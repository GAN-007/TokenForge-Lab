"""Train, adapt, quantize and evaluate TokenForge Lab on synthetic records."""
from __future__ import annotations
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
import argparse,csv,hashlib,io,json,platform,time,zipfile
from pathlib import Path
import numpy as np
from .data import make_data,arrays,digest,ByteTokenizer
from .model import Config,Transformer,LoRA,Adam,softmax,quantize,dequantize

def save_npz(path,weights):
    with zipfile.ZipFile(path,'w') as z:
        for name,arr in sorted(weights.items()):
            buf=io.BytesIO();np.save(buf,arr,allow_pickle=False)
            info=zipfile.ZipInfo(name+'.npy',date_time=(1980,1,1,0,0,0))
            info.compress_type=zipfile.ZIP_DEFLATED
            z.writestr(info,buf.getvalue())
def load_npz(path):
    with np.load(path,allow_pickle=False) as f:return {k:f[k] for k in f.files}
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def measure(model,x,y,steps,lora=None):
    nll=0.;correct=0;label_correct=0;label_nll=0.
    for offset in range(0,len(x),32):
        X,Y=x[offset:offset+32],y[offset:offset+32];S=steps[offset:offset+32]
        p=softmax(model.forward(X,lora)[0]);pred=p.argmax(-1)
        selected=np.take_along_axis(p,Y[...,None],axis=-1)[...,0]
        nll-=float(np.log(np.maximum(selected,1e-30)).sum())
        correct+=int((pred==Y).sum())
        labels=p[np.arange(len(X)),S,Y[np.arange(len(X)),S]]
        label_correct+=int((pred[np.arange(len(X)),S]==Y[np.arange(len(X)),S]).sum())
        label_nll-=float(np.log(np.maximum(labels,1e-30)).sum())
    loss=nll/y.size
    return {'nll':loss,'perplexity':float(np.exp(loss)),'token_accuracy':correct/y.size,
            'label_accuracy':label_correct/len(x),'label_nll':label_nll/len(x),
            'records':len(x),'target_tokens':int(y.size)}
def evaluation(model,triple,lora=None):return measure(model,*triple,lora=lora)
def latency(model,x,reps=40):
    for _ in range(5):model.forward(x)
    start=time.perf_counter()
    for _ in range(reps):model.forward(x)
    return 1000*(time.perf_counter()-start)/reps

def run(out,steps=500,adapt_steps=180,batch=16,seed=2026):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    cfg=Config();model=Transformer(cfg,seed=17);rng=np.random.default_rng(seed)
    data=make_data();a={k:arrays(v) for k,v in data.items()}
    log=[]
    opt=Adam(model.p,lr=.003)
    X,Y,S=a['base_train']
    def record(stage,step,l,metric):
        row={'stage':stage,'step':step,'train_weighted_nll':float(l),'dev_nll':metric['nll'],
             'dev_perplexity':metric['perplexity'],'dev_label_accuracy':metric['label_accuracy']}
        log.append(row)
        print(json.dumps(row),flush=True)
    record('base',0,evaluation(model,a['base_train'])['nll'],evaluation(model,a['base_dev']))
    start=time.perf_counter()
    for i in range(1,steps+1):
        idx=rng.integers(0,len(X),size=batch)
        loss,g=model.loss_and_grad(X[idx],Y[idx])
        opt.step(g)
        if i%50==0 or i==steps:record('base',i,loss,evaluation(model,a['base_dev']))
    train_seconds=time.perf_counter()-start
    save_npz(out/'base.npz',model.p)
    base_hash=sha(out/'base.npz')
    # Development-set-only training monitoring; held-out tests are evaluated after all fitting.
    adapter=LoRA(cfg);opt2=Adam(adapter.p,lr=.025);X,Y,S=a['adapt_train']
    initial_weights=np.ones_like(Y,np.float32);initial_weights[np.arange(len(X)),S]=8.
    record('lora',0,model.loss_and_grad(X,Y,initial_weights,lora=adapter)[0],evaluation(model,a['adapt_dev']))
    start=time.perf_counter()
    for i in range(1,adapt_steps+1):
        idx=rng.integers(0,len(X),size=batch)
        weights=np.ones_like(Y[idx],np.float32)
        weights[np.arange(batch),S[idx]]=8.
        loss,g=model.loss_and_grad(X[idx],Y[idx],weights,lora=adapter)
        opt2.step(g)
        if i%20==0 or i==adapt_steps:record('lora',i,loss,evaluation(model,a['adapt_dev'],adapter))
    adapt_seconds=time.perf_counter()-start
    save_npz(out/'lora.npz',adapter.p)
    save_npz(out/'base-verification.tmp.npz',model.p)
    assert sha(out/'base-verification.tmp.npz')==base_hash,'base changed during LoRA adaptation'
    (out/'base-verification.tmp.npz').unlink()
    merged=adapter.merged(model);save_npz(out/'merged.npz',merged.p)
    testprobe=a['adapt_test'][0][:4]
    max_merge=float(np.max(np.abs(model.forward(testprobe,adapter)[0]-merged.forward(testprobe)[0])))
    assert max_merge<1e-5
    q=quantize(merged.p);save_npz(out/'int8.npz',q)
    start=time.perf_counter();deq=Transformer(cfg,params=dequantize(q));dequant_ms=1000*(time.perf_counter()-start)
    results={'base_on_base_test':evaluation(model,a['base_test']),
             'base_on_adapt_test':evaluation(model,a['adapt_test']),
             'lora_on_adapt_test':evaluation(merged,a['adapt_test']),
             'lora_on_base_test':evaluation(merged,a['base_test']),
             'int8_on_adapt_test':evaluation(deq,a['adapt_test']),
             'int8_on_base_test':evaluation(deq,a['base_test'])}
    sizes={p.name:{'bytes':p.stat().st_size,'sha256':sha(p)} for p in [out/'base.npz',out/'lora.npz',out/'merged.npz',out/'int8.npz']}
    report={'schema_version':1,'experiment':'Original synthetic next-byte prediction; CPU NumPy; no pretrained weights',
            'python':platform.python_version(),'numpy':np.__version__,'config':cfg.__dict__,
            'training':{'seed':seed,'model_seed':17,'adapter_seed':53,'steps':steps,'adapt_steps':adapt_steps,
                        'batch':batch,'base_lr':.003,'lora_lr':.025,'lora_label_weight':8,'rank':4,'alpha':8,
                        'base_seconds':train_seconds,'adapter_seconds':adapt_seconds},
            'splits':{k:{'records':len(v),'sha256':digest(v)} for k,v in data.items()},
            'results':results,'parameters':{'base':sum(m.size for m in model.p.values()),
                        'lora':sum(m.size for m in adapter.p.values())},
            'weights':{'float32_raw_bytes':sum(m.nbytes for m in merged.p.values()),
                       'int8_raw_bytes':sum(m.nbytes for m in q.values()),'adapter_raw_bytes':sum(m.nbytes for m in adapter.p.values()),
                       'base_frozen_sha256':base_hash,'merge_max_abs_logit_delta':max_merge},
            'timing':{'benchmark_batch':4,'repetitions':40,'float32_ms_per_batch':latency(merged,testprobe),
                      'int8_dequantized_ms_per_batch':latency(deq,testprobe),
                      'one_time_dequantization_ms':dequant_ms,
                      'note':'float32 and dequantized int8 both run float32 kernels; not native integer acceleration'},
            'checkpoints':sizes}
    (out/'metrics.json').write_text(json.dumps(report,indent=2)+'\n')
    with (out/'loss_curve.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=log[0]);w.writeheader();w.writerows(log)
    with (out/'data_manifest.json').open('w') as f:json.dump(report['splits'],f,indent=2)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for axes,stage in zip(ax,['base','lora']):
        rows=[r for r in log if r['stage']==stage];x=[r['step'] for r in rows]
        axes.plot(x,[r['dev_nll'] for r in rows],marker='o',label='Held-out development NLL')
        axes.plot(x,[r['train_weighted_nll'] for r in rows],alpha=.7,marker='.',label='Training objective')
        axes.set(title='Base training' if stage=='base' else 'Frozen-base LoRA adaptation',xlabel='Optimizer step',ylabel='Negative log likelihood')
        axes.grid(alpha=.2);axes.legend(fontsize=7)
    fig.suptitle('TokenForge Lab | Synthetic CPU experiment');fig.savefig(out/'loss_curve.png',dpi=150);plt.close(fig)
    print(json.dumps(report,indent=2),flush=True)
    return report
def demo(out,kind,prompt):
    out=Path(out);cfg=Config();tok=ByteTokenizer()
    if kind=='int8':p=dequantize(load_npz(out/'int8.npz'))
    else:p=load_npz(out/('base.npz' if kind=='base' else 'merged.npz'))
    model=Transformer(cfg,params=p)
    ids=[tok.BOS]+tok.encode(prompt,edges=False)
    for _ in range(9):
        n=int(model.forward(np.array([ids[-cfg.context:]],dtype=np.int64))[0][0,-1].argmax())
        if n==tok.EOS:break
        ids.append(n)
    print(tok.decode(ids))
def main():
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='cmd',required=True)
    train=sub.add_parser('train');train.add_argument('--out',default='artifacts');train.add_argument('--steps',type=int,default=500);train.add_argument('--adapt-steps',type=int,default=180)
    infer=sub.add_parser('demo');infer.add_argument('--out',default='artifacts');infer.add_argument('--model',choices=['base','lora','int8'],default='lora');infer.add_argument('--prompt',default='id=0700;kind=B;tag=')
    args=p.parse_args()
    if args.cmd=='train':run(args.out,args.steps,args.adapt_steps)
    else:demo(args.out,args.model,args.prompt)
if __name__=='__main__':main()
