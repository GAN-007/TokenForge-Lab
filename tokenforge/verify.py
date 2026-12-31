"""Verify published archive hashes, split integrity and held-out results."""
from __future__ import annotations
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import argparse,json
from pathlib import Path
import numpy as np
from .data import make_data,arrays,digest
from .model import Config,Transformer,LoRA,dequantize
from .train import load_npz,sha,evaluation
def verify(path):
    p=Path(path);r=json.loads((p/'metrics.json').read_text());cfg=Config(**r['config'])
    for name,meta in r['checkpoints'].items():
        assert sha(p/name)==meta['sha256'],name
        assert (p/name).stat().st_size==meta['bytes'],name
    data=make_data()
    for k,rows in data.items():assert digest(rows)==r['splits'][k]['sha256']
    base=Transformer(cfg,params=load_npz(p/'base.npz'));adapter=LoRA(cfg,rank=r['training']['rank'],alpha=r['training']['alpha'])
    weights=load_npz(p/'lora.npz');adapter.a[:]=weights['a'];adapter.b[:]=weights['b']
    merged=adapter.merged(base)
    for k,v in load_npz(p/'merged.npz').items():np.testing.assert_allclose(merged.p[k],v,rtol=2e-6,atol=2e-6)
    q=Transformer(cfg,params=dequantize(load_npz(p/'int8.npz')))
    for prefix,model in [('base',base),('lora',merged),('int8',q)]:
        for split in ['base_test','adapt_test']:
            expected=r['results'][prefix+'_on_'+split];actual=evaluation(model,arrays(data[split]))
            for k in actual:np.testing.assert_allclose(actual[k],expected[k],rtol=1e-4,atol=1e-5,err_msg=prefix+' '+split+' '+k)
    print('PASS: four checkpoint hashes, six data hashes, merged weights and six held-out result sets.')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',default='artifacts');verify(p.parse_args().out)
