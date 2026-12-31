"""A tiny, original causal transformer implemented directly in NumPy.

All operations (including backward propagation) are visible. No deep-learning
framework, external pretrained weights, or external data is used.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class Config:
    vocab: int = 259
    context: int = 32
    width: int = 32
    hidden: int = 64

def softmax(x):
    z = np.exp(x - x.max(axis=-1, keepdims=True))
    return z / z.sum(axis=-1, keepdims=True)

def norm(x, g, b):
    xc = x - x.mean(axis=-1, keepdims=True)
    inv = 1 / np.sqrt((xc * xc).mean(axis=-1, keepdims=True) + 1e-5)
    z = xc * inv
    return z * g + b, (z, inv, g)

def normback(d, cache):
    z, inv, g = cache
    dz = d * g
    dx = inv * (dz - dz.mean(-1, keepdims=True) - z * (dz*z).mean(-1,keepdims=True))
    return dx, (d*z).sum((0,1)), d.sum((0,1))

class Transformer:
    def __init__(self, config=Config(), seed=17, params=None):
        self.c = config
        d,h,v,t = config.width, config.hidden, config.vocab, config.context
        rng = np.random.default_rng(seed)
        def w(a,b,scale=None): return (rng.standard_normal((a,b))* (scale or a**-.5)).astype(np.float32)
        self.p = params if params is not None else {
            'E':w(v,d,.08),'P':w(t,d,.08),
            'Wq':w(d,d),'Wk':w(d,d),'Wv':w(d,d),'Wa':w(d,d),
            'W1':w(d,h),'W2':w(h,d),'Wout':w(d,v,.03),
            'b1':np.zeros(h,np.float32),'b2':np.zeros(d,np.float32),'bout':np.zeros(v,np.float32),
            **{f'g{i}':np.ones(d,np.float32) for i in range(1,4)},
            **{f'b{i+3}':np.zeros(d,np.float32) for i in range(1,4)},
        }
    def forward(self, ids, lora=None):
        p=self.p
        ids=np.asarray(ids,dtype=np.int64)
        if ids.ndim!=2 or not 0<ids.shape[1]<=self.c.context or np.any(ids<0) or np.any(ids>=self.c.vocab):
            raise ValueError('invalid token shape, context or vocabulary index')
        t=ids.shape[1]; d=self.c.width
        e=p['E'][ids]+p['P'][:t]
        n1,l1=norm(e,p['g1'],p['b4'])
        q,k,v=n1@p['Wq'],n1@p['Wk'],n1@p['Wv']
        score=(q@k.transpose(0,2,1)) / np.sqrt(d)
        mask=np.triu(np.ones((t,t),dtype=bool),k=1)
        score=np.where(mask,-1e9,score)
        a=softmax(score)
        z=a@v
        x=e+z@p['Wa']
        n2,l2=norm(x,p['g2'],p['b5'])
        ff=np.tanh(n2@p['W1']+p['b1'])
        y=x+ff@p['W2']+p['b2']
        n3,l3=norm(y,p['g3'],p['b6'])
        ow=p['Wout'] if lora is None else p['Wout']+lora.scale*(lora.a@lora.b)
        logits=n3@ow+p['bout']
        return logits,(ids,n1,l1,q,k,v,a,z,n2,l2,ff,n3,l3,ow)
    def loss_and_grad(self, ids, targets, weights=None, lora=None):
        logits,c=self.forward(ids,lora)
        ids,n1,l1,q,k,v,a,z,n2,l2,ff,n3,l3,ow=c
        prob=softmax(logits)
        y=np.asarray(targets,dtype=np.int64)
        if y.shape!=ids.shape or np.any(y<0) or np.any(y>=self.c.vocab):raise ValueError('invalid target')
        selected=np.take_along_axis(prob,y[...,None],axis=-1)[...,0]
        if weights is None: weights=np.ones_like(y,dtype=np.float32)
        weights=np.asarray(weights,dtype=np.float32)
        if weights.shape!=y.shape or np.any(weights<0) or weights.sum()<=0: raise ValueError('invalid loss weights')
        wt=weights/weights.sum()
        loss=-float(np.sum(wt*np.log(np.maximum(selected,1e-30))))
        dl=prob.copy()
        np.put_along_axis(dl,y[...,None],np.take_along_axis(dl,y[...,None],axis=-1)-1,axis=-1)
        dl*=wt[...,None]
        def flat(a):return a.reshape(-1,a.shape[-1])
        dw=flat(n3).T@flat(dl)
        if lora is not None:
            # Base parameters are never updated in this branch.
            return loss,{'a':lora.scale*dw@lora.b.T,'b':lora.scale*lora.a.T@dw}
        p=self.p;g={}
        g['Wout']=dw;g['bout']=dl.sum((0,1))
        dy,g['g3'],g['b6']=normback(dl@ow.T,l3)
        g['W2']=flat(ff).T@flat(dy);g['b2']=dy.sum((0,1))
        du=(dy@p['W2'].T)*(1-ff*ff)
        g['W1']=flat(n2).T@flat(du);g['b1']=du.sum((0,1))
        dx1,g['g2'],g['b5']=normback(du@p['W1'].T,l2)
        dx=dy+dx1
        g['Wa']=flat(z).T@flat(dx)
        dz=dx@p['Wa'].T
        da=dz@v.transpose(0,2,1);dv=a.transpose(0,2,1)@dz
        ds=a*(da-(da*a).sum(-1,keepdims=True))
        ds/=np.sqrt(self.c.width)
        dq=ds@k;dk=ds.transpose(0,2,1)@q
        g['Wq']=flat(n1).T@flat(dq);g['Wk']=flat(n1).T@flat(dk);g['Wv']=flat(n1).T@flat(dv)
        dn1=dq@p['Wq'].T+dk@p['Wk'].T+dv@p['Wv'].T
        de1,g['g1'],g['b4']=normback(dn1,l1)
        de=dx+de1
        g['E']=np.zeros_like(p['E']);np.add.at(g['E'],ids,de)
        g['P']=np.zeros_like(p['P']);g['P'][:ids.shape[1]]=de.sum(0)
        assert g.keys()==p.keys()
        return loss,g

class LoRA:
    def __init__(self,c=Config(),rank=4,alpha=8.,seed=53):
        self.rank=rank;self.alpha=alpha;self.scale=alpha/rank
        self.a=(np.random.default_rng(seed).normal(0,.05,(c.width,rank))).astype(np.float32)
        self.b=np.zeros((rank,c.vocab),np.float32)
    @property
    def p(self):return {'a':self.a,'b':self.b}
    def merged(self,base):
        p={k:v.copy() for k,v in base.p.items()}
        p['Wout']+=self.scale*(self.a@self.b)
        return Transformer(base.c,params=p)

class Adam:
    def __init__(self,p,lr=.003):
        self.p=p;self.lr=lr;self.step_n=0
        self.m={k:np.zeros_like(v) for k,v in p.items()}
        self.v={k:np.zeros_like(v) for k,v in p.items()}
    def step(self,g):
        self.step_n+=1
        norm2=sum(float(np.sum(a*a)) for a in g.values())
        scale=min(1.,1./max(np.sqrt(norm2),1e-12))
        if not np.isfinite(norm2):raise FloatingPointError('non-finite gradient')
        for k,w in self.p.items():
            a=g[k]*scale
            self.m[k]*=.9;self.m[k]+=.1*a
            self.v[k]*=.999;self.v[k]+=.001*a*a
            mm=self.m[k]/(1-.9**self.step_n);vv=self.v[k]/(1-.999**self.step_n)
            w-=self.lr*mm/(np.sqrt(vv)+1e-8)

def quantize(p):
    """Per-column symmetric int8 weights, float32 vectors/scales."""
    q={}
    for k,m in p.items():
        if m.ndim==2:
            scale=np.maximum(np.max(np.abs(m),axis=0)/127,1e-8).astype(np.float32)
            q[k+'.q']=np.clip(np.rint(m/scale),-127,127).astype(np.int8)
            q[k+'.scale']=scale
        else:q[k]=m.copy()
    return q

def dequantize(q):
    out={}
    for k,m in q.items():
        if k.endswith('.q'):
            n=k[:-2];out[n]=m.astype(np.float32)*q[n+'.scale']
        elif not k.endswith('.scale'):out[k]=m.copy()
    return out
