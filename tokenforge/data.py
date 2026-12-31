"""Deterministic synthetic records; no real user data or market information."""
from __future__ import annotations
import hashlib
import json
import numpy as np

class ByteTokenizer:
    BOS=256; EOS=257; PAD=258
    vocab=259
    def encode(self,text,edges=True):
        raw=list(text.encode('utf-8'))
        return [self.BOS]+raw+[self.EOS] if edges else raw
    def decode(self,ids):
        return bytes(int(i) for i in ids if 0<=int(i)<256).decode('utf-8',errors='replace')

def make_data():
    bounds={'base_train':(0,384),'base_dev':(384,448),'base_test':(448,512),
            'adapt_train':(512,640),'adapt_dev':(640,672),'adapt_test':(672,704)}
    out={}
    tok=ByteTokenizer()
    for name,(a,b) in bounds.items():
        rows=[]
        for i in range(a,b):
            # Category derives from a deterministic hash, not ID parity.
            k=hashlib.sha256(f'tokenforge-v1:{i}'.encode()).digest()[0]%3
            prefix=f'id={i:04d};kind={chr(65+k)};tag='
            label=('xyz' if name.startswith('base') else 'qrs')[k]
            text=prefix+label+'\n'
            tokens=tok.encode(text)
            rows.append({'id':i,'text':text,'tokens':tokens,'label_step':len(prefix.encode()),'label_byte':ord(label)})
        out[name]=rows
    assert len({r['id'] for rows in out.values() for r in rows})==sum(map(len,out.values()))
    assert len({r['text'] for rows in out.values() for r in rows})==sum(map(len,out.values()))
    return out

def arrays(rows):
    ids=np.asarray([r['tokens'] for r in rows],dtype=np.int64)
    return ids[:,:-1],ids[:,1:],np.asarray([r['label_step'] for r in rows],dtype=np.int64)

def digest(rows):
    raw='\n'.join(json.dumps(x,sort_keys=True,separators=(',',':')) for x in rows)+'\n'
    return hashlib.sha256(raw.encode()).hexdigest()
