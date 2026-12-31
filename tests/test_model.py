import unittest, numpy as np
from tokenforge.model import Transformer, Config, LoRA, Adam, quantize, dequantize
from tokenforge.data import ByteTokenizer,make_data,arrays
class TestModel(unittest.TestCase):
    def test_tokenizer(self):
        t=ByteTokenizer()
        for s in ['hello','Kenya 🌍',''] :self.assertEqual(t.decode(t.encode(s)),s)
    def test_data(self):
        a=make_data();self.assertEqual(sum(map(len,a.values())),704)
        self.assertEqual(len({r['text'] for rows in a.values() for r in rows}),704)
        for rows in a.values():
            x,y,s=arrays(rows)
            self.assertTrue(np.all(y[np.arange(len(y)),s]==[r['label_byte'] for r in rows]))
    def test_causality(self):
        m=Transformer(Config(width=8,hidden=16))
        x=np.array([[256,97,98,99,100]])
        y=x.copy();y[0,-1]=120
        np.testing.assert_allclose(m.forward(x)[0][:,:-1],m.forward(y)[0][:,:-1],atol=1e-6)
    def test_gradient(self):
        m=Transformer(Config(width=8,hidden=12))
        x=np.array([[256,97,98,99],[256,100,98,99]])
        y=np.array([[97,98,99,257],[100,98,99,257]])
        loss,g=m.loss_and_grad(x,y)
        for k,idx in [('Wq',(0,0)),('Wv',(1,2)),('W1',(1,2)),('Wout',(0,97)),('E',(97,0)),('g2',(0,))]:
            p=m.p[k];o=p[idx];eps=.002
            p[idx]=o+eps;l1=m.loss_and_grad(x,y)[0]
            p[idx]=o-eps;l2=m.loss_and_grad(x,y)[0];p[idx]=o
            self.assertAlmostEqual(float(g[k][idx]),(l1-l2)/(2*eps),delta=.008,msg=k)
    def test_lora_and_quantization(self):
        m=Transformer(Config(width=8,hidden=12));a=LoRA(m.c,rank=2,alpha=2.)
        x=np.array([[256,97,98]]);y=np.array([[97,98,257]])
        original={k:p.copy() for k,p in m.p.items()};opt=Adam(a.p)
        for _ in range(4):opt.step(m.loss_and_grad(x,y,lora=a)[1])
        for k,p in original.items():np.testing.assert_array_equal(p,m.p[k])
        np.testing.assert_allclose(m.forward(x,a)[0],a.merged(m).forward(x)[0],atol=1e-6)
        merged=a.merged(m);q=quantize(merged.p);d=dequantize(q)
        for k,p in d.items():
            if p.ndim==2:self.assertTrue(np.all(np.abs(p-merged.p[k]) < q[k+'.scale']/2+1e-6))
            else:np.testing.assert_array_equal(p,merged.p[k])
        self.assertTrue(np.isfinite(Transformer(m.c,params=d).forward(x)[0]).all())
if __name__=='__main__':unittest.main()
