import unittest,math,tempfile,ctypes
from pathlib import Path
from design import candidates
from lower import build
class Tensor:
    class Dev:type="cpu"
    device=Dev()
    dtype="fp32"
    ndim=2
    shape=(2,7)
    def __init__(self,x):self.data=(ctypes.c_float*14)(*x)
    def is_contiguous(self):return True
    def contiguous(self):return self
    def stride(self):return (7,1)
    def numel(self):return 14
    def data_ptr(self):return ctypes.addressof(self.data)
class Compilers(unittest.TestCase):
    def test_generated(self):
        import types,sys
        from unittest.mock import patch
        x=[-3.,0.,.5,2.,1.,4.,5.]*2
        with tempfile.TemporaryDirectory() as root,patch.dict(sys.modules,torch=types.SimpleNamespace(
                empty_like=lambda *a,**k:Tensor([0]*14),float32="fp32",preserve_format=True)):
            for target in ["sigmoid","silu","softmax"]:
                for i,p in enumerate(candidates(target)):
                    if i==2:break
                    d=Path(root)/(target+str(i))
                    d.mkdir()
                    fn,meta=build(p,d)
                    out=fn(Tensor(x))
                    for v,y in zip(x,out.data):
                        ref=(v if target=="silu" else 1)/(1+math.exp(-v))
                        if target=="softmax":ref=math.exp(v)/sum(math.exp(t) for t in x[:7])
                        self.assertAlmostEqual(y,ref,places=6)

