import unittest,sys,tempfile
from pathlib import Path
import torch
from checks import compare
from design import valid,identity
from matrix import backend

class Checks(unittest.TestCase):
    def test_all_elements(self):
        with tempfile.TemporaryDirectory() as d:
            x=torch.randn(1801,583)
            y=torch.softmax(x,-1)
            compare(y,x,torch.softmax,Path(d))
            y[-1,-1]+=0.1
            with self.assertRaises(AssertionError):compare(y,x,torch.softmax,Path(d))
    def test_backends(self):
        p=dict(target="gemm",mode="openblas",formula="none",threads=8,block=1)
        self.assertNotEqual(identity(p),identity(dict(p,mode="onednn")))
        for alt in [dict(p,threads=0),dict(p,mode="other"),dict(p,mode="onednn",threads=4)]:
            with self.assertRaises(ValueError):valid(alt)
    def test_stride(self):
        x=torch.randn(15,17,512)
        a,b=x.chunk(2,-1)
        z=a.reshape(-1,a.shape[-1])
        self.assertEqual(z.data_ptr(),x.data_ptr())
        self.assertEqual(z.stride(),(512,1))
        self.assertTrue(torch.equal(z.flatten(),a.flatten()))
if __name__=="__main__":unittest.main()

