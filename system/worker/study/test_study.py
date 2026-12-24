import unittest,json,sys,types
from pathlib import Path
from policy import verdict,recommend
def row(name="stock",t=100,m=10):
    return dict(verified=True,program=name,elapsed_s=t,peak_rss_kib=m*1048576,calls=int(name!="stock"),torch="2.5.1")
class Gate(unittest.TestCase):
    def modules(self,modules):
        from contextlib import ExitStack
        stack=ExitStack()
        for name,item in modules.items():
            sys.modules[name]=item
            stack.callback(sys.modules.pop,name,None)
        sys.modules.pop("observe",None)
        stack.callback(sys.modules.pop,"observe",None)
        return stack
    def test_memory(self):
        a,b=row(),row("tile64",101,8)
        self.assertTrue(verdict([a,b,b,a])["confirmed"])
        self.assertFalse(verdict([a,b])["confirmed"])
    def test_time(self):
        a,b=row(),row("cond4",97)
        self.assertTrue(verdict([a,b,b,a])["confirmed"])
        self.assertFalse(verdict([a,b,row("cond4",99),a])["confirmed"])
    def test_rss_regression(self):
        self.assertFalse(verdict([row(),row("cond4",90,11)])["continue_test"])
    def test_time_regression(self):
        self.assertFalse(verdict([row(),row("tile64",104,7)])["continue_test"])
    def test_invalid(self):
        for fail in [dict(verified=False),dict(calls=0),dict(torch="2")]:
            with self.assertRaises(ValueError):verdict([row(),dict(row("tile64"),**fail)])
    def test_rank(self):
        hw=json.loads(Path("smoke.json").read_text())
        prof=dict(elapsed_s=100,targets=dict(attention=dict(seconds=30),multiplication=dict(seconds=40)),
            probes=dict(tile64=dict(valid=True,pairs=[[1,1.01]]*4),tile128=dict(valid=False),
                        packmul=dict(valid=True,pairs=[[1,.9]]*4)))
        self.assertEqual(recommend(hw,prof,row(),None,59)["ranking"][0]["code"],"packmul")
        self.assertEqual(recommend(hw,prof,row(),row("chunk32",100,6),20)["ranking"][0]["code"],"tile64")
        prof["probes"]["packmul"]["valid"]=False
        self.assertFalse(recommend(hw,prof,row(),None,59)["ranking"][0]["eligible"])
    def test_operator_paths(self):
        import torch
        from unittest.mock import patch
        fake=types.ModuleType("xfold")
        fake.fastnn=types.SimpleNamespace(dot_product_attention=lambda q,k,v,mask,bias:q+k+v)
        modules={"xfold":fake}
        for name,cls in [("attention","GridSelfAttention"),("triangle_multiplication","TriangleMultiplication"),("diffusion_head","DiffusionHead")]:
            modules["xfold.nn."+name]=types.SimpleNamespace(**{cls:object})
        with self.modules(modules):
            from observe import probe,sample
            torch.set_num_threads(8)
            x=torch.randn(130,4,2,32)
            def f(x):return fake.fastnn.dot_product_attention(x,x,x,torch.ones(130,2),torch.ones(4,2,2))
            for code in ("tile64","tile128","cond4"):self.assertTrue(probe(f,(x,),{},code)["valid"])
            self.assertEqual(torch.get_num_threads(),8)
            self.assertTrue(probe(lambda a:torch.einsum("ij,jk->ik",a,a),(torch.randn(4,4).T,),{},"packmul")["valid"])
            self.assertTrue(sample(lambda:f(x)))

