"""Synthetic wiring only. No weights, native operator or model data."""
import tempfile,sys,types,unittest,importlib,json
from pathlib import Path
from unittest.mock import patch
import torch
from design import identity
class Trace(unittest.TestCase):
    def test_pair(self):
        native=torch.softmax
        class Attention:
            num_head=4
            qkv_dim=32
            def forward(self,x):return torch.softmax(x,dim=-1)
        mod=types.ModuleType("xfold.nn.attention")
        mod.GridSelfAttention=Attention
        with patch.dict(sys.modules,{"xfold.nn.attention":mod}):
            import trace53 as t
            from attribution import explain
            with tempfile.TemporaryDirectory() as tmp:
                p=dict(target="softmax",mode="audit",block=1,threads=8,formula="trace53")
                d=Path(tmp)/identity(p)
                d.mkdir()
                (d/"spec.json").write_text(json.dumps(p))
                rows=[]
                fn=Attention.forward
                def drive(*args,**kw):
                    for _ in range(3):
                        x=torch.randn(4,37)
                        torch.testing.assert_close(Attention().forward(x),native(x,-1))
                for arm in ("short","base","candidate"):
                    metrics=d/arm/"metrics"
                    with patch.object(t,"D",Path(tmp)),patch.object(t,"build",return_value=(lambda x:native(x,-1),dict(binary="test"))),patch.object(t.runpy,"run_path",drive),patch.object(sys,"argv",["test",d.name,"baseline",str(metrics)]):
                        try:t.main()
                        finally:Attention.forward=fn
                    r=json.loads((metrics/"dispatch.json").read_text())
                    self.assertEqual(r["calls"],3)
                    self.assertEqual(r["checks"]==0,arm=="base")
                    self.assertIs(torch.softmax,native)
                    rows.append(dict(r,wall=2.))
                gap=explain(rows[-2:])
                self.assertAlmostEqual(gap["historic_gap_s"],579.57142894,places=4)
    def test_programs(self):
        from programs import compose
        for target,words in (("gemm",["rows pack transpose aten","cols k64 aten","rows wide aten"]),
                             ("softmax",["rows center stable","flatten wide aten","rows logsumexp"])):
            for word in words:
                fn,_=compose(dict(mode="compose",threads=8,block=1,target=target,formula=word),None,False)
                x=torch.randn(5,33)
                if target=="gemm":
                    b=torch.randn(6,33).t()
                    torch.testing.assert_close(fn(x,b),x@b)
                else:torch.testing.assert_close(fn(x),torch.softmax(x,-1))
