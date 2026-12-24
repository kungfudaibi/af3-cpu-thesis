"""Offline smoke through stage report, operator replays, ranking and cloud summary."""
import types,sys,json,tempfile,unittest,shutil,os
from pathlib import Path
from unittest.mock import patch
from policy import recommend

class Replay(unittest.TestCase):
    def modules(self,modules):
        from contextlib import ExitStack
        stack=ExitStack()
        for name,item in modules.items():
            sys.modules[name]=item
            stack.callback(sys.modules.pop,name,None)
        sys.modules.pop("observe",None)
        stack.callback(sys.modules.pop,"observe",None)
        return stack
    def test_report(self):
        import torch
        torch.set_num_threads(8)
        modules={}
        fake=types.ModuleType("xfold")
        fake.fastnn=types.SimpleNamespace(dot_product_attention=lambda q,k,v,mask,bias:q+k+v)
        modules["xfold"]=fake
        class Grid:
            num_head,qkv_dim=4,32
            def forward(self,x):
                return fake.fastnn.dot_product_attention(x,x,x,mask=torch.ones(130,2),bias=torch.ones(4,2,2))
        class Mul:
            def forward(self,x):return torch.einsum(self.equation,x,x)
        class Cond:
            def _conditioning(self,x):return (x*2,x+1)
        for name,cls,obj in [("attention","GridSelfAttention",Grid),("triangle_multiplication","TriangleMultiplication",Mul),("diffusion_head","DiffusionHead",Cond)]:
            modules["xfold.nn."+name]=types.SimpleNamespace(**{cls:obj})
        with tempfile.TemporaryDirectory() as temp,self.modules(modules):
            sys.modules.pop("observe",None)
            import observe
            m=Path(temp)
            def driver(*a,**kw):
                for axis,eq in [(False,"ij,jk->ik"),(True,"ji,jk->ik")]:
                    g=Grid()
                    g.transpose=axis
                    g.forward(torch.randn(130,4,2,32))
                    z=Mul()
                    z.equation=eq
                    z.forward(torch.randn(4,4))
                Cond()._conditioning(torch.randn(4,4))
                (m/"elapsed.json").write_text('{"elapsed_s":1}')
                (m/"stage_times.json").write_text(json.dumps({k:dict(total_s=1,count=1) for k in ["model","trunk","diffusion","confidence"]}))
                raise SystemExit(0)
            with patch.object(sys,"argv",["observe.py","profile","stages",str(m)]),patch.object(observe.runpy,"run_path",driver):
                observe.main()
            out=json.loads((m/"profile.json").read_text())
            self.assertEqual(len(out["probes"]),4)
            for r in out["probes"].values():self.assertTrue(r.get("valid"),str(r))
            plan=recommend(json.loads(Path("smoke.json").read_text()),out,dict(elapsed_s=1,peak_rss_kib=1024),None,25)
            self.assertEqual(len(plan["ranking"]),4)
            sys.path.insert(0,str(Path("../../kunpeng").resolve()))
            from summary import generate
            node=m/"thesis-kunpeng"
            for d in ("history","measurements"):(node/d).mkdir(parents=True,exist_ok=True)
            for stem in ("bw1100","biv150"):
                (node/"history"/(stem+".json")).write_text(json.dumps(dict(device=stem,timing_gate=True,speedup=1,pairs=[dict(native=1,candidate=1)]*2)))
            (node/"measurements/calibration.json").write_text('{"history":[]}')
            (node/"study.json").write_text(json.dumps(dict(phase="complete",profile=out,plan=plan,results=[],after="test",utc="sim")))
            self.assertIn("tile64",generate(m))

