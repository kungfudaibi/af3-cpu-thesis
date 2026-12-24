from pathlib import Path
import unittest,json,sys,tempfile,os,types
from unittest.mock import patch
import council as c
from design import valid,identity,eligible,expr,candidates,estimate
def proposal(k):return next(candidates(k))
def history(keys):
    out=[]
    for key in keys:
        p=next(p for p in candidates(key) if identity(p) not in [r["id"] for r in out])
        out.append(dict(spec=p,id=identity(p),status="rejected"))
    return out
def fixture(arch):
    targets={k:dict(seconds=v) for k,v in [("attention",30),("multiplication",15),("conditioning",12)]}
    samples=dict(attention=[dict(op="aten::_softmax",self_pct=50)],multiplication=[
        dict(op="aten::copy_",self_pct=20),dict(op="aten::sigmoid",self_pct=20)],conditioning=[dict(op="aten::silu",self_pct=16)])
    return dict(arch=arch,phase="complete",after="job1",profile=dict(targets=targets,elapsed_s=100,samples=samples),
        baseline=dict(elapsed_s=111),plan=dict(limit_gib=25,baseline_rss_gib=12,ridge_flops_per_byte=3,ranking=[]),
        hardware=dict(curve=[],torch="2"))
class Tests(unittest.TestCase):
    def setUp(self):
        t=tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.addCleanup(os.chdir,os.getcwd())
        os.chdir(t.name)
        c.D.mkdir()
        self.m=patch.object(c,"call",side_effect=lambda role,prompt,facts:dict(role=role,response=dict(
            target="softmax",spec=proposal("softmax"),hypothesis="test")))
        self.mock=self.m.start()
        self.addCleanup(self.m.stop)
    def test_forgery(self):
        for bad in ("x ;","x x","x open","1","x <","x )","x "*30):
            with self.assertRaises(ValueError):expr(bad)
        with self.assertRaises(ValueError):valid(dict(proposal("softmax"),threads=100))
    def test_rotation(self):
        h=history(["softmax","softmax"])
        self.assertNotIn("softmax",eligible(h))
        p=c.choose(fixture("aarch64"),h,30)
        self.assertNotEqual(p["spec"]["target"],"softmax")
        self.assertEqual(self.mock.call_count,4)
        self.assertEqual(p["source"],"fallback")
        self.assertIn("softmax",eligible(history(["softmax","softmax","silu","layout"])))
    def test_revision(self):
        def answer(role,prompt,facts):
            if role=="revision":return dict(role=role,response=dict(pick="1",hypothesis="repaired"))
            return dict(role=role,response=dict(spec=proposal("softmax"),hypothesis="duplicate"))
        self.mock.side_effect=answer
        h=history(["softmax"])
        r=c.choose(fixture("aarch64"),h,30)
        self.assertEqual(r["source"],"revised")
        self.assertEqual(r["repair_errors"],["duplicate"])
        self.assertNotEqual(r["id"],h[0]["id"])
    def test_platform(self):
        self.assertEqual(set(c.choose(fixture("x86_64"),[],0)["facts"]["allowed"]),{"gemm","bmm"})
        self.assertNotIn("gemm",c.choose(fixture("aarch64"),[],0)["facts"]["allowed"])
    def test_expert(self):
        self.mock.side_effect=lambda role,prompt,facts:dict(role=role,response=dict(pick=1,reason="expert"))
        self.assertEqual(c.choose(fixture("aarch64"),[],0)["source"],"expert_pick")
    def test_dedupe(self):
        h=history(["softmax"])
        p=c.choose(fixture("x86_64"),h,6)
        self.assertNotEqual(p["id"],h[0]["id"])
    def test_coverage(self):
        self.assertEqual(estimate(fixture("x86_64"))["softmax"]["approx_wall_pct"],15)
    def test_wait(self):
        for phase in ("running","queued","failed"):
            c.tick("x86_64",dict(fixture("x86_64"),phase=phase))
        c.tick("x86_64",fixture("aarch64"))
        Path("STOP").touch()
        c.tick("aarch64",fixture("aarch64"))
        self.assertFalse(c.P.exists())
        self.assertFalse(self.mock.called)
    def test_ack(self):
        s=fixture("aarch64")
        c.tick("aarch64",s)
        p=c.read(c.P)
        self.assertEqual(p["source"],"author")
        c.tick("aarch64",s)
        self.assertEqual(c.read(c.P)["id"],p["id"])
        r=dict(p["wire"],status="done",micro=dict(groups=[dict(seed=k,pairs=[[10,9]]*12,quality=True) for k in (173,409)]))
        with self.assertRaises(ValueError):c.finish(p,dict(r,arch="x86_64"),s)
        c.save_json(c.IN,r)
        c.tick("aarch64",s)
        row=c.read(c.D/"round-00001.json")
        self.assertEqual(row["status"],"screen_only")
        self.assertNotEqual(row["id"],c.read(c.P)["id"])
        self.assertEqual(c.read(c.P)["round"],2)
    def test_screen(self):
        groups=[dict(seed=k,pairs=[[10,9]]*12,quality=True) for k in (173,409)]
        r=dict(micro=dict(groups=groups))
        self.assertTrue(c.screen(r)[0])
        groups[1]["pairs"]=[[10,11]]*12
        self.assertFalse(c.screen(r)[0])
        groups[1]["pairs"]=[[10,9]]*2
        with self.assertRaises(ValueError):c.screen(r)
    def test_cross_host(self):
        s=fixture("x86_64")
        c.tick("x86_64",s)
        calls=[]
        def remote(cmd):
            calls.append(cmd)
            return types.SimpleNamespace(returncode=75)
        c.tick("x86_64",s,remote)
        self.assertIn("gate.py lab ",calls[0])
        self.assertTrue(c.P.exists())

    def test_independent_verdict(self):
        a=dict(verified=True,program="stock",elapsed_s=100,peak_rss_kib=100,torch="2",calls=0)
        b=dict(a,program="op",elapsed_s=95,calls=5)
        r=dict(verified=True,short=b,rows=[a,b,b,a],verdict=dict(both_pass=True))
        self.assertTrue(c.audit_full(r,"op"))
        r["rows"][2]=dict(b,peak_rss_kib=109)
        self.assertFalse(c.audit_full(r,"op"))
        r["rows"][2]=dict(b,calls=0)
        self.assertFalse(c.audit_full(r,"op"))
