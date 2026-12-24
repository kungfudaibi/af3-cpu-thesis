import os,tempfile,unittest,json
from pathlib import Path
from test_council import fixture
from iteration import plan,diagnosis
from design import valid,identity
from attribution import explain
class Loop(unittest.TestCase):
    def test_gap(self):
        rows=[dict(wall=100,op=20,attention=45,checks=0),dict(wall=103,op=17,attention=44,checks=1)]
        d=explain(rows)
        self.assertAlmostEqual(sum(v for k,v in d.items() if k.endswith(("_error_s","_delta_s"))),d["gap_s"])
    def test_schema(self):
        for formula in ("rows rows aten","wide onednn","evil aten","rows ;cmd","rows k32 k64 aten"):
            with self.assertRaises(ValueError):valid(dict(target="gemm",formula=formula,mode="compose",threads=8,block=1))
    def test_regenerate_and_reject_repeat(self):
        root=os.getcwd()
        with tempfile.TemporaryDirectory() as tmp:
            os.chdir(tmp)
            try:
                def call(role,*a):return dict(role=role,response=dict(program="rows stable",hypothesis="test",prediction="test",falsifier="test"))
                study=fixture("aarch64")
                audit=plan(study,[],call,lambda *a:None)
                self.assertEqual(len(audit["agents"]),4)
                audit.update(round=74,receipt={},status="diagnosed",outcome=dict(diagnosis={"matched_53":True,"measured_pct":2.5}))
                p=plan(study,[audit],call,lambda *a:None)
                self.assertEqual(p["facts"]["evidence"]["softmax"]["approx_wall_pct"],2.5)
                p.update(round=75,receipt={},status="rejected")
                self.assertIsNone(plan(study,[audit,p],call,lambda *a:None))
            finally:os.chdir(root)
    def test_rotate(self):
        from iteration import cooldown
        h=[dict(spec=dict(mode="compose",formula=p),status="rejected_quality") for p in ("pack onednn","rows onednn")]
        self.assertEqual(cooldown(h),["onednn"])
        h.append(dict(spec=dict(mode="compose",formula="pack aten"),status="rejected"))
        self.assertFalse(cooldown(h))
    def test_memory(self):
        from iteration import lessons
        h=[dict(spec=dict(mode="compose",formula="pack onednn"),status="rejected_quality")]
        self.assertEqual(lessons(h)["pack"],dict(tested=1,mismatch=1,passed_screen=0,confirmed=0))
    def test_partial(self):
        with self.assertRaises(ValueError):diagnosis(dict(diagnosis=dict(samples=[])))
