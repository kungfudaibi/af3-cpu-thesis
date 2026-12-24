from unittest import TestCase
from unittest.mock import patch
from copy import deepcopy
import daily
import learning as l


def day(date="2026-12-17"):
    return dict(date=date,base=[],case=dict(case="case",image="img",signature="v1"),
                profile=dict(hot="op",phase="trunk",sample_self_pct={}),
                log=[dict(mode="profile",response=dict(status="ok",data=dict(torch="t")))],
                decisions={},runs=[],calls=0,policy=l.POLICY)


def fixture(n):
    s=dict(history=[],archive={},day=day())
    for i in range(n):
        d=day("2026-12-%02d"%(i+1))
        d["runs"]=[dict(torch="t",token=str(i))]
        s["archive"][d["date"]]=d
        s["history"].append(dict(date=d["date"],toggle="pin",outcome=dict(
            drift=0,reduction_pct=2,accepted=True,rss_ratio=1),interruptions=[],ratio_AB=.98,
            prediction=10,reason="ok"))
    l.rebuild(s)
    return s


class Tests(TestCase):
    def test_shrink_and_cap(self):
        for n,target in [(0,0),(1,0),(2,0),(3,-3),(12,-5)]:
            s=fixture(n)
            score=l.calibrate(s,s["day"],"pin",5)
            self.assertEqual(target,score["adjustment"])
            self.assertLessEqual(len(score["evidence"]),10)

    def test_no_future_or_mismatch(self):
        s=fixture(4)
        rows=list(s["experience"].values())
        rows[0]["date"]="2026-12-18"
        rows[1]["runtime"]="other"
        rows[2]["env"][2]="changed"
        rows[3]["toggle"]="other"
        self.assertEqual(l.calibrate(s,s["day"],"pin",2)["evidence"],[])

    def test_replay_and_backfill(self):
        s=fixture(2)
        s["history"][1]["source_id"]="2026-12-01/1"
        for _ in range(10): l.rebuild(s)
        self.assertEqual(len(s["experience"]),1)

    def test_cooldown(self):
        s=fixture(1)
        x=s["history"][0]
        x.update(outcome="first_pair_below_gate",ratio_AB=1.02)
        l.rebuild(s)
        for i in range(3):
            self.assertNotIn("pin",l.select(s,s["day"]))
            d=day("2026-12-0"+str(i+2))
            s["archive"][d["date"]]=d
        self.assertIn("pin",l.select(s,s["day"]))
        self.assertFalse(l.calibrate(s,s["day"],"pin",2)["evidence"])

    def test_quarantine_and_no_fallback(self):
        s=fixture(4)
        for key,x in zip(l.SETTINGS,s["history"]):
            x.update(toggle=key,outcome="failed",ratio_AB=None)
        l.rebuild(s)
        self.assertEqual(l.select(s,s["day"]),[])
        s["day"]["case"]["signature"]="new"
        self.assertEqual(len(l.select(s,s["day"])),4)

    def test_infrastructure(self):
        s=fixture(1)
        s["history"][0].update(outcome="incomplete",ratio_AB=None,interruptions=["login"])
        r=next(iter(l.rebuild(s).values()))
        self.assertEqual(r["kind"],"interrupted")
        self.assertIsNone(r["full_gain"])

    def test_exhausted_reflection(self):
        s=fixture(1)
        d=s["day"]
        d.update(done=True,outcome="no_gain")
        s["history"].append(dict(date=d["date"],toggle=None,reason="none",outcome="no_gain",interruptions=[]))
        def ask(d,role,*args):
            d["decisions"][role]=dict(reason="offline test")
            return "coverage"
        l.reflect(s,d,ask)
        before=deepcopy(s)
        l.reflect(s,d,ask)
        self.assertEqual(s,before)
        self.assertEqual(s["hypotheses"][d["date"]]["status"],"pending_review")
        self.assertFalse(l.lessons(s,d))
        self.assertEqual(len(l.lessons(s,day("2026-12-18"))),1)
        self.assertNotIn("offline test",str(l.lessons(s,day("2026-12-18"))))

    def test_failure_does_not_reopen(self):
        s=fixture(0)
        d=s["day"]
        d.update(done=True)
        with patch.object(daily,"s",s),patch.object(daily,"save"),patch.object(daily,"note"), \
             patch.object(daily,"period",return_value=(d["date"],500)), \
             patch.object(l,"reflect",side_effect=ValueError) as f:
            for _ in range(4): daily.postprocess()
            self.assertEqual(f.call_count,2)
            self.assertTrue(d["done"])
