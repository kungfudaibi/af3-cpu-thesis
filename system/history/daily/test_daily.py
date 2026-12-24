import unittest
import json
from pathlib import Path
from ledger import migrate,assess
from unittest.mock import patch
from datetime import datetime,timedelta
import daily as d
from policy_daily import period,choose_case,IMAGE,verdict,valid,analyze,options

NOW=datetime(2026,12,15,23,0)
CASE=dict(image=IMAGE,case="1CF3",verified=True,ready=True,rss_gib=13,wall=3634,signature="test")
P=dict(phase="trunk",hot="triangle_attention",sample_self_pct={},nested_model_pct={"triangle_attention":33})


class Tests(unittest.TestCase):
    def setUp(self):
        d.s.clear()
        d.s.update(queue=[],best=[],history=[],archive={})
        self.receipts={}
        self.calls=[]
        for p in [patch.object(d,"save"), patch.object(d,"node",self.node),
                  patch.object(d,"ask",self.ask)]:
            p.start()
            self.addCleanup(p.stop)

    def ask(self,day,role,choices,facts):
        day.setdefault("decisions",{})[role]=dict(reason="test")
        if role.startswith("Forecast:"):
            return getattr(self,"scores",{}).get(role.split()[1].rstrip("."),"2")
        return choices[0]

    def node(self,act,*args):
        if act=="check": return CASE
        key,mode,config=args
        if key not in self.receipts:
            self.calls.append(key)
            conf=[] if config=="default" else config.split(",")
            self.receipts[key]=dict(status="ok",data=dict(verified=True,mode=mode,image=IMAGE,signature="test",
                config=conf,rss_gib=13,profile=P,wall=3420 if conf else 3634))
            return dict(status="running")
        return self.receipts[key]

    def test_daily(self):
        for i in range(6):
            d.tick(NOW+timedelta(minutes=i*68))
        day=d.s["day"]
        self.assertTrue(day["verdict"]["accepted"])
        self.assertEqual(len(self.calls),5)
        self.assertEqual(d.s["best"],["pin"])
        d.tick(NOW+timedelta(hours=7))
        self.assertEqual(len(self.calls),5)
        d.tick(NOW+timedelta(days=1))
        self.assertEqual(len(self.calls),6)
        self.assertEqual(d.s["day"]["base"],["pin"])
        self.assertEqual(len(d.s["archive"]),1)
        day["runs"][0]["wall"]=3000
        self.assertFalse(verdict(day["runs"])["gate"])
        day["runs"][0]["mode"]="profile"
        with self.assertRaises(ValueError): verdict(day["runs"])

    def test_lost_ack(self):
        d.tick(NOW)
        token=d.s["day"]["pending"]["token"]
        with patch.object(d,"node",side_effect=IndexError):
            with self.assertRaises(IndexError): d.tick(NOW)
        self.assertEqual(token,d.s["day"]["pending"]["token"])
        d.tick(NOW+timedelta(minutes=68))
        self.assertEqual(len(self.calls),2)

    def test_yield(self):
        d.tick(NOW)
        self.receipts[self.calls[0]]=dict(status="yielded")
        d.tick(NOW)
        d.tick(NOW)
        self.assertEqual(len(self.calls),1)
        self.assertFalse(d.s["day"]["runs"])

    def test_clock(self):
        self.assertIsNone(period(NOW-timedelta(minutes=1))[0])
        self.assertEqual(period(NOW+timedelta(hours=6)),("2026-12-15",3600))
        self.assertIsNone(period(NOW+timedelta(hours=7))[0])

    def test_case(self):
        self.assertEqual(choose_case([dict(CASE,wall=5000),dict(CASE,wall=600),CASE],25000),CASE)
        self.assertIsNone(choose_case([dict(CASE,ready=False),CASE],1000))
        self.assertFalse(valid({}))

    def test_profile(self):
        stages={k:dict(total_s=v) for k,v in dict(model=100,trunk=54,diffusion=45,confidence=1,
            triangle_attention=33,triangle_multiplication=11,msa=5).items()}
        p=analyze(stages,{})
        self.assertEqual(p["hot"],P["hot"])
        self.assertNotIn("pin",options(p,[],[dict(base=[],hot=p["hot"],toggle="pin")]))
        with self.assertRaises(KeyError): analyze({},{})

    def test_stop(self):
        d.tick(NOW)
        self.receipts[self.calls[0]]=dict(status="busy",why="STOP")
        d.tick(NOW)
        self.assertTrue(d.s["day"]["done"])
        self.assertEqual(d.s["best"],[])

    def test_history_replay(self):
        state=json.loads(Path("evidence/2026-12-15/daily.json").read_text(encoding="utf8"))
        migrate(state)
        migrate(state)
        self.assertEqual(len(state["history"]),1)
        entry=state["history"][0]
        self.assertEqual(entry["outcome"],"first_pair_below_gate")
        self.assertEqual(entry["interruptions"],["login","process","login"])
        self.assertNotIn("pin",options(state["day"]["profile"],[],state["history"]))

    def first_pair(self):
        for minute in (0,68,136):
            d.tick(NOW+timedelta(minutes=minute))

    def test_early_failure(self):
        self.first_pair()
        self.receipts[self.calls[-1]]["data"]["wall"]=3635
        d.tick(NOW+timedelta(minutes=205))
        self.assertEqual(len(self.calls),3)
        self.assertFalse(d.s["day"].get("done"))
        self.assertAlmostEqual(d.s["history"][0]["ratio_AB"],3635/3634)
        d.tick(NOW+timedelta(minutes=208))
        day=d.s["day"]
        self.assertNotEqual(day["toggle"],day["rounds"][0]["toggle"])
        self.assertEqual(day["pending"]["side"],"A")
        self.assertNotEqual(day["pending"]["token"],self.calls[1])
        d.tick(NOW+timedelta(minutes=276))
        self.receipts[self.calls[-1]]["data"]["wall"]=3635
        d.tick(NOW+timedelta(minutes=344))
        self.assertEqual([x["round_no"] for x in d.s["history"]],[1,2])
        self.assertEqual(len(set(self.calls)),5)
        self.assertTrue(day["done"])

    def test_highest_first(self):
        self.scores={"pin":"-2","wait":"3","arena":"10","blocktime":"5"}
        self.first_pair()
        self.assertEqual(d.s["day"]["toggle"],"arena")
        self.receipts[self.calls[-1]]["data"]["wall"]=3700
        d.tick(NOW+timedelta(minutes=200))
        d.tick(NOW+timedelta(minutes=203))
        self.assertEqual(d.s["day"]["toggle"],"blocktime")

    def test_nonpositive(self):
        self.scores=dict.fromkeys(d.SETTINGS,"-2")
        self.first_pair()
        self.assertEqual(len(self.calls),1)
        self.assertEqual(d.s["day"]["outcome"],"no_gain")

    def test_veto_then_continue(self):
        def mock(day,role,choices,facts):
            choice=self.ask(day,role,choices,facts)
            return "veto" if role.startswith("Critic: round 1") else choice
        with patch.object(d,"ask",mock):
            self.first_pair()
        self.assertEqual(len(self.calls),2)
        self.assertEqual(d.s["history"][0]["outcome"],"veto")
        self.assertEqual(d.s["day"]["round_no"],2)

    def test_too_late(self):
        self.first_pair()
        self.receipts[self.calls[-1]]["data"]["wall"]=3700
        d.tick(NOW+timedelta(minutes=300))
        self.assertTrue(d.s["day"]["done"])
        self.assertEqual(len(self.calls),3)

    def test_reverse_next_night(self):
        self.first_pair()
        d.tick(NOW+timedelta(minutes=300))
        self.assertTrue(d.s["day"]["carry"])
        for minute in (0,68,136,204):
            d.tick(NOW+timedelta(days=1,minutes=minute))
        day=d.s["day"]
        self.assertTrue(day["verdict"]["cross_night"])
        self.assertEqual(day["verdict"]["nights"],["2026-12-15"]*2+["2026-12-16"]*2)
        self.assertEqual(len(self.calls),6)
        day["runs"][1]["night"]="2026-12-16"
        with self.assertRaises(ValueError): assess(day)

    def test_no_unmatched_reuse(self):
        self.first_pair()
        d.tick(NOW+timedelta(minutes=300))
        d.s["day"]["case"]=dict(CASE,signature="old")
        d.tick(NOW+timedelta(days=1))
        d.tick(NOW+timedelta(days=1,minutes=68))
        self.assertEqual(d.s["day"]["pending"]["side"],"A")
        self.assertEqual(d.s["day"]["runs"],[])

    def test_budget_favors_complete_batch(self):
        short=dict(CASE,wall=1500)
        self.assertEqual(choose_case([CASE,short],14000),short)
        self.assertIsNone(choose_case([CASE],12000))
