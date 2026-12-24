import json
import importlib.util
import sys
import types
import unittest
from unittest.mock import patch
from pathlib import Path
from critic import evidence, compare, promoted
from test_policy import fixture


def result(job,ratio):
    return dict(fixture(ratio),job=job,rows=int(job.split("_")[0]))


class CampaignTests(unittest.TestCase):
    def setUp(self):
        runtime = types.ModuleType("runtime")
        runtime.event = runtime.flush = runtime.save = lambda *a: None
        runtime.grid = b"test"
        runtime.digest = "a"*64
        runtime.s = dict(pending="16_reuse_907",history=[dict(trial="256_where_245",score=.8)]*3,
                         measurements={j:result(j,r) for j,r in [("256_where_245",.8),
                          ("256_where_907",.8),("16_reuse_245",.6)]})
        agent = types.ModuleType("agent")
        agent.Pause = RuntimeError
        agent.small = lambda x:x
        self.veto = False
        def ask(key,role,opts,facts):
            choice = opts[0]
            if key.endswith("critic_pre") and self.veto:
                choice = "veto"
            return dict(choice=choice,reason="fixture")
        agent.ask = ask
        spec = importlib.util.spec_from_file_location("sandbox_campaign",Path(__file__).with_name("campaign.py"))
        self.m = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules,{"runtime":runtime,"agent":agent}):
            spec.loader.exec_module(self.m)
        self.m.finish = lambda:None
        self.jobs = []
        def request(n,job):
            self.jobs.append(job)
            return json.dumps(result(job,[.6,.5,.4,.4][len(self.jobs)-1]))
        self.m.request = request

    def test_complete_and_recover(self):
        for _ in range(14):
            c = self.m.init()
            if c["phase"]=="done":
                break
            self.m.step(c)
        self.assertEqual(c["phase"],"done")
        self.assertEqual(len(set(self.jobs)),4)
        self.assertEqual(c["winner"],c["parent"])
        self.assertTrue(c["verification"]["promote"])
        self.assertIn("absolute_error_pp",c["history"][0]["check"])

    def test_veto(self):
        self.veto = True
        c = self.m.init()
        for _ in range(5):
            self.m.step(c)
        self.assertEqual(self.jobs,["16_reuse_907"])
        self.assertEqual(c["winner"],c["initial"])

    def test_mismatch_and_noise(self):
        a,b = "256_where_245","16_reuse_907"
        base = evidence(a,{a:result(a,.8)})
        with self.assertRaises(ValueError):
            compare(base,evidence(b,{b:result(b,.5)}))
        b = "16_reuse_245"
        trial = evidence(b,{b:result(b,.7)})
        trial["cases"]["mixed0"]["mad"] = .15
        check = compare(base,trial)
        self.assertTrue(check["gate"])
        self.assertFalse(promoted(check,dict(choice="accept"),dict(choice="support")))
        check["noise_clear"] = True
        self.assertFalse(promoted(check,dict(choice="accept"),dict(choice="insufficient")))

    def test_stop_on_drift(self):
        c = self.m.init()
        c["hashes"]["agent.py"] = "changed"
        with self.assertRaises(RuntimeError):
            self.m.init()

    def test_yield(self):
        c = self.m.init()
        self.m.request = lambda n,job:"YIELDED"
        self.m.step(c)
        self.assertEqual(c["attempts"][c["pending"]],2)
        self.assertFalse(c["records"])

