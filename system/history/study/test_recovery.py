"""Exercise the actual supervisor without SSH, company API or QQ."""
import importlib.util
import json
import sys
import types
import unittest
from unittest.mock import patch
from pathlib import Path
from subprocess import TimeoutExpired
from test_policy import fixture, ROOT


class LoopTests(unittest.TestCase):
    def setUp(self):
        self.calls = []
        self.sent = []
        state = {"history":[], "queue":[], "attempts":0}
        runtime = types.ModuleType("runtime")
        runtime.s = state
        runtime.save = runtime.flush = lambda:None
        runtime.event = self.sent.append
        runtime.remote = self.measure
        api = types.ModuleType("autopilot.maas_client")
        api.MaaSClient = lambda **kw:types.SimpleNamespace(planner_model="fake",_call_once=self.reply)
        spec = importlib.util.spec_from_file_location("simulation",Path(__file__).with_name("agent.py"))
        self.agent = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules,{"autopilot.maas_client":api, "runtime":runtime}):
            spec.loader.exec_module(self.agent)

    def reply(self,model,messages,*args,**kwargs):
        options = json.loads(messages[1]["content"])["options"]
        return json.dumps(dict(choice=options[0],reason="test"))

    def measure(self,job):
        self.calls.append(job)
        result = fixture(.7 if job.startswith("256_where") else .64)
        return json.dumps(dict(result, job=job))

    def test_replay(self):
        a = self.agent
        a.run()
        self.assertEqual(len(self.calls),6)
        self.assertEqual(len(set(self.calls)),6)
        self.assertTrue(a.s["holdout_pass"])
        self.assertEqual(a.s["attempts"],15)
        self.assertEqual([h["promote"] for h in a.s["history"]],[True,False,False])
        a.s["finished"] = False
        a.run()
        self.assertEqual(len(self.calls),6)
        self.assertEqual(a.s["attempts"],15)

    def test_disconnect(self):
        a = self.agent
        status = iter([TimeoutExpired("ssh",40),"RUNNING",json.dumps(fixture(.7))])
        def poll(job):
            self.calls.append(job)
            reply = next(status)
            if isinstance(reply,Exception):
                raise reply
            return reply
        a.remote = poll
        with patch.object(a.time,"sleep"):
            a.measure(ROOT)
            a.measure(ROOT)
        self.assertEqual(self.calls,[ROOT]*3)
        self.assertEqual(len(self.sent),2)
        self.assertNotIn("pending",a.s)

    def test_missing_profile(self):
        a = self.agent
        data = fixture(.7)
        data["cases"][0]["profile_ms"] = []
        a.remote = lambda job:json.dumps(data)
        with self.assertRaises(ValueError):
            a.run()
        self.assertEqual(a.s["attempts"],0)

    def test_yield(self):
        self.agent.remote = lambda job:"YIELDED"
        with self.assertRaises(self.agent.Pause):
            self.agent.run()
        self.assertEqual(self.agent.s["attempts"],0)

