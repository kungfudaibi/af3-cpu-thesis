from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock,patch
import copy
import json
import math
import tempfile
import unittest

import full_eval as full
import model_queue
import native_kernel as native
import recipes
import research
import search_loop as loop


class NativeTests(unittest.TestCase):
    def setUp(self):
        self.root=(Path(__file__).resolve().parents[2]/"results/hygon")
        self.row=json.loads((self.root/"explore/round-00005.json").read_text(encoding="utf8"))

    def test_real_receipt(self):
        r=self.row
        self.assertEqual(r["model"],research.MODEL)
        self.assertFalse(recipes.assess(r["receipt"],r["key"])["passed"])
        self.assertEqual(loop.feedback(r)["actual"]["outer"],"head")

    def test_boundaries(self):
        for code in ("k0.1.0.1","k128.1.0.1","k1.1.2.1","k8.0.0.0\n","/tmp","k8.0.0.0;"):
            with self.assertRaises(ValueError):
                native.generate(code)

    def test_tamper(self):
        for k,v in (("calls",0),("sha256","other"),("smoke",[float('nan')]*6)):
            with patch.dict(self.row["receipt"]["native"],{k:v}),self.assertRaises(ValueError):
                recipes.assess(self.row["receipt"],self.row["key"])

    def test_distinct_sources(self):
        programs={native.generate(f"k{t}.{a}.{b}.{c}") for t in (1,2,4,8,16,32,64)
                  for a in (0,1) for b in (0,1) for c in (0,1)}
        self.assertEqual(len(programs),56)

    def test_avoid_repeat(self):
        self.assertIsNone(research.design({"key":"other"},[self.row]*4))
        self.assertIsNone(research.design(None,[dict(self.row,decision={"outcome":"screen_pass","axis":"native"})]))

    def test_full_quality(self):
        row=dict.fromkeys(full.LIMITS,0.)
        check=dict(ranking=dict.fromkeys(range(5),0),differences={i:dict(row) for i in range(5)})
        self.assertTrue(full.verified(check))
        check["differences"][1]["ranking_delta"]=math.nan
        self.assertFalse(full.verified(check))

    def test_abba(self):
        rows=[dict(verified=True,elapsed_s=t,peak_rss_kib=100,torch="2.5",calls=int(c!="stock"),program=c)
              for c,t in zip(("stock","sdpa","sdpa","stock"),(100,90,93,100))]
        self.assertTrue(full.judge(rows)["both_pass"])
        rows[2]["elapsed_s"]=101
        self.assertFalse(full.judge(rows)["both_pass"])
        rows[1]["calls"]=0
        with self.assertRaises(ValueError):
            full.judge(rows)

    def test_memory_abba(self):
        a=dict(verified=True,elapsed_s=100,peak_rss_kib=100,torch="2.5",calls=0,program="stock")
        b=dict(a,program="chunk32",calls=1,elapsed_s=101,peak_rss_kib=87)
        self.assertEqual(full.judge([a,b,b,a])["objectives"],["rss"])
        self.assertFalse(full.judge([a,b,dict(b,peak_rss_kib=94),a])["both_pass"])
        c=dict(b,elapsed_s=90,peak_rss_kib=110)
        self.assertFalse(full.judge([a,c,c,a])["both_pass"])

    def test_serialization(self):
        reply=SimpleNamespace(returncode=0,stdout='{"job":"sdpa-20261222T024010Z","status":"running"}')
        with patch.object(model_queue,"save_json"):
            self.assertTrue(model_queue.occupied(Mock(return_value=reply)))
        remote=Mock()
        self.assertFalse(model_queue.promote(remote,[self.row]))
        remote.assert_not_called()


    def test_only_confirmed_583_promoted(self):
        def row(n, verdict):
            return dict(key=f"{n}-8.0.0.0-k8.0.1.0-1",
                        decision=dict(axis="native",length=n,outcome=verdict))
        remote=Mock(return_value=SimpleNamespace(returncode=0,stdout='{"pid":1}'))
        with patch.object(model_queue,"save_json") as save, patch.object(Path,"exists",return_value=False):
            self.assertFalse(model_queue.promote(remote,[row(128,"confirmed"),row(583,"screen_pass")]))
            self.assertTrue(model_queue.promote(remote,[row(583,"confirmed")]))
            remote.assert_called_once_with(model_queue.PREFIX+"model-run k8.0.1.0")
            save.assert_called_once()

    def test_model_history(self):
        items=model_queue.history(self.root/"explore")
        failed=next(i for i in items if i["job"]=="sdpa-20261222T024010Z")
        self.assertEqual(failed["status"],"failed")
        self.assertEqual(failed["wall_s"],[])
        self.assertIn("331/175232",failed["failure"])

    def test_wrong_status_job(self):
        reply=SimpleNamespace(returncode=0,stdout='{"job":"../bad","status":"running"}')
        with self.assertRaises(ValueError):
            model_queue.occupied(Mock(return_value=reply))

    def test_unavailable_counters(self):
        data=loop.feedback(self.row)["bottlenecks"]
        self.assertIn("unavailable",data["candidate"]["pmu"])
        self.assertNotIn("ipc",data["candidate"]["pmu"])
        self.assertGreater(data["static_simd"]["zmm"],0)
