import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import search_loop as loop
from recipes import assess, decode


class SearchTests(unittest.TestCase):
    def setUp(self):
        here = (Path(__file__).resolve().parents[2]/"results/hygon")
        from evidence import replay
        self.reports = replay(here)[0]
        self.rows = [json.loads((here/"explore"/f"round-{i:05}.json").read_text())
                     for i in (1, 2)]

    def test_replay(self):
        for row in self.rows:
            verdict = assess(row["receipt"], row["key"])
            self.assertFalse(verdict["passed"])
            self.assertAlmostEqual(verdict["holdout"]["gain_pct"],
                                   row["decision"]["holdout"]["gain_pct"])
        plan = loop.propose(self.reports, self.rows)
        self.assertEqual(plan["diagnosis"]["previous"]["key"], self.rows[-1]["key"])
        self.assertEqual(plan["diagnosis"]["length"], 128)

    def test_corrupt_evidence(self):
        row = self.rows[0]
        hold = row["receipt"]["history"][1]
        for field, value in (("seed", 245), ("correct", False), ("base_ms", [1]*11),
                             ("candidate_profile", [])):
            with patch.dict(hold, {field: value}), self.assertRaises(ValueError):
                assess(row["receipt"], row["key"])

    def test_recipe(self):
        for key in ("583-8.0.0.0-8.0.0.0-0", "128-8.0.0.0-8.0.128.0-0",
                    "384-8.0.0.0-8.16.64.0-0", "583-8.0.0.0-16.0.0.0-0",
                    "583-8.0.0.0-8.0.0.1-3", "other"):
            with self.assertRaises(ValueError):
                decode(key)

    def test_confirm(self):
        row = self.rows[0]
        for h in row["receipt"]["history"]:
            h["candidate_ms"] = [v*.9 for v in h["base_ms"]]
        self.assertTrue(assess(row["receipt"], row["key"])["passed"])
        row["decision"]["outcome"] = "screen_pass"
        key = loop.propose(self.reports, [row])["key"]
        self.assertEqual(key, row["key"][:-1]+"1")
        with self.assertRaises(ValueError):
            assess(row["receipt"], key)

    def test_no_duplicates(self):
        records = []
        seen = set()
        while True:
            p = loop.propose(self.reports, records)
            if not p:
                break
            self.assertNotIn(p["key"], seen)
            seen.add(p["key"])
            n, _, _, _, axis = decode(p["key"])
            records.append(dict(key=p["key"], hypothesis=p["hypothesis"],
                           decision=dict(length=n, axis=axis, outcome="failed")))
        self.assertGreaterEqual(len(seen), 30)

    def test_pending(self):
        with tempfile.TemporaryDirectory() as td, patch.object(loop, "ROOT", Path(td)), \
             patch.object(loop, "refresh", return_value=(self.reports, [])), \
             patch("source_lookup.enrich"), patch.object(loop, "review") as review:
            remote = Mock(side_effect=[SimpleNamespace(returncode=75), TimeoutError(),
                SimpleNamespace(returncode=0, stdout=json.dumps(self.rows[0]["receipt"]))])
            loop.advance(remote)
            with self.assertRaises(TimeoutError):
                loop.advance(remote)
            result = loop.advance(remote)
            self.assertEqual(result["decision"]["outcome"], "rejected")
            self.assertEqual(review.call_count, 1)
            self.assertEqual(len(set(c.args[0] for c in remote.call_args_list)), 1)
            self.assertFalse((Path(td)/"pending.json").exists())

    def test_stop(self):
        with patch.object(Path, "exists", return_value=True):
            remote = Mock()
            loop.advance(remote)
            remote.assert_not_called()


    def test_novel_tile(self):
        plan = loop.propose(self.reports, [])
        key = "583-8.0.0.0-8.0.152.0-0"
        self.assertNotIn(key, plan["choices"])
        self.assertTrue(loop.allowed(key, plan, set()))
        self.assertFalse(loop.allowed(key, plan, {key}))
        self.assertFalse(loop.allowed("128-8.0.0.0-8.0.80.0-0", plan, set()))
        self.assertFalse(loop.allowed("583-8.16.0.0-8.18.0.0-0", plan, set()))

    def test_refine(self):
        records = self.rows + [dict(key="128-8.0.0.0-8.0.0.1-0", hypothesis="layout",
                                   decision=dict(length=128, axis="pack", outcome="failed"))]
        plan = loop.propose(self.reports, records)
        self.assertIn("583-8.0.0.0-8.18.0.0-0", plan["choices"])
        self.assertNotIn(records[0]["key"], plan["choices"])

    def test_rotation(self):
        last = json.loads((Path(__file__).resolve().parents[2]/"results/hygon/explore"/"round-00003.json").read_text())
        p = loop.propose(self.reports, self.rows+[last])
        self.assertEqual(p["diagnosis"]["previous"]["axis"], "query")
        self.assertEqual(p["diagnosis"]["rotate"], ["pack"])
        self.assertFalse(loop.allowed("583-8.0.0.0-8.0.152.0-0", p, set()))
