import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import evidence
import night


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        self.root = (Path(__file__).resolve().parents[2]/"results/hygon")
        self.data = json.loads((self.root / "test-2026-12-22.json").read_text())

    def test_noisy_winner(self):
        d = evidence.audit(self.data)[0]
        self.assertEqual((d["original"], d["selected"], d["wins"]), (4, 8, 7))
        self.assertAlmostEqual(d["gain_pct"], -7.82, places=2)
        self.assertEqual(d["p"], 3134 / 4096)

    def test_valid_win(self):
        state = json.loads((self.root / "run-20261222-014022.json").read_text())
        d = evidence.audit(state)[0]
        self.assertEqual((d["selected"], d["wins"], d["p"]), (5, 12, 1/4096))

    def test_ties_and_zero(self):
        self.assertEqual(evidence.paired([1]*12, [1]*12)["p"], 1)
        self.assertEqual(evidence.paired([2]*12, [1]*3+[4]*3+[2]*6)["p"], 42/64)

    def test_bad_sample(self):
        for bad in (True, 0, -1, float("nan"), float("inf")):
            self.data["history"][0]["holdout"]["samples_ms"]["4"][0] = bad
            with self.assertRaises(ValueError):
                evidence.audit(self.data)

    def test_missing_pair(self):
        self.data["history"][0]["initial"]["samples_ms"]["8"].pop()
        with self.assertRaises(ValueError):
            evidence.audit(self.data)

    def test_mismatch(self):
        for key, val in (("length", 384), ("seed", 245), ("medians", {})):
            with patch.dict(self.data["history"][0]["holdout"], {key: val}):
                with self.assertRaises(ValueError):
                    evidence.audit(self.data)

    def test_idle(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for name in ("first_run.json", "test-2026-12-22.json",
                         "run-20261222-014022.json", "run-20261222-014106.json"):
                (root / name).write_bytes((self.root / name).read_bytes())
            old = Path.cwd()
            try:
                os.chdir(root)
                with patch.object(night, "remote") as remote:
                    self.assertFalse(night.main())
                    remote.assert_not_called()
                with patch.object(evidence, "save_json") as save:
                    self.assertEqual(evidence.refresh(root)[1], ["", "", ""])
                    save.assert_not_called()
            finally:
                os.chdir(old)

    def test_new_receipt(self):
        with tempfile.TemporaryDirectory() as folder:
            old = Path.cwd()
            try:
                os.chdir(folder)
                with patch.object(night, "plan", return_value="357"), \
                     patch.object(night, "remote") as remote, \
                     patch.object(night, "send", create=True) as send:
                    remote.return_value.returncode = 0
                    remote.return_value.stdout = json.dumps(self.data)
                    self.assertTrue(night.main())
                    self.assertIn("128 选 8", send.call_args.args[0])
                    reports, choices = evidence.refresh(Path("."))
                    self.assertEqual(choices, ["57", "37", "35"])
                    self.assertEqual(reports[0][0][4]["selected"], 8)
            finally:
                os.chdir(old)

