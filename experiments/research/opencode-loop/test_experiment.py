import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import experiment


class ExperimentLedgerTest(unittest.TestCase):
    def test_busy_lease_releases_budget_and_allows_identical_retry(self):
        proposal = dict(
            runtime="torch", question="Scheduler smoke", why="Verify retry",
            gate="Exit zero", program="print(42)",
        )
        responses = [
            subprocess.CompletedProcess([], 75),
            subprocess.CompletedProcess([], 75),
            subprocess.CompletedProcess([], 0),
        ]
        with tempfile.TemporaryDirectory() as workspace:
            directory = Path(workspace)
            with patch.object(experiment.subprocess, "run", side_effect=responses) as ssh:
                for _ in range(2):
                    busy = experiment.run(proposal, directory, budget=1)
                    self.assertTrue(busy["retryable"])
                    self.assertFalse((directory / "runs" / "01").exists())
                finished = experiment.run(proposal, directory, budget=1)
                self.assertEqual(finished["returncode"], 0)
                self.assertEqual(finished["id"], busy["id"])
                self.assertEqual(experiment.run(proposal, directory, budget=1), finished)
                self.assertEqual(ssh.call_count, 3)

                with self.assertRaisesRegex(ValueError, "Compute budget exhausted"):
                    experiment.run({**proposal, "program": "print(43)"}, directory, budget=1)
                self.assertEqual(ssh.call_count, 3)

            attempts = list((directory / "runs" / "busy").glob("*/result.json"))
            self.assertEqual(len(attempts), 2)
            for receipt in attempts:
                self.assertEqual(json.loads(receipt.read_text(encoding="utf-8")), busy)


if __name__ == "__main__":
    unittest.main()
