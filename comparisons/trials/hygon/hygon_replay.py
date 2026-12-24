"""Mac verifier for the installed Hygon output-store hypothesis."""
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
from pathlib import Path
import subprocess
import tempfile


def run_hygon():
    """Obtain three independent process runs through the fixed worker action."""
    with (Path(tempfile.gettempdir())/"run-expert-bw1100.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        command = ["ssh","-T","-o","BatchMode=yes","-o","ConnectTimeout=12",
                   "run-bw1100-container","verified-hygon-store"]
        raw = json.loads(subprocess.check_output(command, text=True, timeout=160))
    source = hashlib.sha256(Path(__file__).with_name("store_merge.hip").read_bytes()).hexdigest()
    runs = raw["process_runs"]
    if len(runs) != 3 or raw["source_sha256"] != source:
        raise ValueError("source or independent-run count differs from the installed trial")
    for run in runs:
        result = run["correctness"]
        if (run["device_count"] != 1 or run["pci"] != "0000:05:00.0" or
                run["arch"].split(":")[0] != "gfx938" or len(run["pairs"]) != 24):
            raise ValueError("wrong device, ISA or pair count")
        if (result["passed"] is not True or result["seeds"] != 4 or
                result["elements_per_seed"] != 4096 or
                any(result[k] != 0 for k in ("baseline_bad","candidate_bad","bit_differences"))):
            raise ValueError("device-reference validation failed")
        if not all(math.isfinite(p[k]) and p[k] > 0 for p in run["pairs"]
                   for k in ("candidate_us","baseline_us")):
            raise ValueError("invalid device timing")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    return {
        "id": "hygon-bw1101-store-"+stamp, "verified": True,
        "evidence": {
            "hardware":"Hygon BW1101 / gfx938", "framework":"DTK 26.04 HIP operator prototype",
            "operator":"FP16 fused-add RMSNorm output, 1 x 4096",
            "candidate_id":source, "binary_sha256":raw["binary_sha256"],
            "method":"Output stores per kernel: 4 x 8 bytes versus 2 x 16 bytes. "
                     "128 warmup launches per arm, alternating AB/BA over 24 HIP-event pairs "
                     "of 256 launches each, repeated in three fresh processes.",
            "reproduction":"python3 trials/hygon/hygon_replay.py",
            "correctness":{"passed":True,"run_on_device":True,
                           "reference":"Independent FP64 host reduction, atol=0.01 rtol=0.002 "
                                       "plus bit-exact baseline/candidate comparison over 4 seeded inputs."},
            "pairs":runs[0]["pairs"],"independent_repeats":runs[1:],
            "first_run":runs[0], "limitations":"Standalone HIP prototype, one shape. "
                    "Framework dispatch and end-to-end inference remain unmeasured."
        }}


if __name__ == "__main__":
    print(json.dumps(run_hygon(),ensure_ascii=False,indent=2))
