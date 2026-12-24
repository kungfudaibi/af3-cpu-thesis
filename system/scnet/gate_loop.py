"""Run inside gate.py with dispatch.lock already held."""
import json
import os
from pathlib import Path
import subprocess
import sys

from recipes import decode


def dispatch(key):
    decode(key)
    root = Path("experiments")
    root.mkdir(exist_ok=True)
    marker = root / (key + ".json")
    if marker.exists():
        print(marker.read_text())
        return
    if Path("STOP").exists():
        sys.exit(75)
    with open("runner.log", "a") as log:
        p = subprocess.run(["/usr/bin/nice", "-n", "15", "/usr/bin/timeout", "600",
                            "/usr/bin/python3", "-u", "bench.py"],
                           env=dict(os.environ, EXPERIMENT=key), stdout=log, stderr=log)
    state = json.loads((Path(Path("latest").read_text()) / "state.json").read_text())
    if state.get("experiment") != key:
        sys.exit("unexpected receipt")
    if state["status"] == "yielded":
        sys.exit(75)
    if p.returncode or state["status"] != "complete":
        state["status"] = "failed"
    tmp = marker.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, allow_nan=False))
    tmp.replace(marker)
    print(marker.read_text())

