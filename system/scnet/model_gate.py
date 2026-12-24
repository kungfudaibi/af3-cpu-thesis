"""A fixed benchmark with stable IDs. Never run arbitrary text from a proposal."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parent
HOME=ROOT/"xfold-env"


def full(command):
    if command=="model-status":
        path=HOME/"full/latest.json"
        if path.exists():
            state=json.loads(path.read_text())
            if state["status"] in ("preflight","running"):
                try:
                    os.kill(state["pid"],0)
                except ProcessLookupError:
                    state["status"]="interrupted"
            print(json.dumps(state))
        else:
            print('{"status":"absent"}')
        return
    from native_kernel import parse
    code=command.split()[1]
    if code not in ("sdpa","chunk32"):
        parse(code)
        # Confirmed native winners must have two matching node-side receipts.
        from recipes import assess
        for trial in (0,1):
            key=f"583-8.0.0.0-{code}-{trial}"
            state=json.loads((ROOT/"experiments"/(key+".json")).read_text())
            if not assess(state,key)["passed"]:
                sys.exit("kernel not confirmed")
    if (ROOT/"STOP").exists() or (HOME/"STOP").exists():
        sys.exit(75)
    lock=(ROOT/"dispatch.lock").open("a")
    try:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:
        sys.exit(75)
    marker=HOME/("launch-"+code+".json")
    if marker.exists():
        print(marker.read_text())
        return
    if "runtime_ready" not in (HOME/"status.txt").read_text():
        sys.exit(75)
    with open(HOME/"logs"/(code+".log"),"ab") as log:
        p=subprocess.Popen(["/usr/bin/nice","-n","15","/usr/bin/python3","-u",
            str(HOME/"full_eval.py"),code], cwd=HOME, start_new_session=True,
            pass_fds=(lock.fileno(),),stdin=subprocess.DEVNULL,stdout=log,stderr=log)
    marker.write_text(json.dumps(dict(pid=p.pid,program=code)))
    print(marker.read_text())

