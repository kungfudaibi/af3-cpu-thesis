import base64
import hashlib
import json
from pathlib import Path
import subprocess
import time
from planner_api import MaaSClient
send = print

grid = Path("grid.py").read_bytes()
digest = hashlib.sha256(grid).hexdigest()
runner = hashlib.sha256(Path("worker.sh").read_bytes()).hexdigest()
state = Path("state.json")
s = json.loads(state.read_text()) if state.exists() else dict(history=[], queue=[], attempts=0, digest=digest, runner=runner)
assert digest == s["digest"] and runner == s["runner"]


def save():
    tmp = state.with_suffix(".tmp")
    tmp.write_text(json.dumps(s, ensure_ascii=False, indent=2))
    tmp.replace(state)


def flush():
    while s["queue"]:
        try:
            if not send("【毕设 V2】" + s["queue"][0]):
                raise RuntimeError()
        except Exception as e:
            print("QQ", type(e).__name__, flush=True)
            return
        print("QQ accepted", flush=True)
        s["queue"].pop(0)
        save()


def event(msg):
    if msg != s.get("last"):
        print(msg, flush=True)
        s["last"] = msg
        s["queue"].append(msg)
        save()
    flush()


def remote(rows):
    import re
    if not re.fullmatch(r"[0-9]{2,3}_(where|copy|reuse|pack|buffer)_(245|907)", rows):
        raise ValueError("invalid job")
    body = f"rows={rows}\ndigest={digest}\npayload={base64.b64encode(grid).decode()}\n" + Path("worker.sh").read_text()
    directory = f"/data/af3-cpu/results/study-v2b-{digest}-{rows}"
    script = f"""set -eu
umask 077
mkdir -p {directory}
cd {directory}
exec 8>submit.lock
flock -n 8 || {{ echo RUNNING; exit; }}
if test -s result; then cat result; exit; fi
if test -f launched; then
    if test -e started && flock -n ../../run.lock true; then cat result 2>/dev/null || echo INTERRUPTED
    elif ! test -e started && find launched -mmin +2 | grep -q .; then echo INTERRUPTED
    else echo RUNNING; fi
    exit
fi
cat > worker.sh <<'END_SCRIPT'
{body}
END_SCRIPT
touch launched
nohup bash -c 'bash worker.sh > status 2> error || echo FAILED > status
if grep -qxE "BUSY|RUNNING" status; then echo YIELDED > result; elif ! test -f result; then echo FAILED > result; fi' 8>&- </dev/null >/dev/null 2>&1 &
echo SUBMITTED
"""
    p = subprocess.run(["ssh","-T","-oBatchMode=yes","-oConnectTimeout=12","lab-biv150","bash -s"],
                       input=script, text=True, capture_output=True, timeout=40, check=True)
    return p.stdout.strip().splitlines()[-1]



