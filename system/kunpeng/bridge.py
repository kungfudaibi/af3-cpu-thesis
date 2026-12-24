"""Forced SSH command. Only static deployment payloads and bounded JSON receipts."""
import json,os,sys,shutil,fcntl
from pathlib import Path
os.chdir(Path(__file__).resolve().parent)
os.umask(0o077)
cmd=os.environ.get("SSH_ORIGINAL_COMMAND","")
if cmd in ("setup-assets.tar.gz","worker.tar.gz"):
    with open(Path("assets")/cmd,"rb") as f:
        shutil.copyfileobj(f,sys.stdout.buffer)
    sys.exit()
if cmd not in ("poll","study","lab"):
    sys.exit(1)
lock=open("poll.lock","a")
fcntl.flock(lock,fcntl.LOCK_EX)
payload=json.loads(sys.stdin.buffer.read(262145))
if payload.get("arch")!="aarch64":
    sys.exit(1)
def store(path,obj):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,allow_nan=False))
    tmp.replace(path)
if cmd=="lab":
    p=Path("lab/job.json")
    plan=json.loads(p.read_text())["wire"] if p.exists() else None
    reply=payload.get("reply")
    if plan and reply and reply.get("id")==plan["id"] and reply.get("study")==plan["study"] and reply.get("arch")=="aarch64":
        store(Path("lab/status.json"),reply)
        if reply.get("status") in ("done","failed"):store(Path("lab/reply.json"),reply)
    if not plan or Path("lab/reply.json").exists() or Path("STOP").exists() or not Path("lab.enabled").exists():print("{}")
    else:print(json.dumps(plan))
    sys.exit()
if cmd=="study":
    if len(json.dumps(payload))>131072 or not isinstance(payload.get("phase"),str):sys.exit(1)
    store(Path("study.json"),payload)
    print(json.dumps(dict(accepted=not Path("STOP").exists())))
    sys.exit()
store(Path("heartbeat.json"),payload["status"])
pending=Path("next.json")
if payload.get("receipt"):
    if pending.exists() and payload["receipt"].get("experiment")==json.loads(pending.read_text())["key"]:
        store(Path("inbox.json"),payload["receipt"])
if Path("STOP").exists() or not pending.exists() or Path("inbox.json").exists():
    print("{}")
else:
    print(pending.read_text())

