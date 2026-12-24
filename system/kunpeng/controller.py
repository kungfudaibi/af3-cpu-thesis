"""Cloud-side ARM planner. No reads from the x86 receipt tree."""
import fcntl,json,os,re,time
from pathlib import Path
from evidence import audit,refresh,save_json
from recipes import assess,decode
from search_loop import propose,diagnose,review
from research import design,author,retrieve
from source_lookup import enrich
from model_queue import history

ROOT=Path(__file__).resolve().parent
NEXT=Path('next.json')
INBOX=Path('inbox.json')
ARCH=dict(cpu="HiSilicon 0xd02",isa="aarch64 SVE256 NEON",cores=8,numa=1,
          memory_gib=25,torch="2.5.1",cache="512 KiB L2 per CPU and shared 32 MiB L3")


def read(p):
    return json.loads(p.read_text()) if p.exists() else None


def consume(plan,receipt):
    key=plan["key"]
    if receipt["experiment"]!=key or receipt["arch"]!="aarch64":
        raise ValueError("receipt target")
    if key=="calibrate":
        audit(receipt)
        save_json(Path("measurements/calibration.json"),receipt)
        return
    n,left,right,t,axis=decode(key)
    if receipt["status"]=="failed":
        d=dict(axis=axis,length=n,outcome="failed")
    else:
        d=assess(receipt,key)
        d["outcome"]=("confirmed" if t else "screen_pass") if d["passed"] else (
            "not_reproduced" if t else "rejected")
    save_json(Path("explore")/plan["file"],dict(**plan,receipt=receipt,decision=d))


def tick():
    if Path("STOP").exists():return
    status=read(Path("heartbeat.json"))
    if not status or "status" not in status:return
    if status.get("job"):
        if not re.fullmatch(r"[a-z0-9.]+-\d{8}T\d{6}Z",status["job"]):raise ValueError("bad id")
        save_json(Path("explore/model")/(status["job"]+".json"),status)
    study=read(Path("study.json"))
    if study and study["after"]==status.get("job") and study["phase"]!="complete":
        print("CPU study",study["phase"],study.get("error",""))
        return
    plan=read(NEXT)
    if plan:
        key=plan["key"]
        if key.startswith("full:"):
            if status.get("program")!=key[5:]:return
            save_json(Path("models")/(key[5:]+".json"),status)
        elif INBOX.exists():
            consume(plan,read(INBOX))
            INBOX.unlink()
        else:return
        NEXT.unlink()
    if status["status"] in ("running","preflight","interrupted","yielded"):return
    if not Path("models/chunk32.json").exists():
        save_json(NEXT,dict(key="full:chunk32",purpose="stock first, matched CPU control"))
        return
    rows=status.get("cases",{}).get("583aa_1CF3",[])
    if not rows or not rows[0].get("verified") or rows[0]["program"]!="stock":
        print("No verified long baseline. Review model state.",flush=True)
        return
    if not Path("measurements/calibration.json").exists():
        save_json(NEXT,dict(key="calibrate"))
        return
    if Path("lab.enabled").exists():
        from council import tick
        return tick("aarch64",study)
    if Path("lab.drain").exists():return
    records=[read(p) for p in sorted(Path("explore").glob("round-*.json"))]
    for r in records:
        d=r["decision"]
        if d["axis"]=="native" and d["length"]==583 and d["outcome"]=="confirmed":
            code=r["key"].split("-")[2]
            if not Path("models",code+".json").exists():
                save_json(NEXT,dict(key="full:"+code))
                return
    reports,_=refresh(Path("measurements"))
    plan=propose(reports,records)
    native=design(plan,records)
    if native:
        plan=native
        plan["diagnosis"]=diagnose(reports,records,int(plan["key"].split("-")[0]),"8.0.0.0")
    if not plan:return
    diag=plan["diagnosis"]
    diag.update(architecture=ARCH,full_model=history(Path("explore")))
    plan["research"]=retrieve(diag)
    enrich(plan)
    if native:author(plan,records)
    else:review(plan,{r["key"] for r in records})
    plan.pop("choices",None)
    decode(plan["key"])
    plan["file"]=f"round-{len(records)+1:05d}.json"
    save_json(NEXT,plan)


if __name__=="__main__":
    os.chdir(ROOT)
    os.umask(0o077)
    Path("explore").mkdir(exist_ok=True)
    with open("poll.lock","a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        tick()

