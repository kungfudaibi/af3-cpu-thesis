"""Poll the SCNet end-to-end queue before dispatching more CPU work."""
from pathlib import Path
import json
from evidence import save_json

PREFIX="/usr/bin/python3 -I /root/private_data/thesis-cpu/gate.py "


def occupied(remote):
    reply=remote(PREFIX+"model-status")
    if reply.returncode:
        raise RuntimeError("SCNet model status unavailable")
    state=json.loads(reply.stdout)
    if state["status"]=="absent":
        return False
    import re
    if not re.fullmatch(r"[a-z0-9.]+-\d{8}T\d{6}Z", state["job"]):
        raise ValueError("bad model job")
    study=state.pop("study",None)
    if study and study["arch"]=="x86_64" and study["after"]==state["job"]:
        save_json(Path("study.json"),study)
    save_json(Path("explore")/"full-latest.json",state)
    save_json(Path("explore/model")/(state["job"]+".json"),state)
    if study and study["phase"]!="complete":
        print("Independent CPU study",study["phase"],study.get("error",""))
        return True
    if state["status"] in ("preflight","running"):
        print("Full benchmark in progress",state["job"],state.get("case"),state.get("active"))
        return True
    return False


def promote(remote,records):
    for r in records:
        d=r["decision"]
        if d["axis"]!="native" or d["length"]!=583 or d["outcome"]!="confirmed":
            continue
        code=r["key"].split("-")[2]
        target=Path("explore")/("promotion-"+code+".json")
        if target.exists():
            continue
        result=remote(PREFIX+"model-run "+code)
        if result.returncode==0:
            save_json(target,json.loads(result.stdout))
        elif result.returncode!=75:
            raise RuntimeError("model dispatch unavailable")
        return True
    return False

def history(root):
    items=[]
    for path in sorted((root/"model").glob("*.json"), key=lambda p:p.stat().st_mtime)[-6:]:
        state=json.loads(path.read_text())
        rows=state["cases"].get("583aa_1CF3",[])
        info=dict(job=state["job"],program=state["program"],status=state["status"],
                  wall_s=[r["elapsed_s"] for r in rows],rss_kib=[r.get("peak_rss_kib") for r in rows],verified=[r["verified"] for r in rows],
                  verdict=state.get("verdict"))
        note=path.with_suffix(".reason")
        if note.exists():
            info["failure"]=note.read_text(encoding="utf8")[:250]
        items.append(info)
    p=Path("study.json")
    if p.exists():
        s=json.loads(p.read_text())
        if s["phase"]=="complete":
            f=s["profile"]
            items.append(dict(arch=s["arch"],ceilings=s["hardware"]["curve"],unit="threads, SGEMM GF/s, copy GB/s",
                targets=f["targets"],top_ops={k:v[:4] for k,v in f["samples"].items() if isinstance(v,list)},
                stages={k:f["stages"][k] for k in ["model","trunk","diffusion","confidence"]},
                forecast=s["plan"],observed=[dict(code=r["code"],decision=r.get("decision"),
                rejected=r.get("rejected")) for r in s["results"]]))
    return items

