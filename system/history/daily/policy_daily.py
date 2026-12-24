"""Fixed-case, same-machine performance policy. No untrusted execution."""
from datetime import timedelta
import math
from statistics import median

IMAGE = "sha256:1f35301954e6989dfd557de9cce04c284ef74be1be9342eb18ad0a389ea42d77"
SETTINGS = {
    "pin": "OMP_PROC_BIND=close",
    "wait": "OMP_WAIT_POLICY=PASSIVE",
    "arena": "MALLOC_ARENA_MAX=2",
    "blocktime": "KMP_BLOCKTIME=1",
}
LIMITS = dict(coordinate_rmsd_angstrom=.02, max_coordinate_delta_angstrom=.1, ranking_delta=.001)


def period(now):
    if 6 <= now.hour < 23:
        return None,0
    day = now.date() if now.hour==23 else now.date()-timedelta(days=1)
    return day.isoformat(), ((6-now.hour)%24)*3600-now.minute*60-now.second


def valid(differences):
    return len(differences)==5 and all(
        all(0 <= row[k] <= bound for k,bound in LIMITS.items())
        for row in differences.values())


def analyze(stages, ops):
    values = {k:v["total_s"] for k,v in stages.items()}
    if not all(math.isfinite(t) and t>=0 for t in values.values()) or values["model"]<=0:
        raise ValueError("stage timing")
    top = {k:round(100*values[k]/values["model"],2) for k in ("trunk","diffusion","confidence")}
    if not 90<=sum(top.values())<=102:
        raise ValueError("invalid phase coverage")
    parent = max(top,key=top.get)
    members = {"trunk":["triangle_attention","triangle_multiplication","msa"],
               "diffusion":["diffusion_conditioning","diffusion_transformer","atom_decoder"],
               "confidence":[]}[parent]
    children = {k:round(100*values[k]/values["model"],2) for k in members}
    hot = max(children,key=children.get) if children else parent
    samples = ops.get(hot,[])
    total = sum(row["self_cpu_us"] for row in samples)
    leaders = sorted(samples,key=lambda x:-x["self_cpu_us"])[:4]
    shares = {row["operator"]:round(row["self_cpu_us"]*100/total,2) for row in leaders} if total>0 else {}
    return dict(phase_pct=top, nested_model_pct=children, phase=parent, hot=hot,
                sample_self_pct=shares, seconds=round(values["model"],2))


def choose_case(cases,seconds):
    # Prefer a full batch, then a profile and a complete first pair.
    good = [x for x in cases if x["ready"] and x["verified"] and x["image"]==IMAGE
            and 0<x["rss_gib"]<32 and 300<=x["wall"]<=4500 and 3*(1.05*x["wall"]+540)<=seconds]
    return max(good,key=lambda x:(5*(1.05*x["wall"]+540)<=seconds,x["wall"]),default=None)


def options(profile, champion, history):
    order = ["pin","wait","blocktime","arena"]
    if profile["phase"]=="diffusion":
        order = ["wait","blocktime","pin","arena"]
    if any("fill" in k or "copy" in k for k in profile["sample_self_pct"]):
        order.remove("arena")
        order.insert(1,"arena")
    tried = [x["toggle"] for x in history if x["base"]==champion and x["hot"]==profile["hot"] and x.get("eligible_skip",True)]
    return [k for k in order if k not in tried] or [min(order,key=lambda k:max(
        (i for i,v in enumerate(tried) if v==k),default=-1))]


def verdict(runs):
    if len(runs)!=4 or [x["side"] for x in runs]!=list("ABBA"):
        raise ValueError("requires AB and BA")
    for x in runs:
        if x["mode"]!="clean" or x["image"]!=IMAGE or not x["verified"] or not (
                0<x["wall"]<5400 and 0<x["rss_gib"]<40):
            raise ValueError("invalid measurement")
    if runs[0]["config"]!=runs[3]["config"] or runs[1]["config"]!=runs[2]["config"]:
        raise ValueError("configuration drift")
    if len(set(runs[0]["config"])^set(runs[1]["config"]))!=1:
        raise ValueError("not a single variable")
    ratios = [runs[b]["wall"]/runs[a]["wall"] for a,b in ((0,1),(3,2))]
    drift = abs(runs[0]["wall"]/runs[3]["wall"]-1)
    mem = max(x["rss_gib"] for x in runs if x["side"]=="B")/max(x["rss_gib"] for x in runs if x["side"]=="A")
    return dict(ratios=ratios, reduction_pct=round(100*(1-median(ratios)),3),drift=drift,rss_ratio=mem,
                gate=max(ratios)<=.98 and drift<=.05 and mem<=1.1)
