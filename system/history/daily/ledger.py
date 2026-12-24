"""Pure summaries and recovery rules. Keep individual receipts in the source day."""
from datetime import date, timedelta
from statistics import median
from policy_daily import IMAGE, SETTINGS, verdict


def pair(d):
    rows=d["runs"][:2]
    if len(rows)!=2 or "trial" not in d:
        return None
    a,b=rows
    if (a["config"]!=d["base"] or b["config"]!=d["trial"] or
        [a["side"],b["side"]]!=["A","B"] or a.get("torch")!=b.get("torch") or
        a.get("night",d["date"])!=b.get("night",d["date"])):
        return None
    if any(r["mode"]!="clean" or not r["verified"] or r["image"]!=IMAGE or
           not (0<r["wall"]<5400 and 0<r["rss_gib"]<40) for r in rows):
        return None
    return b["wall"]/a["wall"]


def remember(s,d):
    if not d.get("done"): return
    key=d["date"]
    idx=d.get("round_no",1)
    if any(x.get("date")==key and x.get("round_no",1)==idx for x in s["history"]): return
    ratio=pair(d)
    outcome=d.get("verdict",d.get("outcome","incomplete"))
    if ratio is not None and ratio>.98 and len(d["runs"])<4:
        outcome="first_pair_below_gate"
    reasons=[item["response"].get("why",item["response"]["status"])
             for item in d["log"][d.get("log_start",0):] if item["response"]["status"]!="ok"]
    reasons=["process" if reason.split(" ")[0].isdigit() else reason for reason in reasons]
    entry=dict(date=key,round_no=idx,source_id=d.get("source_id",f"{key}/{idx}"),base=d["base"],toggle=d.get("toggle"),hot=d.get("profile",{}).get("hot"),
               outcome=outcome,ratio_AB=ratio,completed=len(d["runs"]),interruptions=reasons,
               eligible_skip=bool(ratio is not None or outcome in ("veto","failed")),
               reason=d.get("stop_reason","legacy"))
    if "prediction" in d and ratio is not None:
        actual=(outcome["reduction_pct"] if isinstance(outcome,dict) else 100*(1-ratio))
        entry.update(prediction=d["prediction"],error_pp=round(abs(actual-d["prediction"]),3))
    s["history"].append(entry)


def migrate(s):
    for d in [*s.get("archive",{}).values(),s.get("day")]:
        if d: remember(s,d)


def estimate(d,s):
    case=d["case"]
    values=[r["wall"] for batch in [*d.get("rounds",[]),d] for r in batch["runs"]]
    for old in list(s["archive"].values())[-5:]:
        if all(old.get("case",{}).get(k)==case[k] for k in ("case","image")):
            values.extend(r["wall"] for batch in [*old.get("rounds",[]),old] for r in batch["runs"] if r["verified"])
    return int(max([case["wall"],median(values) if values else 0]+[r["wall"] for r in d["runs"]])*1.05)+540


def resume(s,d):
    old=s["archive"].get(str(date.fromisoformat(d["date"])-timedelta(days=1)))
    if not old or not old.get("done") or old.get("resumed") or not old.get("carry"):
        return False
    if old["base"]!=d["base"] or old["profile"]["hot"]!=d["profile"]["hot"]: return False
    if not d["case"].get("signature") or any(old["case"].get(k)!=d["case"].get(k) for k in ("case","image","signature")): return False
    ratio=pair(old)
    if ratio is None or ratio>.98 or len(old["runs"]) not in (2,3): return False
    if old["toggle"] not in SETTINGS or set(old["base"])^set(old["trial"])!={old["toggle"]}: return False
    d.update(runs=[dict(x,night=old["date"]) for x in old["runs"][:2]],
             trial=old["trial"],toggle=old["toggle"],resumed=old["date"])
    d["source_id"]=f"{old['date']}/{old.get('round_no',1)}"
    if "prediction" in old: d["prediction"]=old["prediction"]
    return True


def assess(d):
    runs=d["runs"]
    nights=[x.get("night",d["date"]) for x in runs]
    if nights!=[d.get("resumed",d["date"])]*2+[d["date"]]*2:
        raise ValueError("split pair")
    if len({x.get("torch") for x in runs})!=1: raise ValueError("runtime drift")
    return dict(verdict(runs),nights=nights,cross_night=bool(d.get("resumed")))
