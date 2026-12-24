"""V5 P0. Evidence is reconstructed from receipts. Model text never changes controls."""
from statistics import median
from policy_daily import SETTINGS, options

POLICY = "v5-p0.1"


def environment(day):
    case = day.get("case", {})
    return [case.get("case"), case.get("image"), case.get("signature"),
            "BI-V150/0-9/10/clean", sorted(day["base"]), day.get("profile", {}).get("hot")]


def classify(x):
    outcome = x["outcome"]
    if isinstance(outcome, dict):
        if outcome["drift"] > .05:
            return "timing_drift", None
        gain = outcome["reduction_pct"]
        if outcome["accepted"]:
            return "accepted", gain
        if outcome["rss_ratio"] > 1.10:
            return "memory_regression", gain
        return ("regression" if gain < 0 else "not_promoted"), gain
    if outcome == "failed" or "校验" in x["reason"] or "签名" in x["reason"]:
        return "execution_or_validation_error", None
    if outcome == "veto": return "veto", None
    if outcome == "no_gain": return "exhausted", None
    if x.get("ratio_AB") is not None:
        return ("screen_miss" if x["ratio_AB"] > .98 else "awaiting_repeat"), None
    if x["interruptions"]: return "interrupted", None
    return "incomplete", None


def rebuild(s):
    days = dict(s.get("archive", {}))
    if s.get("day"): days[s["day"]["date"]] = s["day"]
    records = {}
    for x in s["history"]:
        day = days.get(x.get("date"))
        if not day: continue
        i = x.get("round_no", 1)
        uid = x.get("source_id",f"{x['date']}/{i}")
        batch = (day.get("rounds",[])+[day])[i-1]
        key = x["toggle"]
        score = day.get("scores",{}).get(key,{})
        label,gain = classify(x)
        original = records.get(uid,{})
        ratio=x.get("ratio_AB")
        measured=gain if gain is not None else (round(100*(1-ratio),4) if ratio is not None and label in ("screen_miss","awaiting_repeat") else None)
        prediction=x.get("prediction")
        records[uid] = dict(id=uid,date=x["date"],env=environment(day),toggle=key,
            observed_gain_pct=measured,absolute_error_pp=round(abs(measured-prediction),4)
            if measured is not None and prediction is not None else None,
            kind=label,full_gain=gain,ratio=x.get("ratio_AB"),
            raw=original.get("raw",score.get("raw",x.get("prediction"))),
            predicted=x.get("prediction"),interruptions=x["interruptions"],
            tokens=[r.get("token") for r in batch["runs"]],
            runtime=next((r.get("torch") for r in batch["runs"]),None),
            cross_night=bool(batch.get("resumed")),policy=day.get("policy","legacy"))
    s["experience"]=records
    return records


def select(s,d):
    env=environment(d)
    nights={date for date,day in s.get("archive",{}).items()
            if date<d["date"] and day.get("profile") and day.get("case",{}).get("case")==env[0]}
    skipped={}
    for row in s["experience"].values():
        k=row["toggle"]
        if not k or row["date"]>=d["date"]: continue
        legacy=row["policy"]=="legacy" and row["env"][2] is None and row["kind"]=="screen_miss"
        prior=list(row["env"])
        if legacy: prior[2]=env[2]
        if prior!=env: continue
        if row["kind"]=="execution_or_validation_error":
            skipped[k]="quarantine"
        elif row["kind"] in ("veto","regression","screen_miss","memory_regression","not_promoted"):
            if sum(date>row["date"] for date in nights)<3:
                skipped.setdefault(k,"legacy_cooldown" if legacy else "cooldown")
    d["excluded"]=skipped
    order=options(d["profile"],d["base"],[])
    return [k for k in order if k not in skipped]


def calibrate(s,d,key,p):
    env=environment(d)
    runtime=next((r["response"]["data"].get("torch") for r in d["log"]
                  if r["mode"]=="profile" and r["response"]["status"]=="ok"),None)
    eligible=[r for r in s["experience"].values() if r["date"]<d["date"] and
              r["env"]==env and env[2] and r["toggle"]==key and r["runtime"]==runtime and runtime
              and r["full_gain"] is not None and r["raw"] is not None]
    rows=sorted(eligible,key=lambda r:(r["date"],r["id"]))[-10:]
    n=len(rows)
    correction=0
    if n>=3:
        residual=median(r["full_gain"]-r["raw"] for r in rows)
        correction=round(max(-5,min(5,residual*n/(n+5))),3)
    return dict(raw=p,adjustment=correction,gain=round(p+correction,3),
                evidence=[r["id"] for r in rows],confidence="limited" if n<3 else "calibrated")


def lessons(s,d):
    guidance={"weak_gain":"Avoid repeating a missed screen without new evidence.",
              "coverage":"Identify untested settings. Never invent executable settings.",
              "resource":"Treat interrupts as missing outcomes.",
              "forecast_error":"Consider forecast uncertainty.",
              "execution":"Check eligibility before ranking.",
              "validated":"Check whether the baseline changed."}
    return [dict(date=date,observed=r["observed"],label=r["category"],
                 guidance=guidance[r["category"]]) for date,r in sorted(s.get("reflections",{}).items())
            if date<d["date"]][-3:]


def reflect(s,d,ask):
    """After scoring only. Preserve the original decisions even if reflection fails."""
    records=[r for r in rebuild(s).values() if r["date"]==d["date"]]
    date=d["date"]
    if not records or date in s.setdefault("reflections",{}): return
    exhausted=d.get("outcome")=="no_gain" or "没有其他正收益" in d.get("stop_reason","")
    role=("Reflection Agent: diagnose the dominant issue. Reason must be ONLY a tentative hypothesis "
          "and a falsifiable offline test with rejection criterion in Chinese. Do not restate measurements "
          "or infer causality. Do not output commands or code. Prediction is not an observation.")
    observed=[{k:r[k] for k in ("id","kind","toggle","observed_gain_pct","absolute_error_pp","predicted","interruptions")} for r in records]
    facts=dict(records=observed,excluded=d.get("excluded",{}),exhausted=exhausted,
               events=[x["response"]["status"] for x in d["log"]])
    allowed=["coverage"]
    if any(r["kind"] in ("screen_miss","regression","not_promoted","memory_regression") for r in records):
        allowed.append("weak_gain")
    if any((r["absolute_error_pp"] or 0)>=2 for r in records):
        allowed.append("forecast_error")
    if any(r["interruptions"] for r in records): allowed.append("resource")
    if any(r["kind"]=="execution_or_validation_error" for r in records): allowed.append("execution")
    if any(r["kind"]=="accepted" for r in records): allowed.append("validated")
    category=ask(d,role,allowed,facts)
    text=d["decisions"][role]["reason"]
    ids=[x["id"] for x in records]
    s["reflections"][date]=dict(category=category,lesson=text,evidence=ids,observed=observed)
    if exhausted or category=="coverage":
        s.setdefault("hypotheses",{}).setdefault(date,dict(status="pending_review",text=text,
            metric="paired wall time and validity",evidence=ids,context=environment(d)))
    return category
