"""Decide only from the current host's evidence. Forecasts never pass the verification gate."""
import statistics,math
OPTIONS={"tile64":"attention","tile128":"attention","packmul":"multiplication","cond4":"conditioning"}
def recommend(hw,profile,base,old,limit):
    rows=hw["rows"]
    assert len(rows)==4 and rows[-1]["threads"]==8
    mm,bw=(max(r[k]["median_rate"] for r in rows) for k in ("sgemm_gflops","copy_gbs"))
    wall=base["elapsed_s"]
    rss=base["peak_rss_kib"]/1048576
    pressure=rss/limit
    weight=min(.5,max(.10,pressure-.25))
    # Scale by the previous same-host whole-process RSS delta, never by cumulative allocations.
    delta=0
    if old and old.get("verified") and old["program"]=="chunk32" and old["torch"]==base["torch"]:
        delta=max(0,1-old["peak_rss_kib"]/base["peak_rss_kib"])
    # Use the measured streaming-vs-compute knee to adjust the RSS tie-break.
    scale=rows[3]["copy_gbs"]["median_rate"]/rows[2]["copy_gbs"]["median_rate"]
    weight=min(.55,weight*(1+max(0,1.4-scale)))
    result=[]
    for code,probe in profile["probes"].items():
        scope=OPTIONS[code]
        if not probe.get("valid"):continue
        seconds=profile["targets"][scope]["seconds"]
        share=min(1,seconds/profile["elapsed_s"])
        pairs=probe["pairs"]
        if len(pairs)<2 or not all(math.isfinite(v) and v>0 for pair in pairs for v in pair):continue
        gain=statistics.median(1-b/a for a,b in pairs)
        predicted=share*gain
        # Extrapolation, only an estimate. Never classify a memory win until both orders confirm.
        mem=delta*(583-int(code[4:]))/(583-32) if code.startswith("tile") else 0
        # Handling contiguous packs is already in paired timing. Report a bandwidth reference only.
        copy_ref=2*583**2*128*4*2/(bw*1e9) if code=="packmul" else None
        score=predicted+weight*mem
        result.append(dict(code=code,scope=scope,covered_pct=100*share,local_pct=100*gain,
            copy_reference_s=copy_ref,forecast_wall_s_saved=wall*predicted,forecast_time_pct=100*predicted,
            rss_proxy_gib=rss*mem if mem else None,score=round(100*score,4),
            eligible=predicted>=.01 or (mem>=.1 and predicted>=-.03)))
    result.sort(key=lambda p:p["score"],reverse=True)
    return dict(ranking=result,rss_weight=weight,baseline_rss_gib=rss,limit_gib=limit,
        sgemm_gflops=mm,copy_gbs=bw,ridge_flops_per_byte=mm/bw,
        bandwidth_scaling_4_to_8=rows[3]["copy_gbs"]["median_rate"]/rows[2]["copy_gbs"]["median_rate"],
        compute_scaling_4_to_8=rows[3]["sgemm_gflops"]["median_rate"]/rows[2]["sgemm_gflops"]["median_rate"])

def verdict(rows):
    assert len(rows) in (2,4)
    pairs=[rows[:2]]+([rows[2:][::-1]] if len(rows)==4 else [])
    ratios=[]
    for a,b in pairs:
        if not (a["verified"] and b["verified"] and a["program"]=="stock" and b["program"] in OPTIONS
                and b["program"]==rows[1]["program"] and b["calls"]>0 and a["torch"]==b["torch"]==rows[0]["torch"]):
            raise ValueError("receipt mismatch")
        t,m=[b[k]/a[k] for k in ("elapsed_s","peak_rss_kib")]
        if not all(math.isfinite(x) and x>0 for x in (t,m)):raise ValueError("invalid measurement")
        ratios.append((t,m))
    speed=all(t<=.98 and m<=1.02 for t,m in ratios)
    memory=all(m<=.90 and t<=1.02 for t,m in ratios)
    return dict(pairs=ratios,continue_test=speed or memory,confirmed=len(rows)==4 and (speed or memory),
                objective="speed+rss" if speed and memory else "speed" if speed else "rss" if memory else "none")

