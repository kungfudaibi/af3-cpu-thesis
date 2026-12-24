"""Interpret paired measurements without treating profiler CPU time as latency."""
from statistics import median


def analyze(row):
    h=row["receipt"]["history"][-1]
    result={}
    for side in ("base","candidate"):
        ops=h[side+"_profile"]
        detail=dict(dominant=ops[0][0], self_ms=ops[0][1], calls=ops[0][2],
                    latency_ms=median(h[side+"_ms"]),
                    copy_cat_ms=sum(v for name,v,_ in ops if name in ("aten::cat","aten::copy_")))
        hw=h.get(side+"_hardware")
        if hw:
            detail["avg_cpu_cores"]=round(hw["cpu_seconds_per_wall"],3)
            detail["pmu"]=hw["pmu"]
            detail["estimated_qk_pv_gflops"]=hw["qk_pv_gflops"]
        result[side]=detail
    base,trial=result["base"],result["candidate"]
    findings=[]
    if trial["copy_cat_ms"]>base["copy_cat_ms"]:
        findings.append("extra_copy_or_concat_in_top6")
    if base["dominant"]==trial["dominant"] and trial["calls"]>base["calls"]:
        findings.append("more_kernel_dispatches")
    if trial["latency_ms"]>base["latency_ms"] and "avg_cpu_cores" in base:
        if trial["avg_cpu_cores"]>=.95*base["avg_cpu_cores"]:
            findings.append("slower_despite_similar_or_higher_cpu_occupancy")
        else:
            findings.append("check_parallel_work_distribution")
    if "native" in row["receipt"]:
        result["static_simd"]=row["receipt"]["native"]["simd_register_mentions"]
    result["findings"]=findings
    result["limits"]="Profiler self time and static SIMD do not measure DRAM bandwidth or SIMD utilization"
    return result

