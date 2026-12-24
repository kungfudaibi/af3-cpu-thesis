import math
from statistics import median

ROWS = (16,32,48,64,96,128,192,256,320,384,512,583)
MODES = ("where","copy","reuse","pack","buffer")
ROOT = "256_where_245"


def choices(parent, seen):
    n, mode, _ = parent.split("_")
    return {"layout":[f"{n}_{m}_245" for m in MODES if f"{n}_{m}_245" not in seen],
            "blocking":[f"{r}_{mode}_245" for r in ROWS if f"{r}_{mode}_245" not in seen]}


def summarize(job, result):
    if result.get("job") != job:
        raise ValueError("receipt mismatch")
    cases = {}
    hotspot = {}
    for c in result["cases"]:
        key = c["mask"] + str(int(c["axis"]))
        if key in cases or c["kernel"] != "aten::_scaled_dot_product_flash_attention_for_cpu":
            raise ValueError("case or dispatch")
        pairs = c["pairs_ms"]
        if len(pairs) != 4 or any(not math.isfinite(t) or t<=0 for p in pairs for t in p):
            raise ValueError("timings")
        profile = c["profile_ms"]
        if not profile or not all(math.isfinite(t) and t>=0 for _,t in profile) or not sum(t for _,t in profile):
            raise ValueError("missing profile")
        if not math.isfinite(c["max_error"]):
            raise ValueError("numerics")
        ratios = [b/a for a,b in pairs]
        cases[key] = dict(ratio=median(ratios), spread=max(ratios)-min(ratios),
                          ms=median(b for _,b in pairs), error=c["max_error"])
        if c["mask"]=="mixed":
            for op,t in profile:
                hotspot[op] = hotspot.get(op,0) + t/2
    if set(cases) != {k+str(i) for k in ("mixed","full","padded") for i in (0,1)}:
        raise ValueError("incomplete")
    top = sorted(hotspot, key=hotspot.get, reverse=True)[:10]
    return dict(job=job, score=(cases["mixed0"]["ratio"]+cases["mixed1"]["ratio"])/2,
                cases=cases, hotspots={k:round(hotspot[k],3) for k in top})


def gate(base, trial):
    if trial["score"] > base["score"]*.98:
        return False
    for key,a in base["cases"].items():
        b = trial["cases"][key]
        limit = 1 if key.startswith("mixed") else 1.05
        if b["ratio"] > a["ratio"]*limit or b["ms"] > a["ms"]*limit:
            return False
    return True

