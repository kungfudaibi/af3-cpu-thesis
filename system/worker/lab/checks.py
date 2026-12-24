"""Bound validation memory without dropping any output elements."""
import json,time
from pathlib import Path
import torch

def snapshot():
    m=Path("/sys/fs/cgroup/memory")
    info=dict(t=time.time())
    if Path("/proc/self/status").exists():
        import resource
        info.update(peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if m.exists() and (m/"memory.stat").exists():
        st=dict(l.split() for l in (m/"memory.stat").read_text().splitlines())
        info.update(usage=int((m/"memory.usage_in_bytes").read_text()),rss=int(st["total_rss"]),
            cache=int(st["total_cache"]),inactive=int(st["total_inactive_file"]))
        info["guard_bytes"]=info["usage"]-info["inactive"]
    return info

def compare(y,x,orig,metrics):
    assert x.is_contiguous() and x.shape==y.shape and y.is_contiguous()
    n=x.size(-1)
    a=x.view(-1,n);b=y.view(-1,n)
    step=max(1,(1<<20)//n)
    with (metrics/"memory.jsonl").open("a") as f:
        for i in range(0,len(a),step):
            if i%(32*step)==0:
                print(json.dumps(dict(**snapshot(),checked_rows=i,rows=len(a))),file=f,flush=True)
            torch.testing.assert_close(b[i:i+step],orig(a[i:i+step],-1),rtol=1e-5,atol=2e-6)
        print(json.dumps(dict(**snapshot(),checked_rows=len(a),rows=len(a))),file=f,flush=True)

