"""Achieved FP32 and logical read+write rates on the same 8-core CPU set as the profile."""
import json,os,platform,statistics,time,sys
from pathlib import Path

def measure(op,work,count=7):
    for _ in range(3):op()
    samples=[]
    for _ in range(count):
        t=time.perf_counter_ns()
        op()
        samples.append((time.perf_counter_ns()-t)/1e9)
    return dict(seconds=samples,median_rate=work/statistics.median(samples)/1e9)

def run(small=False):
    import torch
    torch.set_num_interop_threads(1)
    torch.manual_seed(516)
    torch.set_num_threads(8)
    n=256 if small else 2048
    m=2**19 if small else 2**25
    a,b=torch.randn(n,n),torch.randn(n,n)
    c=torch.empty_like(a)
    x,y=torch.randn(m),torch.empty(m)
    rows=[]
    for t in (1,2,4,8):
        torch.set_num_threads(t)
        r=dict(threads=t,sgemm_gflops=measure(lambda:torch.mm(a,b,out=c),2*n**3),
               copy_gbs=measure(lambda:y.copy_(x),8*m),working_set={})
        for elements in (2**15,2**19,2**22):
            if elements<=m:
                r["working_set"][str(elements*8)]=measure(lambda:y[:elements].copy_(x[:elements]),8*elements)
        rows.append(r)
    assert torch.equal(x,y) and torch.isfinite(c).all()
    return dict(arch=platform.machine(),torch=str(torch.__version__),cores=sorted(os.sched_getaffinity(0)) if hasattr(os,"sched_getaffinity") else [],
                fp32_n=n,copy_total_bytes=8*m,rows=rows,
                semantics="warmed FP32 MM and copy logical read+write, median of 7, not hardware counters")
if __name__=="__main__":
    Path(sys.argv[1]).write_text(json.dumps(run("--smoke" in sys.argv)))

