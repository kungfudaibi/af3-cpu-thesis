"""Matched instrumentation for both arms. Trace timings never promote a kernel."""
import time,sys,json,runpy,statistics
from pathlib import Path
import torch
from kernels2 import H,D,read,build,identity,compare
from xfold.nn.attention import GridSelfAttention
from unittest.mock import patch

def main():
    code=sys.argv.pop(1)
    d=D/code
    if identity(read(d/"spec.json"))!=code:raise ValueError("id")
    metrics=Path(sys.argv[2])
    metrics.mkdir(parents=True,exist_ok=True)
    arm=metrics.parent.name
    torch.set_num_threads(8)
    orig=torch.softmax
    old=GridSelfAttention.forward
    p=dict(target="softmax",formula="x exp",threads=8,mode="reuse",block=4)
    if identity(p)!="13f2af1db0c24a55":raise ValueError("reference")
    stock=arm=="base"
    if not stock:
        op,meta=build(p,d,arm!="short")
        if arm=="short":(d/"compile.json").write_text(json.dumps(meta))
        elif meta["binary"]!=read(d/"compile.json")["binary"]:raise ValueError("binary")
    calls=[]
    seen=set()
    durations=[]
    def call(x,*a,**kw):
        if kw.get("dim",a[0] if a else None)!=-1 or kw.get("dtype") is not None or kw.get("out") is not None:
            return orig(x,*a,**kw)
        key=str((tuple(x.shape),x.stride()))
        start=time.perf_counter()
        y=orig(x,*a,**kw) if stock else op(x)
        elapsed=time.perf_counter()-start
        cost=0.
        if not stock and (len(calls)<2 or key not in seen):
            t=time.perf_counter()
            compare(y,x,orig,metrics)
            cost=time.perf_counter()-t
        seen.add(key)
        calls.append((key,elapsed,cost))
        return y
    def forward(self,*a,**kw):
        if (self.num_head,self.qkv_dim)!=(4,32):return old(self,*a,**kw)
        t=time.perf_counter()
        with patch.object(torch,"softmax",call):result=old(self,*a,**kw)
        durations.append(time.perf_counter()-t)
        if len(durations)%32==0:
            (metrics/"live.json").write_text(json.dumps([len(calls),sum(durations),sum(c[1] for c in calls)]))
        return result
    GridSelfAttention.forward=forward
    try:runpy.run_path(str(H/"assets/run_xfold_research.py"),run_name="__main__")
    finally:
        (metrics/"samples.json").write_text(json.dumps([calls,durations]))
        stats=dict(program=code,calls=len(calls),op=sum(c[1] for c in calls),checks=sum(c[2] for c in calls),
                   attention=sum(durations),shapes={})
        for key in seen:
            t=[c[1] for c in calls if c[0]==key]
            stats["shapes"][key]=[len(t),sum(t),statistics.median(t)]
        (metrics/"dispatch.json").write_text(json.dumps(stats))
if __name__=="__main__":main()
