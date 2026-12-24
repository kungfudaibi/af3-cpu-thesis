"""Measure the model's actual layout classes, including all required packing."""
import json,sys,time,runpy,statistics,contextlib
from pathlib import Path
from unittest.mock import patch
import torch
import torch.nn.functional as F
from lower2 import build
from design import identity
from checks import snapshot,compare
from kernels import functions,read,D,H

def batch(op,x,y):
    if x.ndim!=y.ndim or x.shape[:-2]!=y.shape[:-2] or x.shape[-1]!=y.shape[-2]:raise ValueError("shape")
    a=x.reshape(-1,*x.shape[-2:]);b=y.reshape(-1,*y.shape[-2:])
    z=torch.empty((len(a),x.shape[-2],y.shape[-1]),dtype=x.dtype,device=x.device)
    for i in range(len(a)):z[i].copy_(op(a[i],b[i]))
    return z.view(*x.shape[:-2],x.shape[-2],y.shape[-1])

def case(p,op,n,axis):
    kind=p["target"]
    if kind=="gemm":
        k,out=(128,512) if not axis else (267,128)
        x=torch.randn(8192 if n==583 else 37,k)
        w=torch.randn(out,k)
        return lambda:F.linear(x,w),lambda:op(x,w.t())
    if kind=="bmm":
        k,out=(32,n) if not axis else (n,32)
        a=torch.randn(8,n,k)
        b=torch.randn(8,out,k).transpose(1,2) if not axis else torch.randn(8,k,out)
        return lambda:torch.bmm(a,b),lambda:batch(op,a,b)
    if kind=="silu":
        m,c=((n,768) if axis else (n*n,256))
        z=torch.randn(m,c*2)
        a,b=z.chunk(2,-1)
        return lambda:F.silu(a)*b,lambda:op(a)*b
    if kind=="softmax" and p["mode"]=="compose" and n==583 and axis:
        x=torch.randn(64,4,n,n)
        x[0].fill_(-1e9)
        x[1,0,0,0]=90.
        return lambda:torch.softmax(x,-1),lambda:op(x)
    return functions(p,op,n,axis)

def micro(d,p):
    torch.set_num_threads(8);torch.set_num_interop_threads(1)
    op,meta=build(p,d)
    (d/"compile.json").write_text(json.dumps(meta))
    groups=[]
    for seed in (173,409):
        torch.manual_seed(seed)
        pairs=[];errors=[];paths=[];quality=True
        for direction in (False,True):
            for size in (37,583):
                a,b=case(p,op,size,direction)
                x,y=a(),b()
                try:
                    for lhs,rhs in zip(y.reshape(-1).split(1<<20),x.reshape(-1).split(1<<20)):
                        torch.testing.assert_close(lhs,rhs,rtol=1e-5,atol=2e-6)
                    del lhs,rhs
                except AssertionError:quality=False
                errors.append(float((y-x).abs().max()))
                del x,y
            for _ in range(2):a();b()
            times=[]
            for i in range(6):
                pair=[]
                for f in ((b,a) if i%2 else (a,b)):
                    t=time.perf_counter_ns();f()
                    pair.append((time.perf_counter_ns()-t)/1e6)
                times.append(pair[::-1] if i%2 else pair)
            paths.append(times)
        if p["target"]=="silu":
            # Both 2 pair and 2 single calls occur per conditioning iteration.
            paired=[[a+c,b+d1] for (a,b),(c,d1) in zip(*paths)]
            more=[]
            arms=[case(p,op,583,i) for i in (False,True)]
            for i in range(6):
                pair=[]
                for j in ((1,0) if i%2 else (0,1)):
                    t=time.perf_counter_ns()
                    for arm in arms:arm[j]()
                    pair.append((time.perf_counter_ns()-t)/1e6)
                more.append(pair[::-1] if i%2 else pair)
            pairs=paired+more
        else:pairs=paths[0]+paths[1]
        groups.append(dict(seed=seed,pairs=pairs,by_path=paths,quality=quality,max_abs=max(errors)))
    (d/"micro.json").write_text(json.dumps(dict(groups=groups,torch=str(torch.__version__),unit="ms",
        version=2,peak_kib=snapshot()["peak_kib"]),allow_nan=False))

def instrument(d,p):
    from xfold.nn.attention import GridSelfAttention
    from xfold.nn.triangle_multiplication import TriangleMultiplication
    from xfold.nn.diffusion_head import DiffusionHead
    torch.set_num_threads(8)
    op,meta=build(p,d,True)
    if meta.get("binary")!=read(d/"compile.json").get("binary"):raise ValueError("binary drift")
    target=p["target"]
    cls,method,obj,name={
        "softmax":(GridSelfAttention,"forward",torch,"softmax"),
        "gemm":(DiffusionHead,"_conditioning",F,"linear"),
        "bmm":(GridSelfAttention,"forward",torch,"matmul"),
        "layout":(TriangleMultiplication,"forward",torch,"einsum"),
        "sigmoid":(TriangleMultiplication,"forward",torch,"sigmoid"),
        "silu":(DiffusionHead,"_conditioning",F,"silu")}[target]
    old=getattr(cls,method);orig=getattr(obj,name)
    mm=torch.matmul
    stats=dict(program=identity(p),calls=0,verified_calls=0,shapes={})
    metrics=Path(sys.argv[2]);metrics.mkdir(exist_ok=True,parents=True)
    def check(x,y,reference):
        shape=str((tuple(x.shape),x.stride()))
        if shape not in stats["shapes"] or stats["calls"]<2:
            if target=="softmax":compare(y,x,orig,metrics)
            else:torch.testing.assert_close(y,reference(),rtol=1e-5,atol=2e-6)
            stats["verified_calls"]+=1
        stats["calls"]+=1
        stats["shapes"][shape]=stats["shapes"].get(shape,0)+1
        return y
    def linear(x,w,bias=None):
        if bias is not None or x.dtype!=torch.float32 or x.shape[-1] not in (128,267,256):
            return orig(x,w,bias)
        return check(x,op(x.reshape(-1,x.shape[-1]),w.t()).view(*x.shape[:-1],w.shape[0]),lambda:orig(x,w,bias))
    def gated(x,w,*a,**kw):
        if a or kw or w.ndim!=2 or x.shape[-1]!=128:return mm(x,w,*a,**kw)
        return check(x,op(x.reshape(-1,128),w).view(*x.shape[:-1],w.shape[-1]),lambda:mm(x,w))
    def call(*a,**kw):
        if target=="layout":
            if len(a)!=3 or kw or a[0] not in ("ckj,cki->cij","cik,cjk->cij"):return orig(*a,**kw)
            return check(a[1],op(*a),lambda:orig(*a,**kw))
        if target=="bmm":
            if len(a)!=2 or kw or a[0].ndim!=4 or a[1].ndim!=4:return orig(*a,**kw)
            # Per-slice checks avoid retaining another complete attention matrix.
            x,b=a
            out=batch(op,x,b)
            key=str((tuple(x.shape),x.stride(),tuple(b.shape)))
            if key not in stats["shapes"]:
                for i in range(x.shape[0]):
                    torch.testing.assert_close(out[i],orig(x[i],b[i]),rtol=1e-5,atol=2e-6)
                stats["verified_calls"]+=1
            stats["shapes"][key]=stats["shapes"].get(key,0)+1
            stats["calls"]+=1
            return out
        if not a or a[0].dtype!=torch.float32 or a[0].device.type!="cpu":return orig(*a,**kw)
        if target=="softmax" and (kw.get("dim",a[1] if len(a)>1 else None)!=-1 or kw.get("dtype") is not None):return orig(*a,**kw)
        if kw.get("inplace") or kw.get("out") is not None or (target=="silu" and len(a)>1 and a[1]):return orig(*a,**kw)
        return check(a[0],op(a[0]),lambda:orig(*a,**kw))
    def invoke(self,*a,**kw):
        if target in ("softmax","bmm") and (self.num_head,self.qkv_dim)!=(4,32):return old(self,*a,**kw)
        with contextlib.ExitStack() as stack:
            stack.enter_context(patch.object(obj,name,linear if target=="gemm" else call))
            if target=="gemm":stack.enter_context(patch.object(torch,"matmul",gated))
            return old(self,*a,**kw)
    setattr(cls,method,invoke)
    try:runpy.run_path(str(H/"assets/run_xfold_research.py"),run_name="__main__")
    finally:
        (metrics/"dispatch.json").write_text(json.dumps(stats))
        if not stats["calls"]:raise RuntimeError("no matching call")
if __name__=="__main__":
    code=sys.argv.pop(1)
    if len(code)!=16 or any(c not in "0123456789abcdef" for c in code):raise ValueError("id")
    d=D/code
    spec=read(d/"spec.json")
    if identity(spec)!=code:raise ValueError("id mismatch")
    if sys.argv[1]=="micro":
        with torch.inference_mode():micro(d,spec)
    else:instrument(d,spec)

