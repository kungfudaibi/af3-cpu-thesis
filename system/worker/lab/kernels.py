"""Compiled operator benchmark and fixed model dispatch. No planning credentials on workers."""
import json,os,sys,time,runpy,statistics,contextlib,hashlib
from pathlib import Path
from unittest.mock import patch
import torch
import torch.nn.functional as F
from lower import build
from design import identity
D=Path(__file__).resolve().parent
H=D.parent
sys.path[:0]=[str(H/"src/xfold"),str(H/"assets"),str(H.parent)]
def read(p):return json.loads(p.read_text())

def functions(p,op,n,axis):
    target=p["target"]
    if target=="layout":
        z=torch.randn(n,n,32)
        a,b=z.permute(2,0,1).chunk(2,0)
        eq="ckj,cki->cij" if axis else "cik,cjk->cij"
        return lambda:torch.einsum(eq,a,b),lambda:op(eq,a,b)
    if target=="softmax":
        x=torch.randn(8192 if n==583 else 128,n)
        x[0].fill_(-1e9)
        x[1,0]=90.
        if axis:x[2,::2]=-1e9
        return lambda:torch.softmax(x,-1),lambda:op(x)
    z=torch.randn(128 if n==583 else 13,128 if n==583 else 17,256)*3
    z[0,0,:5]=torch.tensor([-110.,-60.,0.,60.,110.])
    x=z.permute(2,0,1) if target=="sigmoid" and axis else z
    fn=torch.sigmoid if target=="sigmoid" else F.silu
    return lambda:fn(x),lambda:op(x)

def micro(d,p):
    torch.set_num_threads(8);torch.set_num_interop_threads(1)
    op,meta=build(p,d)
    (d/"compile.json").write_text(json.dumps(meta))
    groups=[]
    for seed in (173,409):
        torch.manual_seed(seed)
        pairs=[]
        errors=[]
        for direction in (False,True):
            for size in (37,583):
                a,b=functions(p,op,size,direction)
                x,y=a(),b()
                torch.testing.assert_close(y,x,rtol=1e-5,atol=2e-6)
                errors.append((y-x).abs().max().item())
            for _ in range(3):a();b()
            for i in range(6):
                pair=[]
                for f in ((b,a) if i%2 else (a,b)):
                    t=time.perf_counter_ns()
                    f()
                    pair.append((time.perf_counter_ns()-t)/1e6)
                pairs.append(pair[::-1] if i%2 else pair)
        groups.append(dict(seed=seed,pairs=pairs,quality=True,max_abs=max(errors)))
    (d/"micro.json").write_text(json.dumps(dict(groups=groups,torch=str(torch.__version__),unit="ms"),allow_nan=False))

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
        "layout":(TriangleMultiplication,"forward",torch,"einsum"),
        "sigmoid":(TriangleMultiplication,"forward",torch,"sigmoid"),
        "silu":(DiffusionHead,"_conditioning",F,"silu")}[target]
    old=getattr(cls,method);orig=getattr(obj,name)
    stats=dict(program=identity(p),calls=0,verified_calls=0)
    def call(*a,**kw):
        if target=="layout":
            if len(a)!=3 or kw or a[0] not in ("ckj,cki->cij","cik,cjk->cij"):return orig(*a,**kw)
            y=op(*a)
        else:
            if not a or a[0].dtype!=torch.float32 or a[0].device.type!="cpu":return orig(*a,**kw)
            if target=="softmax" and (kw.get("dim",a[1] if len(a)>1 else None)!=-1 or kw.get("dtype") is not None):return orig(*a,**kw)
            if kw.get("inplace") or kw.get("out") is not None or (target=="silu" and len(a)>1 and a[1]):return orig(*a,**kw)
            y=op(a[0])
        if stats["calls"]<2:
            torch.testing.assert_close(y,orig(*a,**kw),rtol=1e-5,atol=2e-6)
            stats["verified_calls"]+=1
        stats["calls"]+=1
        return y
    def invoke(self,*a,**kw):
        if target=="softmax" and (self.num_head,self.qkv_dim)!=(4,32):return old(self,*a,**kw)
        with patch.object(obj,name,call):return old(self,*a,**kw)
    setattr(cls,method,invoke)
    metrics=Path(sys.argv[2])
    try:runpy.run_path(str(H/"assets/run_xfold_research.py"),run_name="__main__")
    finally:
        (metrics/"dispatch.json").write_text(json.dumps(stats))
        if not stats["calls"]:raise RuntimeError("no matching call")

if __name__=="__main__":
    code=sys.argv.pop(1)
    assert len(code)==16 and all(c in "0123456789abcdef" for c in code)
    d=D/code
    spec=read(d/"spec.json")
    if identity(spec)!=code:raise ValueError("id")
    if sys.argv[1]=="micro":
        with torch.inference_mode():micro(d,spec)
    else:instrument(d,spec)

