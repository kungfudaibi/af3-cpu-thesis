"""Time stock calls only. Replay a bounded set of captured calls after the driver has closed its timer."""
from pathlib import Path
import json,sys,time,runpy,statistics
from unittest.mock import patch
from policy import OPTIONS

HOME=Path(__file__).resolve().parent.parent
sys.path[:0]=[str(HOME/"src/xfold"),str(HOME/"assets"),str(HOME.parent)]
import torch
from xfold import fastnn
from xfold.nn.attention import GridSelfAttention
from xfold.nn.triangle_multiplication import TriangleMultiplication
from xfold.nn.diffusion_head import DiffusionHead

def variant(code,fn,args,kwargs):
    if code.startswith("tile"):
        block=int(code[4:])
        dot=fastnn.dot_product_attention
        def split(q,k,v,mask=None,bias=None,**kw):
            if kw or mask is None or bias is None or q.ndim!=4 or q.shape[1]!=4 or q.shape[-1]!=32:
                raise ValueError("unexpected attention path")
            return torch.cat([dot(q[i:i+block],k[i:i+block],v[i:i+block],mask[i:i+block],bias)
                              for i in range(0,len(q),block)],0)
        with patch.object(fastnn,"dot_product_attention",split):
            return fn(*args,**kwargs)
    if code=="packmul":
        einsum=torch.einsum
        def packed(eq,a,b):
            return einsum(eq,a.contiguous(),b.contiguous())
        with patch.object(torch,"einsum",packed):
            return fn(*args,**kwargs)
    if code=="cond4":
        n=torch.get_num_threads()
        try:
            torch.set_num_threads(4)
            return fn(*args,**kwargs)
        finally:
            torch.set_num_threads(n)
    raise ValueError(code)

def sample(call):
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU],profile_memory=True) as prof:
        call()
    rows=sorted(prof.key_averages(),key=lambda x:-x.self_cpu_time_total)
    total=sum(v.self_cpu_time_total for v in rows)
    return [dict(op=e.key,self_pct=100*e.self_cpu_time_total/total,calls=e.count,
             net_bytes=e.self_cpu_memory_usage) for e in rows[:10]]

def probe(fn,args,kw,code):
    a=lambda:fn(*args,**kw)
    b=lambda:variant(code,fn,args,kw)
    ref=a()
    torch.testing.assert_close(b(),ref,rtol=1e-5,atol=2e-6)
    del ref
    def measure(call):
        t=time.perf_counter()
        call()
        return time.perf_counter()-t
    pairs=[]
    for i in range(4):
        ab=[measure(f) for f in ((a,b) if i%2==0 else (b,a))]
        pairs.append(ab if i%2==0 else ab[::-1])
    return dict(valid=True,pairs=pairs)

def main():
    code=sys.argv.pop(1)
    profile=code=="profile"
    metrics=Path(sys.argv[2])
    metrics.mkdir(exist_ok=True,parents=True)
    captured={}
    targets={}
    stats=dict(program=code,calls=0)
    def install(cls,method,scope):
        original=getattr(cls,method)
        data=targets[scope]=dict(calls=0,seconds=0.)
        def wrapper(*args,**kw):
            if scope=="attention" and (args[0].num_head,args[0].qkv_dim)!=(4,32):
                return original(*args,**kw)
            if profile:
                axis=str(getattr(args[0],"transpose",getattr(args[0],"equation","default")))
                group=captured.setdefault(scope,{})
                if axis not in group:group[axis]=(original,args,kw)
                axis_data=data.setdefault("by_axis",{}).setdefault(axis,dict(seconds=0.,calls=0))
                t=time.perf_counter()
                result=original(*args,**kw)
                duration=time.perf_counter()-t
                data["seconds"]+=duration
                axis_data["seconds"]+=duration
                axis_data["calls"]+=1
                data["calls"]+=1
                return result
            stats["calls"]+=1
            return variant(code,original,args,kw)
        setattr(cls,method,wrapper)
    for cls,method,key in [(GridSelfAttention,"forward","attention"),
            (TriangleMultiplication,"forward","multiplication"),(DiffusionHead,"_conditioning","conditioning")]:
        if profile or OPTIONS.get(code)==key:install(cls,method,key)
    try:
        runpy.run_path(str(HOME/"assets/run_xfold_research.py"),run_name="__main__")
    except SystemExit as e:
        if e.code not in (0,None):raise
    (metrics/"dispatch.json").write_text(json.dumps(stats))
    if not profile:return
    elapsed=json.loads((metrics/"elapsed.json").read_text())
    stages=json.loads((metrics/"stage_times.json").read_text())
    out=dict(**elapsed,observer_sha256=__import__("hashlib").sha256(Path(__file__).read_bytes()).hexdigest(),targets=targets,stages={k:dict(seconds=v["total_s"],calls=v["count"]) for k,v in stages.items()},
             samples={},probes={})
    if not all(k in stages for k in ["model","diffusion","trunk","confidence"]) or len(captured)!=3:
        raise ValueError("incomplete stage instrumentation")
    with torch.inference_mode():
        for scope,group in captured.items():
            fn,args,kw=next(iter(group.values()))
            try:out["samples"][scope]=sample(lambda:fn(*args,**kw))
            except Exception as e:out["samples"][scope]=dict(error=str(e)[:180])
            for candidate,target in OPTIONS.items():
                if scope!=target:continue
                try:
                    both={axis:probe(*item,candidate)["pairs"] for axis,item in group.items()}
                    if scope!="conditioning" and len(both)!=2:raise ValueError("incomplete axes")
                    times=targets[scope]["by_axis"]
                    pairs=[[1.,sum(times[axis]["seconds"]*ab[i][1]/ab[i][0] for axis,ab in both.items())
                              /targets[scope]["seconds"]] for i in range(4)]
                    out["probes"][candidate]=dict(valid=True,pairs=pairs,seconds_by_axis=both)
                except Exception as e:out["probes"][candidate]=dict(valid=False,error=str(e)[:220])
            (metrics/"profile.json").write_text(json.dumps(out))
if __name__=="__main__":main()

