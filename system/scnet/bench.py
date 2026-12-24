"""Standalone synthetic CPU attention benchmark. No external inputs or weights."""
import fcntl, json, os, time
from datetime import datetime, timezone, timedelta
from pathlib import Path
from statistics import median

home=Path(__file__).resolve().parent
os.chdir(home)
os.umask(0o077)
lock=open('run.lock','a')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
os.environ.update(OMP_NUM_THREADS='8',MKL_NUM_THREADS='8',OPENBLAS_NUM_THREADS='1',
                  CUDA_VISIBLE_DEVICES='',HIP_VISIBLE_DEVICES='',ROCR_VISIBLE_DEVICES='')
def now():
    return datetime.now(timezone(timedelta(hours=8))).isoformat()

def usage():
    return int(dict(x.split() for x in Path('/sys/fs/cgroup/cpu.stat').read_text().splitlines())['usage_usec'])/1e6

def check():
    if Path("STOP").exists() or int(Path('/sys/fs/cgroup/memory.current').read_text())>45*2**30:
        raise InterruptedError("stop or memory pressure")

def cores():
    def sample():
        return {int(k[3:]):(sum(map(int,x[:8])),int(x[3])) for k,*x in map(str.split,open('/proc/stat')) if k.startswith('cpu') and k[3:].isdigit()}
    a=sample()
    start=usage()
    time.sleep(3)
    b=sample()
    idle=sorted((1-(b[i][1]-a[i][1])/max(1,b[i][0]-a[i][0]),i) for i in os.sched_getaffinity(0))
    if len(idle)<8: raise InterruptedError("insufficient CPU affinity")
    if os.environ.get("EXPERIMENT"):
        if (usage()-start)/3 > 5:
            raise InterruptedError("shared CPU busy")
        groups = {}
        for load, i in idle:
            cpu = Path(f"/sys/devices/system/cpu/cpu{i}")
            node = next(cpu.glob("node*"), cpu.parent).name
            siblings = (cpu/"topology/thread_siblings_list").read_text().strip()
            if load < .35:
                groups.setdefault(node, {}).setdefault(siblings, (load, i))
        pools = [list(g.values())[:8] for g in groups.values() if len(g)>=8]
        if not pools:
            raise InterruptedError("no idle NUMA group")
        return [i for _, i in min(pools, key=lambda g: sum(x for x,_ in g))]
    return [i for _,i in idle[:8]]

folder=Path("runs")/datetime.now().strftime("%Y%m%d-%H%M%S")
folder.mkdir(parents=True)
state=dict(pid=os.getpid(),start=now(),status='starting',scope='synthetic CPU SDPA',history=[])
def save():
    state['updated']=now()
    tmp=folder/'tmp'
    tmp.write_text(json.dumps(state,indent=2))
    tmp.replace(folder/'state.json')
    Path("last.tmp").write_text(str(folder))
    Path("last.tmp").replace("latest")
    print(now(),state['status'],flush=True)

def run():
    check()
    quota,period=Path('/sys/fs/cgroup/cpu.max').read_text().split()
    if quota!='max' and int(quota)/int(period)<12: raise InterruptedError('CPU quota')
    state['cores']=cores()
    os.sched_setaffinity(0,state['cores'])
    import torch
    from torch.nn.functional import scaled_dot_product_attention as sdpa
    torch.set_num_threads(8)
    torch.set_num_interop_threads(1)
    state.update(torch=torch.__version__,status='profiling')
    save()
    if "experiment" in state:
        import recipes
        return recipes.measure(state, check, save)
    def measure(n,seed,options):
        torch.manual_seed(seed)
        # Generic non-contiguous attention tensors and a broadcast bias.
        q,k,v=[torch.randn(64,n,4,32).transpose(1,2) for _ in range(3)]
        bias=torch.randn(1,4,n,n)*.1
        def test(cfg):
            check()
            torch.set_num_threads(cfg)
            t=time.perf_counter()
            out=sdpa(q,k,v,attn_mask=bias)
            return (time.perf_counter()-t)*1000,out
        with torch.inference_mode():
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
                ref=test(8)[1]
            hot=sorted([(e.key,round(e.self_cpu_time_total/1000,3)) for e in prof.key_averages()],key=lambda e:-e[1])[:5]
            samples={x:[] for x in options}
            for x in options:
                torch.testing.assert_close(test(x)[1],ref,rtol=1e-5,atol=2e-6)
            for i in range(12):
                for x in options if i%2==0 else reversed(options):
                    samples[x].append(test(x)[0])
            return dict(length=n,seed=seed,profile_ms=hot,samples_ms=samples,medians={x:median(v) for x,v in samples.items()})
    extras=os.environ.get('EXTRAS','357')
    state['extras']=extras
    for n,extra in zip((128,384,583),extras):
        state['status']=f'screen {n}'
        save()
        initial=measure(n,245,[8,4,6,2,int(extra)])
        winner=min(initial['medians'],key=initial['medians'].get)
        hold=measure(n,907,list(dict.fromkeys([8,winner])))
        ratios=[row['medians'][winner]/row['medians'][8] for row in [initial,hold]]
        state['history'].append(dict(initial=initial,holdout=hold,selected=winner if max(ratios)<=.98 else 8,ratio=ratios))
        save()
    state['status']='complete'

if os.environ.get("EXPERIMENT"):
    state["experiment"] = os.environ["EXPERIMENT"]
save()
try:
    run()
except Exception as exc:
    state.update(status='yielded' if isinstance(exc,InterruptedError) else 'failed',error=str(exc)[:240])
    raise
finally:
    save()
