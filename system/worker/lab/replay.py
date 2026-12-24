"""Run memory scaling/copy tests separately from any timed workload. No model inputs."""
import sys,os,platform,subprocess,json,fcntl,time,resource,statistics,tempfile,hashlib
from pathlib import Path
D=Path(__file__).resolve().parent
H=D.parent
sys.path[:0]=[str(H),str(H.parent)]
import full_eval as fe,cpu_select
from evidence import save_json
R=D/"investigation"
def load(p):return json.loads(p.read_text())
def main():
    R.mkdir(exist_ok=True)
    lock=open(H.parent/"run.lock","a")
    while True:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            if "--queue" not in sys.argv:raise
            time.sleep(25);continue
        try:fe.guard();cpus=cpu_select.choose();break
        except InterruptedError:
            if "--queue" not in sys.argv or (H/"STOP").exists() or (H.parent/"STOP").exists():raise
            fcntl.flock(lock,fcntl.LOCK_UN);time.sleep(60)
    os.sched_setaffinity(0,cpus)
    os.environ.update(OMP_NUM_THREADS="8",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="8",CUDA_VISIBLE_DEVICES="",HIP_VISIBLE_DEVICES="")
    modes=["old","bounded","stride"]
    if platform.machine()=="x86_64":modes.append("matrices")
    for mode in modes:
        print(time.ctime(),mode,flush=True)
        fe.invoke([D/"replay.py",mode],R/(mode+".log"),420)
        print(load(R/(mode+".json")),flush=True)
if len(sys.argv)==1 or sys.argv[1]=="--queue":
    main();sys.exit()
import torch
from checks import compare,snapshot
from lower2 import build
from kernels2 import case
torch.set_num_threads(8);torch.set_num_interop_threads(1);torch.manual_seed(173)
mode=sys.argv[1];data={}
with torch.inference_mode():
    if mode in ("old","bounded"):
        x=torch.randn(64,4,583,583)
        y=torch.softmax(x,-1)
        before=snapshot()
        if mode=="old":torch.testing.assert_close(y,torch.softmax(x,-1),rtol=1e-5,atol=2e-6)
        else:compare(y,x,torch.softmax,R)
        after=snapshot()
        data=dict(before=before,after=after,extra_mib=(after["peak_kib"]-before["peak_kib"])/1024,
                  input_mib=x.numel()*4/2**20)
    elif mode=="stride":
        import lower
        for sched,block in (("static",1),("dynamic",16)):
            p=dict(target="silu",formula="x 1 x neg exp + /",mode=sched,threads=8,block=block)
            fns=[torch.nn.functional.silu]
            for i,impl in enumerate((lower,sys.modules["lower2"])):
                path=R/(sched+str(i));path.mkdir(exist_ok=True)
                fn,meta=impl.build(p,path)
                fns.append(fn)
            for tag,m,k in [("contiguous",16384,256),("pair",583**2,256),("single",583,768)]:
                a,b=torch.randn(m,2*k).chunk(2,-1)
                if tag=="contiguous":a=a.contiguous()
                def run(fn):return fn(a)*b if tag!="contiguous" else fn(a)
                ref=run(fns[0])
                for fn in fns:
                    torch.testing.assert_close(run(fn),ref,rtol=1e-5,atol=2e-6)
                del ref
                ts=[[],[],[]]
                for i in range(12):
                    for j in ((i+z)%3 for z in (0,1,2)):
                        t=time.perf_counter();run(fns[j]);ts[j].append(1000*(time.perf_counter()-t))
                data[sched+"_"+tag]=dict(stride=list(a.stride()),median_ms=[statistics.median(v) for v in ts],copy_mib=0 if a.is_contiguous() else a.numel()*4/2**20)
    else:
        for kind in ("gemm","bmm"):
            for backend in ("onednn","openblas","simd"):
                p=dict(target=kind,formula="none",mode=backend,threads=8,block=1)
                op,meta=build(p,R)
                for direction in (0,1):
                    torch.manual_seed(173)
                    a,b=case(p,op,583,direction)
                    x,y=a(),b()
                    dur=[[],[]]
                    for i in range(6):
                        for idx in (i%2,1-i%2):
                            t=time.perf_counter();(a,b)[idx]();dur[idx].append((time.perf_counter()-t)*1000)
                    data[f"{kind}_{backend}_{direction}"]=dict(max_abs=(x-y).abs().max().item(),ok=torch.allclose(x,y,rtol=1e-5,atol=2e-6),ms=[statistics.median(v) for v in dur])
save_json(R/(mode+".json"),data)

