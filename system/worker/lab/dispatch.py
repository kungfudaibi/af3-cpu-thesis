"""Standalone measurement after taking the node run.lock. CPU only."""
import os,sys,time,subprocess,ctypes,json,statistics,re,collections
from pathlib import Path
D=Path(__file__).resolve().parent
H=D.parent
sys.path[:0]=[str(H),str(H.parent)]
import full_eval as fe,cpu_select
import fcntl
from evidence import save_json
if len(sys.argv)==1:
    lock=open(H.parent/"run.lock","a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    fe.guard();cores=cpu_select.choose()
    os.sched_setaffinity(0,cores)
    os.environ.update(OMP_NUM_THREADS="8",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="8",
                      OMP_DYNAMIC="FALSE",CUDA_VISIBLE_DEVICES="",HIP_VISIBLE_DEVICES="")
    subprocess.run(["g++","-std=c++17","-fPIC","-shared","-O2",D/"sample.cc","-ldl","-o",D/"sample.so"],check=True,timeout=35)
    for stage in ("verbose","measure"):
        os.environ.update(MKL_VERBOSE=str(int(stage=="verbose")),ONEDNN_VERBOSE=str(int(stage=="verbose")))
        fe.invoke([D/"dispatch.py",stage],D/(stage+".log"),240)
    sys.exit()
import torch
from matrix import backend
torch.set_num_threads(8);torch.set_num_interop_threads(1);torch.manual_seed(173)
a=torch.randn(2048,2048);b=torch.randn(2048,2048)
if sys.argv[1]=="verbose":
    print(torch.__config__.show(),flush=True)
    torch.mm(a,b)
    torch.bmm(torch.randn(8,583,32),torch.randn(8,32,583))
    backend("onednn",8)[0](a,b)
    sys.exit()
p=ctypes.CDLL(str(D/"sample.so"))
def sample(fn,tag):
    path=D/(tag+".pc")
    fn()
    if p.begin_profile()!=0:raise RuntimeError("profiler")
    end=time.monotonic()+.65
    while time.monotonic()<end:fn()
    count=p.finish_profile(str(path).encode())
    lines=path.read_text().splitlines()
    hits=collections.Counter(tuple(x.split(" ")[:2]) for x in lines)
    symbols=collections.Counter(x.split(" ",2)[2] for x in lines)
    ins=[]
    for (lib,offset),n in hits.most_common(25):
        addr=int(offset,16)
        if not os.path.isfile(lib):continue
        dis=subprocess.run(["objdump","-d","--no-show-raw-insn","--start-address="+str(addr),"--stop-address="+str(addr+24),lib],
            capture_output=True,text=True,timeout=10).stdout
        found=re.search(r"^\s*"+offset+r":\s+(.+)$",dis,re.M)
        if found:ins.append([os.path.basename(lib),offset,n,found.group(1)])
    return dict(samples=count,symbols=symbols.most_common(5),instructions=ins[:12])
stats=dict(torch=str(torch.__version__),cpu=torch.backends.cpu.get_cpu_capability(),cores=sorted(os.sched_getaffinity(0)),runs={})
ref=a@b
for mode in ("torch","openblas","onednn","bmm"):
    try:
        if mode=="bmm":
            x=torch.randn(16,583,32);y=torch.randn(16,32,583)
            run=lambda:torch.bmm(x,y)
            meta={};flops=2*16*583*583*32
        else:
            mul,meta=backend(mode,8) if mode!="torch" else (torch.mm,{})
            run=lambda:mul(a,b)
            flops=2*2048**3
            val=run()
            meta["max_abs"]=float((val-ref).abs().max())
            meta["close"]=torch.allclose(val,ref,rtol=1e-5,atol=2e-6)
        for i in range(3):run()
        times=[]
        for i in range(9):
            start=time.perf_counter();run();times.append(time.perf_counter()-start)
        stats["runs"][mode]=dict(meta=meta,gflops=flops/statistics.median(times)/1e9,times=times,sample=sample(run,mode))
    except Exception as e:stats["runs"][mode]=dict(error=str(e)[:220])
    save_json(D/"dispatch.json",stats)

