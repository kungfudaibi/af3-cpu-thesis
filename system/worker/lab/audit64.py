"""FP64 reference is diagnostic only. Stock FP32 acceptance remains unchanged."""
import torch,sys,json,time,statistics
from matrix import backend
from pathlib import Path
import torch.nn.functional as F

@torch.inference_mode()
def measure():
    torch.set_num_threads(8)
    torch.set_num_interop_threads(1)
    out=[]
    for seed in (173,409):
        torch.manual_seed(seed)
        for k,n in [(128,512),(267,128)]:
            a=torch.randn(8192,k)
            w=torch.randn(n,k)
            ref=F.linear(a.double(),w.double())
            stock=F.linear(a,w)
            for name in ("onednn","openblas","simd"):
                op,info=backend(name,8)
                f=lambda:F.linear(a,w)
                g=lambda:op(a,w.t())
                y=g()
                def err(z):
                    delta=(z.double()-ref).abs()
                    return dict(rms=delta.square().mean().sqrt().item(),max_abs=delta.max().item())
                wrong=~torch.isclose(y,stock,rtol=1e-5,atol=2e-6)
                better=(y.double()-ref).abs()<(stock.double()-ref).abs()
                row=dict(seed=seed,k=k,n=n,backend=name,info=info,stock=err(stock),candidate=err(y),
                         mismatches=wrong.sum().item(),closer_on_mismatch=(wrong&better).sum().item())
                for _ in range(3):f();g()
                pairs=[]
                for i in range(12):
                    pair=[]
                    for fun in ((g,f) if i%2 else (f,g)):
                        start=time.perf_counter_ns()
                        fun()
                        pair.append((time.perf_counter_ns()-start)/1e6)
                    pairs.append(pair[::-1] if i%2 else pair)
                row.update(ms=pairs,gain=statistics.median(1-b/a for a,b in pairs))
                out.append(row)
    return dict(torch=str(torch.__version__),samples=out)
if __name__=="__main__":
    Path(sys.argv[1]).write_text(json.dumps(measure(),allow_nan=False))
