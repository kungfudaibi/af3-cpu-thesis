import ctypes,hashlib,platform,subprocess,re
from design import expr,valid

def source(p):
    valid(p)
    fun=expr(p["formula"])
    block=p["block"]
    mode=p["mode"]
    threads=p["threads"]
    schedule="dynamic" if mode=="dynamic" else "static"
    pre=f"""#include <cmath>
#include <algorithm>
static inline float formula(float v){{return {fun};}}
extern "C" void apply(const float* __restrict a,float* __restrict b,long n,long width){{
#pragma omp parallel for num_threads({threads}) schedule({schedule},{block})
"""
    if p["target"]=="silu":
        return pre.replace("long width","long width,long pitch")+"""for(long i=0;i<n;i+=width){
const float* x=a+(i/width)*pitch;
#pragma omp simd
for(long j=0;j<width;++j)b[i+j]=formula(x[j]);
}
}
"""
    if p["target"]!="softmax":
        return pre+"""for(long k=0;k<n;k+=2048){
#pragma omp simd
for(long j=k;j<std::min(n,k+2048);++j)b[j]=formula(a[j]);
}
}
"""
    store="y[j]=e;" if mode=="reuse" else ""
    read="y[j]" if mode=="reuse" else "formula(x[j]-m)"
    return pre+"""for(long i=0;i<n;i+=width){
const float* x=a+i;float* y=b+i;float m=x[0],s=0;
#pragma omp simd reduction(max:m)
for(long j=0;j<width;++j)m=std::max(m,x[j]);
#pragma omp simd reduction(+:s)
for(long j=0;j<width;++j){float e=formula(x[j]-m);"""+store+"""s+=e;}
#pragma omp simd
for(long j=0;j<width;++j)y[j]="""+read+"""/s;
}
}
"""
def build(p,d,load_only=False):
    valid(p)
    if p["mode"]=="compose":
        from programs import compose
        return compose(p,d,load_only)
    if p["target"] in ("gemm","bmm"):
        from matrix import backend
        return backend(p["mode"],p["threads"])
    if p["target"]=="layout":
        import torch
        def layout(eq,a,b):
            assert eq in ("ckj,cki->cij","cik,cjk->cij")
            x,y=(b.transpose(1,2),a) if eq=="ckj,cki->cij" else (a,b.transpose(1,2))
            if p["mode"] in ("both","left"):x=x.contiguous()
            if p["mode"] in ("both","right"):y=y.contiguous()
            return torch.bmm(x,y)
        return layout,dict(backend="aten.bmm")
    src=d/"op.cpp";lib=d/"op.so"
    flags=["-O3","-fopenmp","-fPIC","-shared","-fno-math-errno","-ffp-contract=off"]
    flags+=(["-march=armv8.2-a+sve","-msve-vector-bits=256"] if platform.machine()=="aarch64" else ["-march=native"])
    if not load_only:
        src.write_text(source(p))
        proc=subprocess.run(["/usr/bin/g++",*flags,"-fopt-info-vec-optimized",str(src),"-o",str(lib)],
                             capture_output=True,text=True,timeout=60)
        (d/"compiler.log").write_text(proc.stderr)
        if proc.returncode:raise RuntimeError("compile error "+proc.stderr[:240])
    if src.read_text()!=source(p):raise ValueError("source drift")
    asm=subprocess.check_output(["objdump","-d",str(lib)],text=True,timeout=15)
    meta=dict(sha256=hashlib.sha256(src.read_bytes()).hexdigest(),binary=hashlib.sha256(lib.read_bytes()).hexdigest(),
        flags=flags,version=subprocess.check_output(["g++","-dumpfullversion"],text=True).strip(),
        vectorized=[line.split("/")[-1] for line in (d/"compiler.log").read_text().splitlines() if "vectorized" in line][:6],
        opcodes={label:len(re.findall(pattern,asm)) for label,pattern in
        {"sve":r"\bz\d+\.","neon":r"\bv\d+\.","avx512":"%zmm","avx2_width":"%ymm","exp_symbol":"expf"}.items()})
    fn=ctypes.CDLL(str(lib)).apply
    fn.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_long,ctypes.c_long]
    if p["target"]=="silu":fn.argtypes=fn.argtypes+[ctypes.c_long]
    fn.restype=None
    def run(x):
        import torch
        if x.device.type!="cpu" or x.dtype!=torch.float32 or not x.numel() or not x.ndim:raise ValueError("FP32 CPU")
        if p["target"]=="silu":
            if x.ndim<2 or x.stride(-1)!=1:
                z=x.contiguous().reshape(-1,x.shape[-1])
            else:z=x.reshape(-1,x.shape[-1])
            if z.stride(1)!=1:z=z.contiguous()
            y=torch.empty(x.shape,dtype=x.dtype,device=x.device)
            fn(z.data_ptr(),y.data_ptr(),z.numel(),z.shape[-1],z.stride(0))
            return y
        z=x.contiguous() if p["target"]=="softmax" or not (x.is_contiguous() or (x.ndim==3 and x.permute(1,2,0).is_contiguous())) else x
        y=torch.empty_like(z,memory_format=torch.preserve_format)
        if z.stride()!=y.stride():z=x.contiguous();y=torch.empty_like(z)
        fn(z.data_ptr(),y.data_ptr(),z.numel(),z.shape[-1])
        return y
    return run,meta

