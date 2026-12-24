"""Lower a bounded attention program to C++ on the execution host."""
import ctypes as C
import hashlib
from pathlib import Path
import re
import subprocess
import tempfile


def parse(code):
    m = re.fullmatch(r"k(1|2|4|8|16|32|64)\.(0|1)\.(0|1)\.(0|1)", code)
    if not m:
        raise ValueError("invalid native kernel")
    return tuple(map(int, m.groups()))


def generate(code):
    tile, order, normalize, dynamic = parse(code)
    decode = ("int h=x%4, b=x/4;" if not order else "int b=x%B, h=x/B;")
    schedule = "dynamic,1" if dynamic else "static"
    weights = "for(int j=0;j<N;j++) score[j] /= sum;" if normalize else ""
    output = "acc[d]" if normalize else "acc[d]/sum"
    return f"""
#include <cmath>
#include <algorithm>
extern "C" void forward(const float* Q, const float* K, const float* V,
 const float* bias, const unsigned char* mask, float* O, int B, int N, int threads){{
 constexpr int T={tile};
 int groups=(N+T-1)/T;
 #pragma omp parallel for num_threads(threads) schedule({schedule})
 for(int w=0;w<B*4*groups;w++){{
  int x=w/groups, start=(w%groups)*T;
  {decode}
  int offset=b*N*128+h*32;
  alignas(64) float score[584];
  for(int i=start;i<std::min(N,start+T);i++){{
   float mx=-INFINITY;
   for(int j=0;j<N;j++){{
    float dot=0;
    #pragma omp simd reduction(+:dot)
    for(int d=0;d<32;d++) dot+=Q[offset+i*128+d]*K[offset+j*128+d];
    float z=dot*0.1767766952966369f+bias[(h*N+i)*N+j];
    if(mask && !mask[b*N+j]) z=-1e9f;
    score[j]=z;
    mx=std::max(mx,z);
   }}
   float sum=0;
   #pragma omp simd reduction(+:sum)
   for(int j=0;j<N;j++){{score[j]=std::exp(score[j]-mx);sum+=score[j];}}
   {weights}
   alignas(64) float acc[32]={{}};
   for(int j=0;j<N;j++){{
    #pragma omp simd
    for(int d=0;d<32;d++) acc[d]+=score[j]*V[offset+j*128+d];
   }}
   #pragma omp simd
   for(int d=0;d<32;d++) O[offset+i*128+d]={output};
  }}
 }}
}}
"""


def build(code, dest):
    import torch
    source = generate(code)
    digest = hashlib.sha256(source.encode()).hexdigest()
    src = dest / (digest+".cpp")
    src.write_text(source)
    flags = ["-O3", "-fPIC", "-shared", "-fopenmp", "-march=armv8.2-a+sve", "-msve-vector-bits=256", "-fno-math-errno",
             "-fopt-info-vec-optimized"]
    with tempfile.TemporaryDirectory() as td:
        lib = str(Path(td)/"attention.so")
        result = subprocess.run(["/usr/bin/g++", *flags, str(src), "-o", lib],
                                capture_output=True, text=True, check=True, timeout=45)
        asm = subprocess.check_output(["objdump", "-d", lib], text=True)
        fn = C.CDLL(lib).forward
    fn.argtypes = [C.c_void_p]*6 + [C.c_int]*3
    fn.restype = None
    meta = dict(code=code, sha256=digest, compiler=subprocess.check_output(
        ["g++","-dumpfullversion"], text=True).strip(), flags=flags,
        vectorized=result.stderr.splitlines()[:12],
        simd_register_mentions={reg:asm.count(reg) for reg in ("z0.","z1.","p0/","v0.")}, calls=0)

    def forward(q,k,v,bias,mask=None):
        B,H,N,D=q.shape
        if (H,D)!=(4,32) or not 1<=N<=583 or not 1<=B<=583 or bias.shape not in (
                (1,4,N,N),(4,N,N)) or any(t.shape!=q.shape for t in (k,v)):
            raise ValueError("unsupported layout")
        if any(t.device.type!="cpu" or t.dtype!=torch.float32 for t in (q,k,v,bias)):
            raise ValueError("requires CPU fp32")
        inputs = [t.transpose(1,2).contiguous() for t in (q,k,v)] + [bias.contiguous()]
        if mask is not None:
            if mask.shape!=(B,N) or mask.device.type!="cpu":
                raise ValueError("mask")
            mask=mask.bool().contiguous()
        out=torch.empty_like(inputs[0])
        fn(*(t.data_ptr() for t in inputs), mask.data_ptr() if mask is not None else None,
           out.data_ptr(),B,N,min(torch.get_num_threads(),10))
        meta["calls"]+=1
        return out.transpose(1,2)
    return forward, meta


def smoke(fn):
    import torch
    from torch.nn.functional import scaled_dot_product_attention as sdpa
    rng=torch.Generator().manual_seed(751)
    errors=[]
    for reverse in (False,True):
        n=35
        q,k,v=[torch.randn(n,n,4,32,generator=rng).transpose(0,int(reverse)).transpose(1,2)
               for _ in range(3)]
        bias=torch.randn(n,n,4,generator=rng).permute(2,0,1)*.1
        for kind in ("full","shared","mixed"):
            mask=torch.ones(n,n,dtype=torch.bool)
            if kind=="shared":
                mask[:,::4]=False
            if kind=="mixed":
                mask=torch.rand(n,n,generator=rng)>.2
                mask[0]=False
            additive=bias[None].expand(n,-1,-1,-1).masked_fill(~mask[:,None,None,:],-1e9)
            expected=sdpa(q,k,v,attn_mask=additive)
            actual=fn(q,k,v,bias,mask)
            torch.testing.assert_close(actual,expected,rtol=1e-5,atol=2e-6)
            errors.append((expected-actual).abs().max().item())
    return errors

