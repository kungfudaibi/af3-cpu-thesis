"""Dense, strided FP32 CPU BLAS alternatives. No global torch setting changes."""
import ctypes as C
import torch
from pathlib import Path

def simd(t):
    import hashlib
    so=Path(__file__).with_name("simd.so")
    fn=C.CDLL(str(so)).product
    fn.argtypes=[C.c_void_p]*3+[C.c_int]*4
    fn.restype=None
    def mat(a,b):
        if not (a.ndim==b.ndim==2 and a.shape[1]==b.shape[0] and a.dtype==b.dtype==torch.float32 and
            a.device.type==b.device.type=="cpu" and a.numel()>0 and b.numel()>0):raise ValueError("matrix")
        a=a.contiguous();b=b.contiguous()
        m,k=a.shape;n=b.shape[1]
        if max(m,k,n)>2**30:raise ValueError("shape")
        y=torch.empty((m,n),dtype=torch.float32,device="cpu")
        fn(a.data_ptr(),b.data_ptr(),y.data_ptr(),m,k,n,t)
        return y
    return mat,dict(backend="simd",threads=t,binary=hashlib.sha256(so.read_bytes()).hexdigest())
def backend(mode,t):
    if mode=="simd":return simd(t)
    if mode=="onednn":
        def mat(a,b):
            return torch.ops.mkldnn._linear_pointwise.default(a,b.t(),None,"none",[],None)
        return mat,dict(backend=mode,threads=torch.get_num_threads())
    if mode!="openblas":raise ValueError("unexpected backend")
    lib=C.CDLL("libopenblas.so.0",mode=C.RTLD_LOCAL)
    lib.openblas_set_num_threads(t)
    lib.openblas_get_config.restype=C.c_char_p
    lib.openblas_get_corename.restype=C.c_char_p
    n=lib.openblas_get_num_threads()
    if n!=t:raise ValueError("unexpected thread count")
    f=lib.cblas_sgemm
    f.argtypes=[C.c_int]*6+[C.c_float,C.c_void_p,C.c_int,C.c_void_p,C.c_int,C.c_float,C.c_void_p,C.c_int]
    f.restype=None
    def mat(a,b):
        if not(a.ndim==b.ndim==2 and a.shape[1]==b.shape[0] and a.dtype==b.dtype==torch.float32
               and a.device.type==b.device.type=="cpu" and a.numel()>0 and b.numel()>0):
            raise ValueError("GEMM contract")
        a=a.contiguous()
        trans=b.t().is_contiguous()
        if not trans:b=b.contiguous()
        m,k=a.shape
        n=b.shape[1]
        if max(m,n,k)>2**30:raise ValueError("LP64")
        y=torch.empty((m,n),device="cpu",dtype=torch.float32)
        f(101,111,112 if trans else 111,m,n,k,1.,a.data_ptr(),k,b.data_ptr(),k if trans else n,0.,y.data_ptr(),n)
        return y
    return mat,dict(backend=mode,config=lib.openblas_get_config().decode(),cpu=lib.openblas_get_corename().decode(),threads=n)

