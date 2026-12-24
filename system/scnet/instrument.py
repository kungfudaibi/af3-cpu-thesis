"""Instrument only GridSelfAttention in the existing fixed CPU benchmark."""
from pathlib import Path
import json, os, runpy, sys
from unittest.mock import patch

HOME=Path(__file__).resolve().parent
sys.path[:0]=[str(HOME/"src/xfold"),str(HOME/"assets"),str(HOME.parent)]
import torch
from xfold import fastnn
from xfold.nn.attention import GridSelfAttention
from torch.nn.functional import scaled_dot_product_attention as sdpa

def install(code, metrics):
    stock=fastnn.dot_product_attention
    forward=GridSelfAttention.forward
    stats=dict(program=code,calls=0,axes={},fallback=0)
    if code.startswith("k"):
        import native_kernel
        native,meta=native_kernel.build(code,metrics)
        meta["smoke"]=native_kernel.smoke(native)
        stats["native"]=meta
    def attention(q,k,v,mask=None,bias=None,**kwargs):
        if kwargs or q.ndim!=4 or mask is None or bias is None:
            stats["fallback"]+=1
            return stock(q,k,v,mask,bias,**kwargs)
        B,H,N,D=q.shape
        if (H,D)!=(4,32) or bias.shape!=(4,N,N) or mask.shape!=(B,N) or N>583:
            stats["fallback"]+=1
            return stock(q,k,v,mask,bias)
        valid=mask.bool()
        if code=="chunk32":
            out=torch.cat([stock(q[i:i+32],k[i:i+32],v[i:i+32],mask[i:i+32],bias)
                           for i in range(0,B,32)],dim=0)
        elif code.startswith("k"):
            out=native(q,k,v,bias,valid)
        else:
            extra=bias.contiguous()[None]
            if valid.all():
                out=sdpa(q,k,v,attn_mask=extra)
            else:
                pieces=[]
                for start in range(0,B,32):
                    s=slice(start,start+32)
                    additive=extra.expand(len(valid[s]),-1,-1,-1).masked_fill(
                        ~valid[s,None,None,:],-1e9)
                    pieces.append(sdpa(q[s],k[s],v[s],attn_mask=additive))
                out=torch.cat(pieces)
                empty=~valid.any(-1)
                out[empty]=v[empty].mean(-2,keepdim=True)
        if stats["calls"]<2:
            ref=stock(q,k,v,mask,bias)
            torch.testing.assert_close(out,ref,rtol=1e-5,atol=2e-6)
        stats["calls"]+=1
        return out

    def dispatch(self,*args,**kwargs):
        if (self.num_head,self.qkv_dim)!=(4,32):
            stats["outside_scope"]=stats.get("outside_scope",0)+1
            return forward(self,*args,**kwargs)
        axis=str(self.transpose)
        stats["axes"][axis]=stats["axes"].get(axis,0)+1
        with patch.object(fastnn,"dot_product_attention",attention):
            return forward(self,*args,**kwargs)
    GridSelfAttention.forward=dispatch
    return stats


if __name__=="__main__":
    code=sys.argv.pop(1)
    metrics=Path(sys.argv[2])
    metrics.mkdir(exist_ok=True,parents=True)
    stats=dict(program=code,calls=0)
    if code!="stock":
        torch.set_num_threads(8)
        with torch.inference_mode():
            stats=install(code,metrics)
    try:
        runpy.run_path(str(HOME/"assets/run_xfold_research.py"),run_name="__main__")
    finally:
        (metrics/"dispatch.json").write_text(json.dumps(stats))
        if sys.exc_info()[0] is None and code!="stock" and (not stats["calls"] or stats["fallback"] or len(stats["axes"])!=2):
            raise RuntimeError("incomplete candidate dispatch")

