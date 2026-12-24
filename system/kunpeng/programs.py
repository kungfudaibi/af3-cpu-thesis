"""Typed compositional search space. Never interpret model text as code."""
OPS={
 "gemm":("rows","cols","pack","transpose","k32","k64","wide","residual"),
 "softmax":("rows","flatten","pack","center","wide","renorm")}
LEAVES={"gemm":("aten","onednn","openblas","simd"),"softmax":("aten","reuse","recompute","stable","logsumexp")}
def validate(p):
    target=p["target"]
    if p["threads"]!=8 or p["block"]!=1 or target not in OPS:raise ValueError("research contract")
    word=p["formula"].split()
    if p["mode"]=="audit":
        if p["formula"]!=("fp64" if target=="gemm" else "trace53"):raise ValueError("probe")
        return p
    if not 2<=len(word)<=6 or word[-1] not in LEAVES[target]:raise ValueError("leaf")
    ops=word[:-1]
    if len(set(ops))!=len(ops) or not set(ops)<=set(OPS[target]):raise ValueError("invalid op")
    if len(set(ops)&{"k32","k64","residual","wide"})>1:raise ValueError("reduction")
    if "wide" in ops and word[-1] not in ("aten","stable","logsumexp"):raise ValueError("FP64 leaf")
    if "residual" in ops and ops[-1]!="residual":raise ValueError("residual must wrap leaf")
    if word!=p["formula"].split(" "):raise ValueError("canonical")
    return p

def compose(p,d,load_only):
    import torch
    from lower2 import build
    atoms=validate(p)["formula"].split()
    leaf=atoms.pop()
    meta=dict(program=p["formula"])
    if p["target"]=="gemm":
        if leaf=="aten":fn=torch.mm
        else:
            from matrix import backend
            fn,info=backend(leaf,8)
            meta.update(info)
        def wrap(k,f):
            if k=="rows":return lambda a,b:torch.cat([f(x,b) for x in a.split(4096)])
            if k=="cols":return lambda a,b:torch.cat([f(a,x) for x in b.split(128,1)],1)
            if k=="pack":return lambda a,b:f(a.contiguous(),b.contiguous())
            if k=="transpose":return lambda a,b:f(b.t(),a.t()).t().contiguous()
            if k=="wide":return lambda a,b:f(a.double(),b.double()).float()
            if k=="residual":
                def corrected(a,b):
                    # Re-evaluate cancellation-prone outputs in higher precision.
                    z=f(a,b)
                    for i in range(0,len(z),256):
                        t=z[i:i+256]
                        r,c=torch.where(t.abs()<1.)
                        for u,v in zip(r.split(1024),c.split(1024)):
                            t[u,v]=(a[i+u].double()*b.t()[v].double()).sum(-1).float()
                    return z
                return corrected
            tile=int(k[1:])
            def split(a,b):
                z=None
                for x,y in zip(a.split(tile,1),b.split(tile,0)):
                    part=f(x,y).double()
                    if z is None:z=part
                    else:z.add_(part)
                return z.float()
            return split
    else:
        if leaf in ("reuse","recompute"):
            fn,info=build(dict(p,formula="x exp",mode=leaf,block=4),d,load_only)
            meta.update(info)
        elif leaf=="aten":
            native=torch.softmax
            fn=lambda x:native(x,-1)
        elif leaf=="logsumexp":fn=lambda x:(x-torch.logsumexp(x,-1,keepdim=True)).exp()
        else:
            def fn(x):
                z=(x-x.amax(-1,keepdim=True)).exp_()
                return z.div_(z.sum(-1,keepdim=True))
        def wrap(k,f):
            if k=="rows":
                def tile(x):
                    flat=x.reshape(-1,x.shape[-1])
                    y=torch.empty_like(flat)
                    for a,b in zip(flat.split(4096),y.split(4096)):b.copy_(f(a))
                    return y.view(x.shape)
                return tile
            if k=="pack":return lambda x:f(x.contiguous())
            if k=="flatten":return lambda x:f(x.reshape(-1,x.shape[-1])).view(x.shape)
            if k=="center":return lambda x:f(x-x.amax(-1,keepdim=True))
            if k=="wide":return lambda x:f(x.double()).float()
            if k=="renorm":
                def norm(x):
                    z=f(x)
                    return z/z.sum(-1,keepdim=True)
                return norm
    for op in reversed(atoms):fn=wrap(op,fn)
    return fn,meta
