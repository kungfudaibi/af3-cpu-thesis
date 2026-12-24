"""Portable program specification. No model text goes to a shell or directly to C++."""
import hashlib,json,math
GROUPS={"softmax":("attention","aten::_softmax"),"sigmoid":("multiplication","aten::sigmoid"),
        "silu":("conditioning","aten::silu"),"layout":("multiplication","aten::copy_")}
GROUPS.update(gemm=("conditioning","aten::mm"),bmm=("attention","aten::bmm"))
FORM={"gemm":"none","bmm":"none","softmax":"x exp","sigmoid":"1 1 x neg exp + /","silu":"x 1 x neg exp + /","layout":"none"}
def expr(form):
    tokens=form.split()
    if not 1<=len(tokens)<=22:raise ValueError("size")
    stack=[]
    for t in tokens:
        if t in ("1","x","0"):stack.append(t+".0f" if t!="x" else "v")
        elif t in ("exp","neg","abs","tanh") and stack:
            op={"neg":"-","exp":"expf","abs":"fabsf","tanh":"tanhf"}[t]
            stack.append(op+"("+stack.pop()+")")
        elif t in ("+","-","*","/") and len(stack)>=2:
            b=stack.pop();a=stack.pop()
            stack.append(f"({a}{t}({b}))")
        else:raise ValueError("invalid expression")
    if len(stack)!=1 or "x" not in tokens:raise ValueError("stack")
    return stack[0]

def valid(p):
    if set(p)!={"target","formula","mode","threads","block"}:raise ValueError("fields")
    target=p["target"]
    if target not in GROUPS or type(p["threads"])!=int or p["threads"] not in (4,6,8):raise ValueError("target/threads")
    if type(p["block"])!=int or p["block"] not in (1,4,16,64):raise ValueError("block")
    if not isinstance(p["formula"],str) or len(p["formula"])>100:raise ValueError("formula")
    if p["mode"] in ("audit","compose"):
        from programs import validate
        return validate(p)
    if target in ("gemm","bmm"):
        if p["formula"]!="none" or p["block"]!=1 or p["mode"] not in ("onednn","openblas","simd"):raise ValueError("backend")
        if p["mode"]=="onednn" and p["threads"]!=8:raise ValueError("threads")
    elif target=="layout":
        if p["formula"]!="none" or p["mode"] not in ("view","left","right","both") or p["block"]!=1 or p["threads"]!=8:raise ValueError("layout")
    else:
        if p["mode"] not in (("reuse","recompute") if target=="softmax" else ("static","dynamic")):raise ValueError("mode")
        expr(p["formula"])
        p=dict(p,formula=" ".join(p["formula"].split()))
    return p

def identity(p):
    return hashlib.sha256(json.dumps(valid(p),sort_keys=True).encode()).hexdigest()[:16]

def candidates(target):
    if target in ("gemm","bmm"):
        for backend in ("onednn","openblas","simd"):
            for t in ((8,) if backend=="onednn" else (8,6,4)):
                yield dict(target=target,formula="none",block=1,threads=t,mode=backend)
        return
    modes=("left","right","view","both") if target=="layout" else ("reuse","recompute") if target=="softmax" else ("static","dynamic")
    for block in (1,4,16,64):
        for threads in (8,4,6):
            for mode in modes:
                if target=="layout" and (block!=1 or threads!=8):continue
                yield dict(target=target,formula=FORM[target],threads=threads,mode=mode,block=block)

def eligible(history):
    blocked=set()
    for k in GROUPS:
        indices=[i for i,h in enumerate(history) if h["spec"]["target"]==k]
        if len(indices)<2:continue
        last=indices[-1]
        if len(history)-1-last<2 and all(history[i]["status"]!="confirmed" for i in indices[-2:]):
            blocked.add(k)
    return [k for k in GROUPS if k not in blocked]

def estimate(study):
    f=study["profile"]
    out={}
    for k,(scope,op) in GROUPS.items():
        sample=f["samples"].get(scope,[])
        pct=next((x["self_pct"] for x in sample if x["op"]==op),None) if isinstance(sample,list) else None
        coverage=f["targets"][scope]["seconds"]/f["elapsed_s"]
        out[k]=dict(scope=scope,op=op,sampled_pct=pct,scope_pct=100*coverage,
            approx_wall_pct=coverage*pct if pct is not None else None)
    return out

