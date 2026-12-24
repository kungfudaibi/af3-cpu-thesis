"""A/B replay of the installed vLLM function called by DeepSeek-V4 attention."""
import argparse
import hashlib
import inspect
import json
from pathlib import Path
import statistics
import time

import torch
import torch_gcu
import triton
from vllm.models.deepseek_v4.common.ops import fused_qk_rmsnorm as installed
from candidate import _fused_q_kv_rmsnorm_kernel


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(tokens, repetitions, batches):
    if torch.gcu.device_count() != 1:
        raise RuntimeError("Expected one visible GCU")
    path = Path(installed.__file__).resolve()
    if sha(path) != "8ea5fd82ab09db66872be1fbd5e830022bef97f75719a009fef5ed2a9f70fbb8":
        raise RuntimeError("Installed framework source changed")
    wrapper = inspect.getsource(installed.fused_q_kv_rmsnorm)
    edits = [
        ("block_size = triton.next_power_of_2(max(q_size, kv_size))",
         "q_block = triton.next_power_of_2(q_size)\n    kv_block = triton.next_power_of_2(kv_size)"),
        ("BLOCK_SIZE=block_size,", "Q_BLOCK=q_block, KV_BLOCK=kv_block,")
    ]
    for old,new in edits:
        if wrapper.count(old) != 1:
            raise ValueError("Unexpected installed wrapper")
        wrapper = wrapper.replace(old,new)
    namespace = dict(vars(installed), _fused_q_kv_rmsnorm_kernel=_fused_q_kv_rmsnorm_kernel)
    exec(compile(wrapper,"<candidate-wrapper>","exec"),namespace)
    variants = {"baseline":installed.fused_q_kv_rmsnorm,"candidate":namespace["fused_q_kv_rmsnorm"]}
    torch.manual_seed(20261120)
    widths = [3072,512]
    fused = torch.randn(tokens,sum(widths),dtype=torch.bfloat16)
    weights = [torch.randn(n,dtype=torch.bfloat16) for n in widths]
    eps=1e-6
    inputs=fused.to("gcu").split(widths,dim=1)
    args=(*inputs,*(w.to("gcu") for w in weights),eps)
    ref = []
    for x,w in zip(fused.split(widths,dim=1),weights):
        v=x.float()
        ref.append((v*torch.rsqrt(v.square().mean(1,keepdim=True)+eps)*w.float()).bfloat16().float())
    outputs={name:[o.cpu() for o in func(*args)] for name,func in variants.items()}
    checks={"rtol":0.016,"atol":0.01}
    for name,values in outputs.items():
        checks[name]=[dict(max_abs=(v.float()-r).abs().max().item(),
                           passed=torch.allclose(v.float(),r,rtol=checks["rtol"],atol=checks["atol"])) for v,r in zip(values,ref)]
    checks["candidate_bitwise_equal_baseline"]=[torch.equal(a,b) for a,b in zip(*outputs.values())]
    checks["passed"]=all(s["passed"] for key in variants for s in checks[key]) and all(checks["candidate_bitwise_equal_baseline"])
    result=dict(scope="installed vLLM operator wrapper",framework="vLLM 0.24.0+flagos DeepSeek-V4 fused_q_kv_rmsnorm wrapper",
                hardware="ZIXIAOC200",operator="fused_q_kv_rmsnorm",target=str(triton.runtime.driver.active.get_current_target()),
                torch=str(torch.__version__),torch_gcu=str(torch_gcu.__version__),triton=triton.__version__,
                seed=20261120,dtype="bfloat16",widths=widths,tokens=tokens,input_row_stride=inputs[0].stride(0),
                correctness=checks,repetitions_per_batch=repetitions,warmup_launches_per_arm=20,pairs=[],
                timer="synchronized wall time per wrapper call in batch, includes output allocation",
                installed_module_path=str(path),installed_module_sha256=sha(path),
                candidate_wrapper_sha256=hashlib.sha256(wrapper.encode()).hexdigest(),
                source_sha256={n:sha(Path(__file__).with_name(n)) for n in ("baseline.py","candidate.py")})
    if not checks["passed"]:
        return result
    for _ in range(20):
        for fn in variants.values():
            fn(*args)
    for i in range(batches):
        order=list(variants) if i%2==0 else list(reversed(variants))
        pair={"order":order}
        for name in order:
            fn=variants[name]
            torch.gcu.synchronize()
            start=time.perf_counter_ns()
            for _ in range(repetitions):
                fn(*args)
            torch.gcu.synchronize()
            pair[name+"_us"]=(time.perf_counter_ns()-start)/1000/repetitions
        result["pairs"].append(pair)
    for name in variants:
        result[name+"_median_us"]=statistics.median(p[name+"_us"] for p in result["pairs"])
    return result


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--tokens",type=int,required=True)
    cli.add_argument("--output",type=Path,required=True)
    cli.add_argument("--repetitions",type=int,default=64)
    cli.add_argument("--pairs",type=int,default=24)
    args=cli.parse_args()
    if min(args.tokens,args.pairs,args.repetitions)<1:
        cli.error("Positive sizes required")
    result=run(args.tokens,args.repetitions,args.pairs)
    args.output.write_text(json.dumps(result,indent=2)+"\n")
