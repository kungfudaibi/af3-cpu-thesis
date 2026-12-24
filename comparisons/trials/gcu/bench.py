"""Device-event A/B for the deployed DeepSeek-V4 Q/KV RMSNorm kernel."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics

import torch
import torch_gcu
import triton

from baseline import _fused_q_kv_rmsnorm_kernel as baseline_kernel
from candidate import _fused_q_kv_rmsnorm_kernel as candidate_kernel


def run(tokens, repetitions, batches):
    if torch.gcu.device_count() != 1:
        raise RuntimeError("Expected exactly one GCU")
    dtype = torch.bfloat16
    widths = [3072, 512]
    eps = 1e-6
    torch.manual_seed(20261120)
    fused = torch.randn(tokens, sum(widths), dtype=dtype)
    weights = [torch.randn(n, dtype=dtype) for n in widths]
    inputs = fused.to("gcu").split(widths, dim=1)
    device_weights = [w.to("gcu") for w in weights]
    reference = []
    for x, w in zip(fused.split(widths, dim=1), weights):
        x = x.float()
        reference.append((x * torch.rsqrt(x.square().mean(1, keepdim=True) + eps) * w.float()).to(dtype))
    variants = {"baseline": (baseline_kernel, {"BLOCK_SIZE": 4096}),
                "candidate": (candidate_kernel, {"Q_BLOCK": 4096, "KV_BLOCK": 512})}
    outputs = {name: [torch.empty_like(x) for x in inputs] for name in variants}

    def launch(name):
        args = []
        for x, y, w in zip(inputs, outputs[name], device_weights):
            args.extend([x, y, w, x.stride(0), y.stride(0)])
        kernel, block = variants[name]
        kernel[(tokens, 2)](*args, eps, Q_SIZE=widths[0], KV_SIZE=widths[1], **block)

    for name in variants:
        launch(name)
    torch.gcu.synchronize()
    checks = {"rtol": 0.016, "atol": 0.01}
    for name in variants:
        checks[name] = []
        for y, ref in zip(outputs[name], reference):
            actual = y.cpu().float()
            expected = ref.float()
            checks[name].append({
                "max_abs": (actual - expected).abs().max().item(),
                "passed": torch.allclose(actual, expected, rtol=checks["rtol"], atol=checks["atol"]),
            })
    checks["candidate_bitwise_equal_baseline"] = [
        torch.equal(a.cpu(), b.cpu()) for a,b in zip(outputs["baseline"], outputs["candidate"])
    ]
    checks["passed"] = all(row["passed"] for name in variants for row in checks[name])
    result = dict(scope="operator launch microbenchmark", framework="vLLM 0.24.0+flagos DeepSeek-V4 kernel excerpt",
                  hardware="ZIXIAOC200", target=str(triton.runtime.driver.active.get_current_target()),
                  torch=str(torch.__version__), torch_gcu=str(torch_gcu.__version__), triton=triton.__version__,
                  operator="fused_q_kv_rmsnorm", seed=20261120, dtype="bfloat16", tokens=tokens, widths=widths,
                  input_row_stride=inputs[0].stride(0), correctness=checks, pairs=[],
                  repetitions_per_batch=repetitions, warmup_launches_per_arm=20,
                  timer="GCU events, same stream, elapsed microseconds per launch in batch, preallocated outputs",
                  source_sha256={p:hashlib.sha256(Path(__file__).with_name(p).read_bytes()).hexdigest()
                                 for p in ["baseline.py","candidate.py"]})
    if not checks["passed"]:
        return result
    for _ in range(20):
        for name in variants:
            launch(name)
    torch.gcu.synchronize()
    for i in range(batches):
        order = list(variants) if i % 2 == 0 else list(reversed(variants))
        pair = {"order": order}
        for name in order:
            start, end = (torch.gcu.Event(enable_timing=True) for _ in range(2))
            start.record()
            for _ in range(repetitions):
                launch(name)
            end.record()
            end.synchronize()
            pair[name+"_us"] = start.elapsed_time(end) * 1000 / repetitions
        result["pairs"].append(pair)
    for name in variants:
        result[name+"_median_us"] = statistics.median(row[name+"_us"] for row in result["pairs"])
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--tokens", type=int, default=8)
    cli.add_argument("--repetitions", type=int, default=64)
    cli.add_argument("--pairs", type=int, default=24)
    cli.add_argument("--output", type=Path, default=Path("result.json"))
    args = cli.parse_args()
    if min(args.tokens,args.repetitions,args.pairs) < 1:
        cli.error("sizes must be positive")
    result = run(args.tokens,args.repetitions,args.pairs)
    temp = args.output.with_suffix(".tmp")
    temp.write_text(json.dumps(result,indent=2)+"\n")
    os.replace(temp,args.output)
    print(args.output, result["correctness"], result.get("baseline_median_us"), result.get("candidate_median_us"))
