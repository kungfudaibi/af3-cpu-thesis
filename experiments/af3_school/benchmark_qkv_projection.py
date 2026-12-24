"""Microbenchmark separate and fused Q/K/V CPU projections."""

import json
from statistics import median
import time

import torch
import torch.nn.functional as F

torch.manual_seed(1)
torch.set_num_threads(4)
torch.set_num_interop_threads(1)

results = []
for tokens in (37, 107):
    x = torch.randn(tokens, 768)
    q = torch.nn.Linear(768, 768, bias=True)
    k = torch.nn.Linear(768, 768, bias=False)
    v = torch.nn.Linear(768, 768, bias=False)
    weight = torch.cat((q.weight, k.weight, v.weight), dim=0).contiguous()
    bias = torch.cat((q.bias, torch.zeros_like(q.bias), torch.zeros_like(q.bias)))

    def separate():
        return q(x), k(x), v(x)

    def fused():
        return F.linear(x, weight, bias).chunk(3, dim=-1)

    with torch.no_grad():
        a = separate()
        b = fused()
        max_abs = max((left - right).abs().max().item() for left, right in zip(a, b))
        values = {}
        for label, fn in (("separate", separate), ("fused", fused)):
            for _ in range(50):
                fn()
            trials = []
            for _ in range(5):
                start = time.perf_counter()
                for _ in range(2000):
                    fn()
                trials.append(time.perf_counter() - start)
            values[label] = {"trials_seconds": trials, "median_seconds": median(trials)}
    results.append({"tokens": tokens, "max_abs_output_difference": max_abs, **values})

print(json.dumps(results, indent=2))
