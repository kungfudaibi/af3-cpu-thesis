"""Screen CPU SDPA on synthetic grid-attention tensors."""

import json
from statistics import median
from time import perf_counter

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.functional import scaled_dot_product_attention

from xfold.fastnn.attention import dot_product_attention_torch


def record(function):
    start = perf_counter()
    output = function()
    return (perf_counter() - start) * 1000, output


def compare(size, masked):
    heads, depth = 4, 32
    generator = torch.Generator().manual_seed(245)
    inputs = [
        torch.randn(size, size, heads, depth, generator=generator).transpose(1, 2)
        for _ in range(3)
    ]
    bias = torch.randn(size, size, heads, generator=generator).permute(2, 0, 1)
    mask = torch.rand(size, size, generator=generator) > 0.1 if masked else None
    if masked:
        mask[0] = False

    def reference(rows=None):
        if rows is None:
            return dot_product_attention_torch(*inputs, mask=mask, bias=bias)
        return torch.cat([
            dot_product_attention_torch(
                *(x[first:first + rows] for x in inputs),
                mask=None if mask is None else mask[first:first + rows],
                bias=bias,
            )
            for first in range(0, size, rows)
        ])

    def fused():
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            if mask is None:
                return scaled_dot_product_attention(*inputs, attn_mask=bias.contiguous()[None])
            outputs = []
            prepared = bias.contiguous()[None]
            for first in range(0, size, 128):
                q, k, v = (x[first:first + 128] for x in inputs)
                valid = mask[first:first + 128]
                additive = torch.where(valid[:, None, None, :], prepared, -1e9)
                output = scaled_dot_product_attention(q, k, v, attn_mask=additive)
                # The reference uses finite masking, so fully masked rows use a uniform weight.
                empty = ~valid.any(dim=-1)
                output[empty] = v[empty].mean(dim=-2, keepdim=True)
                outputs.append(output)
            return torch.cat(outputs)

    expected = reference()
    try:
        samples = {"original": [], "chunk128": [], "flash_cpu": []}
        functions = {"original": reference, "chunk128": lambda: reference(128), "flash_cpu": fused}
        error = {}
        for label, function in functions.items():
            measured = function()
            torch.testing.assert_close(measured, expected, rtol=1e-5, atol=2e-6)
            error[label] = float((measured - expected).abs().max())
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profiler:
            fused()
        operators = sorted(event.key for event in profiler.key_averages()
                           if "scaled_dot_product" in event.key)
        assert "aten::_scaled_dot_product_flash_attention_for_cpu" in operators, operators
        names = list(functions)
        for _ in range(2):
            for ordering in (names, reversed(names)):
                for name in ordering:
                    elapsed, _output = record(functions[name])
                    samples[name].append(elapsed)
        return {
            "size": size, "mixed_mask": masked, "operators": operators,
            "max_abs_error": error, "samples_ms": samples,
            "median_ms": {k: median(v) for k, v in samples.items()},
        }
    except (RuntimeError, AssertionError) as error:
        return {"size": size, "mixed_mask": masked, "error": str(error)}


if __name__ == "__main__":
    torch.set_num_threads(10)
    torch.set_num_interop_threads(1)
    failed = False
    with torch.inference_mode():
        for mixed_mask in (False, True):
            result = compare(583, mixed_mask)
            print(json.dumps(result), flush=True)
            failed |= "error" in result
    if failed:
        raise SystemExit(1)
