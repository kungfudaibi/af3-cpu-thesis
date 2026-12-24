"""Compare eager and prepacked FP32 linear kernels for a diffusion transition."""

import argparse
import json
from statistics import median
from time import perf_counter

import torch
from torch.nn import functional as F


def summarize(samples):
    return {
        "median_us": median(samples) * 1e6,
        "min_us": min(samples) * 1e6,
        "max_us": max(samples) * 1e6,
    }


def time_calls(fn, repetitions):
    start = perf_counter()
    for _ in range(repetitions):
        fn()
    return (perf_counter() - start) / repetitions


@torch.inference_mode()
def benchmark(tokens, repeats):
    generator = torch.Generator().manual_seed(13)
    dimension = 768
    x = torch.randn(tokens, dimension, generator=generator)
    weight_up = torch.randn(dimension * 4, dimension, generator=generator) / dimension**0.5
    weight_down = torch.randn(dimension, dimension * 2, generator=generator) / (dimension * 2)**0.5
    linear_pointwise = torch.ops.mkldnn._linear_pointwise
    reorder = torch.ops.mkldnn._reorder_linear_weight

    pack_start = perf_counter()
    packed_up = reorder(weight_up, tokens)
    packed_down = reorder(weight_down, tokens)
    packing_s = perf_counter() - pack_start

    def eager():
        left, right = (x @ weight_up.T).chunk(2, dim=-1)
        return F.linear(F.silu(left) * right, weight_down)

    def packed():
        left, right = linear_pointwise(x, packed_up, None, "none", [], None).chunk(2, dim=-1)
        return linear_pointwise(F.silu(left) * right, packed_down, None, "none", [], None)

    eager_y = eager()
    packed_y = packed()
    torch.testing.assert_close(eager_y, packed_y, rtol=1e-4, atol=1e-5)
    for _ in range(4):
        eager()
        packed()

    functions = {"eager": eager, "packed": packed}
    timings = {name: [] for name in functions}
    for round_index in range(8):
        names = ("eager", "packed") if round_index % 2 == 0 else ("packed", "eager")
        for name in names:
            timings[name].append(time_calls(functions[name], repeats))

    delta = eager_y - packed_y
    return {
        "tokens": tokens,
        "channels": dimension,
        "threads": torch.get_num_threads(),
        "pack_once_us": packing_s * 1e6,
        "maximum_absolute_delta": delta.abs().max().item(),
        "rms_delta": delta.square().mean().sqrt().item(),
        "timings": {name: summarize(samples) for name, samples in timings.items()},
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("tokens", type=int, nargs="+")
    parser.add_argument("--threads", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=30)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    print(json.dumps([benchmark(n, args.repeats) for n in args.tokens], indent=2))


if __name__ == "__main__":
    main()
