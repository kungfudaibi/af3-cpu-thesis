"""Profile one xfold CPU case, optionally blocking triangle-attention rows."""

import argparse
from functools import wraps
import json
from pathlib import Path
import sys
from time import perf_counter

import torch
from xfold.nn.attention import GridSelfAttention
from xfold.nn.triangle_multiplication import TriangleMultiplication
from run_xfold_research import Metrics, main


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def enable_attention_chunks(rows):
    original = GridSelfAttention._attention

    @wraps(original)
    def chunked(self, pair, mask, bias):
        if not rows or pair.size(0) <= rows:
            return original(self, pair, mask, bias)
        result = torch.empty(pair.shape, device=pair.device, dtype=pair.dtype)
        for start in range(0, pair.size(0), rows):
            stop = start + rows
            block_mask = mask[start:stop] if mask is not None and mask.ndim == 2 else mask
            result[start:stop].copy_(original(self, pair[start:stop], block_mask, bias))
        return result

    GridSelfAttention._attention = chunked
    return original


@torch.inference_mode()
def check_chunks(rows):
    from xfold.fastnn import config

    config.dot_product_attention_implementation = "torch"
    torch.manual_seed(8)
    length = rows + 7
    pair = torch.randn(length, length, 128)
    mask = torch.rand(length, length) > 0.2
    original = GridSelfAttention._attention
    result = {}
    for transpose in (False, True):
        layer = GridSelfAttention(transpose=transpose).eval()
        reference = layer(pair, mask)
        enable_attention_chunks(rows)
        try:
            candidate = layer(pair, mask)
        finally:
            GridSelfAttention._attention = original
        torch.testing.assert_close(candidate, reference, atol=2e-6, rtol=1e-5)
        result[str(transpose)] = float((reference - candidate).abs().max())
    return result


def instrument(profile_dir):
    original_init = Metrics.__init__
    original_install = Metrics.install
    started = perf_counter()
    steps = {"trunk": 1, "diffusion_step": 25, "confidence": 1}
    sampled = {"triangle_attention", "triangle_multiplication"}

    def init(self, directory, mode):
        original_init(self, directory, mode)
        self.install(GridSelfAttention, "forward", "triangle_attention")
        self.install(TriangleMultiplication, "forward", "triangle_multiplication")

    def install(self, parent, method, label):
        original_install(self, parent, method, label)
        timed = getattr(parent, method)

        @wraps(timed)
        def observe(*args, **kwargs):
            index = self.calls[label] + 1
            if label in steps and (index == 1 or index % steps[label] == 0):
                write_json(profile_dir / "progress.json", {
                    "phase": label, "call": index, "elapsed_s": perf_counter() - started,
                })
            if label not in sampled or index != 1:
                return timed(*args, **kwargs)
            with torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU], profile_memory=True,
            ) as profiler:
                output = timed(*args, **kwargs)
            rows = sorted(profiler.key_averages(), key=lambda event: event.self_cpu_time_total, reverse=True)
            write_json(profile_dir / f"{label}.operators.json", [
                {
                    "operator": row.key, "calls": row.count,
                    "self_cpu_us": row.self_cpu_time_total,
                    "self_cpu_memory_bytes": row.self_cpu_memory_usage,
                }
                for row in rows
            ])
            return output

        setattr(parent, method, observe)

    Metrics.__init__ = init
    Metrics.install = install


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--chunk-rows", type=int, default=0)
    parser.add_argument("--check", action="store_true")
    options, flags = parser.parse_known_args()
    if options.check:
        torch.set_num_threads(10)
        print(json.dumps(check_chunks(options.chunk_rows)))
    else:
        directory = Path(flags[1])
        directory.mkdir(parents=True, exist_ok=True)
        enable_attention_chunks(options.chunk_rows)
        instrument(directory)
        sys.argv = [sys.argv[0], *flags]
        main()
