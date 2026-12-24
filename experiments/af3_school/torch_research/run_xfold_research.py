"""Run pinned xfold with optional CPU stage and sampled operator profiling."""

import argparse
from collections import defaultdict
from functools import wraps
import json
from pathlib import Path
import resource
import runpy
import sys
from time import perf_counter

import torch


SAMPLED_CALLS = {
    "trunk": {1, 11},
    "denoise": {1, 101, 200, 201, 1000},
    "confidence": {1},
}


class Metrics:
    def __init__(self, directory, mode):
        self.directory = directory
        self.mode = mode
        self.records = defaultdict(list)
        self.calls = defaultdict(int)

    def save_operators(self, profiler, label, index):
        name = f"{label}-{index:04}"
        rows = sorted(
            profiler.key_averages(group_by_input_shape=True),
            key=lambda event: event.self_cpu_time_total,
            reverse=True,
        )
        operators = [
            {
                "name": event.key,
                "shape": event.input_shapes,
                "calls": event.count,
                "self_cpu_us": event.self_cpu_time_total,
                "inclusive_cpu_us": event.cpu_time_total,
            }
            for event in rows
        ]
        (self.directory / f"{name}.operators.json").write_text(
            json.dumps(operators, indent=2) + "\n"
        )
        profiler.export_chrome_trace(str(self.directory / f"{name}.trace.json"))

    def install(self, parent, method, label):
        original = getattr(parent, method)

        @wraps(original)
        def record(*args, **kwargs):
            self.calls[label] += 1
            index = self.calls[label]
            start = perf_counter()
            if self.mode == "operators" and index in SAMPLED_CALLS.get(label, ()):
                with torch.profiler.profile(
                    activities=[torch.profiler.ProfilerActivity.CPU],
                    record_shapes=True,
                ) as profiler:
                    result = original(*args, **kwargs)
                self.records[label].append(perf_counter() - start)
                self.save_operators(profiler, label, index)
                return result

            result = original(*args, **kwargs)
            self.records[label].append(perf_counter() - start)
            return result

        setattr(parent, method, record)

    def report(self):
        durations = {
            name: {"count": len(samples), "total_s": sum(samples), "samples_s": samples}
            for name, samples in self.records.items()
        }
        (self.directory / "stage_times.json").write_text(
            json.dumps(durations, indent=2) + "\n"
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("baseline", "stages", "operators"))
    parser.add_argument("metrics_dir", type=Path)
    parser.add_argument("--threads", type=int, default=10)
    args, flags = parser.parse_known_args()
    args.metrics_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    sys.path.insert(0, "/opt/xfold")
    cli = "/opt/xfold/run_alphafold.py"
    sys.argv = [cli, *flags]

    start = perf_counter()
    metrics = Metrics(args.metrics_dir, args.mode)
    if args.mode != "baseline":
        from xfold.alphafold3 import AlphaFold3, Evoformer
        from xfold.nn.atom_cross_attention import AtomCrossAttDecoder, AtomCrossAttEncoder
        from xfold.nn.diffusion_head import DiffusionHead
        from xfold.nn.diffusion_transformer import DiffusionTransformer
        from xfold.nn.head import ConfidenceHead, DistogramHead
        from xfold.nn.pairformer import EvoformerBlock, PairformerBlock

        for parent, method, label in (
            (AlphaFold3, "forward", "model"),
            (AlphaFold3, "create_target_feat_embedding", "target_embedding"),
            (Evoformer, "forward", "trunk"),
            (Evoformer, "_embed_template_pair", "template_embedding"),
            (Evoformer, "_embed_process_msa", "msa"),
            (EvoformerBlock, "forward", "msa_block"),
            (PairformerBlock, "forward", "pairformer_block"),
            (AlphaFold3, "_sample_diffusion", "diffusion"),
            (AlphaFold3, "_apply_denoising_step", "diffusion_step"),
            (DiffusionHead, "forward", "denoise"),
            (DiffusionHead, "_conditioning", "diffusion_conditioning"),
            (DiffusionTransformer, "forward", "diffusion_transformer"),
            (AtomCrossAttEncoder, "forward", "atom_encoder"),
            (AtomCrossAttDecoder, "forward", "atom_decoder"),
            (ConfidenceHead, "forward", "confidence"),
            (DistogramHead, "forward", "distogram"),
        ):
            metrics.install(parent, method, label)

    from alphafold3.data import featurisation

    featurise = featurisation.featurise_input

    @wraps(featurise)
    def record_features(*call_args, **kwargs):
        batches = featurise(*call_args, **kwargs)
        metadata = [
            {
                key: {"shape": list(value.shape), "dtype": str(value.dtype)}
                for key, value in batch.items()
                if hasattr(value, "shape") and hasattr(value, "dtype")
            }
            for batch in batches
        ]
        (args.metrics_dir / "features.json").write_text(json.dumps(metadata, indent=2) + "\n")
        return batches

    featurisation.featurise_input = record_features

    try:
        runpy.run_path(cli, run_name="__main__")
    finally:
        if args.mode != "baseline":
            metrics.report()
        (args.metrics_dir / "elapsed.json").write_text(
            json.dumps({
                "elapsed_s": perf_counter() - start,
                "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                "torch": torch.__version__,
            }) + "\n"
        )


if __name__ == "__main__":
    main()
