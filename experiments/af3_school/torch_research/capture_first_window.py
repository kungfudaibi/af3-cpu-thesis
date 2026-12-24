"""Collect the first 2JO9 denoising window in a diagnostic run."""

from collections import defaultdict
from functools import wraps
import json

import torch

import run_xfold_research as research
from xfold.nn.diffusion_head import DiffusionHead
from xfold.nn.diffusion_transformer import DiffusionTransition, SelfAttention
from xfold.nn.atom_cross_attention import AtomCrossAttDecoder, AtomCrossAttEncoder


class CaptureComplete(Exception):
    pass


def tag(parent, method, label):
    original = getattr(parent, method)

    @wraps(original)
    def marked(*args, **kwargs):
        name = label(*args) if callable(label) else label
        with torch.profiler.record_function(f"xfold::{name}"):
            return original(*args, **kwargs)

    setattr(parent, method, marked)


def group_events(profiler):
    groups = defaultdict(lambda: defaultdict(float))
    for event in profiler.events():
        if not event.key.startswith("aten::"):
            continue
        parent = event.cpu_parent
        while parent is not None and not parent.key.startswith("xfold::"):
            parent = parent.cpu_parent
        label = "other" if parent is None else parent.key.removeprefix("xfold::")
        groups[label][event.key] += event.self_cpu_time_total
    return {name: dict(values) for name, values in groups.items()}


def main():
    research.SAMPLED_CALLS.clear()
    research.SAMPLED_CALLS["denoise"] = {1}

    def transition_label(layer, *_):
        if layer.c_x == 768:
            return "token_transition"
        return "other_transition"

    tag(SelfAttention, "forward", "token_attention")
    tag(DiffusionTransition, "forward", transition_label)
    tag(DiffusionHead, "_conditioning", "conditioning")
    tag(AtomCrossAttEncoder, "forward", "atom_encoder")
    tag(AtomCrossAttDecoder, "forward", "atom_decoder")

    save_capture = research.Metrics.save_operators

    def save_and_stop(self, profiler, label, index):
        save_capture(self, profiler, label, index)
        result = group_events(profiler)
        (self.directory / "denoise-0001.groups.json").write_text(
            json.dumps(result, indent=2) + "\n"
        )
        raise CaptureComplete

    research.Metrics.save_operators = save_and_stop
    try:
        research.main()
    except CaptureComplete:
        print("Completed one denoising window. This diagnostic stops before model outputs.")


if __name__ == "__main__":
    main()
