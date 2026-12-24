"""Run xfold with an isolated FP32 token-transition weight-packing candidate."""

from functools import wraps
import json
from pathlib import Path
import sys
from time import perf_counter
from weakref import WeakKeyDictionary

import torch
from torch.nn import functional as F

import run_xfold_research as research
from xfold.nn.diffusion_transformer import DiffusionTransition


class PackedTokenTransitions:
    def __init__(self):
        self.weights = WeakKeyDictionary()
        self.packing_s = 0.0
        self.packed_layers = set()
        self.packed_inputs = 0

    def install(self):
        original = DiffusionTransition.forward

        @wraps(original)
        def forward(layer, x, single_cond=None):
            if (
                layer.c_x != 768
                or not layer.use_single_cond
                or single_cond is None
                or x.ndim != 2
                or x.dtype != torch.float32
                or x.device.type != "cpu"
                or layer.training
                or torch.is_grad_enabled()
            ):
                return original(layer, x, single_cond)

            weights = self.weights.setdefault(layer, {})
            tokens = x.shape[0]
            if tokens not in weights:
                start = perf_counter()
                reorder = torch.ops.mkldnn._reorder_linear_weight
                weights[tokens] = (
                    reorder(layer.transition1.weight, tokens),
                    reorder(layer.adaptive_zero_init.transition2.weight, tokens),
                )
                self.packing_s += perf_counter() - start
                self.packed_layers.add(id(layer))
                self.packed_inputs += 1
            up, down = weights[tokens]
            project = torch.ops.mkldnn._linear_pointwise

            normalized = layer.adaptive_layernorm(x, single_cond)
            left, right = project(normalized, up, None, "none", [], None).chunk(2, dim=-1)
            output = project(F.silu(left) * right, down, None, "none", [], None)
            gate = layer.adaptive_zero_init.adaptive_zero_cond(single_cond)
            return torch.sigmoid(gate) * output

        DiffusionTransition.forward = forward


@torch.inference_mode()
def self_check():
    torch.set_num_threads(1)
    torch.manual_seed(13)
    module = DiffusionTransition(768, 384, use_single_cond=True).eval()
    inputs = [(torch.randn(n, 768), torch.randn(n, 384)) for n in (37, 107)]
    expected = [module(x, cond) for x, cond in inputs]
    candidate = PackedTokenTransitions()
    candidate.install()
    if not torch.backends.mkldnn.is_available():
        raise RuntimeError("oneDNN is unavailable")

    for (x, cond), baseline in zip(inputs, expected):
        actual = module(x, cond)
        torch.testing.assert_close(actual, baseline, rtol=1e-4, atol=1e-5)
        print(x.shape[0], "tokens, max difference", (actual - baseline).abs().max().item())
    if list(candidate.weights[module]) != [37, 107]:
        raise RuntimeError("The self-check did not cover both packed shapes")


def main():
    if sys.argv[1:] == ["--self-check"]:
        self_check()
        return
    if sys.argv[1] != "baseline" or not torch.backends.mkldnn.is_available():
        raise ValueError("Use the non-instrumented baseline mode with oneDNN")

    directory = Path(sys.argv[2])
    candidate = PackedTokenTransitions()
    candidate.install()
    try:
        research.main()
    finally:
        metadata = {
            "packed_layers": len(candidate.packed_layers),
            "packed_inputs": candidate.packed_inputs,
            "packing_s": candidate.packing_s,
        }
        (directory / "packing.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()
