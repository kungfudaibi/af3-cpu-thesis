"""Join bounded XProf runtime records to optimized HLO operation scopes."""

import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import re


def category(scope):
    if "/diffuser/" not in scope:
        return "outside_diffusion"
    if "/diffusion_atom_transformer_encoder/" in scope:
        return "atom_encoder_transformer"
    if "/diffusion_atom_transformer_decoder/" in scope:
        return "atom_decoder_transformer"
    if any(f"/diffusion_{part}" in scope for part in (
        "project_token_features_for_broadcast", "atom_features_layer_norm",
        "atom_features_to_position_update",
    )):
        return "atom_decoder_other"
    if any(f"/diffusion_{part}" in scope for part in (
        "embed_ref_", "single_to_pair_cond_", "embed_pair_", "embed_trunk_",
        "lnorm_trunk_", "atom_positions_to_features", "pair_mlp_",
        "project_atom_features_for_aggr",
    )):
        return "atom_encoder_other"
    if "/transformer/" in scope and "diffusion_head" in scope:
        if any(tag in scope for tag in ("transition", "ffw", "GatedLinearUnit")):
            return "token_transformer_transition"
        if any(tag in scope for tag in (
            "attention", "logits", "q_projection", "k_projection", "v_projection",
            "gating_query", "...qhc,...khc->...hqk", "...hqk,...khc->...qhc",
        )):
            return "token_transformer_attention"
        return "token_transformer_other"
    if "diffusion_head" in scope:
        return "denoiser_other"
    return "diffusion_sampling_other"


def analyze(directory):
    hlo = directory / "full.optimized-hlo.txt"
    categories = defaultdict(set)
    with hlo.open() as handle:
        for line in handle:
            if match := re.match(r'\s+(?:ROOT )?%([\w.-]+) = .*?op_name="((?:\\.|[^"\\])+)"', line):
                categories[match[1]].add(category(match[2]))

    stats = {}
    for name in ("mid", "late"):
        traces = list((directory / ("trace-" + name)).rglob("*.trace.json.gz"))
        if len(traces) != 1:
            raise ValueError(f"Expected one trace export for {name}: {traces}")
        with gzip.open(traces[0], "rt") as trace:
            events = json.load(trace)["traceEvents"]
        summed_us = Counter()
        counts = Counter()
        ops = Counter()
        begin, end = float("inf"), 0
        for event in events:
            args = event.get("args", {})
            op = args.get("hlo_op")
            if event.get("ph") != "X" or args.get("hlo_module") != "jit_apply_fn" or not op:
                continue
            duration = event["dur"]
            scopes = categories[op]
            group = next(iter(scopes)) if len(scopes) == 1 else "unresolved"
            summed_us[group] += duration
            counts[group] += 1
            ops[group, op] += duration
            begin = min(begin, event["ts"])
            end = max(end, event["ts"] + duration)
        if not counts:
            raise ValueError(f"No jit_apply_fn HLO runtime events in {name}")
        if len(events) >= 1_000_000:
            raise ValueError(f"Trace export reached the event limit in {name}")
        event_span = (end - begin) / 1e6
        if event_span < 3:
            raise ValueError(f"HLO trace spans only {event_span:.3f}s in {name}")
        if not any(group.startswith("token_transformer_") for group in counts):
            raise ValueError(f"No diffusion token transformer events in {name}")
        stats[name] = {
            "total_export_events": len(events),
            "hlo_event_span_seconds": event_span,
            "hlo_event_count": dict(counts),
            "summed_hlo_event_seconds": {group: value / 1e6 for group, value in summed_us.items()},
            "hot_operations": [{"scope": group, "op": op, "summed_seconds": elapsed / 1e6}
                               for (group, op), elapsed in ops.most_common(20)],
        }
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Directory containing traces and corresponding optimized HLO.")
    args = parser.parse_args()
    print(json.dumps(analyze(args.directory), indent=2))
