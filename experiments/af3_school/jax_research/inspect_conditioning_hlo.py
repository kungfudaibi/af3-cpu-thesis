"""Report conditioning operator placement in a scoped, optimized AF3 HLO dump."""

import argparse
from collections import defaultdict
import json
import re
from pathlib import Path

PROJECTIONS = (
    "pair_cond_initial_projection", "pair_transition_0", "pair_transition_1",
    "single_cond_initial_projection", "noise_embedding_initial_projection",
    "single_transition_0", "single_transition_1", "pair_logits_projection",
)


def inspect(path):
    graph = defaultdict(set)
    records = []
    owner, entry, loop = "", "", None
    with path.open(encoding="utf-8") as source:
        for line in source:
            if line.startswith(("%", "ENTRY ")) and "(" in line:
                owner = line.split("(", 1)[0].strip().split()[-1].lstrip("%")
                if line.startswith("ENTRY "):
                    entry = owner
                graph[owner]
            if not owner or " = " not in line:
                continue
            instruction = line.split(" = ", 1)[0].strip().split()[-1].lstrip("%")
            for edge in re.finditer(r"(?:calls|to_apply|body|condition)=%([\w.-]+)", line):
                graph[owner].add(edge[1])
            tag = re.search(r'op_name="([^"]+)"', line)
            if tag is None or not any(scope in tag[1] for scope in ("/af3_diffusion/", "/diffuser/")):
                continue
            if owner == entry and " while(" in line and re.search(r'"known_trip_count":\s*\{"n":\s*"50"\}', line):
                body = re.search(r"body=%([\w.-]+)", line)
                if body:
                    if loop is not None:
                        raise ValueError("Multiple candidate diffusion loops")
                    loop = (instruction, body[1])
            for name in PROJECTIONS:
                if name in tag[1]:
                    records.append((name, owner, instruction))

    if not entry or loop is None:
        raise ValueError("HLO did not expose the scoped, unrolled 50-trip diffusion loop")
    reachable = set()
    pending = [loop[1]]
    while pending:
        computation = pending.pop()
        if computation not in reachable:
            reachable.add(computation)
            pending.extend(graph.get(computation, ()))
    groups = defaultdict(lambda: defaultdict(list))
    for name, computation, instruction in records:
        placement = ("loop_body_reachable" if computation in reachable
                     else "entry" if computation == entry else "other_computation")
        groups[name][placement].append(f"{computation}:{instruction}")
    return {
        "entry": entry, "diffusion_loop": loop[0], "diffusion_body": loop[1],
        "note": "Placement in the compiled call graph, not sampled execution counts.",
        "metadata": groups,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("hlo", type=Path)
    parser.add_argument("--counts", action="store_true", help="Summarize the number of matching HLO instructions.")
    args = parser.parse_args()
    result = inspect(args.hlo)
    if args.counts:
        result["metadata"] = {
            name: {placement: len(instructions) for placement, instructions in groups.items()}
            for name, groups in result["metadata"].items()
        }
    print(json.dumps(result, indent=2, sort_keys=True))
