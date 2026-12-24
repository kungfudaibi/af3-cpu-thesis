#!/usr/bin/env python3
"""Summarize the 37 aa CPU thread grid and check its output inventory."""

import json
from pathlib import Path
import re
from statistics import median, stdev

base = Path.home() / "bishe"
prefix = "xfold_cpu_recycle11_noise_2jo9_grid"
logs = base / "logs"
runs = []

for round_id in (1, 2, 3):
    for threads in (1, 2, 4):
        name = f"{prefix}_r{round_id}_t{threads}"
        metrics = json.loads((logs / f"{name}.json").read_text())
        log = (logs / f"{name}.log").read_text()
        match = re.search(r"Running model inference for seed 1 took\s+([\d.]+) seconds", log)
        if not match:
            raise SystemExit(f"Model time missing: {name}")
        output = base / "outputs" / name / "37aa_2jo9"
        cif_files = [output / f"seed-1_sample-{i}/model.cif" for i in range(5)]
        if any(not file.is_file() or file.stat().st_size == 0 for file in cif_files):
            raise SystemExit(f"Missing CIF: {name}")
        if not (output / "ranking_scores.csv").is_file():
            raise SystemExit(f"Missing rankings: {name}")
        if metrics["returncode"] != 0 or metrics["timed_out"]:
            raise SystemExit(f"Failed run: {name}")
        runs.append({
            "name": name,
            "round": round_id,
            "threads": threads,
            "wall_seconds": metrics["wall_seconds"],
            "model_seconds": float(match[1]),
            "peak_rss_kib": metrics["peak_rss_kib"],
            "cif_count": len(cif_files),
        })

groups = {}
for threads in (1, 2, 4):
    selected = [run for run in runs if run["threads"] == threads]
    walls = [run["wall_seconds"] for run in selected]
    models = [run["model_seconds"] for run in selected]
    groups[str(threads)] = {
        "n": len(selected),
        "wall_median_seconds": median(walls),
        "wall_min_seconds": min(walls),
        "wall_max_seconds": max(walls),
        "wall_stdev_seconds": stdev(walls),
        "model_median_seconds": median(models),
        "model_min_seconds": min(models),
        "model_max_seconds": max(models),
        "peak_rss_max_kib": max(run["peak_rss_kib"] for run in selected),
    }

baseline = groups["1"]["model_median_seconds"]
for group in groups.values():
    group["model_speedup_vs_t1"] = baseline / group["model_median_seconds"]

summary = {"input": "37aa_2JO9.json", "variant": "xfold-cpu-recycle11-noise", "runs": runs, "by_threads": groups}
path = logs / f"{prefix}.summary.json"
path.write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(groups, indent=2))
print(f"Wrote {path}")
