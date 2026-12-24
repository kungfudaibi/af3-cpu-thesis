"""Check coordinate and confidence changes in the exploratory transition pair."""

import argparse
import json
from pathlib import Path

import numpy as np

from verify_output import compare, read_result


def check_confidences(baseline, candidate):
    base_confidence = {path.parent.name: path for path in baseline.rglob("confidences.json")}
    new_confidence = {path.parent.name: path for path in candidate.rglob("confidences.json")}
    if len(base_confidence) != 5 or base_confidence.keys() != new_confidence.keys():
        raise ValueError("Confidence outputs must cover all five matching samples")

    report = {}
    for sample, path in new_confidence.items():
        reference = json.loads(base_confidence[sample].read_text())
        values = json.loads(path.read_text())
        report[sample] = {}
        for name in ("atom_plddts", "pae"):
            old = np.asarray(reference[name], dtype=float)
            new = np.asarray(values[name], dtype=float)
            if old.shape != new.shape or not np.isfinite(old).all() or not np.isfinite(new).all():
                raise ValueError(f"Invalid confidence values for {sample}: {name}")
            report[sample][f"{name}_max_absolute_delta"] = float(np.max(abs(new - old)))

    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("packing", type=Path)
    args = parser.parse_args()
    packing = json.loads(args.packing.read_text())
    ranks, structures = read_result(args.candidate)
    coordinates = compare(ranks, structures, args.baseline)
    confidence = check_confidences(args.baseline, args.candidate)
    passed = (
        packing["packed_layers"] == packing["packed_inputs"] == 24
        and all(
            score["coordinate_rmsd_angstrom"] <= 0.02
            and score["max_coordinate_delta_angstrom"] <= 0.1
            and score["ranking_delta"] <= 0.001
            for score in coordinates.values()
        )
        and all(max(score.values()) <= 0.1 for score in confidence.values())
    )
    print(json.dumps({
        "pass": passed,
        "packing": packing,
        "coordinate_and_score_differences": coordinates,
        "confidence_differences": confidence,
    }, indent=2))
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
