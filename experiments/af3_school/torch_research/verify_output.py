"""Verify all sample outputs and compare baseline and profiled xfold runs."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from alphafold3.cpp import cif_dict


def read_result(output):
    rank_file, = output.rglob("ranking_scores.csv")
    with rank_file.open(newline="") as handle:
        ranks = {
            (int(row["seed"]), int(row["sample"])): float(row["ranking_score"])
            for row in csv.DictReader(handle)
        }
    structures = {}
    for seed, sample in ranks:
        path = rank_file.parent / f"seed-{seed}_sample-{sample}" / "model.cif"
        data = cif_dict.from_string(path.read_text())
        xyz = np.array([data[f"_atom_site.Cartn_{axis}"] for axis in "xyz"], dtype=float).T
        if not len(xyz) or not np.isfinite(xyz).all():
            raise ValueError(f"Invalid coordinates in {path}")
        identities = [
            tuple(data[tag])
            for tag in (
                "_atom_site.label_asym_id",
                "_atom_site.label_seq_id",
                "_atom_site.label_atom_id",
            )
        ]
        structures[(seed, sample)] = (identities, xyz)
    if len(ranks) != 5 or not np.isfinite(list(ranks.values())).all():
        raise ValueError(f"Invalid ranking scores in {rank_file}")
    return ranks, structures


def compare(ranks, structures, baseline):
    base_ranks, base_structures = read_result(baseline)
    if base_ranks.keys() != ranks.keys():
        raise ValueError("The baseline and instrumented outputs have different sample IDs")

    differences = {}
    for key, (identities, xyz) in structures.items():
        reference_identities, reference_xyz = base_structures[key]
        if identities != reference_identities:
            raise ValueError(f"Atom identities differ for sample {key}")
        differences[str(key)] = {
            "max_coordinate_delta_angstrom": float(np.max(abs(xyz - reference_xyz))),
            "coordinate_rmsd_angstrom": float(np.sqrt(np.mean(np.sum((xyz-reference_xyz)**2, axis=1)))),
            "ranking_delta": abs(ranks[key] - base_ranks[key]),
        }
    return differences


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--baseline", type=Path)
    args = parser.parse_args()

    ranks, structures = read_result(args.output)
    result = {
        "ranking": {str(key): score for key, score in ranks.items()},
        "atom_count": {str(key): len(xyz) for key, (_, xyz) in structures.items()},
    }
    if args.baseline:
        result["differences"] = compare(ranks, structures, args.baseline)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
