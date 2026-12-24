"""Compare official AF3 outputs after alpha-carbon rigid alignment."""

import numpy as np

import run_v305_1tce as bench


def audit(first, second):
    """Return per-sample geometry and ranking differences using the existing CIF parser."""
    first_scores, first_geometry = bench.parse_geometry(first)
    second_scores, second_geometry = bench.parse_geometry(second)
    results = []
    for index, ((first_ids, first_xyz), (second_ids, second_xyz)) in enumerate(
        zip(first_geometry, second_geometry, strict=True)
    ):
        if first_ids != second_ids:
            raise ValueError(f"Atom identities changed in sample {index}")
        alpha_carbons = np.asarray(first_ids[2]) == "CA"
        if alpha_carbons.sum() < 3:
            raise ValueError(f"Too few alpha carbons for alignment in sample {index}")
        reference = first_xyz - first_xyz[alpha_carbons].mean(axis=0)
        candidate = second_xyz - second_xyz[alpha_carbons].mean(axis=0)
        u, _, vt = np.linalg.svd(candidate[alpha_carbons].T @ reference[alpha_carbons])
        handedness = np.linalg.det(u @ vt)
        rotation = u @ np.diag([1.0, 1.0, np.sign(handedness)]) @ vt
        distances = np.linalg.norm(reference - candidate @ rotation, axis=1)
        results.append({
            "sample": index,
            "ca_atoms": int(alpha_carbons.sum()),
            "ca_rmsd_a": float(np.sqrt(np.mean(distances[alpha_carbons] ** 2))),
            "all_atom_rmsd_a": float(np.sqrt(np.mean(distances ** 2))),
            "all_atom_p95_a": float(np.percentile(distances, 95)),
            "all_atom_max_a": float(distances.max()),
            "ranking_delta": second_scores[index] - first_scores[index],
        })
    return results
