"""Metal coordination-site neighborhood context descriptors (32-d).

Development ablation for metal-ion binding (evaluated on DevSet1010 only; not used by
the locked AdaBind release predictor, which uses the coordination MLP in
``scripts/training_workflow.py``).
"""
from __future__ import annotations

import numpy as np

from .api import Protein, feature_group
from .coordination import ATOM_DONOR_ATOMS

DONOR_TYPES = ("HIS", "CYS", "ASP", "GLU")
CANONICAL_DONOR_LETTERS = frozenset("HCDE")
METAL_SITE_CTX_DIM = 32
METAL_SITE_CTX_COLUMNS = [
    "donor_count_4A", "donor_count_6A", "donor_count_8A", "donor_count_10A",
    "his_count_6A", "cys_count_6A", "asp_count_6A", "glu_count_6A",
    "his_count_8A", "cys_count_8A", "asp_count_8A", "glu_count_8A",
    "donor_dist8_min", "donor_dist8_mean", "donor_dist8_std", "donor_dist8_max",
    "nearest_donor_1", "nearest_donor_2", "nearest_donor_3", "nearest_donor_4",
    "centroid_dist", "radial_mean", "radial_std", "max_donor_pair_dist",
    "his_frac_8A", "cys_frac_8A", "acidic_frac_8A", "coordination_density_8A",
    "donor_seqsep_min", "donor_seqsep_mean", "donor_seqsep_max",
    "is_canonical_donor",
]
assert len(METAL_SITE_CTX_COLUMNS) == METAL_SITE_CTX_DIM


def donor_atom_centroid(residue) -> np.ndarray | None:
    """Mean coordinate of canonical metal-coordinating donor atoms for HIS/CYS/ASP/GLU."""
    resname = str(residue.resname).strip().upper()
    names = ATOM_DONOR_ATOMS.get(resname)
    if names is None:
        return None
    coords = [np.asarray(residue[name].coord, dtype=np.float32) for name in names if name in residue]
    if not coords:
        return None
    return np.mean(np.stack(coords, axis=0), axis=0)


def _residue_anchor(residue, index: int) -> np.ndarray:
    donor = donor_atom_centroid(residue)
    if donor is not None:
        return donor
    if "CA" in residue:
        return np.asarray(residue["CA"].coord, dtype=np.float32)
    atoms = [np.asarray(atom.coord, dtype=np.float32) for atom in residue]
    if not atoms:
        raise ValueError(f"Residue {index} has no atoms")
    return np.mean(np.stack(atoms, axis=0), axis=0)


def build_metal_site_context(residues, sequence: str) -> np.ndarray:
    """Compute the 32-d label-free coordination-site context matrix for aligned residues."""
    if len(residues) != len(sequence):
        raise ValueError(f"Residue count {len(residues)} != sequence length {len(sequence)}")

    centers = np.empty((len(sequence), 3), dtype=np.float32)
    donor_centers: list[np.ndarray] = []
    donor_types: list[str] = []
    donor_seq_idx: list[int] = []

    for i, res in enumerate(residues):
        centers[i] = _residue_anchor(res, i)
        dcoord = donor_atom_centroid(res)
        if dcoord is not None:
            donor_centers.append(dcoord)
            donor_types.append(str(res.resname).strip().upper())
            donor_seq_idx.append(i)

    donor_arr = np.asarray(donor_centers, dtype=np.float32) if donor_centers else np.zeros((0, 3), dtype=np.float32)
    donor_idx = np.asarray(donor_seq_idx, dtype=np.int64) if donor_seq_idx else np.zeros((0,), dtype=np.int64)
    out = np.zeros((len(sequence), METAL_SITE_CTX_DIM), dtype=np.float32)

    for i, center in enumerate(centers):
        dist = np.linalg.norm(donor_arr - center[None, :], axis=1) if len(donor_arr) else np.zeros((0,), dtype=np.float32)

        for j, radius in enumerate((4.0, 6.0, 8.0, 10.0)):
            out[i, j] = min(float(np.sum(dist <= radius)), 6.0) / 6.0

        col = 4
        for radius in (6.0, 8.0):
            mask = dist <= radius
            for typ in DONOR_TYPES:
                count = sum(1 for keep, t in zip(mask, donor_types) if keep and t == typ)
                out[i, col] = min(float(count), 6.0) / 6.0
                col += 1

        mask8 = dist <= 8.0
        d8 = dist[mask8]
        idx8 = donor_idx[mask8] if len(donor_idx) else np.zeros((0,), dtype=np.int64)
        coords8 = donor_arr[mask8] if len(donor_arr) else np.zeros((0, 3), dtype=np.float32)
        types8 = [t for keep, t in zip(mask8, donor_types) if keep]

        if len(d8):
            out[i, 12:16] = np.clip(np.asarray([np.min(d8), np.mean(d8), np.std(d8), np.max(d8)]) / 10.0, 0.0, 1.0)

        out[i, 16:20] = 1.0
        nearest = np.sort(d8)[:4]
        if len(nearest):
            out[i, 16:16 + len(nearest)] = np.clip(nearest / 10.0, 0.0, 1.0)

        if len(coords8):
            centroid = np.mean(coords8, axis=0)
            to_cent = float(np.linalg.norm(center - centroid))
            radial = np.linalg.norm(coords8 - centroid[None, :], axis=1)
            max_pair = float(np.linalg.norm(coords8[:, None, :] - coords8[None, :, :], axis=-1).max()) if len(coords8) >= 2 else 0.0
            out[i, 20:24] = np.clip(np.asarray([to_cent, np.mean(radial), np.std(radial), max_pair]) / 10.0, 0.0, 1.0)

        denom = max(len(types8), 1)
        out[i, 24] = types8.count("HIS") / denom
        out[i, 25] = types8.count("CYS") / denom
        out[i, 26] = (types8.count("ASP") + types8.count("GLU")) / denom
        out[i, 27] = min(len(types8), 6) / 6.0

        if len(idx8):
            sep = np.abs(idx8 - i)
            out[i, 28:31] = np.clip(np.asarray([np.min(sep), np.mean(sep), np.max(sep)]) / 50.0, 0.0, 1.0)

        out[i, 31] = 1.0 if sequence[i] in CANONICAL_DONOR_LETTERS else 0.0

    return out


@feature_group(
    "METAL_SITE_CTX",
    columns={"METAL_SITE_CTX": METAL_SITE_CTX_COLUMNS},
    needs="structure",
    structure="exact_chain_a",
    legacy_subdir="metal_site_context",
    legacy_cache={"METAL_SITE_CTX": "{split}/{pid}.npy"},
    optional=True,
)
def metal_site_context(p: Protein) -> dict[str, np.ndarray]:
    """32-d canonical donor-site neighborhood probe for metal-ion ablation studies."""
    return {"METAL_SITE_CTX": build_metal_site_context(p.residues, p.sequence)}
