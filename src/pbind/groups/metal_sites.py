"""Label-free candidate metal coordination-site generator (24-d static site features).

Development ablation for metal-ion binding (evaluated on DevSet1010 only; not used by
the locked AdaBind release predictor, which uses the coordination MLP in
``scripts/training_workflow.py``).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..data.structures import _parser, standard_residues
from ..features.metal_sites import DONOR_TYPES, donor_atom_centroid

METAL_SITE_FEAT_DIM = 24
DEFAULT_SITE_RADIUS = 7.5
DEFAULT_MAX_DONORS = 6
CLOSE_PAIR_RADIUS = 5.0


def _site_static_features(
    signature: tuple[int, ...],
    coords: np.ndarray,
    types: list[str],
    max_donors: int,
) -> np.ndarray:
    n = len(signature)
    pair_dist: list[float] = []
    pair_sep: list[int] = []
    for a in range(n):
        for b in range(a + 1, n):
            pair_dist.append(float(np.linalg.norm(coords[a] - coords[b])))
            pair_sep.append(abs(int(signature[a]) - int(signature[b])))

    pair_arr = np.asarray(pair_dist if pair_dist else [0.0], dtype=np.float32)
    sep_arr = np.asarray(pair_sep if pair_sep else [0.0], dtype=np.float32)
    centroid = coords.mean(axis=0)
    radial = np.linalg.norm(coords - centroid[None, :], axis=1)

    if n >= 2:
        centered = coords - centroid[None, :]
        cov = (centered.T @ centered) / max(n - 1, 1)
        eig = np.sort(np.clip(np.linalg.eigvalsh(cov), 0.0, None))[::-1]
    else:
        eig = np.zeros(3, dtype=np.float32)

    counts = np.asarray([types.count(t) for t in DONOR_TYPES], dtype=np.float32)
    acidic = counts[2] + counts[3]

    feat = np.zeros(METAL_SITE_FEAT_DIM, dtype=np.float32)
    feat[0] = min(n, max_donors) / float(max_donors)
    feat[1:5] = np.clip(counts / 6.0, 0.0, 1.0)
    feat[5] = counts[0] / max(n, 1)
    feat[6] = counts[1] / max(n, 1)
    feat[7] = acidic / max(n, 1)
    feat[8:12] = np.clip(np.asarray([pair_arr.min(), pair_arr.mean(), pair_arr.std(), pair_arr.max()]) / 10.0, 0.0, 1.0)
    feat[12:15] = np.clip(np.asarray([radial.mean(), radial.std(), radial.max()]) / 8.0, 0.0, 1.0)
    feat[15:18] = np.clip(np.asarray([sep_arr.min(), sep_arr.mean(), sep_arr.max()]) / 50.0, 0.0, 1.0)
    feat[18:21] = np.clip(eig / 25.0, 0.0, 1.0)
    feat[21] = min(max(signature) - min(signature), 100) / 100.0
    feat[22] = float(len(set(types)) >= 2)
    feat[23] = float(n >= 3)
    return feat


def build_metal_coordination_sites(
    pdb_path: str | Path,
    sequence: str,
    radius: float = DEFAULT_SITE_RADIUS,
    max_donors: int = DEFAULT_MAX_DONORS,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build candidate coordination sites from spatially compatible HIS/CYS/ASP/GLU donors."""
    model = next(_parser().get_structure("metal_site", str(pdb_path)).get_models())
    residues = standard_residues(model["A"])
    if len(residues) != len(sequence):
        raise ValueError(f"{pdb_path}: residue count {len(residues)} != sequence length {len(sequence)}")

    donor_idx: list[int] = []
    donor_type: list[str] = []
    donor_coord: list[np.ndarray] = []

    for i, res in enumerate(residues):
        coord = donor_atom_centroid(res)
        if coord is not None:
            donor_idx.append(i)
            donor_type.append(str(res.resname).strip().upper())
            donor_coord.append(coord)

    if len(donor_idx) < 2:
        return (
            np.zeros((0,), dtype=np.int64),
            np.zeros((0,), dtype=np.int64),
            np.zeros((0, METAL_SITE_FEAT_DIM), dtype=np.float32),
        )

    idx_arr = np.asarray(donor_idx, dtype=np.int64)
    coord_arr = np.asarray(donor_coord, dtype=np.float32)
    dist = np.linalg.norm(coord_arr[:, None, :] - coord_arr[None, :, :], axis=-1)

    signatures: set[tuple[int, ...]] = set()
    for i in range(len(idx_arr)):
        neighbors = np.flatnonzero(dist[i] <= radius)
        neighbors = neighbors[np.argsort(dist[i, neighbors])][:max_donors]
        if len(neighbors) >= 2:
            signatures.add(tuple(sorted(int(r) for r in idx_arr[neighbors])))

    for i in range(len(idx_arr)):
        for j in range(i + 1, len(idx_arr)):
            if dist[i, j] <= CLOSE_PAIR_RADIUS:
                signatures.add((int(idx_arr[i]), int(idx_arr[j])) if idx_arr[i] < idx_arr[j] else (int(idx_arr[j]), int(idx_arr[i])))

    meta_by_res = {int(r): (c, t) for r, c, t in zip(idx_arr, coord_arr, donor_type)}
    edge_res: list[int] = []
    edge_site: list[int] = []
    site_feats: list[np.ndarray] = []

    for sid, sig in enumerate(sorted(signatures)):
        coords = np.stack([meta_by_res[r][0] for r in sig], axis=0)
        types = [meta_by_res[r][1] for r in sig]
        site_feats.append(_site_static_features(sig, coords, types, max_donors))
        for r in sig:
            edge_res.append(r)
            edge_site.append(sid)

    return (
        np.asarray(edge_res, dtype=np.int64),
        np.asarray(edge_site, dtype=np.int64),
        np.asarray(site_feats, dtype=np.float32).reshape(-1, METAL_SITE_FEAT_DIM),
    )
