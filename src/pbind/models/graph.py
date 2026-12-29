"""Relation-aware residue graph models and 18-descriptor edge construction.

Development ablation for metal-ion binding (evaluated on DevSet1010 only; not used by
the locked AdaBind release predictor, which uses the coordination MLP in
``scripts/training_workflow.py``).
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
from scipy.spatial import cKDTree

from ..features.coordination import ATOM_DONOR_ATOMS

EDGE_FEATURE_NAMES = (
    "ca_distance_norm10", "exp_minus_ca_over4", "ca_le6", "ca_le8",
    "seqsep_norm100", "seqsep_eq1", "seqsep_le4", "seqsep_ge12",
    "src_canonical_donor", "dst_canonical_donor", "donor_pair",
    "donor_atom_distance_norm6", "donor_pair_le6", "likely_first_shell_le4p2",
    "donor_polar_second_shell_le4", "acid_acid", "basic_basic", "opposite_charge",
)
EDGE_FEAT_DIM = len(EDGE_FEATURE_NAMES)
assert EDGE_FEAT_DIM == 18

ACID_RESIDUES = frozenset({"ASP", "GLU"})
BASIC_RESIDUES = frozenset({"LYS", "ARG", "HIS"})
POLAR_RESIDUES = frozenset({"SER", "THR", "TYR", "ASN", "GLN", "HIS", "ASP", "GLU", "CYS"})


def _donor_coords(residue) -> list[np.ndarray]:
    resname = str(residue.resname).upper()
    return [np.asarray(residue[name].coord, dtype=np.float32)
            for name in ATOM_DONOR_ATOMS.get(resname, ()) if name in residue]


def _heteroatom_coords(residue) -> list[np.ndarray]:
    coords = []
    for atom in residue:
        elem = (getattr(atom, "element", "") or atom.name[:1]).upper()
        if elem in {"O", "N", "S"}:
            coords.append(np.asarray(atom.coord, dtype=np.float32))
    return coords


def _min_atom_distance(coords_a: list[np.ndarray], coords_b: list[np.ndarray], default: float = 99.0) -> float:
    if not coords_a or not coords_b:
        return default
    arr_a = np.stack(coords_a)
    arr_b = np.stack(coords_b)
    return float(np.linalg.norm(arr_a[:, None, :] - arr_b[None, :, :], axis=2).min())


def _is_second_shell(src_donor, dst_name, dst_hetero, dst_donor, src_name, src_hetero) -> bool:
    return (
        (bool(src_donor) and dst_name in POLAR_RESIDUES and _min_atom_distance(src_donor, dst_hetero) <= 4.0)
        or (bool(dst_donor) and src_name in POLAR_RESIDUES and _min_atom_distance(dst_donor, src_hetero) <= 4.0)
    )


def build_relation_graph(residues) -> dict:
    """Build directed residue relation graph with 18 geometric and coordination edge features."""
    n = len(residues)
    ca = np.stack([np.asarray(r["CA"].coord, dtype=np.float32) for r in residues]) if n else np.empty((0, 3), np.float32)
    donors = [_donor_coords(r) for r in residues]
    heteros = [_heteroatom_coords(r) for r in residues]
    names = [str(r.resname).upper() for r in residues]

    pairs: set[tuple[int, int]] = set()
    if n:
        tree = cKDTree(ca)
        for i, j in tree.query_pairs(10.0):
            pairs.add((i, j))
        for i in range(n):
            for offset in (1, 2):
                j = i + offset
                if j < n:
                    pairs.add((i, j))

    edges: list[tuple[int, int]] = []
    attrs: list[np.ndarray] = []
    for i, j in sorted(pairs):
        dca = float(np.linalg.norm(ca[i] - ca[j]))
        sep = abs(i - j)
        dd = _min_atom_distance(donors[i], donors[j])
        donor_close = bool(donors[i]) and bool(donors[j]) and dd <= 6.0
        second_shell = _is_second_shell(donors[i], names[j], heteros[j], donors[j], names[i], heteros[i])
        if not (dca <= 8.0 or sep <= 2 or donor_close or second_shell):
            continue
        for src, dst in ((i, j), (j, i)):
            ds = _min_atom_distance(donors[src], donors[dst])
            src_d = float(bool(donors[src]))
            dst_d = float(bool(donors[dst]))
            dp = float(src_d and dst_d)
            acid_src, acid_dst = names[src] in ACID_RESIDUES, names[dst] in ACID_RESIDUES
            basic_src, basic_dst = names[src] in BASIC_RESIDUES, names[dst] in BASIC_RESIDUES
            attr = np.asarray([
                min(dca, 10.0) / 10.0, math.exp(-dca / 4.0), dca <= 6.0, dca <= 8.0,
                min(sep, 100) / 100.0, sep == 1, sep <= 4, sep >= 12,
                src_d, dst_d, dp, min(ds, 6.0) / 6.0 if dp else 1.0, dp and ds <= 6.0, dp and ds <= 4.2,
                second_shell, acid_src and acid_dst, basic_src and basic_dst,
                (acid_src and basic_dst) or (basic_src and acid_dst),
            ], dtype=np.float32)
            edges.append((src, dst))
            attrs.append(attr)

    if not edges and n > 1:
        for i in range(n - 1):
            dca = float(np.linalg.norm(ca[i] - ca[i + 1]))
            for src, dst in ((i, i + 1), (i + 1, i)):
                attr = np.zeros(EDGE_FEAT_DIM, dtype=np.float32)
                attr[0] = min(dca, 10.0) / 10.0
                attr[1] = math.exp(-dca / 4.0)
                attr[4] = 0.01
                attr[5] = 1.0
                attr[6] = 1.0
                edges.append((src, dst))
                attrs.append(attr)

    edge_index = np.asarray(edges, dtype=np.int64).T if edges else np.empty((2, 0), dtype=np.int64)
    edge_attr = np.stack(attrs).astype(np.float32) if attrs else np.empty((0, EDGE_FEAT_DIM), dtype=np.float32)
    return {"edge_index": edge_index, "edge_attr": edge_attr, "n": n}


def filter_edges(edge_index: np.ndarray, edge_attr: np.ndarray, mode: str = "rich") -> tuple[np.ndarray, np.ndarray]:
    """Select either all edges ('rich') or donor/coordination-focused edges ('donor')."""
    if mode == "rich":
        return edge_index, edge_attr
    if mode != "donor":
        raise ValueError(f"Unsupported edge mode: {mode!r} (expected 'rich' or 'donor')")
    keep = (
        (edge_attr[:, 2] > 0.5)
        | (edge_attr[:, 5] > 0.5)
        | (edge_attr[:, 12] > 0.5)
        | (edge_attr[:, 13] > 0.5)
        | (edge_attr[:, 14] > 0.5)
    )
    return edge_index[:, keep], edge_attr[keep]


class RelationMessageLayer(nn.Module):
    """Gated edge-conditioned message-passing layer over directed residue graphs."""

    def __init__(self, hidden: int, edge_dim: int = EDGE_FEAT_DIM, edge_hidden: int = 32):
        super().__init__()
        self.edge = nn.Sequential(nn.Linear(edge_dim, edge_hidden), nn.SiLU(), nn.Linear(edge_hidden, edge_hidden))
        self.msg = nn.Sequential(nn.Linear(hidden + edge_hidden, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
        self.gate = nn.Sequential(nn.Linear(hidden + edge_hidden, 1))
        self.update = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
        self.norm = nn.LayerNorm(hidden)

    def forward(self, h: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
        if edge_index.numel() == 0:
            return h
        src, dst = edge_index
        e = self.edge(edge_attr)
        z = torch.cat([h[src], e], dim=1)
        m = self.msg(z)
        g = torch.sigmoid(self.gate(z))
        agg = h.new_zeros(h.shape).index_add(0, dst, m * g)
        den = h.new_zeros((h.shape[0], 1)).index_add(0, dst, g)
        agg = agg / den.clamp_min(1e-6)
        return self.norm(h + self.update(torch.cat([h, agg], dim=1)))


class PureResidueGraph(nn.Module):
    """Message-passing residue graph predicting binding logits from final node states."""

    def __init__(self, in_dim: int, hidden: int = 128, edge_hidden: int = 32, layers: int = 2):
        super().__init__()
        self.input = nn.Sequential(nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.SiLU())
        self.layers = nn.ModuleList([RelationMessageLayer(hidden, EDGE_FEAT_DIM, edge_hidden) for _ in range(layers)])
        self.head = nn.Sequential(nn.Linear(hidden, hidden // 2), nn.SiLU(), nn.Linear(hidden // 2, 1))

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
        h = self.input(x)
        for layer in self.layers:
            h = layer(h, edge_index, edge_attr)
        return self.head(h).squeeze(-1)


class ResidualResidueGraph(nn.Module):
    """Local residue head plus a gated residual correction from relation message passing."""

    def __init__(self, in_dim: int, hidden: int = 128, edge_hidden: int = 32, layers: int = 2,
                 alpha_init_raw: float = -2.2):
        super().__init__()
        self.input = nn.Sequential(nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.SiLU())
        self.layers = nn.ModuleList([RelationMessageLayer(hidden, EDGE_FEAT_DIM, edge_hidden) for _ in range(layers)])
        self.local_head = nn.Sequential(nn.Linear(hidden, hidden // 2), nn.SiLU(), nn.Linear(hidden // 2, 1))
        self.delta_head = nn.Sequential(nn.Linear(hidden, hidden // 2), nn.SiLU(), nn.Linear(hidden // 2, 1))
        self.alpha_raw = nn.Parameter(torch.tensor(float(alpha_init_raw), dtype=torch.float32))

    @property
    def alpha(self) -> float:
        return float(torch.sigmoid(self.alpha_raw.detach()).cpu())

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
        h0 = self.input(x)
        h = h0
        for layer in self.layers:
            h = layer(h, edge_index, edge_attr)
        local = self.local_head(h0).squeeze(-1)
        delta = self.delta_head(h - h0).squeeze(-1)
        return local + torch.sigmoid(self.alpha_raw) * delta
