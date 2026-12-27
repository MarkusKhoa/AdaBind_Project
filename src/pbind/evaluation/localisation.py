"""Residue-localisation metrics: how well are the right residues ranked *inside* each protein?

Pooled AUPRC mixes two abilities: telling which proteins bind and localising the binding residues within a protein.
The metrics here isolate the second one and use a K that is fixed in advance (never the true number of positives,
which is unknown for a new protein):

* macro per-protein AUPRC, Precision@K, Recall@K, hit@K over proteins with at least one annotated residue;
* false-positive burden on proteins with *no* annotated residue (every residue returned there is a false alarm).

Everything is a per-protein number first, so protein-level bootstrap and paired differences are plain weighted means
(same resampling rule as ``scripts/benchmark_metrics.py``: ``np.bincount(rng.integers(0, n, n), minlength=n)``).
Only numpy, pandas and scikit-learn are needed.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

DEFAULT_KS = (5, 10, 15, 20)


def protein_localisation_table(y, p, prot, ks=DEFAULT_KS, threshold: float | None = None) -> pd.DataFrame:
    """One row per protein (in order of first appearance in ``prot``).

    Columns: ``prot_id, L, n_pos, AUPRC`` (NaN without positives); per K: ``P@K, R@K, hit@K, FP@K``
    (K_eff = min(K, L); P@K = TP/K_eff; R@K and hit@K are NaN without positives; FP@K = K_eff - TP);
    with ``threshold``: ``n_pred_pos, fp_at_thr, fp_per_100, any_pred``.
    Ties in the score are broken by residue order (stable sort), so results are deterministic.
    """
    y = np.asarray(y).astype(np.int8)
    p = np.asarray(p, dtype=np.float64)
    prot = np.asarray(prot)
    if not (len(y) == len(p) == len(prot)):
        raise ValueError("y, p and prot must have the same length")
    codes, uniques = pd.factorize(prot)
    order = np.argsort(codes, kind="stable")
    bounds = np.r_[0, np.cumsum(np.bincount(codes, minlength=len(uniques)))]
    rows = []
    for i in range(len(uniques)):
        sel = order[bounds[i]:bounds[i + 1]]
        yi, pi = y[sel], p[sel]
        L, n = len(yi), int(yi.sum())
        r = {"prot_id": uniques[i], "L": L, "n_pos": n,
             "AUPRC": float(average_precision_score(yi, pi)) if n > 0 else np.nan}
        top = np.argsort(-pi, kind="mergesort")
        for k in ks:
            ke = min(int(k), L)
            tp = int(yi[top[:ke]].sum())
            r[f"P@{k}"] = tp / ke if ke else np.nan
            r[f"R@{k}"] = tp / n if n else np.nan
            r[f"hit@{k}"] = float(tp > 0) if n else np.nan
            r[f"FP@{k}"] = float(ke - tp)
        if threshold is not None:
            pred = pi >= float(threshold)
            r["n_pred_pos"] = float(pred.sum())
            r["fp_at_thr"] = float((pred & (yi == 0)).sum())
            r["fp_per_100"] = 100.0 * r["fp_at_thr"] / L if L else np.nan
            r["any_pred"] = float(pred.any())
        rows.append(r)
    return pd.DataFrame(rows)


def metric_specs(table: pd.DataFrame) -> list[tuple[str, str, str]]:
    """(report name, table column, eligible group) for every aggregate.

    Group ``pos``: proteins with >=1 annotated residue (macro localisation metrics).
    Group ``neg``: proteins with no annotated residue (false-positive burden).
    """
    cols = list(table.columns)
    specs = [("macro_AUPRC", "AUPRC", "pos")]
    for pre in ("P", "R", "hit"):
        specs += [(f"macro_{c}", c, "pos") for c in cols if c.startswith(f"{pre}@")]
    specs += [(f"neg_{c}", c, "neg") for c in cols if c.startswith("FP@")]
    if "n_pred_pos" in cols:
        specs += [("neg_n_pred_pos_at_thr", "n_pred_pos", "neg"), ("neg_FP_per_100_residues_at_thr", "fp_per_100", "neg"),
                  ("neg_share_with_any_pred_at_thr", "any_pred", "neg")]
    return specs


def _group_mask(table: pd.DataFrame, group: str) -> np.ndarray:
    return (table.n_pos.to_numpy() > 0) if group == "pos" else (table.n_pos.to_numpy() == 0)


def protein_resamples(n: int, boot: int, seed: int) -> np.ndarray:
    """B x n matrix: how often each protein enters each bootstrap replicate."""
    rng = np.random.default_rng(seed)
    return np.stack([np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(boot)]).astype(float)


def _weighted_mean(counts: np.ndarray, v: np.ndarray, elig: np.ndarray):
    """Mean of v over eligible proteins: original sample and every replicate (NaN where nothing is eligible)."""
    e = elig.astype(float)
    v0 = np.where(elig, v, 0.0)
    den = counts @ e
    with np.errstate(divide="ignore", invalid="ignore"):
        reps = np.where(den > 0, (counts @ v0) / den, np.nan)
    return (float(v0.sum() / e.sum()) if e.sum() else np.nan), reps


def _interval(point: float, reps: np.ndarray) -> dict:
    r = reps[np.isfinite(reps)]
    if len(r) < 2:
        return {"value": point, "sd": np.nan, "ci_lo": np.nan, "ci_hi": np.nan, "n_boot": int(len(r))}
    return {"value": point, "sd": float(np.std(r, ddof=1)), "ci_lo": float(np.percentile(r, 2.5)),
            "ci_hi": float(np.percentile(r, 97.5)), "n_boot": int(len(r))}


def localisation_summary(table: pd.DataFrame, counts: np.ndarray | None = None, boot: int = 10000,
                         seed: int = 2026) -> pd.DataFrame:
    """Macro localisation metrics and FP burden with protein-bootstrap SD and percentile 95% CI.

    Pass the same ``counts`` (``protein_resamples``) for every model of a split to get paired resamples.
    """
    if counts is None:
        counts = protein_resamples(len(table), boot, seed)
    rows = []
    for name, col, grp in metric_specs(table):
        v = table[col].to_numpy(float)
        elig = _group_mask(table, grp) & np.isfinite(v)
        point, reps = _weighted_mean(counts, v, elig)
        rows.append({"metric": name, "group": grp, "n_protein": int(elig.sum()), **_interval(point, reps)})
    return pd.DataFrame(rows)


def paired_difference(table_a: pd.DataFrame, table_b: pd.DataFrame, counts: np.ndarray) -> pd.DataFrame:
    """Metric(a) - metric(b) on identical proteins and identical resamples; tables must list the same proteins."""
    if not table_a.prot_id.equals(table_b.prot_id):
        raise ValueError("tables must contain the same proteins in the same order")
    rows = []
    for name, col, grp in metric_specs(table_a):
        if col not in table_b.columns:
            continue
        va, vb = table_a[col].to_numpy(float), table_b[col].to_numpy(float)
        elig = _group_mask(table_a, grp) & np.isfinite(va) & np.isfinite(vb)
        pa, ra = _weighted_mean(counts, va, elig)
        pb, rb = _weighted_mean(counts, vb, elig)
        r = (ra - rb)[np.isfinite(ra - rb)]
        p = 2 * min(np.mean(r <= 0), np.mean(r >= 0)) if len(r) else np.nan
        rows.append({"metric": name, "group": grp, "n_protein": int(elig.sum()), **_interval(pa - pb, ra - rb),
                     "p_boot": float(min(1.0, max(p, 1.0 / len(r)))) if len(r) else np.nan})
    return pd.DataFrame(rows)
