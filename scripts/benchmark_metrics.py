"""Residue-level and protein-level metrics for the AdaBind benchmark."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import auc, average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

SPLITS = ("DevSet1010", "TestSet300", "TestSetNew46")
TESTS = SPLITS[1:]
METRICS = ("AUPRC", "AUROC", "precision", "recall", "F1", "MCC")


def prep(p):
    order = np.argsort(-p, kind="mergesort")
    return order, np.r_[np.flatnonzero(np.diff(p[order]) != 0), len(p) - 1]


def curve_metrics(y, w, pr) -> tuple[float, float]:
    """Weighted AUPRC and AUROC, equivalent to scikit-learn scoring with sample weights."""
    order, last = pr
    tp = np.cumsum((w * y)[order])[last]
    fp = np.cumsum((w * (1 - y))[order])[last]
    rec = np.r_[0.0, tp / tp[-1]]
    auprc = float(np.sum(np.diff(rec) * tp / np.maximum(tp + fp, 1e-300)))
    fpr = np.r_[0.0, fp / max(fp[-1], 1e-300)]
    return auprc, float(np.sum(np.diff(fpr) * (rec[1:] + rec[:-1]) / 2))


def protein_counts(y, pred, prot, n):
    c = {k: np.bincount(prot, weights=v.astype(float), minlength=n) for k, v in
         {"tp": (y == 1) & pred, "fp": (y == 0) & pred, "fn": (y == 1) & ~pred, "tn": (y == 0) & ~pred}.items()}
    tp, fp, fn, tn = c["tp"], c["fp"], c["fn"], c["tn"]
    with np.errstate(divide="ignore", invalid="ignore"):
        pre = np.where(tp + fp > 0, tp / (tp + fp), 0.0)
        rec = np.where(tp + fn > 0, tp / (tp + fn), 0.0)
        f1 = np.where(pre + rec > 0, 2 * pre * rec / (pre + rec), 0.0)
        den = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
        mcc = np.where(den > 0, (tp * tn - fp * fn) / den, 0.0)
    return {"precision": pre, "recall": rec, "F1": f1, "MCC": mcc, "inc": (tp + fp + fn > 0).astype(float)}


def protein_means(c, cnt) -> dict:
    """Mean over proteins with TP+FP+FN > 0, each protein counted as often as it was resampled."""
    wi = cnt * c["inc"]
    s = wi.sum()
    return {k: float(wi @ c[k] / s) if s else np.nan for k in ("precision", "recall", "F1", "MCC")}


def score(y, prot, models: dict, boot: int, seed: int, paired: list | None = None):
    """Point value, bootstrap SD and percentile 95% interval of the six metrics for every model."""
    n = int(prot.max()) + 1
    y = np.asarray(y, float)
    pre = {m: prep(p) for m, (p, _) in models.items()}
    cnts = {m: protein_counts(y, p >= t, prot, n) for m, (p, t) in models.items()}
    one = np.ones(n)
    point = {m: dict(zip(("AUPRC", "AUROC"), curve_metrics(y, one[prot], pre[m])), **protein_means(cnts[m], one))
             for m in models}
    reps = {m: {k: [] for k in METRICS} for m in models}
    rng = np.random.default_rng(seed)
    for _ in range(boot):
        cnt = np.bincount(rng.integers(0, n, n), minlength=n).astype(float)
        w = cnt[prot]
        if np.sum(w * y) == 0:  # A replicate with no positives has undefined average precision.
            continue
        for m in models:
            a, r = curve_metrics(y, w, pre[m])
            reps[m]["AUPRC"].append(a)
            reps[m]["AUROC"].append(r)
            for k, v in protein_means(cnts[m], cnt).items():
                reps[m][k].append(v)
    rows = []
    for m, (p, t) in models.items():
        for k in METRICS:
            r = np.asarray(reps[m][k], float)
            rows.append({"method": m, "metric": k, "value": point[m][k], "sd": float(np.nanstd(r, ddof=1)),
                         "ci_lo": float(np.nanpercentile(r, 2.5)), "ci_hi": float(np.nanpercentile(r, 97.5)),
                         "n_boot": int(np.isfinite(r).sum()), "threshold": t,
                         "n_protein_included": int(cnts[m]["inc"].sum()) if k not in ("AUPRC", "AUROC") else n})
    if paired is not None:
        for method in sorted(models.keys() - {"AdaBind"}):
            delta = np.asarray(reps["AdaBind"]["AUPRC"]) - reps[method]["AUPRC"]
            lo, hi = np.percentile(delta, [2.5, 97.5])
            paired.append({"comparator": method, "delta": point["AdaBind"]["AUPRC"] - point[method]["AUPRC"],
                           "ci_lo": lo, "ci_hi": hi, "sd": float(np.std(delta, ddof=1)), "n_boot": len(delta)})
    return rows


def thin(x, y, keep=1200):
    """Drop repeated vertices and cap the number of points for plotting (areas are computed before thinning)."""
    pts = pd.DataFrame({"x": np.round(x, 5), "y": np.round(y, 5)}).drop_duplicates().to_numpy()
    if len(pts) > keep:
        pts = pts[np.unique(np.r_[0, np.linspace(0, len(pts) - 1, keep).astype(int), len(pts) - 1])]
    return pts


def curves_and_counts(y, models: dict):
    """ROC and precision-recall curves plus pooled counts at each model's threshold; returns (curve rows, count rows, areas)."""
    cur, cnt, area = [], [], {}
    for m, (p, thr) in models.items():
        fpr, tpr, _ = roc_curve(y, p)
        pre, rec, _ = precision_recall_curve(y, p)
        area[m] = {"AUROC": float(auc(fpr, tpr)), "AUPRC": float(average_precision_score(y, p))}
        for name, (a, b) in {"roc": (fpr, tpr), "pr": (rec, pre)}.items():
            cur += [{"method": m, "curve": name, "x": u, "y": v} for u, v in thin(a, b)]
        pred = p >= thr
        cnt.append({"method": m, "threshold": thr, "n_residue": len(y), "n_positive": int(y.sum()),
                    "n_predicted_positive": int(pred.sum()), "tp": int((pred & (y == 1)).sum()),
                    "fp": int((pred & (y == 0)).sum()), "fn": int((~pred & (y == 1)).sum())})
    return cur, cnt, area


def per_protein(y, prot, p, thr, ids) -> pd.DataFrame:
    rows = []
    for i, pid in enumerate(ids):
        sel = prot == i
        yi, pi = y[sel].astype(bool), p[sel]
        pred = pi >= thr
        tp, fp = int((yi & pred).sum()), int((~yi & pred).sum())
        fn, tn = int((yi & ~pred).sum()), int((~yi & ~pred).sum())
        den = np.sqrt(float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
        rows.append({"prot_id": pid, "n_pos": int(yi.sum()),
                     "auroc": float(roc_auc_score(yi, pi)) if 0 < yi.sum() < len(yi) else np.nan,
                     "mcc": (tp * tn - fp * fn) / den if den > 0 else 0.0,
                     "precision": tp / (tp + fp) if tp + fp else np.nan,
                     "recall": tp / (tp + fn) if tp + fn else np.nan})
    return pd.DataFrame(rows)
