#!/usr/bin/env python
"""Residue-localisation metrics for every model (response to the pooled-AUPRC concern).

Pooled AUPRC mixes "which proteins bind" with "which residues inside a protein bind". This script adds, with a K that is
fixed in advance (never the unknown number of positives of a new protein):

  * macro per-protein AUPRC (mean over proteins with >= 1 annotated residue),
  * Precision@5 / @10 and Recall@K (K = 5, 10, 15, 20) and hit@K (>= 1 true residue in the top K),
  * false-positive burden on proteins with NO annotated residue: residues returned in the top K (all are false alarms)
    and, at each model's locked threshold, predicted residues per protein, false positives per 100 residues and the
    share of such proteins that receive any prediction.

Models: every p_<task>__<model> column of test_residue_predictions.csv.gz (AdaBind and all reproduced baselines) for
metal / small / dna / rna, plus P2Rank and AF2BIND for small molecules when their outputs are available.
Splits: TestSet300, TestSetNew46 and both. Protein-level bootstrap (B = 10,000, seed 2026, the resampling of
finalize_metrics.py), the same resamples for every model of a split, so AdaBind-minus-model differences are paired.

    python scripts/localisation_metrics.py [--boot 10000] [--out reports/localisation]

Gate: pooled AUPRC recomputed here must equal reports/finalize_results/metrics/table34_mean_sd.csv (1e-6); nothing is
written otherwise. Outputs (reports/ is git-ignored):
  per_protein.csv, summary.csv, fp_burden_negative_proteins.csv, paired_vs_adabind.csv, manifest.json,
  results_tables/<split>__<task>.csv and results_tables/results_tables.md (metrics as mean ± SD)
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

# the library needs only numpy / pandas / sklearn; load it by path so this script does not need torch
_spec = importlib.util.spec_from_file_location("pbind_localisation", ROOT / "src/pbind/evaluation/localisation.py")
L = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = L
_spec.loader.exec_module(L)

SPLITS = ("TestSet300", "TestSetNew46")
# task -> (label column, prediction-column prefixes, optional residue mask column)
TASKS = {"metal": ("y_metal_binding", ("p_metal__",), None),
         "small": ("y_small_binding", ("p_small__",), None),
         "dna": ("y_dna", ("p_dna__", "p_nuclear__"), "na_kind_known"),
         "rna": ("y_rna", ("p_rna__", "p_nuclear__"), "na_kind_known")}
BASELINE_THRESHOLD = 0.5            # fixed threshold of the reproduced baselines (finalize_metrics.py)
EXTRA_SMALL = {"P2Rank": 0.4586, "AF2BIND": 0.4901010101010101}  # thresholds used in af2bind_insight.py
GATE_TOL = 1e-6
TABLE34_NAMES = {"ours": "AdaBind", "ESMBind_7ion_max_TRANSFER": "ESMBind", "MetalBind_13ion_max_TRANSFER": "MetalBind"}


def model_columns(pred: pd.DataFrame, task: str) -> dict[str, str]:
    """{display name: column} for every model found for the task, in a stable order (AdaBind first)."""
    found = {}
    for pre in TASKS[task][1]:
        for c in pred.columns:
            if c.startswith(pre):
                found[c[len(pre):]] = c
    return dict(sorted(found.items(), key=lambda kv: (kv[0] != "AdaBind", kv[0])))


def add_small_extras(pred: pd.DataFrame, skipped: dict) -> dict[str, str]:
    """P2Rank and AF2BIND scores aligned to the prediction rows; skipped (and recorded) if unavailable."""
    cols = {}
    try:
        from af2bind_compare import P2_TEST, af2bind_column
        from p2rank_baseline import load_p2rank
        pred["p_AF2BIND"] = af2bind_column(pred)
        pred["p_P2Rank"] = load_p2rank(P2_TEST, pred)
        cols = {"AF2BIND": "p_AF2BIND", "P2Rank": "p_P2Rank"}
    except Exception as e:  # expected on machines without the external P2Rank / AF2BIND outputs
        skipped["small_extras"] = f"{type(e).__name__}: {e}"
        print(f"warning: P2Rank / AF2BIND not added ({skipped['small_extras']})", file=sys.stderr)
    return cols


def export_mean_sd(summary: pd.DataFrame, out: Path, decimals: int = 3) -> None:
    """Results tables as 'mean ± SD' (SD of the protein-bootstrap replicates): one CSV per split and task
    (rows = models, columns = metrics) plus one Markdown file with all of them.
    neg_FP@K is left out: on proteins without annotation it equals K by construction."""
    s = summary[~summary.metric.str.startswith("neg_FP@")]
    tdir = out / "results_tables"
    tdir.mkdir(parents=True, exist_ok=True)
    md = ["# Localisation metrics, mean ± SD (SD of 10,000 protein-bootstrap replicates)\n"]
    for split in ("TestSet300", "TestSetNew46", "both"):
        for task in TASKS:
            d = s[(s.split == split) & (s.task == task)]
            if d.empty:
                continue
            d = d.assign(cell=d.value.map(lambda v: f"{v:.{decimals}f}") + " ± " + d.sd.map(lambda v: f"{v:.{decimals}f}"))
            metrics = list(dict.fromkeys(d.metric))
            methods = sorted(d.method.unique(), key=lambda m: (m != "AdaBind", m))
            wide = d.pivot(index="method", columns="metric", values="cell").loc[methods, metrics]
            wide.index.name = "model"
            wide.to_csv(tdir / f"{split}__{task}.csv", encoding="utf-8-sig")
            npos = int(d[d.metric == "macro_AUPRC"].n_protein.iloc[0])
            nneg = int(d[d.metric == "neg_share_with_any_pred_at_thr"].n_protein.iloc[0])
            md += [f"\n## {split} / {task} ({npos} proteins with positives, {nneg} without)\n",
                   "| model | " + " | ".join(metrics) + " |", "|---|" + "---|" * len(metrics)]
            md += [f"| {m} | " + " | ".join(wide.loc[m]) + " |" for m in methods]
    (tdir / "results_tables.md").write_text("\n".join(md) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pred", default=str(ROOT / "reports/finalize_results/predictions/test_residue_predictions.csv.gz"))
    ap.add_argument("--finalize", default=str(ROOT / "reports/finalize_results"),
                    help="folder written by finalize_metrics.py (manifest.json thresholds, table34 for the gate)")
    ap.add_argument("--out", default=str(ROOT / "reports/localisation"))
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--ks", type=int, nargs="+", default=list(L.DEFAULT_KS))
    ap.add_argument("--no-extras", action="store_true", help="skip P2Rank / AF2BIND")
    args = ap.parse_args()
    out, fin = Path(args.out), Path(args.finalize)

    pred = pd.read_csv(args.pred)
    pred["prot_id"] = pred.prot_id.astype(str)
    mf = fin / "manifest.json"
    thr_ours = json.loads(mf.read_text())["thresholds"] if mf.exists() else {}
    if not thr_ours:
        print("warning: manifest.json not found; AdaBind threshold-based burden skipped", file=sys.stderr)
    skipped: dict = {}
    extras = {} if args.no_extras else add_small_extras(pred, skipped)

    per_protein, summaries, paired, models_found, pooled = [], [], [], {}, {}
    for task, (ycol, _, mask_col) in TASKS.items():
        cols = model_columns(pred, task)
        thr = {m: (thr_ours.get(task) if m == "AdaBind" else BASELINE_THRESHOLD) for m in cols}
        if task == "small":
            cols = {**cols, **extras}
            thr.update({m: EXTRA_SMALL[m] for m in extras})
        if not cols:
            print(f"warning: no model columns for {task}", file=sys.stderr)
            continue
        models_found[task] = list(cols)
        print(f"{task}: models = {', '.join(cols)}", flush=True)
        d = pred[pred[mask_col].astype(bool)] if mask_col else pred
        by_split = {s: d[d.split == s] for s in SPLITS}
        tables = {(s, m): L.protein_localisation_table(ds[ycol].to_numpy(), ds[c].to_numpy(), ds.prot_id.to_numpy(),
                                                       ks=args.ks, threshold=thr[m])
                  for s, ds in by_split.items() for m, c in cols.items()}
        for s, ds in {**by_split, "both": d}.items():
            for m, c in cols.items():
                pooled[(task, s, m)] = float(average_precision_score(ds[ycol], ds[c]))
        for split in (*SPLITS, "both"):
            if split == "both":  # proteins of the two test sets are disjoint; keep the split in the id anyway
                tab = {m: pd.concat([tables[(s, m)].assign(prot_id=s + "|" + tables[(s, m)].prot_id) for s in SPLITS],
                                    ignore_index=True) for m in cols}
            else:
                tab = {m: tables[(split, m)] for m in cols}
            n = len(next(iter(tab.values())))
            counts = L.protein_resamples(n, args.boot, args.seed)  # shared by every model of this split -> paired
            for m, t in tab.items():
                meta = {"task": task, "split": split, "method": m, "threshold": thr[m]}
                per_protein.append(t.assign(**meta))
                summaries.append(L.localisation_summary(t, counts).assign(**meta))
                if m != "AdaBind" and "AdaBind" in tab:
                    paired.append(L.paired_difference(tab["AdaBind"], t, counts).assign(
                        task=task, split=split, comparison=f"AdaBind minus {m}"))
            print(f"  {task:5s} {split:12s} {n} proteins", flush=True)

    # gate: pooled AUPRC equals the manuscript table
    gate_max, gate_n = 0.0, 0
    t34 = fin / "metrics" / "table34_mean_sd.csv"
    if t34.exists():
        ref = pd.read_csv(t34)
        for r in ref[ref.metric == "AUPRC"].itertuples():
            key = (r.task, r.split, TABLE34_NAMES.get(r.method, r.method))
            if key in pooled:
                gate_max = max(gate_max, abs(pooled[key] - r.value))
                gate_n += 1
        print(f"gate (pooled AUPRC vs table34): {gate_n} values compared, max |difference| = {gate_max:.2e}")
        if gate_n == 0 or gate_max > GATE_TOL:
            print("GATE FAILED: nothing written", file=sys.stderr)
            return 1
    else:
        print("warning: table34_mean_sd.csv not found; consistency gate skipped", file=sys.stderr)

    summary = pd.concat(summaries, ignore_index=True)
    out.mkdir(parents=True, exist_ok=True)
    pd.concat(per_protein, ignore_index=True).to_csv(out / "per_protein.csv", index=False)
    summary.to_csv(out / "summary.csv", index=False)
    summary[summary.group == "neg"].to_csv(out / "fp_burden_negative_proteins.csv", index=False)
    export_mean_sd(summary, out)
    pd.concat(paired, ignore_index=True).to_csv(out / "paired_vs_adabind.csv", index=False)
    (out / "manifest.json").write_text(json.dumps({
        "script": "scripts/localisation_metrics.py", "bootstrap_B": args.boot, "seed": args.seed, "ks": args.ks,
        "models": models_found, "skipped": skipped,
        "thresholds": {"AdaBind": thr_ours, "baselines": BASELINE_THRESHOLD, **EXTRA_SMALL},
        "gate_pooled_auprc_max_abs_diff": gate_max if gate_n else None, "gate_n_compared": gate_n,
        "definitions": {
            "macro": "mean over proteins with >=1 annotated residue; negative proteins excluded",
            "P@K": "true positives in the K top-ranked residues / min(K, L)", "R@K": "true positives in top K / n_pos",
            "hit@K": "share of proteins with >=1 true residue in the top K",
            "neg_*": "proteins with no annotated residue; FP@K = residues in top K (all false alarms); *_at_thr use the "
                     "locked threshold of each model",
            "ties": "stable order by residue index", "uncertainty": "SD and percentile 95% CI of protein bootstrap"}},
        indent=1))
    print("wrote", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
