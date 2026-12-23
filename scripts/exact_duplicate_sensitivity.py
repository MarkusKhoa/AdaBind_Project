#!/usr/bin/env python
"""Re-score frozen predictions after removing exact-sequence duplicate proteins."""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, default=Path("data/zenodo_adabind_data_v1/labels"))
    parser.add_argument("--predictions", type=Path, default=Path("reports/finalize_results/predictions/test_residue_predictions.csv.gz"))
    parser.add_argument("--out", type=Path, default=Path("reports/exact_duplicate_sensitivity.csv"))
    args = parser.parse_args()

    frames = []
    for split, name in (("TestSet300", "testset300_binding_sites.csv"), ("TestSetNew46", "testsetnew46_binding_sites.csv")):
        frame = pd.read_csv(args.labels / name)[["prot_id", "sequence"]].assign(split=split)
        frames.append(frame)
    labels = pd.concat(frames, ignore_index=True)
    labels["sequence"] = labels["sequence"].astype(str)
    groups = labels.groupby("sequence", sort=False)[["split", "prot_id"]].agg(list)
    duplicate_groups = groups[groups.prot_id.map(len) > 1]
    duplicate_ids = [pid for row in duplicate_groups.itertuples() for pid in row.prot_id[1:]]
    pred = pd.read_csv(args.predictions)
    pred.prot_id = pred.prot_id.astype(str)
    external = pred[pred.split.isin(["TestSet300", "TestSetNew46"])].copy()
    columns = {"metal": ("y_metal_binding", "p_metal__AdaBind"), "small": ("y_small_binding", "p_small__AdaBind"),
               "nuclear": ("y_nuclear_binding", "p_nuclear__AdaBind"), "DNA": ("y_dna", "p_dna__AdaBind"),
               "RNA": ("y_rna", "p_rna__AdaBind")}
    rows = []
    for label, subset in (("all", external), ("deduplicated", external[~external.prot_id.isin(duplicate_ids)])):
        for task, (y_col, p_col) in columns.items():
            if p_col not in subset or subset[y_col].sum() == 0:
                continue
            y, p = subset[y_col].to_numpy(), subset[p_col].to_numpy()
            rows.append({"evaluation": label, "task": task, "n_proteins": subset.prot_id.nunique(),
                         "n_residues": len(subset), "n_positive": int(y.sum()),
                         "AUPRC": average_precision_score(y, p), "AUROC": roc_auc_score(y, p)})
    report = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    report.to_csv(args.out, index=False)
    print("Exact duplicate groups:")
    for row in duplicate_groups.itertuples():
        print(f"  {row.prot_id}")
    print(report.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
