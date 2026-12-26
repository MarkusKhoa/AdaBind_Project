#!/usr/bin/env python
"""Re-score structure-mapped case contacts at the manuscript inspection budgets."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from reproduce_manuscript import load_inputs, load_profile, prediction_models


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True, type=Path)
    parser.add_argument("--contacts", required=True, type=Path, help="curated verified_contacts.csv")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    profile = load_profile()
    benchmark = load_inputs(args.base, profile)["TestSet300"]
    contacts = pd.read_csv(args.contacts)
    args.out.mkdir(parents=True, exist_ok=True)
    results, mapped = [], []
    for (protein, task), case in contacts.groupby(["prot_id", "task"], sort=False):
        config = profile["profiles"][task]
        rows = benchmark.loc[benchmark.prot_id.eq(protein)].reset_index(drop=True)
        y = rows[config["label"]].to_numpy()
        top_n = int(y.sum())
        indices = case.benchmark_resid.to_numpy(dtype=int) - 1
        if np.any(indices < 0) or np.any(indices >= len(rows)) or not np.array_equal(rows.aa.to_numpy()[indices], case.aa):
            raise ValueError(f"{protein}/{task}: contact residue does not match the benchmark")
        models = prediction_models(rows, task, config)
        if task == "metal":
            models.pop("P2Rank")
        for method, (p, threshold) in models.items():
            ranks = np.empty(len(p), dtype=int)
            ranks[np.argsort(-p, kind="stable")] = np.arange(1, len(p) + 1)
            top = ranks[indices] <= top_n
            called = p[indices] >= threshold
            mapped.append(case.assign(method=method, probability=p[indices], rank=ranks[indices],
                                      top_n=top_n, in_top_n=top, threshold=threshold, at_threshold=called))
            results.append({"prot_id": protein, "task": task, "method": method, "AUPRC": average_precision_score(y, p),
                            "n_benchmark_positive": top_n, "top_n_benchmark_tp": y[ranks <= top_n].sum(),
                            "n_structure_contacts": len(indices), "structure_contacts_in_top_n": top.sum(),
                            "threshold": threshold, "structure_contacts_at_threshold": called.sum()})
    metrics = pd.DataFrame(results)
    predictions = pd.concat(mapped, ignore_index=True)
    metrics.to_csv(args.out / "case_metrics.csv", index=False)
    predictions.to_csv(args.out / "contact_predictions.csv", index=False)
    keys = ["prot_id", "task", "benchmark_label", "top_n"]
    ada = predictions.loc[predictions.method.eq("AdaBind"), [*keys, "rank", "in_top_n"]]
    others = predictions.loc[~predictions.method.eq("AdaBind"), [*keys, "method", "rank", "in_top_n"]]
    pairs = others.merge(ada, on=keys, suffixes=("_comparator", "_ada"), validate="many_to_one")
    discordant = pairs.loc[pairs.in_top_n_ada.ne(pairs.in_top_n_comparator)].copy()
    discordant["direction"] = np.where(discordant.in_top_n_ada, "AdaBind_only", "comparator_only")
    discordant = discordant.rename(columns={"benchmark_label": "residue", "method": "comparator",
                                            "rank_ada": "AdaBind_rank", "rank_comparator": "comparator_rank"})
    discordant[["prot_id", "task", "residue", "comparator", "AdaBind_rank",
                "comparator_rank", "top_n", "direction"]].to_csv(args.out / "discordant_contacts.csv", index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
