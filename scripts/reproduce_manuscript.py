#!/usr/bin/env python
"""Score the frozen AdaBind manuscript predictions against the benchmark labels."""
from __future__ import annotations

import argparse
import ast
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from pbind.evaluation.localisation import protein_resamples
from pbind.evaluation.thresholds import optimize_thresholds_exact

from audit_dataset_integrity import load_tables
from finalize_metrics import SPLITS, TESTS, curves_and_counts, per_protein, protein_counts, protein_means, score
from prepare_release import ROOT, sha256

PROFILE = ROOT / "manuscript_profile.json"
LABELS = ("metal_binding", "small_binding", "nuclear_binding")
PHOTOSYSTEM = {"Q32904", "E1C9L3", "P17227"}
TEST_SEQUENCE_DUPLICATES = {"P62801", "P62805", "P84233"}
MCC_THRESHOLD_GRID = np.linspace(0.1, 0.99, 100)


def load_profile() -> dict:
    profile = json.loads(PROFILE.read_text(encoding="utf-8"))
    if profile.get("version") != 1:
        raise ValueError("Unsupported manuscript profile version")
    return profile


def validate_split(frame: pd.DataFrame, official: pd.DataFrame, kinds: pd.Series, split: str) -> None:
    if not official.prot_id.is_unique or official.sequence.isna().any():
        raise ValueError(f"{split}: invalid official protein table")
    order = frame.prot_id.drop_duplicates().tolist()
    if set(order) != set(official.prot_id):
        raise ValueError(f"{split}: prediction and label protein sets differ")
    official = official.set_index("prot_id").loc[order]
    lengths = official.sequence.str.len()
    if not np.array_equal(frame.prot_id, np.repeat(official.index.to_numpy(), lengths.to_numpy())):
        raise ValueError(f"{split}: protein rows are missing or out of order")
    if not np.array_equal(frame.resid, np.concatenate([np.arange(1, n + 1) for n in lengths])):
        raise ValueError(f"{split}: residue indices are missing or out of order")
    if not np.array_equal(frame.aa, list("".join(official.sequence))):
        raise ValueError(f"{split}: amino acids disagree with the official sequence")
    for label in LABELS:
        if "y_" + label not in frame and split == "DevSet1010" and label == "metal_binding":
            continue
        chunks = official[label].map(ast.literal_eval)
        if not np.array_equal(chunks.str.len(), lengths) or not np.array_equal(
            frame["y_" + label], np.concatenate(chunks.tolist())
        ):
            raise ValueError(f"{split}: {label} labels disagree with the official benchmark")
    nuclear = frame.y_nuclear_binding.to_numpy()
    kind = frame.prot_id.map(kinds).fillna("U")
    carries_nuclear = frame.groupby("prot_id", sort=False).y_nuclear_binding.transform("max").astype(bool)
    if not np.array_equal(frame.na_kind_known, ~carries_nuclear | kind.isin(("D", "R", "B"))):
        raise ValueError(f"{split}: DNA/RNA mask disagrees with the official benchmark")
    for task, code in (("dna", "D"), ("rna", "R")):
        if not np.array_equal(frame[f"y_{task}"], nuclear * kind.isin((code, "B"))):
            raise ValueError(f"{split}: {task} labels disagree with the official benchmark")


def pooled_development_mcc_threshold(labels, probabilities) -> float:
    """Maximize pooled residue-level MCC on the manuscript grid."""
    order = np.argsort(probabilities, kind="stable")
    sorted_p = np.asarray(probabilities)[order]
    positives = np.r_[0, np.cumsum(np.asarray(labels)[order])]
    offsets = np.searchsorted(sorted_p, MCC_THRESHOLD_GRID, side="left")
    tp = positives[-1] - positives[offsets]
    fn = positives[offsets]
    fp = len(labels) - offsets - tp
    tn = offsets - fn
    denominator = np.sqrt((tp + fp).astype(float) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = np.divide(tp * tn - fp * fn, denominator, out=np.zeros_like(denominator), where=denominator > 0)
    return float(MCC_THRESHOLD_GRID[mcc.argmax()])


def validate_development_thresholds(frame: pd.DataFrame, profile: dict) -> None:
    for task, config in profile["profiles"].items():
        if task == "metal" and config.get("threshold_selection") is None:
            continue  # The earlier release archives the metal F1 operating point without OOF scores.
        subset = frame[frame.na_kind_known] if task in ("dna", "rna") else frame
        labels = subset[config["label"]].to_numpy()
        methods = ("AdaBind", *config.get("comparator_threshold_selection", ()))
        for method in methods:
            probabilities = subset[probability_column(task, method)].to_numpy()
            expected = pooled_development_mcc_threshold(labels, probabilities)
            if expected != config["methods"][method]:
                raise ValueError(f"{task}/{method}: frozen threshold disagrees with development predictions")
        if config["threshold"] != config["methods"]["AdaBind"]:
            raise ValueError(f"{task}: predictor and evaluation thresholds differ")


def load_inputs(root: Path, profile: dict) -> dict[str, pd.DataFrame]:
    for file, checksum in profile["inputs"].items():
        if sha256(root / file) != checksum:
            raise ValueError(f"{root / file}: SHA-256 differs from the manuscript manifest")
    official = load_tables(root)
    kinds = pd.read_csv(root / "labels/dna_rna_kinds.csv", dtype=str).set_index("prot_id").kind
    folds = pd.read_csv(root / "folds/dev_folds.csv", dtype={"prot_id": str}).set_index("prot_id").fold
    if kinds.index.has_duplicates or folds.index.has_duplicates or set(folds) != {1, 2, 3, 4, 5}:
        raise ValueError("Invalid DNA/RNA kinds or development folds")
    official["DevSet1010"] = official["DevSet1010"][
        ~official["DevSet1010"].prot_id.isin(profile["development_exclusions"])
    ]
    inputs = {}
    for split in SPLITS:
        frame = pd.read_csv(root / f"{split}.csv.gz", dtype={"prot_id": str}, float_precision="round_trip")
        if not frame.split.eq(split).all():
            raise ValueError(f"{split}: unexpected split label")
        validate_split(frame, official[split], kinds, split)
        values = frame.filter(regex=r"^p_").to_numpy(dtype=float)
        if not np.isfinite(values).all() or not ((values >= 0) & (values <= 1)).all():
            raise ValueError(f"{split}: invalid probability")
        if split == "DevSet1010":
            if not np.array_equal(frame.fold, frame.prot_id.map(folds)):
                raise ValueError(f"{split}: prediction folds disagree with the official folds")
            validate_development_thresholds(frame, profile)
        else:
            for task, config in profile["profiles"].items():
                prediction_models(frame, task, config)
        inputs[split] = frame
    return inputs


def probability_column(task, method):
    if method == "P2Rank":
        return "p_pocket__P2Rank"
    if task in ("dna", "rna") and method != "AdaBind":
        task = "nuclear"
    return f"p_{task}__{method}"


def prediction_models(frame, task, config):
    return {method: (frame[probability_column(task, method)].to_numpy(), threshold)
            for method, threshold in config["methods"].items()}


def development_comparison(frame: pd.DataFrame) -> pd.DataFrame:
    known = frame[frame.na_kind_known]
    rows = []
    for task in ("dna", "rna"):
        for model in ("nuclear", task):
            for fold, residues in known.groupby("fold"):
                value = average_precision_score(residues[f"y_{task}"], residues[f"p_{model}__AdaBind"])
                rows.append({"task": task, "model": model, "fold": fold, "AUPRC": value})
    return pd.DataFrame(rows)


def duplicate_sensitivity(inputs: dict, profile: dict) -> pd.DataFrame:
    pooled = pd.concat([inputs[split] for split in TESTS], ignore_index=True)
    rows = []
    for task, cfg in profile["profiles"].items():
        frame = pooled[pooled.na_kind_known] if task in ("dna", "rna") else pooled
        for scope, group in (("pooled", frame), ("one per exact sequence",
                                                frame[~frame.prot_id.isin(TEST_SEQUENCE_DUPLICATES)])):
            p = group[probability_column(task, "AdaBind")]
            rows.append({"task": task, "scope": scope, "AUPRC": average_precision_score(group[cfg["label"]], p)})
    return pd.DataFrame(rows)


def metal_threshold_sensitivity(inputs: dict, threshold: float, bootstrap: int, seed: int) -> pd.DataFrame:
    """Use the same test scores and paired protein draws for both DevSet-selected cutoffs."""
    dev = inputs["DevSet1010"]
    f1_threshold = optimize_thresholds_exact(dev.y_metal_binding, dev.p_metal__AdaBind)["dev_oof_positive_f1_opt"]
    rows = []
    for split in TESTS:
        frame = inputs[split]
        groups, proteins = pd.factorize(frame.prot_id)
        n = len(proteins)
        y = frame.y_metal_binding.to_numpy()
        draws = protein_resamples(n, bootstrap, seed)
        draws = draws[draws @ np.bincount(groups, weights=y, minlength=n) > 0]
        row = {"scope": split}
        samples = {}
        for rule, cutoff in (("f1", f1_threshold), ("mcc", threshold)):
            calls = frame.p_metal__AdaBind.to_numpy() >= cutoff
            counts = protein_counts(y, calls, groups, n)
            means = protein_means(counts, np.ones(n))
            row.update({f"{rule}_threshold": cutoff, f"{rule}_tp": np.count_nonzero(calls & (y == 1)),
                        f"{rule}_fp": np.count_nonzero(calls & (y == 0))})
            eligible = counts["inc"]
            samples[rule] = {}
            for metric in ("F1", "MCC"):
                row[f"{rule}_{metric}"] = means[metric]
                samples[rule][metric] = (draws @ (eligible * counts[metric])) / (draws @ eligible)
        for metric in ("F1", "MCC"):
            delta = samples["mcc"][metric] - samples["f1"][metric]
            lo, hi = np.percentile(delta, [2.5, 97.5])
            row.update({f"delta_{metric}": row[f"mcc_{metric}"] - row[f"f1_{metric}"],
                        f"delta_{metric}_ci_lo": lo, f"delta_{metric}_ci_hi": hi})
        rows.append(row)
    return pd.DataFrame(rows)


def matched_budget_recovery(inputs: dict) -> pd.DataFrame:
    rows = []
    for split in TESTS:
        for protein, residues in inputs[split].groupby("prot_id", sort=False):
            label = residues.y_small_binding.to_numpy()
            quota = int(label.sum())
            if quota == 0:
                continue
            row = {"split": split, "prot_id": protein, "quota": quota}
            for method in ("AdaBind", "AF2BIND"):
                p = residues[probability_column("small", method)].to_numpy()
                row[method] = int(label[np.argsort(-p, kind="stable")[:quota]].sum())
            rows.append(row)
    return pd.DataFrame(rows)


def evaluate_task(task: str, config: dict, inputs: dict, bootstrap: int, seed: int):
    all_metrics, all_deltas, all_curves, all_proteins, all_sensitivity = [], [], [], [], []
    subsets = {}
    for split in TESTS:
        frame = inputs[split]
        subsets[split] = frame[frame.na_kind_known] if task in ("dna", "rna") else frame
    pooled = pd.concat(subsets.values(), ignore_index=True)
    scopes = {**subsets, "pooled": pooled}
    if task == "small":
        scopes["TestSetNew46 without PSI-LHCI"] = subsets["TestSetNew46"][
            ~subsets["TestSetNew46"].prot_id.isin(PHOTOSYSTEM)
        ]
        scopes["TestSet300 dual annotation"] = subsets["TestSet300"].loc[
            lambda d: d.groupby("prot_id").y_metal_binding.transform("max").eq(1)
            & d.groupby("prot_id").y_small_binding.transform("max").eq(1)
        ]
    if task == "metal":
        scopes["TestSet300 dual annotation"] = subsets["TestSet300"].loc[
            lambda d: d.groupby("prot_id").y_metal_binding.transform("max").eq(1)
            & d.groupby("prot_id").y_small_binding.transform("max").eq(1)
        ]
    for scope, frame in scopes.items():
        groups, ids = pd.factorize(pd.MultiIndex.from_frame(frame[["split", "prot_id"]]))
        y = frame[config["label"]].to_numpy()
        models = prediction_models(frame, task, config)
        deltas = []
        draws = 2_000 if scope == "TestSet300 dual annotation" and bootstrap >= 2_000 else bootstrap
        metrics = score(y, groups, models, draws, seed, paired=deltas)
        all_deltas.extend({"task": task, "scope": scope, **r} for r in deltas)
        target = all_metrics if scope in TESTS else all_sensitivity
        target.extend({"task": task, "scope": scope, **r} for r in metrics)
        if scope in TESTS:
            curves, _, _ = curves_and_counts(y, models)
            all_curves.extend({"task": task, "scope": scope, **r} for r in curves)
            for method, (p, threshold) in models.items():
                by_protein = per_protein(y, groups, p, threshold, [pid for _, pid in ids])
                all_proteins.append(by_protein.assign(task=task, scope=scope, method=method))
        if task == "small" and scope in (*TESTS, "pooled"):
            for field in ("ligand_size_matched", "af2bind_training_dissimilar"):
                include = frame[field].to_numpy(dtype=bool)
                restriction = {}
                for method in ("AdaBind", "AF2BIND"):
                    scores, threshold = models[method]
                    restriction[method] = scores[include], threshold
                deltas = []
                score(y[include], pd.factorize(groups[include])[0], restriction, bootstrap, seed, paired=deltas)
                all_deltas.extend({"task": task, "scope": scope, **r, "comparator": f"AF2BIND ({field})"}
                                  for r in deltas)
        print(f"{task}: {scope} scored", flush=True)
    return all_metrics, all_deltas, all_curves, all_proteins, all_sensitivity


def evaluate(inputs: dict, profile: dict, out: Path, bootstrap: int, *, figures=True, jobs=1) -> None:
    tasks = [(task, config, inputs, bootstrap, profile["bootstrap"]["seed"])
             for task, config in profile["profiles"].items()]
    if jobs == 1:
        results = [evaluate_task(*args) for args in tasks]
    else:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            futures = [pool.submit(evaluate_task, *args) for args in tasks]
            results = [future.result() for future in futures]
    all_metrics, all_deltas, all_curves, all_proteins, all_sensitivity = (
        [row for rows in outputs for row in rows] for outputs in zip(*results)
    )

    metrics = pd.DataFrame(all_metrics)
    mismatches = []
    for row in metrics.itertuples():
        if row.task == "nuclear":
            continue
        expected, sd = profile["expected_tables"][row.scope][row.task][row.method][row.metric]
        if abs(row.value - expected) > 0.00050001 or (
            bootstrap == profile["bootstrap"]["replicates"] and abs(row.sd - sd) > 0.00050001
        ):
            mismatches.append(f"{row.scope}/{row.task}/{row.method}/{row.metric}: "
                              f"{row.value:.3f} ± {row.sd:.3f}, manuscript {expected:.3f} ± {sd:.3f}")
    out.mkdir(parents=True, exist_ok=True)
    files = {"benchmark_metrics": metrics, "paired_auprc": pd.DataFrame(all_deltas),
             "curves": pd.DataFrame(all_curves), "per_protein": pd.concat(all_proteins, ignore_index=True),
             "sensitivity_metrics": pd.DataFrame(all_sensitivity),
             "development_label_comparison": development_comparison(inputs["DevSet1010"]),
             "duplicate_sequence_sensitivity": duplicate_sensitivity(inputs, profile),
             "matched_budget_recovery": matched_budget_recovery(inputs)}
    metal = profile["profiles"]["metal"]
    if metal.get("threshold_selection"):
        files["metal_threshold_sensitivity"] = metal_threshold_sensitivity(
            inputs, metal["threshold"], bootstrap, profile["bootstrap"]["seed"]
        )
    for name, table in files.items():
        table.to_csv(out / f"{name}.csv", index=False)
    if figures:
        from plot_manuscript import plot, plot_case_scores

        plot(files["curves"], files["per_protein"], out)
        plot_case_scores(inputs["TestSetNew46"], profile["profiles"]["small"]["threshold"], out)
    if mismatches:
        raise ValueError("Manuscript table discrepancies:\n" + "\n".join(mismatches))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True, help="extracted benchmark directory")
    parser.add_argument("--out", type=Path, default=Path("results/manuscript"))
    parser.add_argument("--boot", type=int, help="bootstrap draws (default: manuscript count)")
    parser.add_argument("--no-figures", action="store_true")
    parser.add_argument("--jobs", type=int, default=min(4, os.cpu_count() or 1))
    args = parser.parse_args()
    try:
        profile = load_profile()
        bootstrap = profile["bootstrap"]["replicates"] if args.boot is None else args.boot
        if bootstrap < 2:
            parser.error("--boot must be at least 2")
        if args.jobs < 1:
            parser.error("--jobs must be at least 1")
        evaluate(load_inputs(args.base, profile), profile, args.out, bootstrap,
                 figures=not args.no_figures, jobs=args.jobs)
    except (ValueError, OSError, KeyError) as exc:
        parser.exit(1, f"{exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
