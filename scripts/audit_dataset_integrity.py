#!/usr/bin/env python
"""Audit split identity, duplicate sequences, and development-fold coverage."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def load_tables(root: Path) -> dict[str, pd.DataFrame]:
    labels = root / "labels"
    files = {
        "DevSet1010": labels / "devset1010_binding_sites.csv",
        "TestSet300": labels / "testset300_binding_sites.csv",
        "TestSetNew46": labels / "testsetnew46_binding_sites.csv",
    }
    missing = [str(path) for path in files.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing label files:\n" + "\n".join(missing))
    return {name: pd.read_csv(path) for name, path in files.items()}


def audit(root: Path) -> dict:
    tables = load_tables(root)
    problems: list[str] = []
    ids = {name: set(frame["prot_id"].astype(str)) for name, frame in tables.items()}
    for left, left_ids in ids.items():
        for right, right_ids in ids.items():
            if left >= right:
                continue
            overlap = sorted(left_ids & right_ids)
            if overlap:
                problems.append(f"protein IDs overlap between {left} and {right}: {overlap[:5]}")

    sequence_groups: dict[str, list[str]] = {}
    for split, frame in tables.items():
        for row in frame[["prot_id", "sequence"]].itertuples(index=False):
            sequence_groups.setdefault(str(row.sequence), []).append(f"{split}:{row.prot_id}")
    duplicate_sequences = [members for members in sequence_groups.values() if len(members) > 1]
    cross_split_duplicates = [members for members in duplicate_sequences if len({item.split(":", 1)[0] for item in members}) > 1]
    if cross_split_duplicates:
        problems.append(
            "exact sequence duplicates cross split boundaries: "
            + "; ".join(", ".join(group) for group in cross_split_duplicates)
        )

    dev = tables["DevSet1010"]
    fold_path = root / "folds" / "dev_folds.csv"
    folds = pd.read_csv(fold_path) if fold_path.is_file() else pd.DataFrame(columns=["fold", "prot_id"])
    dev_ids = set(dev["prot_id"].astype(str))
    fold_ids = set(folds["prot_id"].astype(str))
    missing_folds = sorted(dev_ids - fold_ids)
    unknown_folds = sorted(fold_ids - dev_ids)
    if missing_folds:
        problems.append(f"development proteins missing from fold metadata: {missing_folds[:5]}")
    if unknown_folds:
        problems.append(f"fold metadata contains unknown proteins: {unknown_folds[:5]}")
    repeated_fold_ids = folds[folds["prot_id"].duplicated(keep=False)]["prot_id"].astype(str).unique().tolist()
    if repeated_fold_ids:
        problems.append(f"development proteins assigned to multiple folds: {repeated_fold_ids[:5]}")
    invalid_folds = sorted(set(folds["fold"].tolist()) - {1, 2, 3, 4, 5})
    if invalid_folds:
        problems.append(f"invalid development fold values: {invalid_folds}")

    length_mismatches = []
    for split, frame in tables.items():
        for row in frame[["prot_id", "sequence", "sequence_length"]].itertuples(index=False):
            if len(str(row.sequence)) != int(row.sequence_length):
                length_mismatches.append(f"{split}:{row.prot_id}")
    if length_mismatches:
        problems.append(f"sequence length mismatches: {length_mismatches[:5]}")

    return {
        "root": str(root),
        "split_counts": {name: int(len(frame)) for name, frame in tables.items()},
        "fold_counts": {str(k): int(v) for k, v in folds["fold"].value_counts().sort_index().items()},
        "cross_split_exact_sequence_duplicates": cross_split_duplicates,
        "within_or_cross_split_exact_sequence_duplicate_groups": duplicate_sequences,
        "sequence_length_mismatches": length_mismatches,
        "problems": problems,
        "homology_search": "not performed by this exact-duplicate audit; use the documented HSSP/MMseqs2 provenance",
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True, help="Extracted zenodo_adabind_data_v1 directory")
    parser.add_argument("--json", type=Path, help="Optional JSON report path")
    args = parser.parse_args()
    report = audit(args.root)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 1 if report["problems"] or report["cross_split_exact_sequence_duplicates"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
