#!/usr/bin/env python
"""Validate the inputs of the requested AdaBind release tier."""
from __future__ import annotations

import argparse
import ast
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from audit_dataset_integrity import load_tables
from prepare_release import ROOT, sha256
from evaluate_benchmark import LABELS, load_inputs, load_profile
from training_inputs import TASKS, input_paths, validate_features


def raw_inputs(root: Path, profile: dict) -> None:
    tables = load_tables(root)
    folds = pd.read_csv(root / "folds/dev_folds.csv", dtype={"prot_id": str})
    if not folds.prot_id.is_unique or set(folds.fold) != {1, 2, 3, 4, 5}:
        raise ValueError("folds/dev_folds.csv: expected a unique assignment in five nonempty folds")
    if set(folds.prot_id) != set(tables["DevSet1010"].prot_id):
        raise ValueError("folds/dev_folds.csv: coverage differs from the development label table")
    kinds = pd.read_csv(root / "labels/dna_rna_kinds.csv", dtype=str)
    if kinds.empty or not kinds.prot_id.is_unique or not set(kinds.kind) <= {"D", "R", "B", "U"}:
        raise ValueError("labels/dna_rna_kinds.csv: invalid class annotations")
    observed = set()
    for split, table in tables.items():
        if table.empty or not table.prot_id.is_unique or table.sequence.isna().any():
            raise ValueError(f"{split}: label table is empty or lacks unique proteins and sequences")
        if observed.intersection(table.prot_id):
            raise ValueError(f"{split}: protein IDs overlap between splits")
        observed.update(table.prot_id)
        for row in table.itertuples(index=False):
            if not isinstance(row.sequence, str) or not row.sequence or len(row.sequence) != row.sequence_length:
                raise ValueError(f"{split}/{row.prot_id}: invalid sequence length")
            for label in LABELS:
                y = ast.literal_eval(getattr(row, label))
                if len(y) != len(row.sequence) or not set(y) <= {0, 1}:
                    raise ValueError(f"{split}/{row.prot_id}: invalid {label} label vector")
            if split == "DevSet1010" and row.prot_id in profile["development_exclusions"]:
                continue
            pdb = root / "structures/esmfold" / f"{row.prot_id}.pdb"
            exact = root.parent / "exact_structures" / split / f"{row.prot_id}.pdb"
            for path in (pdb, exact):
                if path.is_file():
                    with path.open("rb") as stream:
                        if any(line.startswith(b"ATOM  ") for line in stream):
                            break
            else:
                raise ValueError(f"{split}/{row.prot_id}: no nonempty ESMFold structure ({pdb})")


def checkpoint_inputs(root: Path, profile: dict) -> None:
    entries = profile.get("checkpoint_inputs", {})
    if not entries:
        raise ValueError("No checkpoint artifact is registered for this profile")
    for file, digest in entries.items():
        path = root / file
        if not path.is_file() or not path.stat().st_size or sha256(path) != digest:
            raise ValueError(f"{path}: missing, empty or SHA-256 differs from the benchmark manifest")
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    models = manifest["profiles"]["release"]
    tasks = {task for task, config in profile["profiles"].items() if config["checkpoint_inference"]}
    if not tasks or set(models) != tasks:
        raise ValueError("Checkpoint manifest and benchmark inference tasks disagree")
    for task, model in models.items():
        config = profile["profiles"][task]
        if model["threshold"] != config["threshold"]:
            raise ValueError(f"{task}: checkpoint threshold differs from the benchmark threshold")
        if config.get("threshold_selection") and model.get("threshold_rule") != config["threshold_selection"]:
            raise ValueError(f"{task}: checkpoint threshold rule differs from the benchmark rule")
        if not model["terms"]:
            raise ValueError(f"{task}: no checkpoint members")
        for term in model["terms"]:
            for member in term["members"]:
                info = manifest["members"][member]
                files = {name for name in info["sha1_16"] if name.endswith(".pt")}
                if len(files) != 5 or any(str(Path(member) / name) not in entries for name in files):
                    raise ValueError(f"{member}: expected five hash-verified fold checkpoints")


def training_inputs(root: Path, profile: dict, bundle: Path) -> None:
    raw_inputs(root, profile)
    validate_features(input_paths(root, bundle), bundle, profile, TASKS)


def trained_models_inputs(root: Path, profile: dict) -> None:
    expected = {
        "metal": (42,),
        "small": (2026,),
        "nuclear": (2026,),
        "dna": (2026, 3026, 4026),
        "rna": (2026, 3026, 4026),
    }
    missing = []
    for task, seeds in expected.items():
        for seed in seeds:
            for fold in range(1, 6):
                ckpt = root / task / f"seed{seed}" / f"fold{fold}.pt"
                if not ckpt.is_file() or not ckpt.stat().st_size:
                    missing.append(str(ckpt))
    if missing:
        raise ValueError(f"missing or empty trained fold checkpoints ({len(missing)} missing, e.g. {missing[0]})")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=Path(os.environ.get("PBIND_BASE", ROOT / "data")))
    parser.add_argument("--tier", choices=("raw", "benchmark", "inference", "training", "trained-models"),
                        help="which tier to inspect (omit to show all tiers)")
    parser.add_argument("--strict", action="store_true", help="return a nonzero status for an incomplete tier")
    parser.add_argument("--training-bundle", type=Path, help="training bundle (default: <base>/training_bundle)")
    args = parser.parse_args()
    base = args.base
    profile = load_profile()
    raw = base if (base / "labels").is_dir() else base / "benchmark_data"
    benchmark = base if (base / "TestSet300.csv.gz").is_file() else base / "benchmark"
    checkpoint = base if (base / "example/input.json").is_file() else base / "checkpoints"
    trained_models = base if (base / "small/seed2026/fold1.pt").is_file() else base / "trained_models"
    bundle = args.training_bundle or base / "training_bundle"
    checks = {"raw": (raw_inputs, raw), "benchmark": (load_inputs, benchmark),
              "inference": (checkpoint_inputs, checkpoint), "training": (lambda path, p: training_inputs(path, p, bundle), raw),
              "trained-models": (trained_models_inputs, trained_models)}
    status = {}
    for tier in ((args.tier,) if args.tier else checks):
        check, path = checks[tier]
        try:
            check(path, profile)
        except (AttributeError, KeyError, OSError, SyntaxError, ValueError) as exc:
            print(f"{tier}: incomplete ({exc})")
            status[tier] = False
        else:
            print(f"{tier}: ready")
            status[tier] = True
    return int(args.strict and not status[args.tier or "benchmark"])


if __name__ == "__main__":
    raise SystemExit(main())
