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
from reproduce_manuscript import LABELS, SPLITS, load_inputs, load_profile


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
            exact = root.parent / "shared_exact_pdb_v1" / split / f"{row.prot_id}.pdb"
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
            raise ValueError(f"{path}: missing, empty or SHA-256 differs from the manuscript manifest")
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    models = manifest["profiles"]["manuscript"]
    tasks = {task for task, config in profile["profiles"].items() if config["checkpoint_inference"]}
    if not tasks or set(models) != tasks:
        raise ValueError("Checkpoint manifest and manuscript inference tasks disagree")
    for task, model in models.items():
        config = profile["profiles"][task]
        if model["threshold"] != config["threshold"]:
            raise ValueError(f"{task}: checkpoint threshold differs from the manuscript threshold")
        if config.get("threshold_selection") and model.get("threshold_rule") != config["threshold_selection"]:
            raise ValueError(f"{task}: checkpoint threshold rule differs from the manuscript rule")
        if not model["terms"]:
            raise ValueError(f"{task}: no checkpoint members")
        for term in model["terms"]:
            for member in term["members"]:
                info = manifest["members"][member]
                files = {name for name in info["sha1_16"] if name.endswith(".pt")}
                if len(files) != 5 or any(str(Path(member) / name) not in entries for name in files):
                    raise ValueError(f"{member}: expected five hash-verified fold checkpoints")


def training_inputs(root: Path, profile: dict) -> None:
    raw_inputs(root, profile)
    release = root.parent
    fs = Path(os.environ.get("PBIND_FEATURE_STORE", release / "feature_store"))
    metadata = json.loads((fs / "manifest.json").read_text(encoding="utf-8"))
    blocks = ("ESM", "ESMIF", "ATOM", "CHEM", "METALSPEC", "ELEC3D", "TOPO", "SOLV", "SEQMOTIF",
              "ACCESS", "SM_POCKET3D44", "SM_TOPO16", "NA_PATCH3D40", "NA_TOPO12")
    for split in SPLITS:
        index = pd.read_csv(fs / split / "index.csv")
        if index.empty or not index.prot_id.is_unique or (index.end <= index.start).any():
            raise ValueError(f"{fs / split}: invalid feature index")
        count = int(metadata["splits"][split]["n_residues"])
        if count != index.end.max() or not np.array_equal(index.start, np.r_[0, index.end.to_numpy()[:-1]]):
            raise ValueError(f"{fs / split}: feature index disagrees with manifest")
        with np.load(fs / split / "labels.npz", allow_pickle=False) as y:
            if any(y[label].shape != (count,) for label in LABELS):
                raise ValueError(f"{fs / split}: missing or misaligned feature labels")
        for block in blocks:
            data = np.load(fs / split / f"{block}.npy", allow_pickle=False, mmap_mode="r")
            if data.shape != (count, int(metadata["blocks"][block]["dim"])):
                raise ValueError(f"{split}/{block}: invalid feature block size")
    raise ValueError("A complete training configuration with candidate caches is not registered for this release")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=Path(os.environ.get("PBIND_BASE", ROOT / "data")))
    parser.add_argument("--tier", choices=("raw", "manuscript", "inference", "training"),
                        help="which tier to inspect (omit to show all tiers)")
    parser.add_argument("--strict", action="store_true", help="return a nonzero status for an incomplete tier")
    args = parser.parse_args()
    base = args.base
    profile = load_profile()
    raw = base if (base / "labels").is_dir() else base / "zenodo_adabind_data_v1"
    benchmark = base if (base / "TestSet300.csv.gz").is_file() else base / "benchmark"
    checkpoint = base if (base / "example/input.json").is_file() else base / "final_model"
    checks = {"raw": (raw_inputs, raw), "manuscript": (load_inputs, benchmark),
              "inference": (checkpoint_inputs, checkpoint), "training": (training_inputs, raw)}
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
    return int(args.strict and not status[args.tier or "manuscript"])


if __name__ == "__main__":
    raise SystemExit(main())
