#!/usr/bin/env python
"""Reproduce residue predictions for the example shipped with the checkpoint archive."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from pbind import Predictor

from check_release import checkpoint_inputs
from evaluate_benchmark import load_profile


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True, help="extracted checkpoints directory")
    parser.add_argument("--task", help="task to run (default: the task supplied with the example)")
    args = parser.parse_args()
    profile = load_profile()
    available = [task for task, config in profile["profiles"].items() if config.get("checkpoint_inference")]
    task = args.task or (available[0] if len(available) == 1 else None)
    if task not in available:
        parser.error(f"Available checkpoint tasks: {', '.join(available)}")
    checkpoint_inputs(args.base, profile)
    assets = args.base / "example"
    sample = json.loads((assets / "input.json").read_text(encoding="utf-8"))
    with np.load(assets / "embeddings.npz", allow_pickle=False) as saved:
        predictor = Predictor(args.base, device="cpu")
        predictions = predictor.predict(sample["sequence"], task, assets / "structure.pdb",
                                        embeddings=dict(saved), return_pdb=False)
    reference = np.load(assets / "reference.npy", allow_pickle=False)
    pipeline = np.load(assets / "pipeline_reference.npy", allow_pickle=False)
    scores = np.asarray(predictions["probability"])
    threshold = predictions["threshold"]
    pipeline_error = np.max(np.abs(pipeline - scores))
    benchmark_error = np.max(np.abs(reference - scores))
    if pipeline_error > 1e-4 or benchmark_error > 1e-3 or not np.array_equal(
        scores >= threshold, reference >= threshold
    ):
        parser.exit(1, f"{sample['prot_id']}: pipeline error {pipeline_error:.6g}, "
                       f"frozen benchmark error {benchmark_error:.6g} or threshold calls differ\n")
    print(f"{sample['prot_id']}: {len(reference)} residues, pipeline error {pipeline_error:.2g}, "
          f"frozen benchmark error {benchmark_error:.2g}, identical calls at threshold {threshold:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
