#!/usr/bin/env python
"""Report which AdaBind reproduction tiers are available in a local checkout."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pbind.paths import resolve_paths


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, help="data root, including the Zenodo release layout")
    parser.add_argument("--strict", action="store_true", help="fail unless final-model and benchmark artifacts are present")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]

    try:
        paths = resolve_paths(args.base)
    except FileNotFoundError as exc:
        print(f"raw inputs: MISSING ({exc})")
        return 1

    raw_checks = {
        "labels and folds": paths.train_csv.exists() and paths.test300_csv.exists() and paths.test46_csv.exists(),
        "ESMFold structures": paths.esmfold_pdb.exists(),
    }
    exact_checks = {
        "final_model": (paths.final_model / "manifest.json").exists(),
        "feature_store": (paths.feature_store / "manifest.json").exists(),
        "cache": paths.cache.exists(),
        "baseline predictions": paths.baseline_work.exists(),
        "foundation model manifest": (root / "model_weights" / "MANIFEST.json").exists(),
        "release reproducibility": (root / "REPRODUCIBILITY.md").exists(),
    }

    for name, present in raw_checks.items():
        print(f"{'present' if present else 'missing':8s} {name}")
    for name, present in exact_checks.items():
        print(f"{'present' if present else 'missing':8s} {name}")

    raw_ready = all(raw_checks.values())
    final_ready = raw_ready and exact_checks["final_model"] and exact_checks["feature_store"]
    manuscript_ready = final_ready and exact_checks["baseline predictions"] and exact_checks["release reproducibility"]
    print(f"\nraw recomputation tier: {'ready' if raw_ready else 'incomplete'}")
    print(f"final inference tier: {'ready' if final_ready else 'incomplete'}")
    print(f"manuscript reproduction tier: {'ready' if manuscript_ready else 'incomplete'}")

    if args.strict and not manuscript_ready:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
