#!/usr/bin/env python
"""Generate feature blocks and candidate banks for a local workspace.

Use --groups to select optional blocks explicitly. To generate the complete
input set for the benchmark profiles, use reproduce_training.py prepare.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pbind.features.store import FEATURE_GROUPS  # noqa: E402
from pbind.pipelines.features import build_store, precompute_all  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tasks", nargs="+", default=["metal", "nuclear", "small"], choices=["metal", "nuclear", "small"])
    ap.add_argument("--base", default=None, help="benchmark dataset directory")
    ap.add_argument("--local", default=None, help="fast scratch dir (default: <base>/_local)")
    ap.add_argument("--esm-batch-size", type=int, default=8)
    ap.add_argument("--store-only", action="store_true", help="only the residue feature store")
    ap.add_argument("--groups", nargs="+", default=None, choices=list(FEATURE_GROUPS),
                    help="feature groups (default: all registered non-optional groups)")
    ap.add_argument("--force", action="store_true", help="rewrite the chosen groups even if already in the store")
    ap.add_argument("--no-legacy", action="store_true",
                    help="never import original backend caches (cache/spatial_revamp/*.pkl); always recompute")
    ap.add_argument("--require-legacy", action="store_true", help="fail if an expected original cache is invalid")
    ap.add_argument("--no-ms", action="store_true", help="skip the multi-scale patch/pocket banks")
    a = ap.parse_args()
    if a.no_legacy and a.require_legacy:
        ap.error("--no-legacy and --require-legacy cannot be combined")
    fs = build_store(a.base, a.local, a.groups, a.esm_batch_size, force=a.force, legacy=not a.no_legacy,
                     require_legacy=a.require_legacy)
    print("Feature store:", fs.root, {s: fs.blocks(s) for s in fs.manifest["splits"]})
    if not a.store_only:
        print(precompute_all(a.tasks, a.base, a.local, a.esm_batch_size, include_ms=not a.no_ms))


if __name__ == "__main__":
    main()
