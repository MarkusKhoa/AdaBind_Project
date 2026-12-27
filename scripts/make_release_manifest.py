#!/usr/bin/env python
"""Create a checksum manifest for a local AdaBind reproduction release."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


from prepare_release import sha256


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("release_manifest.json"))
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    distribution = json.loads((root / "release_artifacts.json").read_text(encoding="utf-8"))
    profile = json.loads((root / "benchmark_profile.json").read_text(encoding="utf-8"))
    manifest = {
        "release_version": distribution["release_version"],
        "source_repository": distribution["source_repository"],
        "manifest_sha256": {name: sha256(root / name) for name in ("release_artifacts.json", "benchmark_profile.json")},
        "inference_example_tasks": [task for task, config in profile["profiles"].items()
                                    if config["checkpoint_inference"]],
        "checkpoint_replay_tasks": list(profile["profiles"]) if "trained_models" in distribution["artifacts"] else [],
        "tiers": list(distribution["tiers"]),
    }
    output = args.output if args.output.is_absolute() else root / args.output
    output.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
