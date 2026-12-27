#!/usr/bin/env python
"""Create a checksum manifest for a local AdaBind reproduction release."""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path


from prepare_release import sha256


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("release_manifest.json"))
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    distribution = json.loads((root / "release_artifacts.json").read_text(encoding="utf-8"))
    profile = json.loads((root / "manuscript_profile.json").read_text(encoding="utf-8"))
    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "manuscript_reference_commit": profile["manuscript_commit"],
        "source_repository": "https://github.com/MarkusKhoa/AdaBind_Project",
        "zenodo_record": distribution["zenodo_record"],
        "zenodo_record_status": distribution["zenodo_record_status"],
        "manifest_sha256": {name: sha256(root / name) for name in ("release_artifacts.json", "manuscript_profile.json")},
        "artifacts": distribution["artifacts"],
        "reproduction_status": {
            "manuscript": "frozen predictions and official benchmark labels",
            "checkpoint_inference": [task for task, config in profile["profiles"].items()
                                     if config["checkpoint_inference"]],
            "training": ("versioned training inputs available" if "training_inputs" in distribution["artifacts"]
                         else "full training reproduction pending"),
        },
    }
    output = args.output if args.output.is_absolute() else root / args.output
    output.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
