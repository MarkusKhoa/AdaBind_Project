#!/usr/bin/env python
"""Create a checksum manifest for a local AdaBind reproduction release."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def git_value(*args: str) -> str:
    return subprocess.check_output(["git", *args], text=True).strip()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("release_manifest.json"))
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    candidates = [
        root / "data/AdaBind_data_v1.tar.gz",
        root / "overleaf/main_jcheminf.pdf",
        root / "overleaf/supplementary_jcheminf.pdf",
        root / "reports/finalize_results/manifest.json",
        root / "reports/dataset_integrity_audit.json",
        root / "reports/exact_duplicate_sensitivity.csv",
    ]
    artifacts = []
    for path in candidates:
        if path.is_file():
            artifacts.append({"path": str(path.relative_to(root)), "bytes": path.stat().st_size, "sha256": sha256(path)})
    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source_commit": git_value("rev-parse", "HEAD"),
        "source_remote": git_value("config", "--get", "remote.origin.url"),
        "manuscript_repository": "https://git.overleaf.com/6ab524fe31fdcef96ab48c0c",
        "manuscript_commit": "bb2550f",
        "zenodo_record": "https://zenodo.org/records/24065041",
        "zenodo_record_status": "restricted record currently contains no files; complete upload pending",
        "artifacts": artifacts,
        "reproduction_status": {
            "synthetic_tests": "37 passed in Conda environment AdaBind",
            "dataset_integrity": "exact duplicate sequence detected across TestSet300 and TestSetNew46",
            "full_retraining": "not included in this release manifest",
            "checkpoint_archive": "not present in the repository and must be attached to the Zenodo release",
            "zenodo_upload": "record 24065041 is reserved and currently contains no files; complete upload is pending",
        },
    }
    output = args.output if args.output.is_absolute() else root / args.output
    output.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
