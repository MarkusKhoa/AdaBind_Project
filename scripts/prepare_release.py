#!/usr/bin/env python
"""Verify and extract the archive portion of an AdaBind release tier.

The source directory contains archives downloaded from the Drive release. Larger feature-store, cache and
foundation-model folders remain linked source folders and are checked separately by ``--check-only``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tarfile
import zipfile
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def archive_roots(path: Path) -> set[str]:
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as archive:
            names = archive.namelist()
    else:
        with tarfile.open(path) as archive:
            names = archive.getnames()
    return {name.split("/", 1)[0] for name in names if name}


def extract(path: Path, destination: Path) -> None:
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as archive:
            archive.extractall(destination)
    else:
        with tarfile.open(path) as archive:
            archive.extractall(destination)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tier", choices=("raw", "inference", "training"), required=True)
    parser.add_argument("--source", type=Path, required=True, help="directory containing downloaded archives")
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--check-only", action="store_true", help="verify archive inputs without extracting")
    parser.add_argument("--force", action="store_true", help="replace an existing extracted root")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    manifest = json.loads((root / "release_artifacts.json").read_text(encoding="utf-8"))
    missing = []
    for key in manifest["tiers"][args.tier]:
        item = manifest["artifacts"][key]
        archive = args.source / item["filename"]
        if not archive.is_file():
            missing.append(str(archive))
            continue
        digest = sha256(archive)
        if digest != item["sha256"]:
            raise SystemExit(f"{archive}: SHA-256 mismatch, got {digest}, expected {item['sha256']}")
        roots = archive_roots(archive)
        if item["root"] is not None and roots != {item["root"]}:
            raise SystemExit(f"{archive}: roots {sorted(roots)} do not match {item['root']!r}")
        print(f"PASS {archive.name}: {digest}")
        if not args.check_only:
            args.destination.mkdir(parents=True, exist_ok=True)
            targets = [args.destination / name for name in roots]
            existing = [target for target in targets if target.exists()]
            if existing and not args.force:
                raise SystemExit(f"Existing extraction roots found: {existing}. Use --force to replace them.")
            for target in existing:
                if target.is_dir():
                    shutil.rmtree(target)
                else:
                    target.unlink()
            extract(archive, args.destination)
            print(f"EXTRACTED {', '.join(str(target) for target in targets)}")

    if missing:
        print("Missing archives:")
        for path in missing:
            print(f"  {path}")
        return 1
    if args.tier == "training":
        print("Training tier also requires the linked feature_store, cache and foundation_models source folders.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
