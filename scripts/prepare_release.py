#!/usr/bin/env python
"""Verify and stage a set of AdaBind release archives."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import stat
import sys
import tarfile
import zipfile
from collections.abc import Iterator
from contextlib import ExitStack
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def archive_entries(path: Path) -> Iterator[tuple[str, bool]]:
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as archive:
            for member in archive.infolist():
                if stat.S_ISLNK(member.external_attr >> 16):
                    raise ValueError(f"{path.name}: unsupported link {member.filename}")
                yield member.filename, member.is_dir()
    else:
        with tarfile.open(path) as archive:
            for member in archive:
                if not (member.isfile() or member.isdir()):
                    raise ValueError(f"{path.name}: unsupported archive entry {member.name}")
                yield member.name, member.isdir()


def archive_roots(path: Path) -> set[str]:
    entries: dict[PurePosixPath, bool] = {}
    files = set()
    for name, directory in archive_entries(path):
        entry = PurePosixPath(name)
        if entry.is_absolute() or ".." in entry.parts or "\\" in name or ":" in name:
            raise ValueError(f"{path.name}: invalid member path {name!r}")
        if not entry.parts and directory:
            continue
        if not entry.parts or (entry in entries and not (directory and entries[entry])):
            raise ValueError(f"{path.name}: invalid or duplicate member {name!r}")
        entries[entry] = directory
        if not directory:
            files.add(entry)
    if not files:
        raise ValueError(f"{path.name}: archive has no files")
    for entry in entries:
        if any(parent in files for parent in entry.parents):
            raise ValueError(f"{path.name}: a file is an ancestor of {entry}")
    return {entry.parts[0] for entry in entries}


def extract(path: Path, destination: Path) -> None:
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as archive:
            archive.extractall(destination)
    else:
        with tarfile.open(path) as archive:
            if sys.version_info >= (3, 12):
                archive.extractall(destination, filter="data")
            else:
                archive.extractall(destination)


def assemble_archive(item: dict, source: Path, stack: ExitStack) -> Path:
    archive = source / item["filename"]
    if archive.exists() or not item.get("parts"):
        return archive
    name = Path(item["filename"])
    if name.name != item["filename"] or any(
        Path(part["filename"]).name != part["filename"] for part in item["parts"]
    ):
        raise ValueError("Archive and part filenames must be relative basenames")
    temporary = Path(stack.enter_context(TemporaryDirectory(prefix=".adabind-archive-")))
    combined = temporary / name
    with combined.open("wb") as out:
        for part in item["parts"]:
            path = source / part["filename"]
            if sha256(path) != part["sha256"]:
                raise ValueError(f"{path}: part SHA-256 mismatch")
            with path.open("rb") as stream:
                shutil.copyfileobj(stream, out, length=1024 * 1024)
    return combined


def prepare(manifest: dict, tier: str, source: Path, destination: Path, *, check_only=False, force=False):
    with ExitStack() as stack:
        _prepare(manifest, tier, source, destination, stack, check_only=check_only, force=force)


def _prepare(manifest, tier, source, destination, stack, *, check_only, force):
    archives = []
    owners: dict[str, str] = {}
    for key in manifest["tiers"][tier]:
        item = manifest["artifacts"][key]
        archive = assemble_archive(item, source, stack)
        digest = sha256(archive)
        if digest != item["sha256"]:
            raise ValueError(f"{archive}: SHA-256 mismatch, got {digest}, expected {item['sha256']}")
        roots = archive_roots(archive)
        if item["root"] is not None and roots != {item["root"]}:
            raise ValueError(f"{archive}: roots {sorted(roots)} do not match {item['root']!r}")
        for name in sorted(roots):
            if name in owners:
                raise ValueError(f"Extraction root {name!r} belongs to both {owners[name]} and {archive.name}")
            owners[name] = archive.name
        archives.append(archive)
        print(f"PASS {archive.name}: {digest}")

    if check_only:
        return
    if destination.is_symlink():
        raise ValueError(f"Use a real release destination directory: {destination}")
    existing = [name for name in owners if (destination / name).exists() or (destination / name).is_symlink()]
    if existing and not force:
        raise ValueError(f"Existing extraction roots: {existing}. Use --force to replace them.")

    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".adabind-release-", dir=destination.parent) as temp:
        staging = Path(temp) / "staging"
        previous = Path(temp) / "previous"
        staging.mkdir()
        previous.mkdir()
        for archive in archives:
            extract(archive, staging)
        if not destination.exists():
            staging.rename(destination)
        else:
            installed = []
            backed_up = []
            try:
                for name in existing:
                    (destination / name).rename(previous / name)
                    backed_up.append(name)
                for name in owners:
                    (staging / name).rename(destination / name)
                    installed.append(name)
            except OSError:
                for name in reversed(installed):
                    (destination / name).rename(staging / name)
                for name in reversed(backed_up):
                    (previous / name).rename(destination / name)
                raise
    print(f"EXTRACTED {', '.join(str(destination / name) for name in owners)}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=ROOT / "release_artifacts.json")
    parser.add_argument("--tier", choices=("raw", "benchmark", "inference", "training", "trained-models"), required=True)
    parser.add_argument("--source", type=Path, required=True, help="directory containing downloaded archives")
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--check-only", action="store_true", help="verify hashes and extraction roots")
    parser.add_argument("--force", action="store_true", help="replace previously extracted roots after verification")
    args = parser.parse_args()
    try:
        manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
        prepare(manifest, args.tier, args.source, args.destination, check_only=args.check_only, force=args.force)
    except (OSError, ValueError, KeyError, tarfile.TarError, zipfile.BadZipFile) as exc:
        parser.exit(1, f"{exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
