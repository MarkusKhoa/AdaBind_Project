#!/usr/bin/env python
"""Check the repository against the public reproducibility checklist."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path


ARCHIVE_URL = "https://zenodo.org/records/24065041"
ISSUES_URL = "https://github.com/MarkusKhoa/AdaBind_Project/issues"


def check(root: Path) -> list[tuple[str, str, bool]]:
    readme = root / "README.md"
    pyproject = root / "pyproject.toml"
    environment = root / "environment.yml"
    license_file = root / "LICENSE"
    manifest = root / "release_manifest.json"
    readme_text = readme.read_text(encoding="utf-8") if readme.exists() else ""
    repro = root / "REPRODUCIBILITY.md"
    archive_text = repro.read_text(encoding="utf-8") if repro.is_file() else ""
    archive_referenced = ARCHIVE_URL in readme_text or ARCHIVE_URL in archive_text
    metadata = json.loads(manifest.read_text(encoding="utf-8")) if manifest.is_file() else {}
    archive_complete = archive_referenced and metadata.get("zenodo_record_status") == "verified"
    issues_referenced = bool(re.search(re.escape(ISSUES_URL), readme_text))
    install_documented = "conda env create -f environment.yml" in readme_text
    lint_configured = "[tool.ruff" in pyproject.read_text(encoding="utf-8") if pyproject.exists() else False
    return [
        ("root license", "LICENSE", license_file.exists()),
        ("root README", "README.md", readme.exists()),
        ("public issue tracker", ISSUES_URL, issues_referenced),
        ("external archive", f"{ARCHIVE_URL} (complete upload)", archive_complete),
        ("installation documentation", "environment.yml and README", environment.exists() and install_documented),
        ("package metadata", "pyproject.toml", pyproject.exists()),
        ("external lint configuration", "Ruff in pyproject.toml", lint_configured),
    ]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--strict", action="store_true", help="fail when the external archive is pending")
    args = parser.parse_args()

    results = check(args.root.resolve())
    for name, evidence, passed in results:
        print(f"{'PASS' if passed else 'FAIL'}  {name}: {evidence}")

    if args.strict:
        return 0 if all(passed for _, _, passed in results) else 1
    return 0 if all(passed for name, _, passed in results if name != "external archive") else 1


if __name__ == "__main__":
    sys.exit(main())
