#!/usr/bin/env python
"""Fail when Vietnamese text appears in source code or repository documentation."""
from __future__ import annotations

import argparse
import re
from pathlib import Path

TEXT_EXTENSIONS = {".py", ".sh", ".yaml", ".yml", ".json", ".md", ".toml", ".ipynb", ".tex"}
EXCLUDED_PARTS = {".git", ".venv", "__pycache__", ".pytest_cache", "reports", "data", "overleaf"}
VIETNAMESE_LETTERS = re.compile(r"[\u0102\u0103\u0110\u0111\u0128\u0129\u0168\u0169\u01A0\u01A1\u01AF\u01B0\u1EA0-\u1EF9]")
_ASCII_WORDS = (
    "6b686f6e67", "7468696575", "6261742062756f63", "7475792063686f6e",
    "67696169206e656e", "6b686f6e672074686179", "7472756e67", "6e616d2074726f6e6720746170",
    "6875616e206c7579656e", "64756f6e6720686f70206c65", "7068616e",
)
_UNICODE_WORDS = ("kh\u00f4ng", "thi\u1ebfu", "b\u1eaft bu\u1ed9c", "t\u00f9y ch\u1ecdn", "gi\u1ea3i n\u00e9n",
                  "kh\u00f4ng th\u1ea5y", "n\u1eb1m trong t\u1eadp", "hu\u1ea5n luy\u1ec7n",
                  "\u0111\u01b0\u1eddng h\u1ee3p l\u1ec7", "ph\u1ea7n")
VIETNAMESE_WORDS = re.compile(
    r"\b(?:" + "|".join([bytes.fromhex(word).decode() for word in _ASCII_WORDS] + list(_UNICODE_WORDS)) + r")\b",
    re.IGNORECASE,
)


def iter_sources(root: Path):
    for path in root.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in TEXT_EXTENSIONS:
            continue
        if any(part in EXCLUDED_PARTS for part in path.parts):
            continue
        yield path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()

    findings = []
    for path in iter_sources(args.root):
        for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if VIETNAMESE_LETTERS.search(line) or VIETNAMESE_WORDS.search(line):
                findings.append(f"{path.relative_to(args.root)}:{line_number}: {line.strip()}")
    if findings:
        print("Vietnamese text found in repository source files:")
        print("\n".join(findings))
        return 1
    print("Language audit passed: no Vietnamese text found in repository source files.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
