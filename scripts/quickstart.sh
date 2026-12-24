#!/usr/bin/env bash
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
INPUT="${1:-${REPO}/data/AdaBind_data_v1.tar.gz}"
ENV_NAME="${PBIND_ENV_NAME:-AdaBind}"

command -v conda >/dev/null 2>&1 || {
  echo "Conda is required. Install Miniconda or Anaconda before running this script." >&2
  exit 2
}

if [ -f "$INPUT" ]; then
  case "$INPUT" in
    *.tar.gz|*.tgz)
      mkdir -p "$REPO/data"
      tar -xzf "$INPUT" -C "$REPO/data"
      ;;
    *)
      echo "Unsupported release archive: $INPUT" >&2
      exit 2
      ;;
  esac
  if [ -d "$REPO/data/zenodo_adabind_data_v1" ]; then
    INPUT="$REPO/data/zenodo_adabind_data_v1"
  fi
fi

[ -d "$INPUT" ] || {
  echo "Release data directory not found: $INPUT" >&2
  exit 2
}

if conda env list | awk '{print $1}' | grep -Fxq "$ENV_NAME"; then
  conda env update -n "$ENV_NAME" -f "$REPO/environment.yml" --prune
else
  conda env create -n "$ENV_NAME" -f "$REPO/environment.yml"
fi

conda run -n "$ENV_NAME" python -m pip install -e "$REPO[all,dev]"
conda run -n "$ENV_NAME" python "$REPO/scripts/audit_language.py" --root "$REPO"
conda run -n "$ENV_NAME" python "$REPO/scripts/audit_dataset_integrity.py" --root "$INPUT" || {
  status=$?
  echo "Dataset audit reported the documented exact-sequence duplicate caveat." >&2
  [ "$status" -eq 1 ] || exit "$status"
}
conda run -n "$ENV_NAME" python "$REPO/scripts/check_setup.py" --base "$INPUT"
conda run -n "$ENV_NAME" python "$REPO/scripts/check_release.py" --base "$INPUT"
conda run -n "$ENV_NAME" python "$REPO/scripts/check_reproducibility.py"
conda run -n "$ENV_NAME" ruff check "$REPO/src" "$REPO/scripts" "$REPO/tests"
conda run -n "$ENV_NAME" python -m pytest -q "$REPO/tests"

echo "User quickstart completed for $INPUT"
