#!/usr/bin/env bash
set -euo pipefail

: "${DATA_ROOT:?Set DATA_ROOT to the dataset directory}"
PACKAGE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

python -m py_compile \
  "$PACKAGE_ROOT/train/FT.py" \
  "$PACKAGE_ROOT/train/patc.py" \
  "$PACKAGE_ROOT/evaluation/eval_TGA.py" \
  "$PACKAGE_ROOT/evaluation/eval_checkpoints.py"

if [[ ! -d "$DATA_ROOT/tiny-imagenet-200" ]]; then
  echo "Missing source dataset directory: $DATA_ROOT/tiny-imagenet-200" >&2
  exit 1
fi

echo "Syntax and dataset-layout checks completed."
