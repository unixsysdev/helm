#!/usr/bin/env bash
# Run after repair_run.sh q4 in the same work directory.
set -euo pipefail
cd "$(dirname "$0")"
w=${FORECAST_WORK:-scratch}
py=${PYTHON:-python}
test ! -e results/repair_batch.npz || { echo "Use a fresh directory" >&2; exit 2; }
"$py" repair_batch.py prepare
"$w/repair_digit" "${MODEL_Q4:?}" "$w/repair_batch.txt" "$w/repair_batch.bin" 4 0
"$py" repair_batch.py store
"$py" repair_batch.py analyze
