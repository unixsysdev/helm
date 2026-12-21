#!/usr/bin/env bash
# Full CPU reproduction from two archived digit-logit arrays. Run in a new directory.
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
py=${PYTHON:-python}
for stage in programs probes teacher_eval train parity route_stats stability boost finite extra mixed stats repair timings certificate verify web_data; do
  echo "Starting $stage"
  if [[ $stage == verify ]]; then
    "$py" -u verify.py --full
  else
    "$py" -u "$stage.py"
  fi
done
PYTHON="$py" bash replay_chance.sh
