#!/usr/bin/env bash
# Requires the original case (results/finite.npz and parity.json), no teacher.
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
py=${PYTHON:-python}
for stage in chance_fit chance_stats chance_control chance_bridge chance_proof; do
  echo "Starting $stage"
  "$py" -u "$stage.py"
done
"$py" -u chance_verify.py --full
"$py" -u chance_audit.py
"$py" -u chance_web.py
