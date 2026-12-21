#!/usr/bin/env bash
# Reconstruct tables and the static explorer from paired model observations.
set -euo pipefail
cd "$(dirname "$0")"
py=${PYTHON:-python}
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
"$py" repair_policy.py
"$py" repair_score.py
"$py" repair_audit.py --tables
"$py" repair_swap.py
"$py" repair_batch.py analyze
"$py" repair_public.py
"$py" repair_audit.py
