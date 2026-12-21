#!/usr/bin/env bash
# Offline analysis from archived observations, run in a clean copy.
set -euo pipefail
cd "$(dirname "$0")"
py=${PYTHON:-python}
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
"$py" forecast.py --verify-lock
"$py" stress.py --check
"$py" scoring.py
"$py" challenge.py
"$py" followup.py
"$py" extra.py
"$py" budget.py
"$py" repeat.py --score
"$py" stability.py
"$py" -c 'from placement import analyze; analyze()'
"$py" public.py
"$py" verify.py --browser
if [[ -f results/repair_lock.json ]]; then
    bash repair_replay.sh
fi
