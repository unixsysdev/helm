#!/usr/bin/env bash
# Full CPU workflow. Run with a dedicated virtual environment activated.
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
python -B -c "import sys; sys.exit('Python assertions must be enabled') if not __debug__ else None"
run_step() {
    printf '\nRunning %s\n' "$*"
    python -Bu "$@"
}
run_step test_lab.py
run_step fetch.py
run_step corpus.py
run_step embed.py
run_step features.py
run_step grid.py
run_step pair.py
run_step precise.py
run_step hubs.py
run_step characters.py
run_step score.py
run_step estimate.py
run_step score.py stack
run_step estimate.py stack
run_step origin.py
run_step origin_pack.py
run_step origin_stats.py
run_step replacement.py
run_step replacement_stats.py
run_step math_checks.py
run_step dense.py
run_step threshold.py
run_step export.py
