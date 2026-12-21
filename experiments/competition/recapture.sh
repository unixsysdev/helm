#!/usr/bin/env bash
# Keep the original archive intact, including the pre-comment Qwen4 snapshot.
set -euo pipefail
cd "$(dirname "$0")"
dest=${1:?Supply an absolute path to a fresh directory}
[[ "$dest" == /* && ! -e "$dest" ]] || { echo "Choose a new absolute destination" >&2; exit 2; }
: "${MODEL_Q4:?}" "${MODEL_Q3:?}" "${LLAMA_SRC:?}"
export COMP_WORK="$dest/scratch" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export THREADS=${THREADS:-11}
py=${PYTHON:-python}
mkdir -p "$dest"/{primary,followup}/results
for stage in primary followup;do
    cp ./*.py ./*.sh ./*.cpp ./*.json ./*.md ./*.csv ./*.sha256 requirements.txt "$dest/$stage/"
done
cp results/q4.npz "$dest/followup/results/"
(
    cd "$dest/primary"
    bash run.sh q4
    bash run.sh q3
    "$py" analysis.py
    "$py" heads.py
    "$py" sensitivity.py
)
(cd "$dest/followup" && bash comments.sh)
