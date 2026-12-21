#!/usr/bin/env bash
# Recompute the full study in a new directory without replacing the public evidence.
set -euo pipefail
cd "$(dirname "$0")"
test -n "${1:-}" || { echo 'Pass a new absolute destination directory' >&2; exit 2; }
[[ "$1" == /* ]] && [[ ! -e "$1" ]] || { echo 'Use a new absolute destination' >&2; exit 2; }
dest=$1
: "${MODEL_Q3:?}" "${MODEL_Q35:?}" "${MODEL_Q4:?}" "${LLAMA_SRC:?}"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export FORECAST_WORK="$dest/scratch"
py=${PYTHON:-python}
mkdir -p "$dest"
cp ./*.py ./*.sh ./*.cpp ./*.md "$dest/"
cp -r demo "$dest/"
cd "$dest"
"$py" programs.py
for split in gate fit;do
  for model in q3 q35 q4;do bash collect.sh "$split" "$model";done
done
"$py" evaluate.py
"$py" forecast.py
for model in q3 q35 q4;do bash collect.sh test "$model";done
"$py" scoring.py
"$py" treatment.py write
for model in q3 q35 q4;do bash rewrite.sh "$model";done
"$py" stress.py
"$py" stress.py --check
"$FORECAST_WORK/digit" "$MODEL_Q4" "$FORECAST_WORK/stress.txt" "$FORECAST_WORK/q4_stress.bin" 8 0
"$py" -c "from capture import gguf;gguf('q4','stress')"
"$py" placement.py
"$FORECAST_WORK/digit" "$MODEL_Q4" "$FORECAST_WORK/last.txt" "$FORECAST_WORK/last.bin" 8 0
"$py" placement.py --convert
"$py" patch.py
"$py" patch.py --repeat
"$py" probes.py --extract
"$py" layer_control.py
bash audit_logits.sh
bash stability.sh
bash replay.sh
