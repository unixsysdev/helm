#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
w=${FORECAST_WORK:-scratch}
py=${PYTHON:-python}
for batch in 4 8;do
 "$w/audit" "$MODEL_Q4" "$w/batch.txt" "$w/check$batch.bin" "$batch" 0
done
"$py" stability.py --convert
