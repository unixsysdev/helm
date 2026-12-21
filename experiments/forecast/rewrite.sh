#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
w=${FORECAST_WORK:-scratch}
py=${PYTHON:-python}
"$py" forecast.py --verify-lock
case $1 in
q4) model=${MODEL_Q4:?}; batch=8 ;;
q35) model=${MODEL_Q35:?}; batch=10 ;;
q3) exec "$py" -u treatment.py q3 ;;
*) exit 2 ;;
esac
"$w/digit" "$model" "$w/rewrite.txt" "$w/${1}_rewrite.bin" "$batch" 0
"$py" -u treatment.py "$1"
