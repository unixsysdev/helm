#!/usr/bin/env bash
# Capture both forms of every question on one local checkpoint. Run in a clean copy.
set -euo pipefail
cd "$(dirname "$0")"
w=${FORECAST_WORK:-scratch}
py=${PYTHON:-python}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
test ! -e "results/${1}_repair.npz" || { echo "Keep archived responses in place. Use a fresh directory." >&2; exit 1; }
case "$1" in
 q4)
    src=${LLAMA_SRC:?}
    lib="$src/build-vulkan/bin"
    "$py" repair_capture.py prepare
    g++ -std=c++17 -O3 -Wno-deprecated-declarations -I"$src/include" -I"$src/ggml/include" digit.cpp -L"$lib" -Wl,-rpath,"$lib" -lllama -lggml -lggml-base -o "$w/repair_digit"
    "$w/repair_digit" "${MODEL_Q4:?}" "$w/repair.txt" "$w/q4_repair.bin" 8 0
    ;;
 q3) export THREADS=${THREADS:-11} ;;
 *) echo "Choose q4 or q3" >&2; exit 2 ;;
esac
"$py" -u repair_capture.py "$1"
