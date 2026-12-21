#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
w=${COMP_WORK:-scratch}
py=${PYTHON:-python}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
test ! -e results/"$1".npz || { echo "Use a fresh destination" >&2; exit 1; }
"$py" designs.py
case "$1" in
 q4)
    src=${LLAMA_SRC:?}
    lib="$src/build-vulkan/bin"
    g++ -std=c++17 -O3 -Wno-deprecated-declarations -I"$src/include" -I"$src/ggml/include" digit.cpp -L"$lib" -Wl,-rpath,"$lib" -lllama -lggml -lggml-base -o "$w/digit"
    "$w/digit" "${MODEL_Q4:?}" "$w/trials.txt" "$w/q4.bin" 8 0
    ;;
 q3) export THREADS=${THREADS:-11} ;;
 *) echo "Choose q4 or q3" >&2; exit 2 ;;
esac
"$py" -u capture.py "$1"
