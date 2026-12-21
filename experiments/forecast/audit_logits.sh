#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
w=${FORECAST_WORK:-scratch}
py=${PYTHON:-python}
src=${LLAMA_SRC:?}
lib="$src/build-vulkan/bin"
"$py" repeat.py
g++ -std=c++17 -O3 -Wno-deprecated-declarations -I"$src/include" -I"$src/ggml/include" audit_logits.cpp -L"$lib" -Wl,-rpath,"$lib" -lllama -lggml -lggml-base -o "$w/audit"
"$w/audit" "$MODEL_Q4" "$w/batch.txt" "$w/batch.bin" 4 0
"$py" repeat.py --convert
