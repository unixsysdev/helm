#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
w=${FORECAST_WORK:-scratch}
py=${PYTHON:-python}
split=$1
case "$split" in gate|fit|test) ;; *) exit 2;; esac
if [ "$split" = test ]; then
 "$py" forecast.py --verify-lock
fi
if [ "$2" = q3 ]; then
 "$py" -u capture.py q3 "$split"
 exit
fi
src=${LLAMA_SRC:?Set LLAMA_SRC to the pinned llama.cpp build}
lib="$src/build-vulkan/bin"
if [ "$2" = q35 ];then model=${MODEL_Q35:?}; batch=10
elif [ "$2" = q4 ];then model=${MODEL_Q4:?}; batch=8
else exit 2; fi
if [ ! -x "$w/digit" ] || [ digit.cpp -nt "$w/digit" ];then
 g++ -std=c++17 -O3 -Wno-deprecated-declarations -I"$src/include" -I"$src/ggml/include" digit.cpp -L"$lib" -Wl,-rpath,"$lib" -lllama -lggml -lggml-base -o "$w/digit"
fi
"$w/digit" "$model" "$w/$split.txt" "$w/${2}_$split.bin" "$batch" 0
"$py" capture.py "$2" "$split"
