#!/usr/bin/env bash
set -euo pipefail
ulimit -c 0
cd "$(dirname "$0")"
w=${PARITY_WORK:-scratch}
src=${LLAMA_SRC:?Set LLAMA_SRC to the pinned llama.cpp checkout}
lib="$src/build-vulkan/bin"
gguf=${QWEN_GGUF:?Set QWEN_GGUF to the local Qwen4 GGUF}
mkdir -p "$w"
test -s "$w/${1:-teacher}.txt"
g++ -std=c++17 -O3 -Wno-deprecated-declarations -I"$src/include" -I"$src/ggml/include" teacher.cpp -L"$lib" -Wl,-rpath,"$lib" -lllama -lggml -lggml-base -o "$w/teacher"
"$w/teacher" "$gguf" "$w/${1:-teacher}.txt" "$w/${2:-raw}.bin" 8 0
