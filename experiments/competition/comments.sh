#!/usr/bin/env bash
# Use the same binary built by run.sh q4. The live/unused token test is specific
# to the original 14-prompt design. The comment check enforces equal lengths instead.
set -eu
cd "$(dirname "$0")"
w=${COMP_WORK:-scratch}
py=${PYTHON:-python}
test ! -e results/comments.npz || { echo "Use a fresh destination" >&2; exit 1; }
"$py" comments.py prepare
"$w/digit" "${MODEL_Q4:?}" "$w/comments.txt" "$w/comments.bin" 8 2016
"$py" comments.py capture
"$py" comments.py analyze
