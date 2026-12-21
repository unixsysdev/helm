# The Parity Trap

[Interactive experiment](https://unixsysdev.github.io/helm/parity/) · [Working paper](../../papers/The-Parity-Trap.pdf) · [Sinorom](https://sinorom.ro/)

A 16-logit recursive model returns the right answer on every tested 12-hop routing program and the wrong one on every 13-hop program. Its local operation flips the selected bit. Four flips in training and twelve in testing conceal the same error. See the [weight certificate](results/certificate.json) and [all initial categorical fits](results/finite.csv).

This is a selected failure case. Across 24 fresh starts on each of six draws, 23 of 144 fits learn the entire complemented table. The original hyperbolic comparison misses its decision thresholds. The separate routing analysis was motivated by the results. The [local plan](plan.md), [optimizer choices](optimization.md) and [chronology of exploratory tests](followup.md) record the distinction. These are local design notes, without an external timestamp or independent registration.

## Recheck the results

Run from this directory. The supplied tables, generated programs, weights, predictions and restricted teacher logits are enough to replay the results offline. No teacher installation is needed after the Python dependencies are available. Tested with CPython 3.12.12, NumPy 1.26.4 and PyTorch 2.8.0+cpu on x86-64 Linux.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install numpy==1.26.4
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.8.0
python certificate.py
python verify.py --full
```

The certificate checks rational inequalities for all eight transition rows and exercises 4,096 random combs through 150 steps. The full audit replays 3,948 validation-selected fit records. The repeated parity analysis intentionally reuses some fits from the original grid. These counts describe computation and are not independent replications. The shorter `python verify.py` samples 45 fits.

## Retrain from the saved teacher outputs

Use a fresh destination so the original measurements remain available. On a multicore Linux host, the example below regenerates the data, tunes, trains, scores, benchmarks and checks the fits. Change WORKERS to suit the CPU and memory. Each fit uses one PyTorch thread. The code uses Linux fork workers for numerical jobs.

```bash
tmp=$(mktemp -d)
mkdir -p "$tmp/results"
cp *.py reproduce.sh "$tmp"
cp results/teacher.npz results/probes.npz "$tmp/results"
WORKERS=8 bash "$tmp/reproduce.sh"
```

The training script reuses a saved learning-rate sweep when its JSON already exists. The fresh-directory procedure avoids that reuse. Timing varies by machine. Very small numerical changes may alter optimization across PyTorch builds. `paper.py` renders the archived working paper with ReportLab 5.1.3 and the Liberation font family. Pass an output path as its argument and set LIBERATION_DIR if the fonts are outside /usr/share/fonts/liberation. The prose and several summary numbers refer to the archived run.

## Optional local Qwen4 capture

The checkpoint identifies itself as Qwen4-35B-A3B. The local mixed quantization file was named Qwen4-35B-A3B-XL-dense-q5_K.gguf, reported as Q4_K Medium, 33.13 GiB, 5.05 bits per weight. The model weights are excluded. The build used llama.cpp revision `8b8de44c287ae2390adbb7a6d7e251f514602c43`, shared libraries under build-vulkan/bin, a C++17 compiler and Radeon 8060S Vulkan. Set LLAMA_SRC and QWEN_GGUF to absolute paths. Work in a copy to preserve the original outputs.

```bash
python programs.py
python probes.py
bash capture.sh
python logits.py
python teacher_eval.py
bash capture.sh probes probes
python repair.py
```

The prompt is Python text ending in a print statement and a comment requesting its output. The teacher receives text while the students receive parsed nodes. Scores are last-position logits restricted to one-token digits, using 1 and 2 for binary programs and 0 through 4 for arithmetic. No generated reasoning or chat template. Batches pack eight separate sequences with right padding after the measured position. The archive maps rows to teacher IDs and token counts. Changing prompt or quantization can change teacher results. The independent Qwen CLI design reviewer was separate from this checkpoint and contributed no labels.

## Files and conventions

* `programs.py` generates trees and checks them against Python. Train draws are disjoint ordered samples. A pair comprises adjacent rows. `cohorts.json` lists half-open intervals, hashes and commutative overlap. `route.json`, `extrema.json` and `residue.json` each store the split name, tree and label. A leaf is a zero-based integer. An internal node is [operator, left, right].
* `model.py`, `train.py` and `stability.py` implement the continuous students, tuning, distillation and fresh starts. `stats.py` computes strict, individual, unconditioned and canonical-disjoint metrics plus the paired bootstrap. `summary_exact.csv` and `contrast_exact.csv` in results are the primary readouts. V selects E or F using only validation cross-entropy. H uses ordered Möbius composition. R reverses its inputs.
* `parity.py` builds the new 16-leaf path sweep, enumerates Boolean tables and fits continuous students and G. G uses two sigmoid gates, fixed bipolar leaves and a fixed readout. `route_stats.py` scores the sweep. `boost.py` changes the sampling weight of a single distinguishing pair. The quartets are ordered by four hops, swapped four hops, five hops, swapped five hops.
* `finite.py`, `extra.py` and `mixed.py` implement categorical D. In the first 48 rows of results/finite.csv the model on row index 7 is the highlighted run. The two logits in each row are converted by softmax. No intermediate states are supervised. `certificate.py` bounds the exact probability from the saved binary32 parameters.
* `probes.py`, `decoder.py` and `repair.py` test permutation constraints. A full table is visible in each teacher prompt for this follow-up. The decoder only receives coordinates and logits for 20 of 25 entries. The eight Latin grammars are relabeled addition tables. The eight other grammars have shuffled rows. The gated decoder compares minimum disagreement counts, then maximizes summed logits under the chosen constraint. Check results/cells.csv, results/transfer.csv and results/decoded.json for all controls.
* `timings.py` measures inference on precompiled batched graphs without shared subtrees. Training wall times in seconds include checkpoint evaluation. Score CSV files store fractions. The site and paper generally display percentages. The primary deep contrast uses percentage points in the paper.
* `web_data.py` generates the static demo subset and the 16 corrections of known arithmetic mistakes. Correcting a cell there uses the true answer. This is separate from constrained decoding. The 3D diagram redraws the same abstract tree around the currently selected path. The dim nodes represent the unused branches. The animation uses computed geometry and saved answers. No inference service is required.

To run the public replay locally, open demo/index.html or run `python -m http.server 8000 --bind 127.0.0.1 --directory demo`. The paper link expects a copy of the PDF at demo/paper.pdf. All fonts are local with their licenses. The public deployment is a self-contained directory on the repository’s GitHub Pages branch.
