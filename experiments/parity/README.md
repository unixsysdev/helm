# The Parity Trap

[Interactive experiment](https://unixsysdev.github.io/helm/parity/) · [Current working paper](../../papers/The-Parity-Trap.pdf) · [Sinorom](https://sinorom.ro/)

The [512 individual answers](demo/routing-answers.csv) reproduce the opening result for draw 0, seed 307. Each row gives the executable routing expression, correct bit and saved prediction. The 256 programs at each length form 128 swap pairs. Run `python web_data.py` to regenerate the CSV and check all 512 answers.

## Revision 2 · chance, nonbinary routing and the first exception

[Try the chance controls](https://unixsysdev.github.io/helm/parity/#chance) · [Step through the first exception](https://unixsysdev.github.io/helm/parity/#limits) · [Compare repairs](https://unixsysdev.github.io/helm/parity/#teaching) · [Archived revision 1](../../papers/The-Parity-Trap-v1.pdf)

The binary counterexample scores 50% on equal numbers of even and odd paths. A uniform guesser has the same expected item accuracy. The conditional predictions differ. On new controlled trees of height 15, every binary answer matched the learned flip rule. The model was also severely miscalibrated. It lost 3.248 bits per answer on paths 1–12 compared with one bit for a uniform guess.

Among ordinary fits, 50 of 144 three-symbol models followed a three-cycle on the entire fresh battery. Four-symbol training missed the primary prediction, with zero four-cycles out of 144. A schedule control yielded one verified four-cycle. Ordinary five-symbol training yielded none. Read [the local design](chance_plan.md), [later controls](followup_chance.md), and pages 8–11 of the [working paper](../../papers/The-Parity-Trap-v2.pdf) for denominators and limits.

| Selected model | Alphabet | Training schedule | Guaranteed agreement with the shortcut | Shortest exception |
|---|---:|---|---:|---:|
| Original, draw 0 seed 307 | 2 | 4-hop, validation selected | 1–580 | 581 |
| Draw 0 seed 2002 | 3 | 3-hop, final step | 1–100 | 101 |
| Draw 3 seed 2001 | 4 | 4-hop, repeated four long pairs first | 1–12 | 13 |

These thresholds are per-model results in exact arithmetic on the saved logits. They describe the first possible **departure from the shortcut**, which may restore the correct task answer. The first-bad paths specify a leaf followed by [operator, sibling symbol] steps in bottom-up order. Operator 0 wraps the current state on the left, operator 1 on the right. Every step attaches one real leaf as a sibling. The [full traces](results/chance/certificates.json) include integer lower bounds on probabilities, scaled by the indicated denominator.

### Audit or reproduce the revision

Use the CPU environment below. For an audit of the published files, run the three commands from this directory.

```bash
sha256sum --check --quiet SHA256SUMS
python chance_verify.py --full
python chance_audit.py
```

The first Python command rebuilds the trees and replays all 8,304 new records, including 96 untrained controls. It cross-checks the three paths with 80-digit arithmetic and the original PyTorch transition kernel. The second recomputes the all-tree bounds using a different exponential enclosure and a finer grid. The geometric search logic is shared. These are computational checks of this proof, not an external peer review.

To retrain the revision alone, start with the original categorical weights and the original test trees. The output is written to a fresh directory. Set WORKERS to suit the CPU.

```bash
tmp=$(mktemp -d)
mkdir -p "$tmp/results"
cp *.py replay_chance.sh parity.json "$tmp"
cp results/finite.npz "$tmp/results"
WORKERS=8 bash "$tmp/replay_chance.sh"
```

The original fit file is used only to replay the frozen binary example. All other student weights are trained from fresh initializations or explicitly labeled untrained. The full reproduction script below runs both revisions. The demo reads saved metrics, without uploading inputs or running any model.

### Files added in revision 2

* `chance_data.py` generates duplicate-free ordered pairs. Test program order is 15 × 120 × 2 controlled programs, then 15 × 32 × K single-leaf interventions, then 1,024 random programs. Controlled paths use different labels, with all ordered distinct pairs balanced at every length. A program's selected length may be much shorter than the full tree.
* `chance_fit.py` and `chance_stats.py` implement the fixed-budget comparison and permutation checks. See [summary](results/chance/summary.csv), [all runs](results/chance/runs.csv), [differences](results/chance/effects.csv) and [original example](results/chance/original.csv). A strong cycle must have all 2K² local decisions and every tested prediction consistent with one full K-cycle compatible with the training length. The permutation column lists images of 0 through K−1 in order. Preserve leading zeros as text. The witnesses CSV uses the simpler minimum-row product bound capped at 150. The separate certificates use the stronger exhaustive method.
* `chance_control.py` tests the short-path curriculum on fresh data and seeds. See [the controls](results/chance/control_summary.csv). The wrong-label intervention supplies a shifted answer on every one-hop example. It forces a failure mode and must be distinguished from spontaneous learning. The 100% result uses strong supervision, covering every off-diagonal transition. `chance_bridge.py` repeats the comparison without one-hop evidence. See [those results](results/chance/bridge_summary.csv).
* `chance_proof.py` bounds all possible selected paths. Binary and ternary cases use convex hulls with a conservative rounding allowance. The four-symbol case uses lower bounds on target-minus-rival margins, branching over the remaining matrix choices whenever the relaxation is inconclusive. The beam search only finds a candidate failing path. It plays no role in excluding shorter failures. Every exceptional output is certified against **all** rival symbols by allowing every bit of unassigned probability mass to favor the strongest rival.
* `chance_web.py` rebuilds demo/cycles.js. The plots cover an integer number of complete cycles (1–12) and report the three chosen examples. Summary tables include every model and average scores over 1–15. All confidence intervals condition on the fixed test set, with draws and seeds resampled as crossed factors.

## Original study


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
cp *.py reproduce.sh replay_chance.sh "$tmp"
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
