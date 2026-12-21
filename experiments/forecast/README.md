# Failure Forecast · HELM Study 03

[Try the interactive study](https://unixsysdev.github.io/helm/forecast/) · [Working paper](../../papers/Failure-Forecast.pdf) · [sinorom.ro](https://sinorom.ro/)

Which of two questions about the same Python program will a model get wrong? We saved our pre-call predictions in two Git checkpoints before evaluating their respective deep queries. This branch carries the scored outcomes, activation experiments and static replay.

**The main result is a limit.** On five eligible Qwen4 families, the learned predictor called 360 of 429 split decisions. The simple rule that picks the longer chain got the equivalent of 357 after giving half credit to ties. In a tougher follow-up, the two ranked 67.2% and 67.0% correctly. Equal-depth accuracy was statistically compatible with chance. Removing irrelevant lines changed the model’s actual accuracy from 58.5% to 71.8% with 281 fixes and 90 regressions. Copying drove most of the net gain.

## Revision 2 · selective repair

[Explore the new test](https://unixsysdev.github.io/helm/forecast/#policy) · [Frozen forecasts](https://github.com/unixsysdev/helm/tree/adb2e8713e0d2bd9209ca7589310a85c510e7d61/experiments/forecast) · [Plan](repair_plan.md) · [First edition](../../papers/Failure-Forecast-v1.pdf)

Which 960 of 1,920 fresh questions should we trim? Using the first edition’s observations for training, we predicted both error risk and the net benefit of shortening each input. A fix counts +1, a regression −1. Both policies use the same source features. The two versions were scored separately for every fresh question. We selected neither model nor task using these results.

| Qwen4 on five familiar tasks | Edits | Fixed | Broken | Correct | Accuracy | Input tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 0 | 0 | 0 | 910 | 47.40% | 212,736 |
| Error risk | 960 | 313 | 72 | 1,151 | 59.95% | 160,364 |
| Expected gain | 960 | 355 | 50 | 1,215 | 63.28% | 159,351 |
| Always trim | 1,920 | 502 | 134 | 1,278 | 66.56% | 86,712 |

The primary contrast was +3.33 percentage points [1.98, 4.64]. This cleared the frozen threshold. Always trimming was more accurate than either half-budget rule and used fewer tokens. With no quota, [trimming on any positive estimate](results/repair_positive.csv) led trimming all by four answers (+0.21 points [−0.10, 0.52]). On 768 questions from two new operations the comparison with risk reversed to −1.30 points [−2.60, −0.13]. Qwen3 results are descriptive because only copying passed its earlier reasoning screen.

**Where the advantage came from.** In an exploratory swap, using the gain rule’s task counts with the risk rule’s ordering recovered 60 of the 64 extra correct answers. Swapping in the opposite order gave a different intermediate result. Averaging over both orders attributes 55 to allocating edits across tasks and nine to ranking within tasks. This is a decomposition of the measured policy difference. Neither component identifies a mechanism inside a language model.

* [All pre-call scores](results/repair_forecasts.csv), [immutable input hashes](results/repair_lock.json), [paired choices](results/repair_observed.csv), [policy results](results/repair_policies.csv) and [paired intervals](results/repair_contrasts.csv).
* [Calibration](results/repair_calibration.csv) uses bin −1 for the entire pool and bins 0–9 for probability deciles of fixed width. [Allocation](results/repair_allocation.csv) includes expected corrections at the same task counts under random within-task selection. [Swap analysis](results/repair_swap.csv) crosses task allocation with item ranking. [Batch sensitivity](results/repair_batch.csv) checks 224 programs selected without looking at outcomes. The batch comparison changes both batch size and the surrounding prompts.
* Program and side indices start at zero. Each row of repair.json gives two questions. Each NPZ logit array has dimensions 2,688 × 2 × 4 in program and side order, original then trimmed, digits zero through three. Token counts are unpadded. Both versions are available for offline scoring. The confidence rule would require an additional original call on edited items. Budget refers to edit count.
* The new generators and selectors are in repair_inputs.py and repair_policy.py. Regenerate the entire analysis with the replay command below, or run `bash repair_replay.sh` for this extension only. `python repair_audit.py` checks the saved forecasts and explorer without writing results. The SHA-256 manifest covers the shipped copy. Numerical variation is possible on different hardware.
* To recollect the new observations, copy this directory to a fresh destination, omitting only results/q4_repair.npz, results/q3_repair.npz and results/repair_batch.npz. Keep the original training files, published lock and other observations. With the local model environment below, run `bash repair_run.sh q4`, `bash repair_run.sh q3`, `bash repair_batch.sh`, then `bash repair_replay.sh` there. The first call compiles the helper used by the batch test. The first edition’s recapture.sh remains specific to that earlier collection. A fresh capture can change answers. Retain the published record for comparison.

## Evidence trail

* [First forecast checkpoint](https://github.com/unixsysdev/helm/tree/31251436e34adb3f3124d8a5415b6d1d54b290ca/experiments/forecast) holds 2,016 risk predictions for each of five methods on each of three checkpoints. Read [screening](plan.md), [analysis criteria](analysis_plan.md), [secondary questions](followups.md), [input hashes](results/lock.json), [forecasts](results/forecasts.csv) and [outcomes](results/outcomes.csv). The direct lookup task is a separate control. Qwen3.5 failed the six reasoning screens. Qwen3 passed copying only.
* [Second forecast checkpoint](https://github.com/unixsysdev/helm/tree/6e323241cd6a6cf3c39d9c3b7e316471d488fd13/experiments/forecast) adds 1,560 Qwen4 predictions. It follows the original analysis. Read the [stress plan](stress_plan.md), [forecasts](results/stress_forecasts.csv), [challenge results](results/challenge.csv) and [item outcomes](results/stress_outcomes.csv). The simple depth comparison was introduced after the first results.
* [Source edits](results/rewrite_summary.csv), [fixed-budget evaluations](results/policies.csv), [recency check](results/placement.csv), [four-head swap](results/patch_summary.csv), [fresh swap](results/patch_repeat_summary.csv), [probe comparison](results/probe_summary.csv) and [batch sensitivity](results/batch_sensitivity.csv) are complementary tests. The last-line swap, batch controls and added replication are exploratory.
* Program indices refer to the zero-based row of test.json or stress.json. Side 0 and side 1 choose the corresponding variable in asks. The two questions share all assignments. The reference checks were used to balance generated inputs. The forecaster fits on calibration labels and prior model outcomes only. Predictions are time-ordered local records, without independent preregistration or peer review.

## Replay without the language models

Use CPython 3.12.12 on Linux, NumPy 1.26.4, SciPy 1.13.1 and scikit-learn 1.6.1. No model or internet connection is needed for the score audit after installing dependencies. From this directory run

```bash
sha256sum --quiet -c SHA256SUMS
python -m pip install numpy==1.26.4 scipy==1.13.1 scikit-learn==1.6.1
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python verify.py --browser
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python repair_audit.py
```

To recompute tables in a separate directory, run

```bash
tmp=$(mktemp -d)
cp -r . "$tmp/"
bash "$tmp/replay.sh"
```

The replay checks all three forecast manifests, re-creates the inputs, recomputes probabilities from calibration logits and tests the browser data. It uses saved model observations for all treatment and intervention analyses. The last-position copy states permit probe refitting with the CPU PyTorch build via `python probes.py` and `python layer_control.py`. The paper is generated by `python paper.py output.pdf` with ReportLab 5.1.3 and Liberation fonts. Set LIBERATION_DIR if necessary. Prose and examples describe the archived run and should be rechecked for any new experiment.

## Recollect observations locally

Weights are excluded. [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca) uses a local Transformers directory. The other checkpoints are the Qwen3.5-0.8B-Q8_0 and Qwen4-35B-A3B-XL-dense-q5_K GGUF files identified by local metadata. Check [Transformers hashes](q3_model.sha256) and [GGUF hashes](gguf.sha256). The run used PyTorch 2.8.0+cpu, Transformers 4.52.3 and the local llama.cpp build at commit 8b8de44c287ae2390adbb7a6d7e251f514602c43, with Vulkan shared libraries in build-vulkan/bin. Hardware was a Ryzen AI MAX+ 395 with Radeon 8060S integrated graphics. Use absolute environment paths for MODEL_Q3, MODEL_Q35, MODEL_Q4 and LLAMA_SRC. The first is a directory and the next two are files. Set THREADS=11 for the main CPU run. Then run `bash recapture.sh /absolute/path/to/new-directory` with a fresh destination. The full workflow uses the local model files and needs no listening socket.

Other hardware and batch arrangements may change outputs. The published verifier checks the specific archived totals. On a new capture, a different observation can fail that regression check. Preserve both records and report any discrepancy. The reference site, manuscript and eligibility decisions describe this experiment. Keep experimental replicas separate from the published results.

## What the tests measure

The scoring target is the maximum of four legal next-token digit logits, not an unrestricted completion. The prompt ends in a Python output comment. No natural-language reasoning trace is generated. L uses task and length. R adds final assignment position. T adds character n-grams. P adds the dependency path. The transfer variant fits without the task it scores. C calibrates the model’s final digit confidence after inference.

All risk columns are probabilities. The primary ranking denominator is programs where exactly one response fails. Scores for both-right and both-wrong programs are included in Brier loss and individual AUROC. The interactive opening draws only from the split subset. The outcome grid includes all 720 eligible programs. Intervals use 10,000 paired resamples of whole programs within design cells. No correction for exploratory comparisons is implied.

The selected intervention sites are zero-indexed heads before attention output projection at the last prompt position. Calibration gradients select sites. The paired donor differs only at the queried variable. A replay of this experiment shows a causal shift in a specific margin on copying, without establishing a full mechanism. Neither the heads nor the probe results were measured on Qwen4.

All demo data are static. Open demo/index.html or serve the folder locally with `python -m http.server 8000 --bind 127.0.0.1 --directory demo`. The fonts and license notices are included. The two earlier studies stay on [parity-trap](https://github.com/unixsysdev/helm/tree/parity-trap) and [curvature-lab](https://github.com/unixsysdev/helm/tree/curvature-lab).
