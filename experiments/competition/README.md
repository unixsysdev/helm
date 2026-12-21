# Competing Computations · HELM 04

Curvature Lab · [sinorom.ro](https://sinorom.ro/) · [Interactive experiment](https://unixsysdev.github.io/helm/competition/) · [Paper](../../papers/Competing-Computations.pdf) · [Earlier study](https://unixsysdev.github.io/helm/forecast/)

A Python program carries three digits along three chains. The print statement asks for the end of one chain. Can changing an irrelevant reference pull the answer toward a different chain?

**The largest effect was specific to the Qwen4 checkpoint.** On 576 target queries it chose the shortcut rival 378 times and the other rival 104 times. The 47.57-point difference [41.32, 53.65] met our frozen criterion. Qwen3 scored +1.39 [−1.56, 4.34]. A comment naming a rival root was also enough to shift Qwen4’s choices.

| Qwen4 copy intervention | Rival preference in points | Target accuracy |
| --- | ---: | ---: |
| Five steps on every path | No designated rival | 29.17% |
| One step | +47.57 | 16.15% |
| Unused shortcut, matched token counts | +39.41 | 20.66% |
| Two steps | +53.82 | 14.93% |
| Comment only | +37.33 | 18.58% |
| Target alone | No rival | 100.00% |

For each pair we subtract the frequency of selecting the other rival from the frequency of selecting the designated rival. Each master layout includes a mirror that exchanges rival digits. Bootstrap draws keep the layout, its mirrors and all questions together. The experiment distinguishes sensitivity to an irrelevant reference from ordinary accuracy. It cannot separate every combination of name repetition, location and graph structure.

**Fresh comment check.** All executable syntax trees stayed the same within each of 144 fresh layouts. A late rival name produced +36.11 points [29.17, 43.40]. Naming the correct starting variable gave 86 correct choices, versus 50 for an unused name and 52 with no added comment. Choosing that correct cue requires knowing the relevant path.

**A contrast with limits.** Subtracting the average digit scores across three queries increased Qwen4 accuracy on distinct copying answers from 46.35% to 64.24%. When all three answers matched it collapsed from 99.65% to 34.72%. The readout requires three queries and cannot serve as a general correction.

## Record

* [Original design](https://github.com/unixsysdev/helm/tree/1bed82c2fdf3e5b2c31ee96b69b10c56e3b4fc13/experiments/competition) and [preflight correction](https://github.com/unixsysdev/helm/tree/4a029262f0606a41de4bd9a9cc59ed007ecc740b/experiments/competition) record the frozen plan before inference. The token check stopped the first attempt before the first forward pass. We spaced operators in the reflection control only. Both tokenizers then passed the histogram checks.
* [Follow-up design](https://github.com/unixsysdev/helm/tree/591033d99cf4e56c1e007058b77adcd6d7413a46/experiments/competition) records the first Qwen4 observations and the separate comment test before collecting its answers. This was an exploratory follow-up. Neither Git record constitutes external preregistration or peer review.
* [All model choices and logits](results/observed.csv), [paired statistics](results/summary.csv), [comment choices](results/comment_choices.csv), [comment contrasts](results/comment_summary.csv), [head swaps](results/heads.csv) and [tie sensitivity](results/ties.csv). CSV indices start at zero. The web replay starts at one. Replay 004 corresponds to row 3. Comment case 008 corresponds to layout 7.
* Layout digits are in T, X, Y order. The names string gives those three identifiers at each of six rounds. Order arrays give the sequence of assignments in each round. The main NPZ score shape is 480 × 14 × 4. See ORDER and MODES in designs.py. A suffix on liveXX through liveYY specifies the queried endpoint after the shortcut lane. The default query is T. The comments NPZ has 144 × 14 × 4 scores in comments.py order. Unrestricted −1 means a top token outside 0–3. The four-digit scores use the lowest index at exact ties.
* The head swap has 288 bodies × 2 rival shortcuts × 3 conditions × 4 digits. Each recipient retains the same target as its donor. The sites and comparison heads are the ones [selected in the earlier experiment](https://github.com/unixsysdev/helm/blob/4e78fc0cc6bd8ba8983594187855f5c9132abc1b/experiments/forecast/results/heads.csv). All activations in this test came from Qwen3. Model names reflect local checkpoint metadata.

## Reproduce from the archive

Use CPython 3.12.12 and NumPy 1.26.4. No model or internet connection is necessary after installing NumPy. From this directory run

```bash
sha256sum --quiet -c SHA256SUMS
OPENBLAS_NUM_THREADS=1 python verify.py
```

The verifier reconstructs inputs, checks Python behavior and both design locks, recomputes all CSV tables from the saved model observations and compares the static explorer data. Rebuild the paper with ReportLab 5.1.3 and Liberation fonts using `python paper.py output.pdf`. Set LIBERATION_DIR to the font directory if necessary. The narrative and illustrations describe this archived run. The browser replay is self-contained. Open demo/index.html locally.

## Recollect with local weights

Set MODEL_Q4 to the absolute path of the GGUF identified in gguf.sha256 and LLAMA_SRC to llama.cpp at commit 8b8de44c287ae2390adbb7a6d7e251f514602c43, built with Vulkan shared libraries in build-vulkan/bin. Set MODEL_Q3 to a local Transformers directory matching q3_model.sha256. For the smaller model use PyTorch 2.8.0+cpu, Transformers 4.52.3 and THREADS=11. The original host used a Ryzen AI MAX+ 395. The full requirements file also retains dependencies from the earlier project. No weights are distributed.

Run `bash recapture.sh /absolute/path/to/new-folder` for fresh observations in a separate directory. The comment lock binds the original Qwen4 file, so the script verifies the historical record in its own copy before running the precommitted follow-up. The new primary responses remain separate. Rebatching, floating-point precision and hardware can change answers. The audit and paper refer to the distributed observations only.
