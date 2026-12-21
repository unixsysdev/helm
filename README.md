# Competing Computations

**HELM 04** · Curvature Lab, a Sinorom project · [sinorom.ro](https://sinorom.ro/)

[Move the shortcut](https://unixsysdev.github.io/helm/competition/) · [Change only a comment](https://unixsysdev.github.io/helm/competition/#comments) · [Paper](papers/Competing-Computations.pdf) · [Code and all results](experiments/competition/)

Three variable chains, one print statement. Changing a rival reference left every Python value unchanged. On the primary test Qwen4 picked the shortcut rival 378 times and the other rival 104 times out of 576 trials. Qwen3 showed little directional preference. A fresh test also found that the name in a Python comment can redirect Qwen4’s answer.

The [frozen inputs](https://github.com/unixsysdev/helm/tree/4a029262f0606a41de4bd9a9cc59ed007ecc740b/experiments/competition) and [separate follow-up](https://github.com/unixsysdev/helm/tree/591033d99cf4e56c1e007058b77adcd6d7413a46/experiments/competition) preserve the design timeline. The results are specific to these generated programs and model checkpoints. All inference ran locally. The public demo uses recorded scores.

---

# Failure Forecast

[Interactive demo](https://unixsysdev.github.io/helm/forecast/) · [Working paper](papers/Failure-Forecast.pdf) · [Code, predictions and audit](experiments/forecast/) · [sinorom.ro](https://sinorom.ro/)

**HELM Study 03** · Curvature Lab, a Sinorom project

**Revision 2 · [Selective repair](https://unixsysdev.github.io/helm/forecast/#policy).** With 960 edits for 1,920 fresh questions, predicting the benefit of trimming earned 64 more correct Qwen4 answers than predicting error risk. Most of the difference came from how edits were divided among tasks. Trimming every question was still more accurate and used fewer tokens. The advantage over risk reversed on two new operations. [Frozen predictions](https://github.com/unixsysdev/helm/tree/adb2e8713e0d2bd9209ca7589310a85c510e7d61/experiments/forecast) · [Protocol](experiments/forecast/repair_plan.md) · [First edition](papers/Failure-Forecast-v1.pdf)

In the first edition we published two sets of predictions before running the corresponding questions through local Qwen checkpoints. On Qwen4, a source-only predictor identified the failure in 360 of 429 programs with one wrong answer. Choosing the longer variable chain nearly matched it. On a harder second test the scores were 67.2% and 67.0%. The evidence for predicting errors beyond dependency depth remains weak.

The demo lets you choose which print statement fails, inspect the 720-program grid, and compare code rewrites that corrected 281 answers and broke 90. A separate Qwen3 experiment tests the influence of four attention heads.

[Initial forecast](https://github.com/unixsysdev/helm/tree/31251436e34adb3f3124d8a5415b6d1d54b290ca/experiments/forecast) · [Second forecast](https://github.com/unixsysdev/helm/tree/6e323241cd6a6cf3c39d9c3b7e316471d488fd13/experiments/forecast)

---

# The Parity Trap

[Open the interactive study](https://unixsysdev.github.io/helm/parity/) · [Read the paper](papers/The-Parity-Trap.pdf) · [Run the audit](experiments/parity/) · [sinorom.ro](https://sinorom.ro/)

**HELM, study 02** · Curvature Lab, a Sinorom project

One 16-parameter model got every one of 256 answers right on 12-hop paths and every answer wrong on 13-hop paths. Its learned rule flipped the selected bit at every step. Training on four-hop routes hid the mistake.

[Revision 2](https://unixsysdev.github.io/helm/parity/#chance) tests the chance explanation. The selected binary model averaged 50%, yet the learned rule predicted each error. On independent test programs, 50 of 144 three-symbol fits followed a three-cycle everywhere. Ordinary four-symbol training missed our prediction. A separate schedule yielded one four-cycle.

The [interactive proof](https://unixsysdev.github.io/helm/parity/#limits) shows the first possible departure from each selected model’s shortcut at 581, 101 or 13 steps. A separate [repair experiment](https://unixsysdev.github.io/helm/parity/#teaching) shows why the type of supervision matters. The original hyperbolic comparison missed the threshold for an efficiency gain.

This branch keeps the earlier project below. The [default research branch](https://github.com/unixsysdev/helm/tree/curvature-lab) and [retrieval demo](https://unixsysdev.github.io/helm/) remain available.

---

# Curvature Lab

[A Sinorom Project](https://sinorom.ro/) · [Earlier interactive demonstration](https://unixsysdev.github.io/helm/) · [Research code and methods](experiments/curvature_lab/)

Curvature Lab studies how distance geometry affects knowledge transfer and nearest-neighbor retrieval. The experiment fits small text encoders against relationships learned by frozen Qwen3 and MiniLM teachers. It compares Euclidean and hyperbolic training, measures the effect of radius, and audits records that have no feature coverage.

## [Zero vectors in hyperbolic retrieval](papers/Sinorom-Origin-Study-v2.pdf)

**Sinorom working paper · Revision 2 · 21 December 2026 · 13 pages**

What happens when a search index gets better at finding the wrong neighbors? In our Stack Overflow experiment, 13 of 16,015 titles had no words in the encoder’s vocabulary. Those titles mapped to zero vectors and filled 93.4% of the top-ten slots in exact hyperbolic search.

Page 7 shows what happened when we increased the search budget in HNSW. Recall of exact neighbors rose from 45.3% to 78.8%, while the share of results with the right topic fell from 45.8% to 27.3%. The paper reports the controls, the limits of this result and the original training hypothesis that failed.

## Run the offline example

With Python 3.12 and NumPy installed, run the origin audit on a small synthetic gallery.

```bash
python experiments/curvature_lab/audit.py
```

The example requires no model or network connection. To reproduce the CPU experiments, use the [setup guide, tests and data sources](experiments/curvature_lab/README.md). Those experiments have their own Python dependencies and download pinned public inputs.

## Original HELM work

The [H-MICE architecture and training guide](H-MICE.md) documents the existing transformer implementation. Its code remains at the repository root. The [h-mice](https://github.com/unixsysdev/helm/tree/h-mice) and [h200-optimizations](https://github.com/unixsysdev/helm/tree/h200-optimizations) branches preserve the earlier work. The recorded demonstration is maintained separately on the [gh-pages branch](https://github.com/unixsysdev/helm/tree/gh-pages).
