# Curvature Lab

[A Sinorom Project](https://sinorom.ro/) · [Earlier interactive demonstration](https://unixsysdev.github.io/helm/) · [Research code and methods](experiments/curvature_lab/)

Curvature Lab studies how distance geometry affects knowledge transfer and nearest-neighbor retrieval. The experiment fits small text encoders against relationships learned by frozen Qwen3 and MiniLM teachers. It compares Euclidean and hyperbolic training, measures the effect of radius, and audits records that have no feature coverage.

## Run the offline example

With Python 3.12 and NumPy installed, run the origin audit on a small synthetic gallery.

```bash
python experiments/curvature_lab/audit.py
```

The example requires no model or network connection. To reproduce the CPU experiments, use the [setup guide, tests and data sources](experiments/curvature_lab/README.md). Those experiments have their own Python dependencies and download pinned public inputs.

## Original HELM work

The [H-MICE architecture and training guide](H-MICE.md) documents the existing transformer implementation. Its code remains at the repository root. The [h-mice](https://github.com/unixsysdev/helm/tree/h-mice) and [h200-optimizations](https://github.com/unixsysdev/helm/tree/h200-optimizations) branches preserve the earlier work. The recorded demonstration is maintained separately on the [gh-pages branch](https://github.com/unixsysdev/helm/tree/gh-pages).
