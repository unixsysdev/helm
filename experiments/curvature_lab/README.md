# Curvature Lab

[A Sinorom Project](https://sinorom.ro/) · [Earlier interactive demonstration](https://unixsysdev.github.io/helm/)

This experiment asks whether fitting a student with hyperbolic distances helps when its search index uses Euclidean distance. It measures how retrieval responds to vector lengths, a shared-radius approximation and records with no vocabulary coverage. It is separate from the H-MICE training code at the repository root.

## Try the origin audit

Run the following from the directory containing this README. The command needs Python 3.12 and NumPy. It uses synthetic points, makes no network requests and requires no teacher.

```bash
python -m pip install numpy==1.26.4
python audit.py
```

With two arrays of your own, supply one row per item in normal coordinates at the origin of hyperbolic space of curvature −1. Both arrays must have the same number of columns. A coordinate norm is a tangent-space radius, so raw Poincaré ball coordinates need conversion first. This small, exact audit sorts the entire gallery per query. It excludes zero queries and reports any near ties at the cutoff.

```bash
python audit.py --gallery gallery.npy --queries queries.npy -k 10
```

## Run the experiment

Use a fresh virtual environment. The reference environment is x86-64 Linux, CPython 3.12 and CPU PyTorch with bfloat16 support. The local teachers run in separate stages. The reference run used twelve CPU threads for encoding and up to four CPU processes for the numerical comparisons. No inference server or API credentials are required.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python test_lab.py
bash reproduce.sh
```

Set the optional environment variable `CURVATURE_CACHE` to choose another working directory. The first full run uses curl to fetch about 1.3 GB of public model and data files under `../../work/study3`. Reserve several additional GB for intermediate features, gallery indices and Python packages. Pinned file URLs and SHA-256 digests are recorded in [sources.json](sources.json). No code is loaded from the model repositories. The suite needs an internet connection for the downloads only. The pipeline checks input digests and skips completed numerical stages. Clear the appropriate local cache for a fresh fit. The output directories `results/` and `students/` are generated locally. Results can vary with hardware, math libraries and precision. Run in a new checkout to guarantee a clean capture if changing code, packages, data, models or settings.

## Design

1. [Sampling](corpus.py) uses the original in-scope splits for CLINC150, BANKING77 and English MASSIVE. Stack Overflow titles form a separate tag-retrieval test. A deterministic hash assigns about one fifth to test. Exact matches after case folding and whitespace normalization are removed, training first.
2. [Teacher capture](embed.py) uses [Qwen3 Embedding](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) and [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2). The student sees training texts and teacher relations only. Ground-truth labels measure retrieval quality.
3. [Training](train.py) learns a 32-coordinate encoder from word features. All fitted arms share initialization and a schedule. The batch consists of training anchors and sampled training neighbors. The loss matches the teacher’s pairwise squared distances using a scale estimated separately in each batch. Fitting the Lorentz and flat variants uses the same number of parameters.
4. [Scale controls](pair.py), [numerical sensitivity](precise.py), [retrieval controls](hubs.py) and [character features](characters.py) examine alternate explanations. The restricted-vocabulary and character students have different feature coverage. A comparison between them changes multiple factors.
5. [Score packing](score.py) and [estimation](estimate.py) report macro precision at ten, overlap with teacher retrieval and matched bootstrap contrasts. Sampling units are whole test labels within collection and synchronized seeds across conditions and teachers. The estimate conditions on the fitted galleries. The stack-prefixed files are separate. Do not treat each retrieved pair or each seed as an independent test corpus.
6. [Origin diagnostics](origin.py) compare fixed representations before and after removing zero vectors or the same count of nonzero vectors. [Fixed-size controls](replacement.py) retain all labels and vary the radii of former zeros. [Dense checks](dense.py) and [threshold curves](threshold.py) simulate adding placeholder rows at a shared radius. [Mathematical checks](math_checks.py) compare differential identities in double precision.
7. [Export](export.py) trains the unit-normalized character student from the first seed of the Qwen3 run. Each compressed NumPy file holds the weight table, IDF, gallery vectors and labels. [Offline lookup](lookup.py) works without either teacher.

```bash
python lookup.py bank "When will my card arrive?"
```

Classification uses the nearest training examples, so even unrelated input can receive a label. The output is a retrieval diagnostic. No component answers banking questions or provides execution or financial advice.

## Data and background

- [CLINC150, Larson et al.](https://aclanthology.org/D19-1131/) and [source](https://github.com/clinc/oos-eval)
- [BANKING77, Casanueva et al.](https://aclanthology.org/2020.nlp4convai-1.5/) and [source](https://github.com/PolyAI-LDN/task-specific-datasets)
- [MASSIVE, FitzGerald et al.](https://arxiv.org/abs/2204.08582) and [MTEB English subset](https://huggingface.co/datasets/mteb/amazon_massive_intent)
- [Stack Overflow titles, Xu et al.](https://aclanthology.org/W15-1509/) and [source](https://github.com/jacoxu/StackOverflow). We acknowledge Kaggle for making this data available.
- [Relational knowledge distillation](https://arxiv.org/abs/1904.05068), [fixed-radius embeddings](https://arxiv.org/abs/2309.10013) and [nearest-neighbor hubness](https://jmlr.org/papers/v11/radovanovic10a.html)

Consult the source repositories for their model and dataset terms. The [working paper](../../papers/Sinorom-Origin-Study-v2.pdf) includes subsequent experiments on coverage, normalization and approximate search. The scripts here reproduce the original study. External model weights, text corpora and raw result files are excluded.
