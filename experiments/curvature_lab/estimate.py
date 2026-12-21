"""Only NumPy and the per-query hits are needed. All intervals condition on these corpora."""

import csv
import sys
from pathlib import Path

import numpy as np

from config import SEEDS

ROOT = Path(__file__).resolve().parent
R = ROOT / "results"
SETS = ["clinc", "bank", "mass"]
TEACHERS = ["qwen", "mini"]
PREFIX = ""
if "stack" in sys.argv:
    SETS = ["stack"]
    PREFIX = "stack-"


def write(name, keys, items):
    name = PREFIX + name
    with (R / f"{name}.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(keys.split())
        w.writerows(items)


def main():
    rng = np.random.default_rng(34922)
    ns = 10000
    seedw = rng.multinomial(10, np.full(10, 0.1), ns) / 10
    rows = []
    seeds = []
    byintent = []
    effects = []
    scores = {}
    boots = {}
    for ds in SETS:
        f = np.load(R / f"{ds}.npz")
        unique, ids = np.unique(f["labels"], return_inverse=True)
        den = np.bincount(ids)
        g = len(unique)
        weights = rng.multinomial(g, np.full(g, 1 / g), ns) / g
        methods = sorted({k.split(".")[1] for k in f.files if k.endswith(".hit")})
        for m in TEACHERS:
            for arm in methods:
                stats = []
                for met in ("hit", "overlap"):
                    a = f[f"{m}.{arm}.{met}"].astype(float) * 10
                    assert a.shape == (10, len(ids)) and a.min() >= 0 and a.max() <= 100
                    item = (
                        np.stack([np.bincount(ids, weights=x, minlength=g) for x in a])
                        / den
                    )
                    stats.append(item.mean())
                    if met == "hit":
                        scores[ds, m, arm] = item.mean()
                        boots[ds, m, arm] = np.einsum("ij,ij->i", seedw @ item, weights)
                        for j, v in enumerate(item.mean(1)):
                            seeds.append([ds, m, arm, SEEDS[j], v])
                        for j, v in enumerate(item.mean(0)):
                            byintent.append([ds, m, arm, unique[j], den[j], v])
                        micro = a.mean()
                rows.append([ds, m, arm, *stats, micro])
        f.close()
    pairs = [
        ("hyp", "flat"),
        ("hyp", "shell"),
        ("hyp", "pair"),
        ("hyp", "unit"),
        ("hyp", "switched"),
        ("flat", "shuffle"),
        ("flat", "tfidf"),
        ("hyp", "tfidf"),
        ("hyp", "svd"),
        ("hyp", "shuffle"),
        ("hyp", "random"),
        ("teacher", "length"),
        ("teacher", "tfidf"),
        ("hyp64", "flat64"),
        ("hyp64", "shell64"),
        ("hyp64", "pair64"),
        ("hypcos", "flatcos"),
        ("hypcos", "shellcos"),
        ("hypcos", "paircos"),
        ("hyp64", "hyp"),
    ]
    pairs += [
        ("unit", "unit_shuffle"),
        ("unit", "tfidf"),
        ("unit", "teacher"),
        ("unit", "svd"),
        ("hyp", "weighted"),
        ("weighted", "flat"),
        ("hyp", "cos"),
        ("switched", "h_gallery"),
        ("switched", "h_query"),
        ("hyp", "e_gallery"),
        ("hyp", "e_query"),
        ("unit", "cos"),
        ("hyp", "hyp64"),
        ("hyp", "hypcos"),
    ]
    for a in ("switched", "hyp", "flat", "pair", "shell"):
        pairs += [(a + "_removed", a + "_randomdel"), (a + "_removed", a)]
    pairs += [
        ("unit", "tfidf_cos"),
        ("unit", "char_cos"),
        ("unit", "char_unit"),
        ("char_hyp", "char_switched"),
        ("char_unit", "char_hyp"),
        ("hyp", "char_hyp"),
        ("hyp", "tfidf_cos"),
    ]
    pairs += [
        (k, "flat")
        for k in [
            "unit",
            "shell",
            "pair",
            "svd",
            "tfidf",
            "random",
            "length",
            "teacher",
        ]
    ]
    allmeans = []
    for d in ["all", *SETS]:
        for t in ["all", *TEACHERS]:
            cells = [
                (ds, m)
                for ds in SETS
                for m in TEACHERS
                if d in ("all", ds) and t in ("all", m)
            ]

            def avg(k, dic):
                return np.mean([dic[ds, m, k] for ds, m in cells], axis=0)

            for arm in methods:
                allmeans.append(
                    [
                        d,
                        t,
                        arm,
                        avg(arm, scores),
                        *np.quantile(avg(arm, boots), [0.025, 0.975]),
                    ]
                )
            for a, b in pairs:
                if a not in methods or b not in methods:
                    raise KeyError(f"Missing comparison {a} versus {b}")
                z = avg(a, boots) - avg(b, boots)
                effects.append(
                    [
                        d,
                        t,
                        a,
                        b,
                        avg(a, scores) - avg(b, scores),
                        *np.quantile(z, [0.025, 0.975]),
                    ]
                )
    write(
        "performance", "data teacher arm precision10 overlap10 micro_precision10", rows
    )
    write("estimates", "data teacher arm macro_pct lo hi", allmeans)
    write("seeds", "data teacher arm seed macro_pct", seeds)
    write("intents", "data teacher arm intent_id test_queries precision10", byintent)
    write("effects", "data teacher A B delta_pp lo hi", effects)
    print(
        "All-split macro estimates",
        [(a, round(s, 3)) for d, t, a, s, *_ in allmeans if d == t == "all"],
    )
    print(
        "Primary contrasts",
        [
            tuple(round(v, 3) if isinstance(v, float) else v for v in x)
            for x in effects[:5]
        ],
    )


if __name__ == "__main__":
    main()
