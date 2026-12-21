"""Held-out control block for supervision, ordering, and information content."""

import itertools
import json
import multiprocessing as mp
import os
import random
from functools import lru_cache

import numpy as np

from chance_data import (
    anchors,
    build,
    chase,
    compile_trees,
    fingerprint,
    make_pair,
    pack,
    samples,
    test_sets,
)
from chance_fit import OUT, optimize
from chance_stats import crossed, stats
from programs import addresses, key
from repair import save

CONDS = ((4, 4), (5, 5), (5, 4))
CONTROLS = ("fixed", "sparse", "broad", "wrong", "mixed", "long", "one_edge")


def first_examples(k, d, j, known):
    g = random.Random(73540000 + 100 * k + 10 * d + j)
    basic = []
    big = []
    for op in range(2):
        for x, y in itertools.combinations(range(k), 2):
            basic += make_pair([0, 0, 0], (op + 1,), (2 - op,), x, y)
            while True:
                left = build(7, d - 1, k, g)
                t = [op, left, 0] if op else [op, 0, left]
                p = (op + 1,)
                q = g.choice([q for q in addresses(t) if q != p])
                pair = make_pair(t, p, q, x, y)
                keys = {key(t, "route") for t in pair}
                if keys.isdisjoint(known):
                    known.update(keys)
                    big += pair
                    break
    return basic, big


@lru_cache(None)
def controls(k):
    known = {key(t, "route") for t in test_sets(k)}
    tests = test_sets(k, 71700000, known)
    depth, y = np.array([chase(t) for t in tests]).T
    seen = set()
    train = {}
    dig = {"test": fingerprint(tests)}
    for d in [4, 5] if k == 5 else [4]:
        for j in range(6):
            samples(k, d, j, seen)
    for a, d in CONDS:
        if a != k:
            continue
        for j in range(6):
            baseline = samples(k, d, j, seen, 71400000)
            basic, big = first_examples(k, d, j, seen)
            train[d, j] = (pack(baseline), pack(basic), pack(big))
            dig[f"{d}_{j}"] = [fingerprint(s) for s in (baseline, basic, big)]
    return train, compile_trees(tests, k), depth, y, dig


def fit(args):
    k, d, j, seed, arm = args
    train, graph, depth, y, dig = controls(k)
    (x, y0), basic, big = train[d, j]
    x = x.clone()
    labels = y0.clone()
    n = k * (k - 1)
    if arm not in ("fixed", "long"):
        if arm == "sparse":
            n = k
            short = pack(anchors(k))
        elif arm == "one_edge":
            short = big
        else:
            short = basic
        x[: 2 * n], labels[: 2 * n] = short
        if arm == "wrong":
            labels[: 2 * n] = (labels[: 2 * n] + 1) % k
    return optimize(args, x, labels, graph, y, 0 if arm in ("fixed", "mixed") else n)


def summarize():
    f = np.load(OUT / "controls.npz")
    meta = json.loads((OUT / "controls.json").read_text())
    rows = []
    for r, w, p, l in zip(meta, f["weights"], f["pred"], f["log_p"], strict=True):
        rows.append(stats(r, w, p, l, controls(r["k"])[2:4]))
    save("chance/control_runs", rows)
    summary = []
    contrasts = []
    for k, d in CONDS:
        scores = {}
        for arm in CONTROLS:
            group = [r for r in rows if (r["k"], r["d"], r["arm"]) == (k, d, arm)]
            assert len(group) == 144
            scores[arm] = np.array([r["pairs"] for r in group]).reshape(6, 24)
            r = dict(k=k, d=d, arm=arm, n=144)
            for column in ("identity", "hidden", "other", "incompatible", "strong"):
                r[column] = sum(x[column] for x in group)
            for column in ["items", "pairs", "context", "blind", "bits"] + [
                f"pair{i}" for i in range(1, 16)
            ]:
                r[column] = np.mean([x[column] for x in group])
            summary.append(r)
            print(
                k,
                d,
                arm,
                r["identity"],
                r["hidden"],
                round(r["pairs"], 4),
                round(r["blind"], 4),
            )
        for a, b in [
            ("sparse", "fixed"),
            ("broad", "fixed"),
            ("broad", "sparse"),
            ("broad", "wrong"),
            ("broad", "mixed"),
            ("broad", "long"),
            ("one_edge", "fixed"),
        ]:
            contrasts.append(dict(k=k, d=d, a=a, b=b, **crossed(scores[a] - scores[b])))
    save("chance/control_summary", summary)
    save("chance/control_effects", contrasts)


def run():
    data = {str(k): controls(k)[-1] for k in (4, 5)}
    (OUT / "control_hashes.json").write_text(json.dumps(data, indent=2))
    jobs = [
        (k, d, j, s, arm)
        for k, d in CONDS
        for j, s, arm in itertools.product(range(6), range(3000, 3024), CONTROLS)
    ]
    out = []
    with mp.get_context("fork").Pool(int(os.environ.get("WORKERS", "10"))) as pool:
        for i, r in enumerate(pool.imap(fit, jobs)):
            out.append(r)
            if (i + 1) % 252 == 0:
                print(i + 1, len(jobs), flush=True)
    records, weights, pred, scores = zip(*out)
    (OUT / "controls.json").write_text(json.dumps(records, separators=(",", ":")))

    def pad(arr):
        n = max(map(len, arr))
        return np.stack([np.pad(v, (0, n - len(v))) for v in arr])

    np.savez_compressed(
        OUT / "controls.npz",
        weights=pad(weights),
        pred=pad(pred),
        log_p=np.stack(scores),
    )
    summarize()


if __name__ == "__main__":
    run()
