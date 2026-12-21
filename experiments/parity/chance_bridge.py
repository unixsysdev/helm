"""Exploratory equal-size paths with no one-hop labels."""

import itertools
import json
import multiprocessing as mp
import os
import random
from functools import lru_cache

import numpy as np

from chance_control import CONDS, controls, first_examples
from chance_data import build, fingerprint, make_pair, pack, samples
from chance_fit import OUT, optimize
from chance_stats import crossed, stats
from programs import addresses, key
from repair import save

VARIANTS = ("long128", "two", "three", "both")


@lru_cache(None)
def banks(k):
    seen = set()
    out = {}
    hashes = {}
    for d in [4, 5] if k == 5 else [4]:
        for j in range(6):
            samples(k, d, j, seen)
    for a, d in CONDS:
        if a != k:
            continue
        for j in range(6):
            samples(k, d, j, seen, 71400000)
            first_examples(k, d, j, seen)
    for a, d in CONDS:
        if a != k:
            continue
        for j in range(6):
            for h in [2, 3]:
                g = random.Random(74108100 + 1000 * k + 100 * d + 10 * j + h)
                trees = []
                while len(trees) < 256:
                    t = build(8, d, k, g)
                    ps = addresses(t)
                    targets = [p for p in ps if len(p) == h]
                    if not targets:
                        continue
                    p = g.choice(targets)
                    q = g.choice([q for q in ps if q != p])
                    x, y = g.sample(range(k), 2)
                    pair = make_pair(t, p, q, x, y)
                    keys = {key(t, "route") for t in pair}
                    if keys.isdisjoint(seen):
                        trees += pair
                        seen.update(keys)
                hashes[f"{d}_{j}_{h}"] = fingerprint(trees)
                out[d, j, h] = pack(trees)
    return out, hashes


def fit(args):
    k, d, j, s, arm = args
    train, graph, depth, y, dig = controls(k)
    x, t = train[d, j][0]
    x = x.clone()
    t = t.clone()
    if arm != "long128":
        h1 = 3 if arm == "three" else 2
        h2 = 2 if arm == "two" else 3
        b = banks(k)[0]
        u, v = b[d, j, h1]
        x[:128] = u[:128]
        t[:128] = v[:128]
        u, v = b[d, j, h2]
        x[128:256] = u[128:]
        t[128:256] = v[128:]
    return optimize(args, x, t, graph, y, 128)


def summarize():
    f = np.load(OUT / "bridge.npz")
    meta = json.loads((OUT / "bridge.json").read_text())
    rows = [
        stats(r, w, p, l, controls(r["k"])[2:4])
        for r, w, p, l in zip(meta, f["weights"], f["pred"], f["log_p"], strict=True)
    ]
    save("chance/bridge_runs", rows)
    summary = []
    contrasts = []
    for k, d in CONDS:
        scores = {}
        for arm in VARIANTS:
            sample = [r for r in rows if (r["k"], r["d"], r["arm"]) == (k, d, arm)]
            assert len(sample) == 144
            scores[arm] = np.array([r["pairs"] for r in sample]).reshape(6, 24)
            r = dict(k=k, d=d, arm=arm, n=144)
            for column in ("identity", "hidden", "other", "incompatible", "strong"):
                r[column] = sum(x[column] for x in sample)
            for column in ["items", "pairs", "context", "blind", "bits"] + [
                f"pair{i}" for i in range(1, 16)
            ]:
                r[column] = np.mean([x[column] for x in sample])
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
        for a, b in [("two", "long128"), ("three", "long128"), ("both", "long128")]:
            contrasts.append(dict(k=k, d=d, a=a, b=b, **crossed(scores[a] - scores[b])))
    save("chance/bridge_summary", summary)
    save("chance/bridge_effects", contrasts)


def run():
    data = {str(k): banks(k)[1] for k in (4, 5)}
    (OUT / "bridge_hashes.json").write_text(json.dumps(data, indent=2))
    controls(4)
    controls(5)
    jobs = [
        (k, d, j, s, arm)
        for k, d in CONDS
        for j, s, arm in itertools.product(range(6), range(3000, 3024), VARIANTS)
    ]
    with mp.get_context("fork").Pool(int(os.environ.get("WORKERS", "10"))) as pool:
        out = list(pool.imap(fit, jobs))
    records, weights, pred, scores = zip(*out)
    (OUT / "bridge.json").write_text(json.dumps(records, separators=(",", ":")))

    def pad(arr):
        n = max(map(len, arr))
        return np.stack([np.pad(v, (0, n - len(v))) for v in arr])

    np.savez_compressed(
        OUT / "bridge.npz", weights=pad(weights), pred=pad(pred), log_p=np.stack(scores)
    )
    summarize()


if __name__ == "__main__":
    run()
