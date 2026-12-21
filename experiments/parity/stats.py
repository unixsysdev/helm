"""Metrics per run, validation-selected flat arm, and uncertainty estimates."""

import json
from functools import lru_cache

import numpy as np
from model import discrete
from programs import LEVELS, ROOTS, SHAPES, TASKS, R, key, load
from repair import save


def unpack(kind):
    m = json.loads((R / (kind + ".json")).read_text())
    return m, np.load(R / (kind + ".npz"))["pred"]


@lru_cache(None)
def prep(task):
    rows, b = load(task)
    a = b["dev"][1]
    return rows, b, a, np.asarray([x[2] for x in rows[a:]])


@lru_cache(None)
def clean(task, j, n):
    rows, b, a, y = prep(task)
    i = b[f"train{j}"][0]
    known = {key(t, task, True) for s, t, _ in rows[i : i + n * 2]}
    raw = [key(t, task, True) not in known for s, t, _ in rows[slice(*b["same"])]]
    return np.array(raw).reshape(-1, 2).all(1)


def discrete_all(ts, tab):
    return np.array([discrete(t, tab) for t in ts])


def selected(m):
    best = {}
    for i, r in enumerate(m):
        if r["arm"] in "EF":
            k = tuple(r[t] for t in ("task", "pairs", "width", "draw", "seed"))
            if k not in best or r["dev"] < m[best[k]]["dev"]:
                best[k] = i
    return set(best.values())


def metrics(kind):
    m, pred = unpack(kind)
    best = selected(m)
    arr = {}
    lines = []
    for idx, r in enumerate(m):
        t = r["task"]
        n = r["pairs"]
        d = r["width"]
        arm = r["arm"]
        draw = r["draw"]
        seed = r["seed"]
        rows, b, z, y = prep(t)
        k = LEVELS[t]
        p = pred[idx, : len(y)]
        assert (p < k).all()
        hit = p == y
        rec = {h: v for h, v in r.items() if h != "curve"}
        rec["chosen_flat"] = int(idx in best)
        for step, ce, val, tr in r["curve"]:
            rec["val" + str(step)] = val
            rec["train" + str(step)] = tr
        a, e = b["atoms"]
        tab = p[a - z : e - z].reshape(2, k, k)
        rec["atoms"] = hit[a - z : e - z].mean()

        def subset(group):
            i, j = b[group]
            return hit[i - z : j - z]

        for s in SHAPES:
            v = subset(s)
            pair = v.reshape(-1, 2).all(1)
            rec[s] = pair.mean()
            rec["item_" + s] = v.mean()
            rec["blind_" + s] = subset("blind_" + s).mean()
            if s == "same":
                mask = clean(t, draw, n)
                rec["unseen_n"] = mask.sum()
                rec["unseen_same"] = pair[mask].mean()
            if s in ["deep", "far", "same"]:
                arr[t, n, d, arm, draw, seed, s] = pair
                if idx in best:
                    arr[t, n, d, "V", draw, seed, s] = pair
            if s in ("deep", "far") and kind != "fresh":
                i, j = b[s]
                ts = [u for _, u, _ in rows[i:j]]
                rec["discrete_" + s] = (
                    (discrete_all(ts, tab) == y[i - z : j - z])
                    .reshape(-1, 2)
                    .all(-1)
                    .mean()
                )
        rec["primary"] = (rec["deep"] + rec["far"]) / 2
        lines.append(rec)
    save("runs_" + kind, lines)
    for i in sorted(best):
        lines.append({**lines[i], "arm": "V"})
    grouped = []
    for t in (*TASKS, "all"):
        for d in [4, 16]:
            for n in (16, 64, 256):
                for h in "EFHVR":
                    r = [
                        v
                        for v in lines
                        if (v["task"] == t or t == "all")
                        and (v["width"], v["pairs"], v["arm"]) == (d, n, h)
                    ]
                    if not r:
                        continue
                    head = dict(kind=kind, task=t, width=d, pairs=n, arm=h, runs=len(r))
                    for field in r[0]:
                        if field in [
                            "task",
                            "draw",
                            "seed",
                            "arm",
                            "kind",
                            "width",
                            "pairs",
                        ]:
                            continue
                        head[field] = np.mean([v[field] for v in r])
                    av = np.mean(
                        [
                            [v["primary"] for v in r if v["draw"] == j]
                            for j in sorted(set(v["draw"] for v in r))
                        ],
                        axis=1,
                    )
                    sds = np.mean(
                        [
                            [v["primary"] for v in r if v["seed"] == j]
                            for j in sorted(set(v["seed"] for v in r))
                        ],
                        axis=1,
                    )
                    head.update(draw_sd=av.std(ddof=1), seed_sd=sds.std(ddof=1))
                    grouped.append(head)
    save("summary_" + kind, grouped)
    return arr


def resample(blocks, cross=False):
    # Shape tests x independent training draws x seeds x strict pairs.
    a = np.asarray(blocks, dtype="float32")
    if not cross:
        a = a.mean(2, keepdims=True)
    b, j, s, p = a.shape
    rng = np.random.default_rng(20261221)
    out = []
    for _ in range(50):

        def weights(n, sh):
            return rng.multinomial(n, [1 / n] * n, sh).astype("float32") / n

        draws = weights(j, (200,))
        pairs = weights(p, (200, b))
        seeds = weights(s, (200,))
        tmp = seeds @ a.transpose(2, 0, 1, 3).reshape(s, -1)
        avg = np.einsum("tijp,tj->tip", tmp.reshape(200, b, j, p), draws)
        out.append((avg * pairs).sum((1, 2)) / b)
    return np.quantile(np.concatenate(out), [0.025, 0.975])


def contrasts(kind, arr):
    lines = []
    seeds = sorted(set(k[5] for k in arr))

    def mat(t, s, h, n=64, d=4):
        return np.float32([[arr[t, n, d, h, j, i, s] for i in seeds] for j in ROOTS])

    for ref, n, d in [("F", 64, 4), ("E", 64, 4), ("V", 64, 4)] + (
        [("V", 256, 4), ("V", 64, 16)] if kind == "exact" else []
    ):
        for target in ["all", *TASKS]:
            if (n, d) != (64, 4) and target != "all":
                continue
            tasks = TASKS if target == "all" else [target]
            diff = np.stack(
                [
                    mat(t, s, "H") - mat(t, s, ref, n, d)
                    for t in tasks
                    for s in ("deep", "far")
                ]
            )
            shallow = np.stack(
                [mat(t, "same", "H") - mat(t, "same", ref, n, d) for t in tasks]
            )
            low, high = resample(diff, kind == "fresh")
            r = dict(
                study=kind,
                target=target,
                ref=ref,
                pairs=n,
                width=d,
                delta=diff.mean(),
                low=low,
                high=high,
                shallow=shallow.mean(),
                draw_sd=diff.mean((0, 2, 3)).std(ddof=1),
                seed_sd=diff.mean((0, 1, 3)).std(ddof=1),
            )
            lines.append(r)
            if target == "all" or ref == "F":
                print(
                    kind,
                    target,
                    ref,
                    n,
                    d,
                    *[round(100 * v, 2) for v in (r["delta"], low, high, r["shallow"])],
                    flush=True,
                )
    save("contrast_" + kind, lines)


if __name__ == "__main__":
    import sys

    for kind in sys.argv[1:] or ["exact", "soft", "reverse", "fresh"]:
        arr = metrics(kind)
        if kind in ("exact", "fresh"):
            contrasts(kind, arr)
