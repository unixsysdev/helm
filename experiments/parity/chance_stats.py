"""Metrics for the held-out length experiment, including all failed fits."""

import json
import math
from fractions import Fraction as Q
from functools import lru_cache
from itertools import permutations

import numpy as np
import torch

from certificate import bound
from chance_data import ARMS, CONDITIONS, DRAWS, SEEDS, prepare
from chance_fit import OUT
from finite import Finite
from programs import R
from repair import save


@lru_cache(None)
def tables(k):
    ps = np.asarray(list(permutations(range(k))))
    x, y = np.indices((k, k))
    return ps, ps[:, np.stack([x, y])]


def period(p):
    z = np.arange(len(p))
    for n in range(1, 121):
        z = p[z]
        if np.array_equal(z, np.arange(len(p))):
            return n
    raise ValueError("bad permutation")


def sequence(p, depth, y):
    # Evaluate P^L(x) from the extracted permutation, independently of the network.
    powers = [np.arange(len(p))]
    for i in range(15):
        powers.append(p[powers[-1]])
    return np.stack(powers)[depth, y]


def classify(theta):
    k = theta.shape[-1]
    ps, target = tables(k)
    winners = theta.argmax(-1)
    errors = (target != winners).sum((1, 2, 3))
    ix = errors.argmin()
    sorted_scores = np.sort(theta.astype(float), axis=-1)
    gaps = sorted_scores[..., -1, None] - sorted_scores[..., :-1]
    mass = (1 / (1 + np.exp(-gaps).sum(-1))).min()
    # Disallow an argmax tie even if the implementation chooses a compatible index.
    return ps[ix], int(errors[ix]), gaps.min(), mass


def rigorous(theta, p):
    """Lower bound on minimum local mass via exact softmax odds."""
    k = len(p)
    lower = Q(1)
    for op, a, b in np.ndindex(2, k, k):
        v = theta[op, a, b]
        winner = p[(a, b)[op]]
        inv = Q(1)
        for i in range(k):
            if i == winner:
                continue
            margin = Q(float(v[winner])) - Q(float(v[i]))
            # bound(t) = lower_exp(t)/(1+lower_exp(t)); invert for an upper bound.
            inv += (1 / bound(margin)) - 1
        lower = min(lower, 1 / inv)
    return lower


def stats(r, w, pred, lp, targets=None):
    k, d = r["k"], r["d"]
    depth, y = prepare(k)[3:5] if targets is None else targets
    theta = w[: 2 * k**3].reshape(2, k, k, k)
    p, err, gap, minimum = classify(theta)
    o = period(p) if err == 0 and gap > 0 else 0
    consistent = o > 0 and d % o == 0
    code = "".join(map(str, p)) if o else "-"
    pred = pred[: len(y)]
    assert np.all(pred < k)
    hit = pred == y
    individual = hit[:3600].reshape(15, 240).mean(1)
    both = hit[:3600].reshape(15, 120, 2).all(2).mean(1)
    context = hit[3600:-1024].reshape(15, -1, k).all(-1).mean()
    full = int(o == k and consistent)
    n = 15 if k == 5 else 12
    agreement = rounded = 0
    if o:
        inferred = sequence(p, depth, y)
        agreement = (pred == inferred).mean()
        rounded = int(agreement == 1)
    summary = dict(
        k=k,
        d=d,
        draw=r["draw"],
        seed=r["seed"],
        arm=r["arm"],
        perm=code,
        order=o,
        row_errors=err,
        min_gap=gap,
        min_row=minimum,
        identity=int(o == 1),
        hidden=int(consistent and o > 1),
        incompatible=int(o > 0 and not consistent),
        other=int(not o),
        cycle=full,
        plus_one=int(full and np.array_equal(p, (np.arange(k) + 1) % k)),
        strong=int(full and rounded),
        agreement=agreement if o else "",
        items=individual.mean(),
        pairs=both.mean(),
        context=context,
        blind=hit[-1024:].mean(),
        bits=-lp.mean() / math.log(2),
        balanced_item=individual[:n].mean(),
        balanced_pair=both[:n].mean(),
        balanced_bits=-lp[:n].mean() / math.log(2),
        **{f"item{i + 1}": x for i, x in enumerate(individual)},
        **{f"pair{i + 1}": x for i, x in enumerate(both)},
    )
    return summary


def binary():
    saved = np.load(R / "finite.npz")["weights"][7, :16]
    net = Finite(2)
    _, _, graph, depth, y, _ = prepare(2)
    with torch.inference_mode():
        net.theta.copy_(torch.tensor(saved.reshape(2, 4, 2)))
        log = net.sparse(graph)
        pred = log.argmax(-1).numpy()
        lp = (
            log[torch.arange(len(y)), torch.tensor(y)][:3600]
            .reshape(15, 240)
            .mean(1)
            .numpy()
        )
    assert np.array_equal(pred, (y + depth) % 2)
    rec = stats(dict(k=2, d=4, draw=0, seed=307, arm="original"), saved, pred, lp)
    original = np.load(R / "finite.npz")["extra"][7, :2560]
    from parity import chosen, get

    trees = sum([get()["test"][str(d)] for d in range(4, 14)], [])
    assert [(chosen(t)[1] + chosen(t)[0]) % 2 for t in trees] == original.tolist()
    return rec


def crossed(a):
    assert a.shape == (6, 24)
    g = np.random.default_rng(921171)
    rows = g.integers(6, size=(10000, 6, 1))
    cols = g.integers(24, size=(10000, 1, 24))
    q = np.quantile(a[rows, cols].mean((1, 2)), [0.025, 0.975])
    return dict(delta=a.mean(), lo=q[0], hi=q[1])


def export():
    m = json.loads((OUT / "fits.json").read_text())
    f = np.load(OUT / "fits.npz")
    arr = f["weights"]
    pred = f["pred"]
    lp = f["log_p"]
    assert len(m) == 3552
    runs = [stats(r, w, p, l) for r, w, p, l in zip(m, arr, pred, lp, strict=True)]
    orig = binary()
    print(
        "original",
        *[
            round(orig[x], 4)
            for x in (
                "balanced_item",
                "balanced_pair",
                "balanced_bits",
                "items",
                "blind",
                "agreement",
            )
        ],
    )
    save("chance/runs", runs)
    save("chance/original", [orig])
    rows = []
    effects = []
    witness = []
    for k, d in CONDITIONS:
        sets = {}
        for arm in [*ARMS, "untrained"]:
            ids = [
                i
                for i, r in enumerate(runs)
                if (r["k"], r["d"], r["arm"]) == (k, d, arm)
            ]
            if not ids:
                continue
            sample = [runs[i] for i in ids]
            row = dict(k=k, d=d, arm=arm, n=len(ids))
            for key in (
                "identity",
                "hidden",
                "incompatible",
                "other",
                "cycle",
                "strong",
                "plus_one",
            ):
                row[key] = sum(r[key] for r in sample)
            assert row["identity"] + row["hidden"] + row["incompatible"] + row[
                "other"
            ] == len(ids)
            for key in [
                "items",
                "pairs",
                "blind",
                "context",
                "balanced_item",
                "balanced_pair",
                "bits",
                "balanced_bits",
            ] + [f"pair{i + 1}" for i in range(15)]:
                row[key] = np.mean([r[key] for r in sample])
            if arm != "untrained":
                assert [(r["draw"], r["seed"]) for r in sample] == [
                    (j, s) for j in DRAWS for s in SEEDS
                ]
                sets[arm] = np.array([r["pairs"] for r in sample]).reshape(6, 24)
            if arm == "fixed":
                for i in ids:
                    r = runs[i]
                    if not r["hidden"]:
                        continue
                    p = np.array(list(map(int, r["perm"])))
                    weights = arr[i, : 2 * k**3].reshape(2, k, k, k)
                    lower = rigorous(weights, p)
                    hops = max([0] + [l for l in range(1, 151) if lower**l > Q(1, 2)])
                    witness.append(
                        dict(
                            index=i,
                            k=k,
                            d=d,
                            draw=r["draw"],
                            seed=r["seed"],
                            perm=r["perm"],
                            order=r["order"],
                            mass=float(lower),
                            hops=hops,
                            agreement=r["agreement"],
                            strong=r["strong"],
                            balanced=r["balanced_item"],
                        )
                    )
            rows.append(row)
            print(
                k,
                d,
                arm,
                *[
                    row[f]
                    for f in ("identity", "hidden", "cycle", "strong", "plus_one")
                ],
                *[round(row[v], 4) for v in ("items", "pairs", "blind")],
            )
        for a, b in [("anchor", "fixed"), ("anchor", "warm"), ("fixed", "shuffle")]:
            effects.append(dict(k=k, d=d, a=a, b=b, **crossed(sets[a] - sets[b])))
    save("chance/summary", rows)
    save("chance/effects", effects)
    save("chance/witnesses", witness)
    print("witness counts", len(witness))


if __name__ == "__main__":
    export()
