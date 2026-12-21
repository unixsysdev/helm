"""Offline evaluation of frozen policies. Two outcomes per question, two questions per body."""

import json
import sys
import numpy as np
from scipy.special import softmax

from evaluate import read, save
from programs import R, load, labels
from repair_inputs import FAMILIAR, NEW, TAGS
from repair_policy import check

SCORES = (
    "gain",
    "risk",
    "gap",
    "family",
    "depth",
    "P",
    "transfer",
    "random",
    "confidence",
)
POOLS = {
    "familiar": FAMILIAR,
    "new": NEW,
    "noncopy": FAMILIAR[1:],
    **{t: (t,) for t in FAMILIAR + NEW},
}


def observed(model):
    a = load("repair")
    ref = np.array(labels("repair")).ravel()
    with np.load(R / f"{model}_repair.npz") as f:
        n, z = f["n"], f["z"]
    assert z.shape == (len(ref), 2, 4) and n.shape == (len(ref), 2)
    assert np.isfinite(z).all() and (n[:, 0] > n[:, 1]).all()
    raw = [r for r in read("repair_forecasts") if r["model"] == model]
    assert all(
        int(r["program"]) == i // 2 and int(r["side"]) == i % 2
        for i, r in enumerate(raw)
    )
    s = {k: np.array([float(r[k]) for r in raw]) for k in raw[0] if k != "model"}
    np.testing.assert_allclose(s["gain"], s["fix"] - s["harm"], atol=2e-12)
    np.testing.assert_allclose(s["same"] + s["fix"] + s["harm"], 1)
    s["confidence"] = 1 - softmax(z[:, 0].astype(float), axis=1).max(axis=1)
    s["task"] = np.repeat([r["task"] for r in a], 2)
    s["cell"] = np.repeat(
        ["/".join(str(r[k]) for k in ("task", "h", "layout", "cell")) for r in a], 2
    )
    s["actual"] = ref
    s["before"], s["after"] = z.argmax(-1).T
    s["n0"], s["n1"] = n.T
    s["hit"] = (s["before"] == ref).astype(int)
    s["delta"] = (s["after"] == ref).astype(int) - s["hit"]
    return s


def subset(s, pool):
    keep = np.isin(s["task"], POOLS[pool])
    assert np.array_equal(keep[::2], keep[1::2])
    return {k: v[keep] for k, v in s.items()}


def rank(s, k):
    return np.lexsort((-s["tie"], -s[k]))


def choose(s, k, q=50):
    m = len(s["delta"])
    b = m * q // 100
    if k == "uniform":
        return np.full(m, b / m)
    if k == "positive":
        return (s["gain"] > 0).astype(int)
    if k == "ceiling":
        return (s["delta"] > 0).astype(int)
    if k == "all":
        return np.ones(m, int)
    if k == "never":
        return np.zeros(m, int)
    sel = np.zeros(m, int)
    sel[rank(s, k)[:b]] = 1
    return sel


def record(model, pool, s, k, sel, q):
    fix = (sel * (s["delta"] == 1)).sum()
    harm = (sel * (s["delta"] == -1)).sum()
    n = len(sel)
    score = (s["hit"].sum() + fix - harm) / n
    tokens = (s["n0"] + sel * (s["n1"] - s["n0"])).sum()
    return dict(
        model=model,
        pool=pool,
        rule=k,
        quota=q,
        n=n,
        selected=sel.sum(),
        correct0=s["hit"].sum(),
        fix=fix,
        harm=harm,
        net=fix - harm,
        correct=s["hit"].sum() + fix - harm,
        accuracy=score,
        tokens=tokens,
    )


def draws(s, rep=10000):
    """Weights for complete programs stratified by the frozen design."""
    assert np.array_equal(s["cell"][::2], s["cell"][1::2])
    cells = s["cell"][::2]
    rng = np.random.default_rng(122109)
    w = np.zeros((rep, len(cells)), dtype=np.int16)
    for cell in np.unique(cells):
        ix = np.flatnonzero(cells == cell)
        assert len(ix) == 12
        w[:, ix] = rng.multinomial(len(ix), np.ones(len(ix)) / len(ix), rep)
    return w


def prefix(w, s, k, quotas):
    # Rank is frozen. Replicated rows consume replicated slots up to the exact quota.
    order = rank(s, k)
    values = s["delta"][order]
    out = {q: np.zeros(len(w)) for q in quotas}
    for lo in range(0, len(w), 256):
        sl = slice(lo, lo + 256)
        mult = w[sl][:, order // 2]
        prior = np.cumsum(mult, axis=1, dtype=np.int16) - mult
        for q in quotas:
            n = len(order) * q // 100
            picked = np.clip(n - prior, 0, mult)
            assert np.all(picked.sum(axis=1) == n)
            out[q][sl] = (picked * values).sum(axis=1)
    return out


def contrasts(model, pool, s):
    res = []
    w = draws(s)
    n = len(s["delta"])
    quotas = (25, 50, 75) if pool in ("familiar", "new") else (50,)
    target = prefix(w, s, "gain", quotas)
    refs = ["risk", "all", "never", "uniform"]
    if pool in ("familiar", "new"):
        refs.extend(["gap", "family", "depth", "P", "transfer", "confidence", "random"])
    total = w @ s["delta"].reshape(-1, 2).sum(axis=1)
    for k in refs:
        if k in SCORES:
            comp = prefix(w, s, k, quotas)
        else:
            comp = {
                q: total * {"all": 1, "never": 0, "uniform": q / 100}[k] for q in quotas
            }
        for q in quotas:
            d = (choose(s, "gain", q) - choose(s, k, q)) * s["delta"]
            lo, hi = np.quantile((target[q] - comp[q]) / n, [0.025, 0.975])
            res.append(
                dict(
                    model=model,
                    pool=pool,
                    quota=q,
                    reference=k,
                    adv=d.mean(),
                    lo=lo,
                    hi=hi,
                )
            )
    return res


def calibration(model, pool, s):
    records = []
    for k in ("fix", "harm", "same"):
        truth = s["delta"] == {"fix": 1, "harm": -1, "same": 0}[k]
        values = s[k]
        for bin_id in range(-1, 10):
            mask = (
                np.ones(len(values), bool)
                if bin_id < 0
                else np.minimum((10 * values).astype(int), 9) == bin_id
            )
            if mask.any():
                records.append(
                    dict(
                        model=model,
                        pool=pool,
                        event=k,
                        bin=bin_id,
                        n=mask.sum(),
                        forecast=values[mask].mean(),
                        observed=truth[mask].mean(),
                        brier=((values[mask] - truth[mask]) ** 2).mean(),
                    )
                )
    return records


def run(tags):
    check()
    results, ci, cal, obs = [], [], [], []
    for model in tags:
        data = observed(model)
        for j in range(len(data["hit"])):
            obs.append(
                dict(
                    model=model,
                    program=j // 2,
                    side=j % 2,
                    **{
                        k: data[k][j]
                        for k in (
                            "task",
                            "actual",
                            "before",
                            "after",
                            "delta",
                            "n0",
                            "n1",
                            "confidence",
                        )
                    },
                )
            )
        for pool, tasks in POOLS.items():
            s = subset(data, pool)
            for k in ("never", "all", "positive", "ceiling"):
                results.append(record(model, pool, s, k, choose(s, k), ""))
            for q in (25, 50, 75):
                for k in (*SCORES, "uniform"):
                    results.append(record(model, pool, s, k, choose(s, k, q), q))
            if pool in ("familiar", "new", "noncopy"):
                for k in ("gain", "risk"):
                    sel = np.zeros(len(s["task"]), int)
                    for t in tasks:
                        sel[s["task"] == t] = choose(subset(s, t), k)
                    results.append(record(model, pool, s, "within_" + k, sel, 50))
            cal.extend(calibration(model, pool, s))
            comparisons = contrasts(model, pool, s)
            ci.extend(comparisons)
            print(
                next(
                    x
                    for x in comparisons
                    if x["quota"] == 50 and x["reference"] == "risk"
                ),
                flush=True,
            )
    for stem, items in [
        ("policies", results),
        ("contrasts", ci),
        ("calibration", cal),
        ("observed", obs),
    ]:
        save("repair_" + stem, items)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        raise SystemExit("usage: python repair_score.py")
    run(TAGS)
