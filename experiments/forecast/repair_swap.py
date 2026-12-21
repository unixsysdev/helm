"""Exploratory factorial replay. Swap family allocations and rankings independently."""

import numpy as np

from evaluate import save
from repair_inputs import TAGS
from repair_score import POOLS, draws, observed, rank, subset


def count_at_cutoff(s, w, k):
    order = rank(s, k)
    multiplicity = w[:, order // 2]
    prior = np.cumsum(multiplicity, axis=1, dtype=np.int16) - multiplicity
    picked = np.clip(len(order) // 2 - prior, 0, multiplicity)
    assert np.all(picked.sum(1) == len(order) // 2)
    return order, picked


def replay(s, tasks, w):
    # The first row is the original sample, followed by paired bootstrap draws.
    out = {}
    for quota in ("gain", "risk", "equal"):
        if quota != "equal":
            order, pick = count_at_cutoff(s, w, quota)
        for t in tasks:
            m = s["task"] == t
            need = (
                np.full(len(w), m.sum() // 2)
                if quota == "equal"
                else pick[:, m[order]].sum(1)
            )
            for k in ("gain", "risk"):
                order_k = rank(s, k)
                ii = order_k[m[order_k]]
                mult = w[:, ii // 2]
                prior = np.cumsum(mult, axis=1, dtype=np.int16) - mult
                sel = np.clip(need[:, None] - prior, 0, mult)
                assert np.all(sel.sum(1) == need)
                out[quota, k] = out.get((quota, k), 0) + (sel * s["delta"][ii]).sum(1)
    g, r = "gain", "risk"
    out["total", "contrast"] = out[g, g] - out[r, r]
    out["quota", "contrast"] = ((out[g, g] - out[r, g]) + (out[g, r] - out[r, r])) / 2
    out["rank", "contrast"] = ((out[g, g] - out[g, r]) + (out[r, g] - out[r, r])) / 2
    out["equal", "contrast"] = out["equal", g] - out["equal", r]
    out["gain", "contrast"] = out[g, g] - out[g, r]
    out["risk", "contrast"] = out[r, g] - out[r, r]
    assert np.all(
        out["total", "contrast"] == out["quota", "contrast"] + out["rank", "contrast"]
    )
    return out


def run(tags=TAGS):
    res = []
    for tag in tags:
        raw = observed(tag)
        for pool in ("familiar", "new"):
            s = subset(raw, pool)
            n = len(s["task"])
            w = np.vstack([np.ones(n // 2, np.int16), draws(s)])
            batches = [
                replay(s, POOLS[pool], w[i : i + 250]) for i in range(0, len(w), 250)
            ]
            for q, k in batches[0]:
                v = np.concatenate([b[q, k] for b in batches])
                lo, hi = np.quantile(v[1:] / n, [0.025, 0.975])
                res.append(
                    dict(
                        model=tag,
                        pool=pool,
                        allocation=q,
                        ranking=k,
                        net=v[0],
                        effect=v[0] / n,
                        lo=lo,
                        hi=hi,
                    )
                )
    save("repair_swap", res)


if __name__ == "__main__":
    run()
