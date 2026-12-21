"""Depth-only challenge and paired diagnostic tests."""

import numpy as np
from scipy.special import softmax
from scipy.stats import binomtest

from evaluate import read, save
from forecast import parse
from programs import R, labels, load
from scoring import describe, inputs, interval, resamples
from stress import CELLS


def report(study, name, mask, meta, y, score, depth, confidence):
    selected = y[mask]
    wins, d, _ = describe(selected, score[mask])
    count = int(d.sum())
    ties = int((wins == 0.5).sum())
    if not count:
        return None
    depthwins = describe(selected, depth[mask])[0]
    cw = describe(selected, confidence[mask])[0]
    weights = resamples(meta, mask)
    denom = weights @ d
    keep = denom > 0

    def ci(a):
        return interval((weights @ a)[keep] / denom[keep])

    lo, hi = ci(wins)
    a, b = ci(wins - depthwins)
    q = (
        binomtest(
            int((wins == 1).sum()), count - ties, 0.5, alternative="two-sided"
        ).pvalue
        if count > ties
        else 1
    )
    return dict(
        study=study,
        group=name,
        n=int(mask.sum()),
        errors=int(selected.sum()),
        discordant=count,
        correct=int((wins == 1).sum()),
        ties=ties,
        rank=wins.sum() / count,
        low=lo,
        high=hi,
        depth=depthwins.sum() / count,
        conf=cw.sum() / count,
        advantage=(wins - depthwins).sum() / count,
        lo_gain=a,
        hi_gain=b,
        orientation_p=q,
    )


def run(original_only=False):
    rows, meta, y, z, wrong, p, eligible = inputs("q4")
    depth = np.array([[parse(r, j)[2][0] for j in (0, 1)] for r in rows])
    out = []
    for group, mask in [
        ("all", eligible),
        ("equal", eligible & (meta["jump"] == -1)),
        ("mixed", eligible & (meta["jump"] != -1)),
    ]:
        out.append(report("main", group, mask, meta, wrong, p["P"], depth, p["C"]))
    if not original_only:
        test = load("stress")
        q = np.load(R / "q4_stress.npz")["z"].reshape(-1, 2, 4)
        scores = np.array([float(r["risk"]) for r in read("stress_forecasts")]).reshape(
            -1, 2
        )
        dep = np.array([r["levels"] for r in test])
        assert all(
            list(dep[i]) == [parse(r, j)[2][0] for j in (0, 1)]
            for i, r in enumerate(test)
        )
        flags = (q.argmax(-1) != np.array(labels("stress"))).astype(float)
        groups = [
            ("all", dep[:, 0] > 0),
            ("equal", dep[:, 0] == dep[:, 1]),
            ("unequal", dep[:, 0] != dep[:, 1]),
            ("nontrivial", (dep.min(1) > 1) & (dep[:, 0] != dep[:, 1])),
        ]
        groups += [
            (str(m) + "-" + str(n), (dep.min(1) == m) & (dep.max(1) == n))
            for m, n in CELLS
        ]
        md = dict(
            task=np.array([r["task"] for r in test]),
            h=dep[:, 0],
            jump=dep[:, 1],
            layout=np.zeros(len(test)),
        )
        for g, ids in groups:
            out.append(
                report(
                    "stress",
                    g,
                    ids,
                    md,
                    flags,
                    scores,
                    dep,
                    1 - softmax(q.astype(float), axis=-1).max(-1),
                )
            )
        save(
            "stress_outcomes",
            [
                dict(
                    program=i,
                    task=r["task"],
                    side=j,
                    steps=int(dep[i, j]),
                    answer=y,
                    prediction=int(q[i, j].argmax()),
                    error=int(flags[i, j]),
                    risk=scores[i, j],
                )
                for i, (r, ys) in enumerate(zip(test, labels("stress"), strict=True))
                for j, y in enumerate(ys)
            ],
        )
    for r in out:
        if r is not None:
            print(
                r["study"],
                r["group"],
                r["n"],
                r["discordant"],
                *[
                    round(r[k], 4)
                    for k in (
                        "rank",
                        "depth",
                        "conf",
                        "lo_gain",
                        "hi_gain",
                        "orientation_p",
                    )
                ],
            )
    if not original_only:
        save("challenge", [r for r in out if r is not None])


if __name__ == "__main__":
    import sys

    run("--main-only" in sys.argv)
