"""Read the locked forecasts. Evaluate them on marginal items and entire program pairs."""

import sys

import numpy as np
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from evaluate import read, save
from forecast import verify
from programs import MODELS, TASKS, R, labels, load


def fields(rows):
    return {f: np.array([r[f] for r in rows]) for f in ("task", "h", "layout", "jump")}


def inputs(m):
    rows = load("test")
    meta = fields(rows)
    y = np.array(labels("test"))
    z = np.load(R / (m + "_test.npz"))["z"].reshape(-1, 2, 4)
    wrong = (z.argmax(-1) != y).astype(float)
    eligible = [
        r["task"]
        for r in read("gate")
        if r["task"] != "record" and r["model"] == m and r["passed"] == "1"
    ]
    idx = np.isin(meta["task"], eligible)
    files = read("forecasts")
    assert all(
        int(r["program"]) == i // 2 and int(r["side"]) == i % 2
        for i, r in enumerate(files)
    )
    p = {
        k: np.array([float(r[m + "_" + k]) for r in files]).reshape(-1, 2)
        for k in ("L", "R", "T", "P", "transfer")
    }
    assert np.all(p["L"][:, 0] == p["L"][:, 1])
    fit = np.load(R / (m + "_fit.npz"))["z"]
    targets = (fit.argmax(1) != np.array(labels("fit")).ravel()).astype(int)
    ok = np.repeat(fields(load("fit"))["task"] != "record", 2)
    raw = lambda a: 1 - softmax(a.astype(float), axis=-1).max(-1)
    conf = LogisticRegression(C=1.0, max_iter=800).fit(
        raw(fit[ok])[:, None], targets[ok]
    )
    p["C"] = conf.predict_proba(raw(z).reshape(-1, 1))[:, 1].reshape(-1, 2)
    p["raw"] = raw(z)
    return rows, meta, y, z, wrong, p, idx


def describe(y, p):
    # Credit half when both predicted risks coincide.
    orient = (y[:, 0] - y[:, 1]) * (p[:, 0] - p[:, 1])
    wins = (orient > 1e-10).astype(float) + 0.5 * (np.abs(orient) <= 1e-10)
    mask = y[:, 0] != y[:, 1]
    wins[~mask] = 0
    return wins, mask, ((y - p) ** 2).mean(1)


def point(y, p):
    w, d, b = describe(y, p)
    return dict(
        n=len(y),
        discordant=int(d.sum()),
        rank=w.sum() / d.sum() if d.any() else "",
        brier=b.mean(),
        auc=roc_auc_score(y.ravel(), p.ravel()) if y.min() != y.max() else "",
        acc=1 - y.mean(),
        joint=(1 - y).prod(1).mean(),
        mean_risk=p.mean(),
    )


def resamples(meta, mask, n=10000):
    groups = {}
    for i, r in enumerate(
        zip(*[meta[f][mask] for f in ("task", "h", "layout", "jump")])
    ):
        groups.setdefault(r, []).append(i)
    rng = np.random.default_rng(5103026)
    w = np.zeros((n, mask.sum()), dtype="float32")
    for ids in groups.values():
        count = len(ids)
        w[:, ids] = rng.multinomial(count, [1 / count] * count, n)
    return w


def interval(data):
    q = np.quantile(data, [0.025, 0.975])
    return float(q[0]), float(q[1])


def contrasts(m, meta, mask, y, p):
    weights = resamples(meta, mask)
    a, d, b = describe(y[mask], p["P"][mask])
    nn = weights @ d
    out = []
    for name in p:
        w, _, loss = describe(y[mask], p[name][mask])
        rlo, rhi = interval((weights @ w) / nn)
        dlo, dhi = interval((weights @ (a - w)) / nn)
        blo, bhi = interval((weights @ (loss - b)) / mask.sum())
        out.append(
            dict(
                model=m,
                arm=name,
                n=mask.sum(),
                discordant=d.sum(),
                rank=w.sum() / d.sum(),
                rank_lo=rlo,
                rank_hi=rhi,
                advantage=(a - w).sum() / d.sum(),
                lo=dlo,
                hi=dhi,
                brier=loss.mean(),
                brier_gain=(loss - b).mean(),
                gain_lo=blo,
                gain_hi=bhi,
            )
        )
    return out


def analyze(tags):
    verify()
    results = []
    delta = []
    individual = []
    for tag in tags:
        rows, meta, y, z, wrong, p, eligible = inputs(tag)
        print(tag, "eligible", int(eligible.sum()))
        subsets = {t: (meta["task"] == t) for t in TASKS}
        for name, extra in [
            ("primary", np.ones(len(rows), bool)),
            ("balanced", meta["jump"] == -1),
            ("mixed", meta["jump"] != -1),
            ("plain", meta["layout"] == "plain"),
            ("spaced", meta["layout"] == "spaced"),
            ("h5", meta["h"] == 5),
            ("h7", meta["h"] == 7),
        ]:
            if eligible.any():
                subsets[name] = eligible & extra
        for group, mask in subsets.items():
            for method, risk in p.items():
                results.append(
                    dict(
                        model=tag,
                        group=group,
                        method=method,
                        **point(wrong[mask], risk[mask]),
                    )
                )
        if eligible.any():
            d = contrasts(tag, meta, eligible, wrong, p)
            delta += d
            for r in d:
                print(
                    r["arm"],
                    r["discordant"],
                    *[
                        round(r[k], 4)
                        for k in ["rank", "advantage", "lo", "hi", "brier"]
                    ],
                )
        for i, row in enumerate(rows):
            for j in (0, 1):
                individual.append(
                    dict(
                        model=tag,
                        program=i,
                        side=j,
                        task=row["task"],
                        h=row["h"],
                        layout=row["layout"],
                        jump=row["jump"],
                        eligible=int(eligible[i]),
                        digit=int(y[i, j]),
                        prediction=int(z[i, j].argmax()),
                        error=int(wrong[i, j]),
                        **{k: risk[i, j] for k, risk in p.items()},
                    )
                )
    if list(tags) == list(MODELS):
        save("scores", results)
        save("contrasts", delta)
        save("outcomes", individual)
    return results, delta


if __name__ == "__main__":
    analyze(sys.argv[1:] or MODELS)
