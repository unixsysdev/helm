"""Post-hoc sensitivity: allocate the same rewrite budget by path depth only."""

import numpy as np

from evaluate import save
from forecast import parse
from programs import R
from scoring import inputs, interval, resamples


def run():
    rows, md, y, z, w, p, el = inputs("q4")
    depth = np.array([[parse(r, j)[2][0] for j in (0, 1)] for r in rows])[el]
    before = 1.0 - w[el]
    n = before.size // 2
    weights = resamples(md, el)
    cutoff = np.sort(depth.ravel())[n]
    q = (depth > cutoff).astype(float)
    q[depth == cutoff] = (n - q.sum()) / (depth == cutoff).sum()
    assert np.isclose(q.sum(), n)
    use = np.zeros(n * 2, bool)
    use[np.argsort(-p["P"][el].ravel(), kind="stable")[:n]] = True
    post = np.load(R / "q4_rewrite.npz")["z"].reshape(-1, 2, 2, 4)[el].argmax(3)
    records = []
    for i, typ in enumerate(["slice", "order"]):
        delta = (post[:, :, i] == y[el]).astype(float) - before
        diff = ((use.reshape(n, 2) - q) * delta).mean(1)
        lo, hi = interval(weights @ diff / n)
        records.append(
            dict(
                kind=typ,
                rule="depth",
                n=n,
                acc=(before + q * delta).mean(),
                gain=diff.mean(),
                lo=lo,
                hi=hi,
            )
        )
    save("depth_budget", records)


if __name__ == "__main__":
    run()
