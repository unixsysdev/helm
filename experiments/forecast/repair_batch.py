"""Numerical sensitivity check on the first two shuffled programs per design cell."""

from collections import Counter
import sys
import numpy as np
from programs import W, R, load, labels
from repair_inputs import checked_inputs
from repair_policy import check
from repair_score import observed, subset, choose
from evaluate import save


def ids():
    counts = Counter()
    picked = []
    for i, r in enumerate(load("repair")):
        key = tuple(r[k] for k in ("task", "h", "layout", "cell"))
        if counts[key] < 2:
            picked.append(i)
        counts[key] += 1
    assert len(picked) == 224 and set(counts.values()) == {12}
    return np.array(picked)


def prepare():
    rows, ys, texts = checked_inputs()
    assert rows == load("repair") and ys == labels("repair")
    with (W / "repair_batch.txt").open("w") as f:
        for i, p in enumerate(ids()):
            for k in range(4):
                t = texts[4 * p + k]
                print(4 * i + k, len(t), file=f)
                print(t, file=f)


def store():
    a = np.fromfile(
        W / "repair_batch.bin", dtype=[("i", "<i4"), ("n", "<i4"), ("z", "<f4", (5,))]
    )
    a.sort(order="i")
    assert np.array_equal(a["i"], np.arange(896)) and np.isfinite(a["z"]).all()
    np.savez_compressed(
        R / "repair_batch.npz",
        z=a["z"][:, :4].reshape(-1, 2, 4),
        n=a["n"].reshape(-1, 2),
        ids=ids(),
    )


def analyze():
    obs = observed("q4")
    selected = np.repeat(np.isin(np.arange(len(load("repair"))), ids()), 2)
    s = {k: v[selected] for k, v in obs.items()}
    f = np.load(R / "repair_batch.npz")
    assert np.array_equal(f["ids"], ids())
    assert np.array_equal(f["n"], np.column_stack([s["n0"], s["n1"]]))
    s["repeat0"], s["repeat1"] = f["z"].argmax(2).T
    out = []
    for pool in ["familiar", "new"]:
        a = subset(s, pool)
        for label, before, after in [(8, "before", "after"), (4, "repeat0", "repeat1")]:
            base = (a[before] == a["actual"]).astype(int)
            delta = (a[after] == a["actual"]).astype(int) - base
            d = dict(
                pool=pool,
                batch=label,
                n=len(base),
                correct=base.sum(),
                changed_before=(a[before] != a["before"]).sum(),
                changed_after=(a[after] != a["after"]).sum(),
            )
            for k in ("gain", "risk", "all"):
                pick = choose(a, k)
                d[k] = (base + pick * delta).sum()
            out.append(d)
    save("repair_batch", out)
    print(out)


if __name__ == "__main__":
    check()
    {"prepare": prepare, "store": store, "analyze": analyze}[sys.argv[1]]()
