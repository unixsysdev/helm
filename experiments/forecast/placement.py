"""Post-hoc control. Swap only the final two independent assignments."""

import sys

import numpy as np

from evaluate import save
from forecast import parse
from programs import R, W, build, load, prompt
from scoring import inputs, interval, resamples


def prepare():
    rows, answers = build()["test"]
    assert load("test") == rows
    eligible = inputs("q4")[-1]
    ids = []
    with (W / "last.txt").open("w") as f:
        for i in np.flatnonzero(eligible):
            r = rows[i]
            lines = r["body"].splitlines()
            lines[-2], lines[-1] = lines[-1], lines[-2]
            for j in (0, 1):
                if parse(r, j)[1] == 0:
                    continue
                q = prompt(dict(r, body="\n".join(lines)), j)
                a = []
                exec(
                    compile(q, "<generated>", "exec"),
                    {"__builtins__": dict(print=a.append, min=min, max=max)},
                )
                assert a == [answers[i][j]]
                print(len(ids), len(q), file=f)
                print(q, file=f)
                ids.append(2 * i + j)
    assert len(ids) == 720
    return np.array(ids)


def analyze():
    rows, meta, y, z, fail, p, el = inputs("q4")
    ids = prepare()
    a = np.load(R / "last.npz")
    assert np.array_equal(a["ix"], ids)
    base = np.load(R / "q4_test.npz")
    assert np.array_equal(a["n"], base["n"][ids])
    re = np.load(R / "q4_rewrite.npz")["z"]
    last = base["z"].copy()
    last[ids] = a["z"]
    v = {
        "original": 1 - fail,
        "last": (last.argmax(-1).reshape(-1, 2) == y).astype(float),
    }
    for j, key in enumerate(["slice", "order"]):
        v[key] = (re[:, j].argmax(-1).reshape(-1, 2) == y).astype(float)
    masks = np.zeros(len(y) * 2, bool)
    masks[ids] = True
    moved = masks.reshape(-1, 2)[el]
    assert np.all(moved.sum(1) == 1)
    weights = resamples(meta, el)
    out = []
    for group, mask in [
        ("all", np.ones_like(moved)),
        ("already_last", ~moved),
        ("moved", moved),
    ]:
        for k, r in v.items():
            val = r[el][mask].reshape(len(moved), -1)
            diff = (val - v["original"][el][mask].reshape(len(moved), -1)).mean(1)
            lo, hi = interval(weights @ diff / len(diff))
            out.append(
                dict(
                    group=group,
                    method=k,
                    n=val.size,
                    right=val.sum(),
                    accuracy=val.mean(),
                    gain=diff.mean(),
                    lo=lo,
                    hi=hi,
                )
            )
    save("placement", out)
    print(out[:4])


if __name__ == "__main__":
    ids = prepare()
    if sys.argv[1:] == ["--convert"]:
        d = np.fromfile(
            W / "last.bin", dtype=[("id", "<i4"), ("n", "<i4"), ("z", "<f4", (5,))]
        )
        d.sort(order="id")
        assert np.array_equal(d["id"], np.arange(len(ids)))
        np.savez_compressed(R / "last.npz", ix=ids, n=d["n"], z=d["z"][:, :4])
        analyze()
