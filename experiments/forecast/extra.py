"""Mechanism replication, same-layer controls and individual error examples."""

import numpy as np

from evaluate import read, save
from programs import R, labels, load
from scoring import interval, resamples


def heads():
    d = np.load(R / "patch_repeat.npz")
    ix = d["ids"]
    y = np.array(labels("stress"))[ix]
    z = d["z"].astype(float)
    rows = load("stress")
    assert np.array_equal(
        ix, np.array([i for i, r in enumerate(rows) if r["task"] == "copy"])
    )
    lev = np.array([rows[i]["levels"] for i in ix])
    meta = dict(
        task=lev[:, 0], h=lev[:, 1], layout=np.ones(len(ix)), jump=np.ones(len(ix))
    )
    b = resamples(meta, np.ones(len(y), bool))

    def margin(x):
        return (
            np.take_along_axis(x, y[..., None], -1)[..., 0]
            - np.take_along_axis(x, y[:, ::-1, None], -1)[..., 0]
        )

    table = []
    vectors = []
    for j, key in enumerate(
        ["baseline", "half", "swap", "control", "amplify", "amplify_control"]
    ):
        actual = z[:, j].argmax(-1) == y
        effect = (margin(z[:, 0]) - margin(z[:, j])).mean(1)
        gain = (actual.astype(float) - (z[:, 0].argmax(-1) == y).astype(float)).mean(1)
        lo, hi = interval(b @ effect / len(y))
        a, c = interval(b @ gain / len(y))
        vectors.append(effect)
        table.append(
            dict(
                arm=key,
                n=len(ix),
                acc=actual.mean(),
                donor_acc=(z[:, j].argmax(-1) == y[:, ::-1]).mean(),
                move=effect.mean(),
                lo=lo,
                hi=hi,
                gain=gain.mean(),
                gain_low=a,
                gain_high=c,
            )
        )
    for j, k, name in [(2, 3, "swap-control"), (4, 5, "amp-control")]:
        v = vectors[j] - vectors[k]
        lo, hi = interval(b @ v / len(y))
        table.append(
            dict(
                arm=name,
                n=len(ix),
                acc="",
                donor_acc="",
                move=v.mean(),
                lo=lo,
                hi=hi,
                gain="",
                gain_low="",
                gain_high="",
            )
        )
    save("patch_repeat_summary", table)


def layers():
    a = read("layer_control")
    keys = ["accuracy", "brier", "rank", "auc"]
    out = []
    for target in ["answer", "error"]:
        for block in (8, 16, 28):
            for arm in ["linear", "flat", "curved"]:
                rows = [
                    r
                    for r in a
                    if r["target"] == target
                    and r["layer"] == str(block)
                    and r["arm"] == arm
                ]
                assert len(rows) == 12
                out.append(
                    dict(
                        target=target,
                        layer=block,
                        arm=arm,
                        **{
                            k: np.mean([float(r[k]) for r in rows])
                            if rows[0][k]
                            else ""
                            for k in keys
                        },
                    )
                )
    save("layer_summary", out)


if __name__ == "__main__":
    heads()
    layers()
