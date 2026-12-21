"""Reproduce the contrasts, block bootstrap and per-question evidence without model calls."""

import csv
import json
from pathlib import Path
import numpy as np
from designs import BASE, R, generate, verify, ORDER

SEED = 422610
ARMS = ("base", "live", "dead", "near", "note", "trim")
GROUPS = ("copy", "reflect", "same")


def save(name, rows, folder=R):
    with (folder / (name + ".csv")).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read(name, folder=R):
    with (folder / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def retrieve(tag):
    rows = generate()
    assert rows == json.loads((BASE / "layouts.json").read_text())
    with np.load(R / f"{tag}.npz") as f:
        z, n, free = f["z"].astype(float), f["n"], f["free"]
    assert z.shape == (480, 14, 4) and n.shape == free.shape == z.shape[:2]
    assert np.isfinite(z).all() and (n > 0).all() and (n[:, 1:3] == n[:, 3:5]).all()
    assert np.all((free == -1) | (free == z.argmax(2)))
    return rows, z, n, free


def weights(layout):
    ids, inv = np.unique(layout, return_inverse=True)
    rep = len(layout) // len(ids)
    assert np.all(np.bincount(inv) == rep)
    w = np.random.default_rng(SEED).multinomial(
        len(ids), np.full(len(ids), 1 / len(ids)), 10000
    )
    return w[:, inv] / len(layout)


def summarize(tag, key, group, layout, values):
    names = list(values)
    arr = np.column_stack(list(values.values())).astype(float)
    assert len(arr) == len(layout) and np.isfinite(arr).all()
    boot = weights(layout) @ arr
    lo, hi = np.quantile(boot, [0.025, 0.975], axis=0)
    return [
        dict(
            model=tag,
            group=group,
            analysis=key,
            metric=name,
            layouts=len(np.unique(layout)),
            rows=len(layout),
            mean=arr[:, i].mean(),
            lo=lo[i],
            hi=hi[i],
        )
        for i, name in enumerate(names)
    ]


def matrix(z):
    # Rows: which competitor is short. Columns: query T, X, Y.
    return z[:, [[1, 10, 11], [2, 12, 13]], :]


def attribution(pred, ans):
    # Symmetric average of two indicators for selecting the one-step
    # competitor minus the corresponding indicators for the other competitor.
    v = (pred == ans[:, 1:]).astype(float) - (pred == ans[:, [2, 1]]).astype(float)
    return v.mean(1)


def metrics(tag, group, data):
    rows, z, n, free = data
    ix = np.array([i for i, r in enumerate(rows) if r["group"] == group])
    rows = [rows[i] for i in ix]
    ans = np.array([r["digits"] for r in rows])
    layouts = np.array([r["layout"] for r in rows])
    assert len(ix) == {"copy": 288, "reflect": 144, "same": 48}[group]
    z, n, free = z[ix], n[ix], free[ix]
    p = z.argmax(2)
    hit = p == ans[:, [0]]
    main = dict()
    output = []
    for arm, j in zip(ARMS, ([0], [1, 2], [3, 4], [5, 6], [7, 8], [9])):
        stats = {
            "accuracy": hit[:, j].mean(1).astype(float),
            "tokens": n[:, j].mean(1),
            "legal": (free[:, j] >= 0).mean(1),
        }
        main[arm + "_accuracy"] = stats["accuracy"]
        if group != "same" and len(j) == 2:
            a = p[:, j]
            stats.update(
                short=(a == ans[:, 1:]).mean(1),
                other=(a == ans[:, [2, 1]]).mean(1),
                absent=(a == (6 - ans.sum(1))[:, None]).mean(1),
                capture=attribution(a, ans),
                switch=(a[:, 0] != a[:, 1]),
                follow=np.all(a == ans[:, 1:], axis=1),
                reverse=np.all(a == ans[:, [2, 1]], axis=1),
                unrestricted=attribution(free[:, j], ans),
            )
            main[arm] = stats["capture"]
            assert np.allclose(stats["short"] - stats["other"], stats["capture"])
        output += summarize(tag, arm, group, layouts, stats)
    contrast = {
        "target_live_minus_base": main["live_accuracy"] - main["base_accuracy"],
        "target_live_minus_dead": main["live_accuracy"] - main["dead_accuracy"],
        "target_trim_minus_live": main["trim_accuracy"] - main["live_accuracy"],
    }
    if group != "same":
        contrast.update(
            live_minus_dead=main["live"] - main["dead"],
            live_minus_near=main["live"] - main["near"],
            live_minus_note=main["live"] - main["note"],
        )
        # Per-layout swapping the two root values and controlling static features.
        shorter = np.stack([z[np.arange(len(z)), j, ans[:, j]] for j in (1, 2)], 1)
        ordinary = np.stack([z[np.arange(len(z)), j, ans[:, 3 - j]] for j in (1, 2)], 1)
        contrast.update(logit_margin=(shorter - ordinary).mean(1))
        for t in (0, 1, 2):
            mask = np.array([r["order"][-1][t] == 0 for r in rows])
            output += summarize(
                tag,
                "by_position",
                group,
                layouts[mask],
                {"target_slot_" + str(t + 1): main["live"][mask]},
            )
    output += summarize(tag, "contrast", group, layouts, contrast)
    logits = matrix(z)
    direct = logits.argmax(-1)
    centered = (logits - logits.mean(2, keepdims=True)).argmax(-1)
    correct = direct == ans[:, None, :]
    after = centered == ans[:, None, :]
    diff = after.astype(float) - correct.astype(float)
    q = dict(
        direct=correct.mean((1, 2)),
        centered=after.mean((1, 2)),
        delta=diff.mean((1, 2)),
        raw_T=correct[:, :, 0].mean(1),
        centered_T=after[:, :, 0].mean(1),
        delta_T=diff[:, :, 0].mean(1),
        short=(correct[:, 0, 1].astype(float) + correct[:, 1, 2]) / 2,
        long=(correct[:, 0, 2].astype(float) + correct[:, 1, 1]) / 2,
        all_same=(direct.max(2) == direct.min(2)).mean(1),
        fixed=((~correct) & after).mean((1, 2)),
        harmed=(correct & ~after).mean((1, 2)),
    )
    q["short_minus_long"] = q["short"] - q["long"]
    output += summarize(tag, "query", group, layouts, q)
    return output


def outcomes(tag, data):
    rows, z, n, free = data
    for i, r in enumerate(rows):
        for j, key in enumerate(ORDER):
            lane = 0 if j < 10 else 1 + (j - 10) % 2
            yield dict(
                model=tag,
                group=r["group"],
                layout=r["layout"],
                row=i,
                mirror=r["mirror"],
                variant=key,
                query="TXY"[lane],
                truth=r["digits"][lane],
                choice=z[i, j].argmax(),
                unrestricted=free[i, j],
                tokens=n[i, j],
                **{f"logit{d}": float(k) for d, k in enumerate(z[i, j])},
            )


def tables(tags=("q4", "q3"), folder=R):
    stats = []
    detail = []
    for tag in tags:
        obs = retrieve(tag)
        for group in GROUPS:
            stats.extend(metrics(tag, group, obs))
        detail.extend(outcomes(tag, obs))
    save("summary", stats, folder)
    save("observed", detail, folder)
    for r in stats:
        if r["analysis"] == "live" and r["metric"] == "capture":
            print(r)


if __name__ == "__main__":
    verify()
    tables()
