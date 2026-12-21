"""Generate answer-free pre-call risk predictions. No deep labels or logits are read."""

import ast
import hashlib
import json
import sys

import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from programs import HERE, MODELS, TASKS, R, load, prompt


def parse(row, j):
    # Inspect left-hand side and referenced variable names only. Do not execute code.
    body = row["body"]
    lines = ast.parse(body).body
    pos = {r.targets[0].id: i for i, r in enumerate(lines)}
    parents = []
    for statement in lines:
        refs = [
            pos[t.id]
            for t in ast.walk(statement.value)
            if isinstance(t, ast.Name) and t.id in pos
        ]
        assert len(refs) <= 1
        parents.append(refs[0] if refs else None)
    root = pos[row["asks"][j]]
    route = [root]
    while parents[route[-1]] is not None:
        assert parents[route[-1]] < route[-1]
        route.append(parents[route[-1]])
    lag = len(lines) - 1 - root
    assert lag in (0, 1)
    active = len(route) - 1
    gaps = [a - b for a, b in zip(route, route[1:])]
    length = np.array(
        [len(lines), len(body), np.log(len(lines)), (len(lines) - 2) // 2], float
    )
    dep = np.array(
        [
            active,
            np.log1p(active),
            int(active == 1),
            len(lines) - len(route),
            sum(g > 2 for g in gaps),
            sum(g == 1 for g in gaps),
            max(gaps, default=0),
            gaps[0] if gaps else 0,
            route[-1],
            sum(gaps),
        ],
        float,
    )
    return length, float(lag), dep


def features(rows):
    tasks = np.repeat([x["task"] for x in rows], 2)
    onehot = np.stack([tasks == t for t in TASKS], 1).astype(float)
    cols = [parse(r, j) for r in rows for j in (0, 1)]
    lengths, lag, deps = [np.stack(a) for a in zip(*cols)]

    def interact(x):
        return (onehot[:, :, None] * x[:, None, :]).reshape(len(x), -1)

    l = np.column_stack([onehot, lengths, interact(lengths[:, [2]])])
    r = np.column_stack([l, lag, interact(lag[:, None])])
    p = np.column_stack([r, deps, interact(deps[:, [1, 2, 7]])])
    texts = [prompt(x, j) for x in rows for j in (0, 1)]
    return dict(L=l, R=r, P=p), texts, tasks


def logit(x, y, target, c):
    est = LogisticRegression(C=c, solver="lbfgs", max_iter=900, tol=1e-8).fit(x, y)
    assert max(est.n_iter_) < 900
    return est.predict_proba(target)[:, 1]


def normalize(x, t):
    scaler = StandardScaler().fit(x)
    return scaler.transform(x).clip(-3, 3), scaler.transform(t).clip(-3, 3)


def make():
    train = load("fit")
    test = load("test")
    # Only the fit split's reference answers are accessed here.
    gold = np.array(json.loads((R / "fit_answers.json").read_text())).reshape(-1)
    A, text, tasks = features(train)
    B, newtext, groups = features(test)
    mask = tasks != "record"
    tf = TfidfVectorizer(
        analyzer="char",
        ngram_range=(2, 4),
        min_df=3,
        lowercase=False,
        sublinear_tf=True,
    )
    words = tf.fit_transform(np.array(text)[mask])
    new = tf.transform(newtext)
    out = {}
    for tag in MODELS:
        z = np.load(R / (tag + "_fit.npz"))["z"]
        y = (z.argmax(1) != gold).astype(float)
        for key in ("L", "R", "P"):
            x, t = normalize(A[key][mask], B[key])
            out[tag + "_" + key] = logit(x, y[mask], t, 0.04)
            if key == "R":
                out[tag + "_T"] = logit(
                    hstack([x, words * 5]), y[mask], hstack([t, new * 5]), 0.04
                )
        transfer = np.zeros(len(groups))
        for task in TASKS:
            ids = mask & (tasks != task)
            x, t = normalize(A["P"][ids], B["P"][groups == task])
            transfer[groups == task] = logit(x, y[ids], t, 0.04)
        out[tag + "_transfer"] = transfer
    assert all(len(q) == len(test) * 2 and np.isfinite(q).all() for q in out.values())
    return out


def digest(p):
    return hashlib.sha256((HERE / p).read_bytes()).hexdigest()


def seal():
    assert not (R / "lock.json").exists()
    assert not any(R.glob("q*_test.npz"))
    out = make()
    cols = list(out)
    with (R / "forecasts.csv").open("w") as f:
        print("program,side," + ",".join(cols), file=f)
        for i, v in enumerate(zip(*out.values(), strict=True)):
            print(
                str(i // 2)
                + ","
                + str(i % 2)
                + ","
                + ",".join(format(x, ".12g") for x in v),
                file=f,
            )
    paths = [
        "plan.md",
        "analysis_plan.md",
        "programs.py",
        "forecast.py",
        "gate.json",
        "fit.json",
        "test.json",
        "results/gate.csv",
        "results/fit_answers.json",
        "results/forecasts.csv",
    ]
    paths += [
        "results/" + m + "_" + split + ".npz"
        for m in MODELS
        for split in ("gate", "fit")
    ]
    (R / "lock.json").write_text(
        json.dumps({p: digest(p) for p in paths}, indent=2) + "\n"
    )


def verify():
    hashes = json.loads((R / "lock.json").read_text())
    for name, h in hashes.items():
        assert digest(name) == h, name
    print(
        "Verified",
        len(hashes),
        "files. Forecast SHA-256",
        hashes["results/forecasts.csv"],
    )


if __name__ == "__main__":
    if len(sys.argv) == 1:
        seal()
    elif sys.argv[1] != "--verify-lock":
        raise SystemExit("usage: forecast.py [--verify-lock]")
    verify()
