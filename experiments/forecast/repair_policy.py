"""Predict repair effects from source alone. No new answers or test calls enter fit()."""

import json
import sys
import numpy as np
from sklearn.linear_model import LogisticRegression

from evaluate import save
from forecast import digest, features, logit, normalize, verify
from programs import R, load
from repair_inputs import FAMILIAR, TAGS


def fit(tag):
    new = load("repair")
    old = load("test")
    use = np.repeat([r["task"] in FAMILIAR for r in old], 2)
    task = np.repeat([r["task"] for r in old], 2)[use]
    target = np.repeat([r["task"] for r in new], 2)
    x = features(old)[0]["P"][use]
    b = features(new)[0]["P"]
    train, test = normalize(x, b)
    # Archived observations only. Exclude old direct lookup and permutation.
    truth = np.array(json.loads((R / "test_answers.json").read_text())).ravel()[use]
    err = np.load(R / f"{tag}_test.npz")["z"][use].argmax(1) != truth
    trimerr = np.load(R / f"{tag}_rewrite.npz")["z"][use, 0].argmax(1) != truth
    change = err.astype(int) - trimerr.astype(int)
    assert len(change) == 1440
    clf = LogisticRegression(C=0.04, solver="lbfgs", max_iter=900, tol=1e-8).fit(
        train, change
    )
    assert clf.n_iter_.max() < 900 and list(clf.classes_) == [-1, 0, 1]
    harm, same, fix = clf.predict_proba(test).T
    risk = logit(train, err, test, 0.04)
    # A two-model estimate of the identity E[change]=risk(before)-risk(after).
    gap = risk - logit(train, trimerr, test, 0.04)
    family = np.array(
        [change[task == t].mean() if t in FAMILIAR else change.mean() for t in target]
    )
    # Original 1-3 round error forecaster and its leave-family-out variant.
    shallow = load("fit")
    a, _, classes = features(shallow)
    ref = np.array(json.loads((R / "fit_answers.json").read_text())).ravel()
    miss = np.load(R / f"{tag}_fit.npz")["z"].argmax(1) != ref

    def p(mask, ix):
        u, v = normalize(a["P"][mask], b[ix])
        return logit(u, miss[mask], v, 0.04)

    orig = p(classes != "record", slice(None))
    transfer = orig.copy()
    for t in FAMILIAR:
        ix = target == t
        transfer[ix] = p((classes != "record") & (classes != t), ix)
    tie = np.random.default_rng(81471).permutation(len(target))
    depth = np.array([r["depth"] for r in new]).ravel()
    n = len(target)
    return dict(
        harm=harm,
        same=same,
        fix=fix,
        gain=fix - harm,
        risk=risk,
        gap=gap,
        family=family,
        depth=depth,
        P=orig,
        transfer=transfer,
        tie=tie,
        random=tie / n,
    )


def predictions():
    data = []
    for tag in TAGS:
        d = fit(tag)
        for i in range(len(d["gain"])):
            data.append(
                dict(
                    model=tag,
                    program=i // 2,
                    side=i % 2,
                    **{k: format(v[i], ".12g") for k, v in d.items()},
                )
            )
    return data


def seal():
    file = R / "repair_lock.json"
    assert not file.exists()
    verify()
    save("repair_forecasts", predictions())
    paths = [
        "repair_plan.md",
        "repair_policy.py",
        "repair_inputs.py",
        "repair_capture.py",
        "repair_run.sh",
        "repair.json",
        "digit.cpp",
        "programs.py",
        "forecast.py",
        "treatment.py",
        "capture.py",
        "evaluate.py",
        "fit.json",
        "test.json",
        "gate.json",
        "stress.json",
        "results/repair_answers.json",
        "results/test_answers.json",
        "results/fit_answers.json",
        "results/repair_forecasts.csv",
        "results/lock.json",
        "results/stress_lock.json",
        "q3_model.sha256",
        "gguf.sha256",
    ]
    paths += [
        f"results/{tag}_{key}.npz" for tag in TAGS for key in ["fit", "test", "rewrite"]
    ]
    file.write_text(json.dumps({p: digest(p) for p in paths}, indent=2) + "\n")


def check():
    files = json.loads((R / "repair_lock.json").read_text())
    for name, h in files.items():
        if digest(name) != h:
            raise ValueError(f"Repair forecast input differs: {name}")
    print(
        "Verified",
        len(files),
        "files. Repair forecast SHA-256",
        files["results/repair_forecasts.csv"],
    )


if __name__ == "__main__":
    if sys.argv[1:] == ["--seal"]:
        seal()
    elif sys.argv[1:]:
        raise SystemExit("use --seal once or no arguments to verify")
    check()
