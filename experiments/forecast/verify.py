"""Audit predictions, per-item calls, outcomes, and treatment data from saved evidence."""

import json
import sys

import numpy as np

from evaluate import read
from forecast import make, verify
from programs import HERE, MODELS, R, build, labels, load
from scoring import inputs
from stress import generate, predict
from treatment import stimuli


def check_forecasts():
    verify()
    corpus = build()
    for s, (raw, ys) in corpus.items():
        assert raw == load(s) and ys == labels(s)
        for tag in MODELS:
            bundle = np.load(R / (tag + "_" + s + ".npz"))
            assert (
                bundle["z"].shape == (len(ys) * 2, 4) and np.isfinite(bundle["z"]).all()
            )
            assert np.array_equal(bundle["n"][::2], bundle["n"][1::2])
    original = read("forecasts")
    for k, v in make().items():
        np.testing.assert_allclose(
            v, [float(r[k]) for r in original], atol=2e-8, rtol=0
        )
    print("Reproduced all 15 columns, three checkpoints and five methods.")
    assert len(stimuli()) == 4032
    new, y = generate()
    assert json.dumps(new, separators=(",", ":")) == (HERE / "stress.json").read_text()
    assert list(y) == labels("stress")
    f = read("stress_forecasts")
    np.testing.assert_allclose(
        predict(new), [float(r["risk"]) for r in f], atol=2e-8, rtol=0
    )
    print("Fresh depths reproduce. Python confirms all 4,032 rewrites.")


def check_totals():
    for tag in MODELS:
        rows, meta, y, z, fail, p, ok = inputs(tag)
        assert np.isfinite(z).all()
        w = np.load(R / (tag + "_rewrite.npz"))
        assert np.allclose(w["n"][:, 1], np.load(R / (tag + "_test.npz"))["n"])
        if tag != "q4":
            continue
        one = np.where(ok & (fail.sum(1) == 1))[0]
        right = sum(int(p["P"][i].argmax() == fail[i].argmax()) for i in one)
        assert len(one) == 429 and right == 360 and ok.sum() == 720
        assert int((1 - fail[ok]).sum()) == 843
        assert (
            int((w["z"][:, 0].reshape(-1, 2, 4)[ok].argmax(2) == y[ok]).sum()) == 1034
        )
        assert int((w["z"][:, 1].reshape(-1, 2, 4)[ok].argmax(2) == y[ok]).sum()) == 885
    for stem, split in [("patch", "test"), ("patch_repeat", "stress")]:
        f = np.load(R / (stem + ".npz"))
        z = f["z"]
        idx = f["ids"]
        yy = np.array(labels(split))[idx]
        assert z.shape[0] == len(idx) and np.isfinite(z).all()
        margins = (z * np.eye(4)[yy][:, None]).sum(3) - (
            z * np.eye(4)[yy[:, ::-1]][:, None]
        ).sum(3)
        difference = (margins[:, 3] - margins[:, 2]).mean()
        row = next(
            i
            for i in read(stem + "_summary")
            if i.get("arm", i.get("condition")) == "swap-control"
        )
        assert abs(float(row["move"]) - difference) < 1e-8
    print("Confirmed 360/429, 843/1440, 1034/1440, 885/1440 and head contrasts.")


def check_browser():
    from public import data

    bundle = json.loads(
        (HERE / "demo/data.js")
        .read_text()
        .removeprefix("const LAB=")
        .removesuffix(";\n")
    )
    assert data() == bundle
    assert len(bundle["cases"]) == 720 and len(bundle["heads"]) == 448
    assert all(r["treated"] is not None for r in bundle["cases"])
    assert len(bundle["challenge"]) >= 12
    print("Static demo data agree with the audit.")


if __name__ == "__main__":
    check_forecasts()
    check_totals()
    if "--browser" in sys.argv:
        check_browser()
