"""Rebuild all descriptive summaries from frozen logits. No model or network required."""

import tempfile
from pathlib import Path
import numpy as np
from designs import BASE, R, checked, generate, verify
import analysis
import comments
import heads
import public
import sensitivity


def audit_rows():
    rows = generate()
    assert len(checked(rows)) == 6720
    observed = analysis.read("observed")
    assert len(observed) == 13440
    primary = [
        r
        for r in observed
        if r["model"] == "q4"
        and r["group"] == "copy"
        and r["variant"] in ("liveX", "liveY")
    ]
    counts = [0] * 4
    for r in primary:
        y = rows[int(r["row"])]["digits"]
        shortcut = 1 if r["variant"] == "liveX" else 2
        q = int(r["choice"])
        assert int(r["unrestricted"]) == q
        counts[
            0
            if q == y[0]
            else 1
            if q == y[shortcut]
            else 2
            if q == y[3 - shortcut]
            else 3
        ] += 1
    assert counts == [93, 378, 104, 1]
    reference = analysis.read("summary")

    def score(metric):
        return next(
            r
            for r in reference
            if (r["group"], r["model"], r["metric"], r["analysis"])
            == ("copy", "q4", metric, "live")
        )

    assert np.isclose(float(score("capture")["mean"]), (378 - 104) / 576)
    assert np.isclose(float(score("accuracy")["mean"]), 93 / 576)
    assert np.isclose(float(score("follow")["mean"]), 113 / 288)
    # Independent check on all three-query top choices and tie rule.
    for model in ("q4", "q3"):
        z = np.load(R / (model + ".npz"))["z"].astype(float)
        for group in analysis.GROUPS:
            correct = [0, 0]
            total = 0
            for i, r in enumerate(rows):
                if r["group"] != group:
                    continue
                for indices in ([1, 10, 11], [2, 12, 13]):
                    x = z[i, indices]
                    for j, truth in enumerate(r["digits"]):
                        correct[0] += int(np.argmax(x[j]) == truth)
                        correct[1] += int(np.argmax(3 * x[j] - x.sum(0)) == truth)
                        total += 1
            for key, v in zip(("direct", "centered"), correct):
                (sr,) = [
                    a
                    for a in reference
                    if (a["group"], a["model"], a["metric"], a["analysis"])
                    == (group, model, key, "query")
                ]
                assert np.isclose(float(sr["mean"]), v / total)
    print("All templates, raw choices, primary counts and centered readouts verified.")


def audit_comments():
    comments.prepare()
    c = analysis.read("comment_choices")
    assert len(c) == 144
    assert sum(r["rootT"] == r["target"] for r in c) == 86
    assert sum(r["unused"] == r["target"] for r in c) == 50
    assert sum(r["plain"] == r["target"] for r in c) == 52
    assert sum(r["root" + l] == r[l] for r in c for l in ("X", "Y")) == 163
    assert (
        sum(r["root" + l] == r[k] for r in c for l, k in (("X", "Y"), ("Y", "X"))) == 59
    )
    assert (
        sum(
            all(
                r["root" + l] == r[k]
                for l, k in [("T", "target"), ("X", "X"), ("Y", "Y")]
            )
            for r in c
        )
        == 22
    )


def compare(gold, new):
    a = analysis.read(gold.stem, gold.parent)
    b = analysis.read(new.stem, new.parent)
    assert len(a) == len(b) and a[0].keys() == b[0].keys()
    for x, y in zip(a, b, strict=True):
        for k in x:
            if x[k] != y[k]:
                assert np.isclose(float(x[k]), float(y[k]), rtol=1e-10, atol=1e-12), (
                    k,
                    x[k],
                    y[k],
                )


def run():
    verify()
    audit_rows()
    audit_comments()
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        analysis.tables(folder=path)
        heads.analyze(path)
        comments.analyze(path)
        sensitivity.report(path)
        for f in R.glob("*.csv"):
            compare(f, path / f.name)
    assert public.payload() == (BASE / "demo/data.js").read_text()
    print("All CSVs, resampling, intervention estimates and site data verified.")


if __name__ == "__main__":
    run()
