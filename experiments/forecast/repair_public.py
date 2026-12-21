"""Static inputs to the budget explorer. No model or interpreter runs in the browser."""

import json

from evaluate import read
from programs import HERE, load
from repair_score import TAGS, observed, rank
from treatment import rewrite


def export():
    rows = load("repair")
    sample = []
    for i, r in enumerate(rows):
        lines = r["body"].splitlines()
        for j in (0, 1):
            kept = rewrite(r, j)[0].splitlines()[:-2]
            mask = sum(1 << l for l, line in enumerate(lines) if line in kept)
            assert mask.bit_count() == 1 + r["depth"][j]
            sample.append([r["task"], r["asks"][j], mask])
    trials = {}
    for tag in TAGS:
        s = observed(tag)
        cols = [
            "gain",
            "risk",
            "gap",
            "family",
            "depth",
            "P",
            "transfer",
            "confidence",
            "random",
        ]
        trials[tag] = dict(
            ranks={k: rank(s, k).tolist() for k in cols},
            before=s["before"].tolist(),
            after=s["after"].tolist(),
            original=s["n0"].tolist(),
            trim=s["n1"].tolist(),
            fix=s["fix"].round(5).tolist(),
            harm=s["harm"].round(5).tolist(),
            risk=s["risk"].round(5).tolist(),
        )
    ci = [
        r
        for r in read("repair_contrasts")
        if r["reference"] == "risk" and r["quota"] == "50"
    ]
    return dict(
        sample=sample,
        body=[r["body"] for r in rows],
        actual=s["actual"].tolist(),
        models=trials,
        ci=ci,
    )


def packed():
    return "const REPAIR_DATA=" + json.dumps(export(), separators=(",", ":")) + ";\n"


if __name__ == "__main__":
    (HERE / "demo" / "repair-data.js").write_text(packed())
