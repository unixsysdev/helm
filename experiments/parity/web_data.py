"""Small static subset for the public browser illustration."""

import csv
import json
from pathlib import Path

import numpy as np
from programs import HERE, R, value


def read(stem):
    return list(csv.DictReader((R / (stem + ".csv")).open()))


def oracle():
    """Literal counterfactual replacements, not a learned repair procedure."""
    from programs import load

    rows, b = load("residue")
    raw = [
        r["decoded"]
        for r in json.loads((R / "decoded.json").read_text())
        if r["grammar"] == -1 and r["mode"] == "raw"
    ]
    raw = np.array(raw)
    gold = np.array([v for _, _, v in rows[slice(*b["atoms"])]]).reshape(2, 5, 5)
    errors = np.argwhere(raw != gold)
    assert len(errors) == 4
    cells = [
        [int(o), int(x), int(y), int(raw[o, x, y]), int(gold[o, x, y])]
        for o, x, y in errors
    ]

    def run(tree):
        if isinstance(tree, int):
            return tree
        return table[tree[0], run(tree[1]), run(tree[2])]

    counts = []
    for mask in range(16):
        table = raw.copy()
        for i, (o, x, y) in enumerate(errors):
            if mask & (1 << i):
                table[o, x, y] = gold[o, x, y]
        counts.append([])
        for split in ["same", "deep", "far"]:
            hit = np.array([run(t) == y for _, t, y in rows[slice(*b[split])]])
            counts[-1].append(int(hit.reshape(-1, 2).all(1).sum()))
    assert counts[0] == [108, 43, 16] and counts[-1] == [256] * 3
    return dict(cells=cells, counts=counts)


def payload():
    meta = read("finite")
    pred = np.load(R / "finite.npz")["extra"]
    tests = json.loads((HERE / "parity.json").read_text())["test"]
    trees = sum(tests.values(), [])
    y = np.array([value(t, "route") for t in trees])
    cases = []
    for i, r in enumerate(meta[:48]):
        hit = pred[i] == y
        strict = hit[:2560].reshape(10, 128, 2).all(-1).sum(1)
        cases.append(
            [
                int(r["draw"]),
                int(r["seed"]),
                strict.tolist(),
                int(r["exact_rule"]),
                int(r["complement"]),
            ]
        )
    tables = []
    for stem in ("finite_extra", "finite_mixed"):
        data = read(stem)
        for n in sorted(set(int(r["odd"]) for r in data)):
            subset = [r for r in data if int(r["odd"]) == n]
            tables.append(
                dict(
                    n=n,
                    true=sum(int(r["exact_rule"]) for r in subset),
                    flip=sum(int(r["complement"]) for r in subset),
                    score=round(
                        np.mean([float(r["balanced_sweep"]) for r in subset]) * 100, 2
                    ),
                    quartet=round(
                        np.mean([float(r["quartet"]) for r in subset]) * 100, 2
                    ),
                )
            )
    quartets = []
    for i in [23, 29, 35, 60, 70, 79]:
        start = i * 4
        tt = tests["quartet"][start : start + 4]
        quartets.append(
            dict(
                id=i + 1,
                trees=tt,
                answers=[value(t, "route") for t in tt],
                pred=pred[7, -1024 + start : -1024 + start + 4].tolist(),
            )
        )
    cert = json.loads((R / "certificate.json").read_text())["cases"][0]
    return dict(
        oracle=oracle(),
        cases=cases,
        fits=tables,
        quartets=quartets,
        rows=cert["local_rows"],
    )


if __name__ == "__main__":
    import sys

    out = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "demo"
    out.mkdir(exist_ok=True)
    d = payload()
    print(d["fits"])
    print(d["quartets"][0]["pred"])
    (out / "evidence.js").write_text(
        "const LAB=" + json.dumps(d, separators=(",", ":")) + ";\n"
    )
