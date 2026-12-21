"""Metrics common to the held-out study and the screening split."""

import csv

import numpy as np

from programs import MODELS, TASKS, R, labels, load


def save(name, lines):
    with (R / (name + ".csv")).open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=lines[0], lineterminator="\n")
        out.writeheader()
        out.writerows(lines)


def read(name):
    with (R / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def gate():
    rows = load("gate")
    y = np.array(labels("gate"))
    lines = []
    for m in MODELS:
        a = np.load(R / (m + "_gate.npz"))
        z = a["z"]
        hits = z.argmax(1).reshape(-1, 2) == y
        for t in TASKS:
            ids = [i for i, r in enumerate(rows) if r["task"] == t]
            s = hits[ids]
            assert s.size == 96
            r = dict(
                model=m,
                task=t,
                n=s.size,
                correct=s.sum(),
                acc=s.mean(),
                strict=s.all(1).mean(),
                passed=int(s.mean() >= 0.8),
            )
            print(
                m,
                t,
                int(s.sum()),
                round(s.mean(), 3),
                round(r["strict"], 3),
                r["passed"],
            )
            lines.append(r)
    save("gate", lines)


if __name__ == "__main__":
    gate()
