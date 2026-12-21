"""Small full-vocabulary and batching sensitivity check, sampled independently of outcomes."""

import random
import sys

import numpy as np

from evaluate import save
from programs import R, W, labels, load, write_prompts


def pick():
    rows = load("test")
    groups = {}
    for i, r in enumerate(rows):
        if r["task"] in ("record", "symbols"):
            continue
        groups.setdefault((r["task"], r["h"], r["layout"], r["jump"]), []).append(i)
    rng = random.Random(301003)
    ids = [i for v in groups.values() for i in rng.sample(v, 2)]
    rng.shuffle(ids)
    assert len(ids) == 120
    write_prompts([rows[i] for i in ids], W / "batch.txt")
    return np.array(ids)


def score():
    data = np.load(R / "audit_logits.npz")
    ids = data["ids"]
    p = data["z"].argmax(-1)
    original = np.load(R / "q4_test.npz")["z"].reshape(-1, 2, 4)[ids].argmax(-1).ravel()
    top = data["top"]
    y = np.array(labels("test"))[ids].ravel()
    scores = dict(
        calls=len(y),
        same=int((p == original).sum()),
        raw_eligible=int((top >= 0).sum()),
        mean_mass=data["mass"].mean(),
        original_correct=int((original == y).sum()),
        restricted_correct=int((p == y).sum()),
        raw_correct=int((top == y).sum()),
    )
    print(scores)
    save("audit_summary", [scores])


if __name__ == "__main__":
    ids = pick()
    if sys.argv[1:] == ["--convert"]:
        d = np.fromfile(
            W / "batch.bin",
            dtype=[
                ("id", "<i4"),
                ("n", "<i4"),
                ("z", "<f4", (5,)),
                ("top", "<i4"),
                ("mass", "<f4"),
            ],
        )
        d.sort(order="id")
        assert np.array_equal(d["id"], np.arange(240))
        np.savez_compressed(
            R / "audit_logits.npz",
            ids=ids,
            z=d["z"][:, :4],
            top=d["top"],
            mass=d["mass"],
        )
    if sys.argv[1:]:
        score()
