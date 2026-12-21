"""Re-batch the 120-body subset, with an exact same-order repeat."""

import sys

import numpy as np

from evaluate import save
from programs import R, W
from scoring import describe, inputs


def convert():
    for batch in (4, 8):
        d = np.fromfile(
            W / ("check" + str(batch) + ".bin"),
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
            R / f"check{batch}.npz", z=d["z"][:, :4], top=d["top"], mass=d["mass"]
        )


def run():
    data = np.load(R / "audit_logits.npz")
    ix = data["ids"]
    rows, md, y, z, f, p, ok = inputs("q4")
    assert ok[ix].all() and len(set(ix.tolist())) == 120
    pred = data["z"].argmax(-1)
    records = []
    for name, l in [
        ("main", z[ix].reshape(-1, 4)),
        ("small", data["z"]),
        ("repeat", np.load(R / "check4.npz")["z"]),
        ("eight", np.load(R / "check8.npz")["z"]),
    ]:
        guess = l.argmax(-1)
        wrong = (guess.reshape(-1, 2) != y[ix]).astype(float)
        w, d, _ = describe(wrong, p["P"][ix])
        records.append(
            dict(
                version=name,
                correct=int(240 - wrong.sum()),
                splits=d.sum(),
                called=w.sum(),
                rank=w.sum() / d.sum(),
                same_main=(guess == z[ix].argmax(2).ravel()).sum(),
                same_four=(guess == pred).sum(),
                max_logit=np.abs(l - data["z"]).max(),
            )
        )
    save("batch_sensitivity", records)
    for r in records:
        print(r)


if __name__ == "__main__":
    if "--convert" in sys.argv:
        convert()
    run()
