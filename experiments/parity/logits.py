import json

import numpy as np
from programs import HERE, R, W


def convert(src, dest):
    ids = json.loads((HERE / "teacher_ids.json").read_text())
    a = np.fromfile(
        src, dtype=[("id", "<i4"), ("length", "<i4"), ("score", "<f4", (5,))]
    )
    a.sort(order="id")
    assert len(ids) == len(a) == 2322 and np.array_equal(a["id"], np.arange(len(ids)))
    assert (
        np.isfinite(a["score"]).all()
        and (a["length"] > 0).all()
        and len(set(map(tuple, ids))) == len(a)
    )
    np.savez(dest, logits=a["score"], lengths=a["length"])
    print("validated", len(ids), "examples", a["length"].sum(), "tokens")


def scores():
    ids = json.loads((HERE / "teacher_ids.json").read_text())
    z = np.load(R / "teacher.npz")["logits"]
    return {
        (t, i): v[1:3].copy() if t != "residue" else v.copy()
        for (t, i), v in zip(ids, z, strict=True)
    }


if __name__ == "__main__":
    convert(W / "raw.bin", R / "teacher.npz")
