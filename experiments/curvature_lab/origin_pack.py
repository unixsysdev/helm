"""Pack exact query counters for independent reanalysis, keeping source text local."""

import numpy as np

from artifacts import atomic
from corpus import OUT, SETS, W
from train import RUN, SEEDS


def pack():
    for ds in SETS:
        data = np.load(W / f"{ds}-base.npz")
        y = data["y"]
        n = int(data["n"])
        _, ids = np.unique(y, return_inverse=True)
        result = {"labels": ids[n:].astype("uint16")}
        for m in ["qwen", "mini"]:
            storage = {}
            for seed in SEEDS:
                f = np.load(RUN / f"{ds}-{m}-{seed}-origin.npz")
                q, r = f["q"], f["r"]
                if "keep" not in result:
                    result["keep"] = q > 0
                assert np.array_equal(result["keep"], q > 0)
                result["num_zero"] = int((r == 0).sum())
                result["N"] = n
                s = {
                    a: f[a].astype("uint8")
                    for a in ("switch", "cap", "e_audit", "h_audit", "low")
                }
                for k in ("e", "h", "e_clean", "h_clean", "e_drop", "h_drop"):
                    neigh = f[k]
                    match = ids[neigh] == ids[n:, None]
                    for depth in (1, 10, 50):
                        s[f"{k}{depth}"] = match[:, :depth].sum(1).astype("uint8")
                    if k in ("h", "e"):
                        z = r[neigh[:, :10]] == 0
                        assert np.array_equal(z.sum(1), s[k + "_audit"][:, 0])
                        s[k + "_empty_hits"] = (
                            (z & match[:, :10]).sum(1).astype("uint8")
                        )
                        s[k + "_radius"] = r[neigh[:, :10]].mean(1)
                        s[k + "_count"] = np.bincount(
                            neigh[:, :10].ravel(), minlength=n
                        ).astype("uint16")
                    if k.endswith("clean"):
                        assert np.min(r[neigh]) > 0
                for key, v in s.items():
                    storage.setdefault(key, []).append(v)
                f.close()
            result.update({m + "." + k: np.stack(v) for k, v in storage.items()})
        atomic(np.savez_compressed, OUT / f"{ds}-origin.npz", **result)
        print(ds, "done", flush=True)


if __name__ == "__main__":
    pack()
