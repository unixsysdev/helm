"""Stress-test the analytical threshold on dense, equal-radius pretrained vectors."""

import numpy as np
from safetensors.numpy import load_file

from artifacts import atomic
from corpus import OUT, SETS, W


def main():
    for ds in SETS:
        base = np.load(W / f"{ds}-base.npz")
        y = base["y"]
        n = int(base["n"])
        pack = {}
        for m in ["qwen", "mini"]:
            x = load_file(W / f"{ds}-{m}.safetensors")["x"].astype(float)
            norms = np.linalg.norm(x, axis=1)
            assert abs(norms - 1).max() < 2.0e-6
            x /= norms[:, None]
            allcos = []
            matches = []
            for start in range(n, len(x), 256):
                q = x[start : start + 256]
                c = q @ x[:n].T
                sel = np.argpartition(-c, 10, axis=1)[:, :10]
                v = np.take_along_axis(c, sel, axis=1)
                perm = np.lexsort((sel, -v), axis=1)
                allcos.append(np.take_along_axis(v, perm, axis=1))
                matches.append(
                    y[np.take_along_axis(sel, perm, axis=1)]
                    == y[start : start + len(q), None]
                )
                if start == n:
                    # Compare the first 32 against a literal full-gallery Lorentz computation.
                    for R in [0.25, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0]:
                        raw = np.cosh(R) ** 2 - np.sinh(R) ** 2 * c[:32]
                        count = (raw < np.cosh(R)).sum(1).clip(0, 10)
                        closed = (v[:32] > np.cosh(R) / (np.cosh(R) + 1)).sum(1)
                        assert (count == closed).all()
            pack[m] = np.concatenate(allcos)
            pack[m + "_hit"] = np.concatenate(matches)
        atomic(np.savez_compressed, OUT / f"{ds}-dense.npz", **pack)
        print(ds, "dense scores checked", flush=True)


if __name__ == "__main__":
    main()
