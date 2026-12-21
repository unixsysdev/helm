import multiprocessing as mp
import os

import numpy as np
from finite import fit_d
from model import data
from parity import prep
from programs import ROOTS, R
from repair import save

if __name__ == "__main__":
    prep()
    data("route")
    jobs = [
        ("route", j, s, n, 0.02)
        for n in (16, 32)
        for j in ROOTS
        for s in range(1000, 1024)
    ]
    with mp.get_context("fork").Pool(int(os.environ.get("WORKERS", "8"))) as pool:
        entries = pool.map(fit_d, jobs)
    m, w, p, e = zip(*entries)
    save("finite_mixed", m)
    np.savez_compressed(
        R / "finite_mixed.npz", weights=np.stack(w), pred=np.stack(p), extra=np.stack(e)
    )
    for n in (16, 32):
        print(
            n,
            "complement",
            sum(x["complement"] for x in m if x["odd"] == n),
            "exact",
            sum(x["exact_rule"] for x in m if x["odd"] == n),
            "seeds",
            sorted(set(x["seed"] for x in m if x["odd"] == n and x["complement"])),
        )
