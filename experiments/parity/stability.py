import json
import multiprocessing as mp
import os
from time import perf_counter as clock

import numpy as np
from model import data
from programs import ROOTS, TASKS, R
from train import ARMS, fit


def main():
    rates = json.loads((R / "tune.json").read_text())

    def lr(t, h):
        return min(
            (u for u in rates if (u["task"], u["arm"], u["width"]) == (t, h, 4)),
            key=lambda a: (a["dev"], a["lr"]),
        )["lr"]

    jobs = [
        (t, 4, h, 64, j, s, "fresh", lr(t, h))
        for s in range(1000, 1024)
        for j in ROOTS
        for t in TASKS
        for h in ARMS
    ]
    m = []
    pr = []
    ws = []
    start = clock()
    for t in TASKS:
        data(t)
    with mp.get_context("fork").Pool(int(os.environ.get("WORKERS", "8"))) as pool:
        for meta, pred, weight in pool.imap(fit, jobs):
            m.append(meta)
            pr.append(pred)
            ws.append(weight)
            if len(m) % 108 == 0:
                print(len(m), len(jobs), round(clock() - start, 1), flush=True)
    np.savez_compressed(
        R / "fresh.npz",
        pred=np.stack(
            [
                np.pad(p, (0, max(map(len, pr)) - len(p)), constant_values=255)
                for p in pr
            ]
        ),
        weights=np.stack([np.pad(v, (0, max(map(len, ws)) - len(v))) for v in ws]),
    )
    (R / "fresh.json").write_text(json.dumps(m))


if __name__ == "__main__":
    main()
