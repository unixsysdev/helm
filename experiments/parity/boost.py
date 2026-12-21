import itertools
import json
import multiprocessing as mp
import os
from time import perf_counter as clock

import numpy as np
from parity import S, prep, run
from programs import ROOTS, R

if __name__ == "__main__":
    prep()
    start = clock()
    jobs = list(itertools.product(ROOTS, [1], S, "EFH", [1, 4]))
    m = []
    pr = []
    with mp.get_context("fork").Pool(int(os.environ.get("WORKERS", "8"))) as pool:
        for meta, pred in pool.imap(run, jobs):
            m.append(meta)
            pr.append(pred)
            if len(m) % 72 == 0:
                print(len(m), len(jobs), round(clock() - start, 1), flush=True)
    (R / "boost.json").write_text(json.dumps(m))
    np.savez_compressed(R / "boost.npz", pred=np.stack(pr))
