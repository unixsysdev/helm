"""Run numerical trials on four CPU cores. No language-model or network access."""

import os

for name in ["OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"]:
    os.environ[name] = "1"
import multiprocessing as mp
import sys

import train
from artifacts import require


def run(item):
    train.torch.set_num_threads(1)
    train.features.top10 = train.torch_top10
    train.evaluate(*item)


if __name__ == "__main__":
    require(
        (train.W / f"{ds}-{m}-near.npz" for ds in train.SETS for m in ("mini", "qwen")),
        "features.py",
    )
    jobs = [
        (ds, m, s)
        for m in ["mini", "qwen"]
        for ds in train.SETS
        for s in train.SEEDS
        if not (train.RUN / f"{ds}-{m}-{s}.npz").exists()
    ]
    print("Pending numerical trials", len(jobs), flush=True)
    with mp.get_context("spawn").Pool(
        int(sys.argv[1]) if len(sys.argv) > 1 else 4
    ) as cpu:
        cpu.map(run, jobs, chunksize=1)
