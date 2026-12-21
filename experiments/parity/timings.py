"""One CPU thread. Batched inference, without common subtree caching."""

import json
import random
from time import perf_counter as clock

import numpy as np
import torch
from finite import Finite
from model import Student, compile_trees
from parity import Gate
from programs import LEVELS, TASKS, R, load
from repair import save


def main():
    lines = []
    meta = json.loads((R / "exact.json").read_text())
    weights = np.load(R / "exact.npz")["weights"]
    torch.manual_seed(7)
    with torch.inference_mode():
        for task in TASKS:
            rows, b = load(task)
            k = LEVELS[task]
            for split in ["same", "far"]:
                i, e = b[split]
                graph = compile_trees([t for _, t, _ in rows[i:e]], k, False)
                models = []
                for d in (4, 16):
                    for h in "EFH":
                        index = next(
                            i
                            for i, r in enumerate(meta)
                            if (r["task"], r["width"], r["arm"], r["pairs"])
                            == (task, d, h, 64)
                        )
                        net = Student(k, d, h)
                        n = sum(p.numel() for p in net.parameters())
                        torch.nn.utils.vector_to_parameters(
                            torch.tensor(weights[index, :n]), net.parameters()
                        )
                        models.append((h, d, net))
                models.append(("D", k, Finite(k)))
                if task == "route":
                    models.append(("G", 1, Gate()))
                for _, _, model in models:
                    for _ in range(5):
                        model.sparse(graph)
                rng = random.Random(829)
                timing = {}
                for _ in range(21):
                    rng.shuffle(models)
                    for h, d, model in models:
                        a = clock()
                        for _ in range(4):
                            model.sparse(graph)
                        timing.setdefault((h, d), []).append((clock() - a) / 4)
                for h, d, model in models:
                    times = timing[h, d]
                    t = np.median(times)
                    lines.append(
                        dict(
                            task=task,
                            split=split,
                            width=d,
                            arm=h,
                            params=sum(p.numel() for p in model.parameters()),
                            programs=e - i,
                            ms=1000 * t,
                            per_second=(e - i) / t,
                            p10_ms=1000 * np.quantile(times, 0.1),
                            p90_ms=1000 * np.quantile(times, 0.9),
                        )
                    )
    save("timings", lines)
    for h in "EFHDG":
        print(
            h,
            [
                (r["params"], round(r["ms"], 3))
                for r in lines
                if r["task"] == "route" and r["split"] == "far" and r["arm"] == h
            ],
        )


if __name__ == "__main__":
    main()
