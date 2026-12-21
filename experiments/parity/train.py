import copy
import json
import multiprocessing as mp
import os
import sys
from functools import lru_cache
from time import perf_counter as clock

import numpy as np
import torch
import torch.nn.functional as F
from logits import scores
from model import Student, data
from programs import LEVELS, ROOTS, TASKS, R

DIMS = [4, 16]
ARMS = "EFH"
SEEDS = [41, 73]
BUDGET = [16, 64, 256]
LRS = [0.006, 0.02, 0.06]


@lru_cache(None)
def targets():
    return scores()


def fit(args):
    task, d, arm, n, draw, seed, kind, rate = args
    T, Y, b, dev, test = data(task)
    i = b["train" + str(draw)][0]
    j = i + 2 * n
    x = T[i:j]
    y = Y[i:j]
    if kind == "soft":
        z = torch.tensor(np.stack([targets()[task, u] for u in range(i, j)]))
        p = (z / 2).softmax(-1)
    torch.manual_seed(seed)
    net = Student(LEVELS[task], d, arm)
    opt = torch.optim.Adam(net.parameters(), lr=rate, foreach=False)
    gen = torch.Generator().manual_seed(seed + 40100)
    pairs = torch.stack([torch.randperm(n, generator=gen)[:16] for _ in range(320)])
    ids = (2 * pairs.unsqueeze(-1) + torch.arange(2)).reshape(320, -1)
    a, z = b["dev"]
    log = []
    best = 1e30
    start = clock()
    for step, ix in enumerate(ids, 1):
        opt.zero_grad(set_to_none=True)
        out = net(x[ix])
        loss = (
            F.cross_entropy(out / 2, p[ix]) * 4
            if kind == "soft"
            else F.cross_entropy(out, y[ix])
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        if step in (40, 80, 160, 320):
            with torch.no_grad():
                valid = net.sparse(dev)
                ce = float(F.cross_entropy(valid, Y[a:z]))
                accuracy = float(
                    (valid.argmax(1) == Y[a:z]).reshape(-1, 2).all(1).float().mean()
                )
                train = float(
                    (net(x).argmax(1) == y).reshape(-1, 2).all(1).float().mean()
                )
                log.append([step, ce, accuracy, train])
                if step > 40 and ce < best:
                    best = ce
                    checkpoint = step
                    state = copy.deepcopy(net.state_dict())
    sec = clock() - start
    meta = dict(
        task=task,
        width=d,
        arm=arm,
        pairs=n,
        draw=draw,
        seed=seed,
        kind=kind,
        lr=rate,
        nparam=sum(p.numel() for p in net.parameters()),
        step=checkpoint,
        dev=best,
        seconds=sec,
        curve=log,
    )
    if kind == "tune":
        return meta
    net.load_state_dict(state)
    with torch.no_grad():
        pred = net.sparse(test)
        assert torch.isfinite(pred).all()
        weight = torch.nn.utils.parameters_to_vector(net.parameters())
    return meta, pred.argmax(-1).byte().numpy(), weight.numpy()


def run(arms, kind, w):
    tune = [
        (task, d, arm, 64, 0, 41, "tune", rate)
        for rate in LRS
        for task in TASKS
        for d in DIMS
        for arm in arms
    ]
    start = clock()
    for task in TASKS:
        data(task)
    with mp.get_context("fork").Pool(w) as pool:
        tuning = "reverse_tune" if kind == "reverse" else "tune"
        path = R / (tuning + ".json")
        if not path.exists():
            res = []
            for r in pool.imap_unordered(fit, tune):
                res.append(r)
                if len(res) % 9 == 0:
                    print("tuned", len(res), round(clock() - start, 1), flush=True)
            path.write_text(
                json.dumps(
                    sorted(
                        res, key=lambda r: (r["task"], r["width"], r["arm"], r["lr"])
                    ),
                    indent=1,
                )
            )
        entries = json.loads(path.read_text())

        def lr(t, d, h):
            return min(
                (a for a in entries if (a["task"], a["width"], a["arm"]) == (t, d, h)),
                key=lambda a: (a["dev"], a["lr"]),
            )["lr"]

        jobs = [
            (t, d, h, n, j, seed, kind, lr(t, d, h))
            for n in ([64] if kind != "exact" else [64, 16, 256])
            for d in ([4] if kind == "reverse" else DIMS)
            for j in (range(4) if kind == "soft" else ROOTS)
            for seed in SEEDS
            for t in TASKS
            for h in arms
        ]
        m = []
        pr = []
        ws = []
        for meta, pred, weight in pool.imap(fit, jobs):
            m.append(meta)
            pr.append(pred)
            ws.append(weight)
            if len(m) % 18 == 0:
                print(kind, len(m), len(jobs), round(clock() - start, 1), flush=True)
        np.savez_compressed(
            R / (kind + ".npz"),
            pred=np.stack(
                [
                    np.pad(p, (0, max(map(len, pr)) - len(p)), constant_values=255)
                    for p in pr
                ]
            ),
            weights=np.stack([np.pad(v, (0, max(map(len, ws)) - len(v))) for v in ws]),
        )
        (R / (kind + ".json")).write_text(json.dumps(m, indent=1))


if __name__ == "__main__":
    for kind in sys.argv[1:] or ("exact", "soft", "reverse"):
        run(
            "R" if kind == "reverse" else ARMS,
            kind,
            int(os.environ.get("WORKERS", "8")),
        )
