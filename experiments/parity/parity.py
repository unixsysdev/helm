"""Fresh routing tests. The training intervention holds program length and budget fixed."""

import copy
import itertools
import json
import multiprocessing as mp
import os
import random
from functools import lru_cache
from time import perf_counter as clock

import numpy as np
import torch
import torch.nn.functional as F
from model import Student, compile_trees, heap
from programs import (
    HERE,
    ROOTS,
    R,
    addresses,
    at,
    causal_pair,
    check,
    generate,
    key,
    load,
    setval,
)
from torch import nn

ODD = [0, 1, 16, 32]
S = [41, 73, 109, 137, 173, 203, 251, 307]


def chosen(t):
    d = 0
    while not isinstance(t, int):
        t = t[t[0] + 1]
        d += 1
    return d, t


def quartet(rng):
    while True:
        t = generate(16, 8, "route", rng)
        a = addresses(t)
        ev = [p for p in a if len(p) == 4]
        od = [p for p in a if len(p) == 5]
        if ev and od:
            break
    p = rng.choice(ev)
    q = rng.choice(od)
    for x in (p, q):
        for j, side in enumerate(x):
            at(t, x[:j])[0] = side - 1
    b = next(i for i in range(4) if p[i] != q[i])
    bit = rng.randrange(2)
    setval(t, p, bit)
    setval(t, q, 1 - bit)
    out = []
    for x in (p, q):
        at(t, x[:b])[0] = x[b] - 1
        t1 = copy.deepcopy(t)
        t2 = copy.deepcopy(t)
        setval(t2, p, 1 - bit)
        setval(t2, q, bit)
        assert (
            chosen(t1)[0] == chosen(t2)[0] == len(x) and chosen(t1)[1] != chosen(t2)[1]
        )
        out.extend([t1, t2])
    return out


def prepare():
    rng = random.Random(599182)
    rows, b = load("route")
    seen = {key(t, "route") for _, t, _ in rows}

    def batch(n, d, m, typ="pair"):
        trees = []
        while len(trees) < m:
            if typ == "quartet":
                items = quartet(rng)
            else:
                t = generate(n, d, "route", rng)
                items = [t] if typ == "blind" else causal_pair(t, "route", rng)
            if not items:
                continue
            ids = {key(t, "route") for t in items}
            if len(ids) != len(items) or seen.intersection(ids):
                continue
            seen.update(ids)
            trees.extend(items)
        return trees

    train = []
    for j in ROOTS:
        start = b[f"train{j}"][0]
        base = [t for _, t, _ in rows[start : start + 128]]
        alt = batch(8, 3, 64)
        for n in ODD:
            train.append([j, n, alt[: 2 * n] + base[2 * n :]])
    orig = [t for _, t, _ in rows[slice(*b["dev"])]]
    other = batch(8, 3, 128)
    dev = {str(n): other[: 4 * n] + orig[4 * n :] for n in ODD}
    test = {str(d): batch(16, d, 256) for d in range(4, 14)}
    for d in range(4, 14):
        test["blind" + str(d)] = batch(16, d, 128, "blind")
    test["quartet"] = batch(16, 8, 1024, "quartet")
    for group in test.values():
        for t in group:
            check(t, "route")
    for _, _, group in train:
        for t in group:
            check(t, "route")
    obj = json.dumps(dict(train=train, dev=dev, test=test), separators=(",", ":"))
    (HERE / "parity.json").write_text(obj)


def get():
    return json.loads((HERE / "parity.json").read_text())


def enumerate_rules():
    combos = np.asarray(list(itertools.product([0, 1], repeat=8))).reshape(256, 2, 2, 2)

    def fit(trees):
        layers, head = compile_trees(trees, 2)
        vals = np.tile(np.arange(2), (256, 1))
        for l, r, o in layers:
            sol = combos[
                np.arange(256)[:, None],
                (~o[:, 0]).long().numpy(),
                vals[:, l.numpy()],
                vals[:, r.numpy()],
            ]
            vals = np.concatenate((vals, sol), axis=1)
        y = np.array([chosen(t)[1] for t in trees])
        return np.flatnonzero((vals[:, head.numpy()] == y).all(1))

    findings = []
    for j, n, trees in get()["train"]:
        ids = fit(trees)
        findings.append(
            dict(draw=j, odd=n, ids=ids.tolist(), tables=combos[ids].tolist())
        )
    (R / "rules.json").write_text(json.dumps(findings, indent=1))
    print(
        "consistent rules",
        [(r["draw"], r["odd"], r["ids"]) for r in findings[:8]],
        flush=True,
    )


class Gate(Student):
    def __init__(self):
        nn.Module.__init__(self)
        self.gate = nn.Parameter(torch.randn(2))
        self.register_buffer("leaf", torch.tensor([[-1.0], [1.0]]))

    def cell(self, l, r, op):
        g = torch.where(op, self.gate[0], self.gate[1]).sigmoid()
        return g * l + (1 - g) * r

    def out(self, s):
        return torch.cat([-4 * s, 4 * s], -1)


@lru_cache(None)
def prep():
    data = get()

    def group(trees, dense=False):
        return (heap(trees) if dense else compile_trees(trees, 2)), torch.tensor(
            [chosen(t)[1] for t in trees]
        )

    return (
        {(j, n): group(ts, True) for j, n, ts in data["train"]},
        {int(n): group(ts) for n, ts in data["dev"].items()},
        group(sum(data["test"].values(), [])),
    )


def run(job):
    j, n, seed, arm = job[:4]
    boost = job[4] if len(job) > 4 else 0
    trains, devs, test = prep()
    x, y = trains[j, n]
    vd, vy = devs[n]
    torch.manual_seed(seed)
    net = Gate() if arm == "G" else Student(2, 4, arm)
    optimizer = torch.optim.Adam(net.parameters(), lr=0.06, foreach=False)
    gen = torch.Generator().manual_seed(seed + 40100)
    if boost:
        assert n == 1 and boost in [1, 4]
        ids = torch.stack(
            [
                torch.cat(
                    [
                        torch.zeros(boost, dtype=torch.long),
                        torch.randperm(63, generator=gen)[: 16 - boost] + 1,
                    ]
                )
                for _ in range(320)
            ]
        )
    else:
        ids = torch.stack([torch.randperm(64, generator=gen)[:16] for _ in range(320)])
    ids = (2 * ids.unsqueeze(-1) + torch.arange(2)).reshape(320, -1)
    start = clock()
    best = 1e30
    for step, ix in enumerate(ids, 1):
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(net(x[ix]), y[ix])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        if step in (80, 160, 320):
            with torch.no_grad():
                ce = float(F.cross_entropy(net.sparse(vd), vy))
                if ce < best:
                    checkpoint = step
                    best = ce
                    state = copy.deepcopy(net.state_dict())
    sec = clock() - start
    with torch.no_grad():
        final = net.sparse(test[0]).argmax(-1)
        net.load_state_dict(state)
        pred = net.sparse(test[0]).argmax(-1)
        weights = torch.nn.utils.parameters_to_vector(net.parameters())
        return dict(
            draw=j,
            odd=n,
            seed=seed,
            arm=arm,
            boost=boost,
            seconds=sec,
            step=checkpoint,
            dev=best,
            weights=weights.tolist(),
        ), torch.stack([pred, final]).byte().numpy()


if __name__ == "__main__":
    prepare()
    enumerate_rules()
    prep()
    start = clock()
    jobs = list(itertools.product(ROOTS, ODD, S, "EFHG"))
    m = []
    pr = []
    with mp.get_context("fork").Pool(int(os.environ.get("WORKERS", "8"))) as pool:
        for meta, pred in pool.imap(run, jobs):
            m.append(meta)
            pr.append(pred)
            if len(m) % 64 == 0:
                print(len(m), len(jobs), round(clock() - start, 1), flush=True)
    (R / "parity.json").write_text(json.dumps(m))
    np.savez_compressed(R / "parity.npz", pred=np.stack(pr))
