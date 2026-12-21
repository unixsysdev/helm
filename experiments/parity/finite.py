"""Non-geometric baseline with categorical states. Root marginalization only."""

import copy
import multiprocessing as mp
import os
from time import perf_counter as clock

import numpy as np
import torch
import torch.nn.functional as F
from model import Student, data
from parity import S, prep
from programs import LEVELS, ROOTS, SHAPES, TASKS, R
from repair import save
from torch import nn
from train import LRS


class Finite(Student):
    def __init__(self, k):
        nn.Module.__init__(self)
        self.theta = nn.Parameter(torch.randn(2, k * k, k) * 0.35)
        self.register_buffer("leaf", torch.eye(k))

    def cell(self, l, r, op):
        p = self.theta.softmax(-1)
        joint = (l.unsqueeze(-1) * r.unsqueeze(-2)).flatten(-2)
        return torch.where(op, joint @ p[0], joint @ p[1])

    def out(self, s):
        return torch.log(s.clamp_min(1e-20))


def fit_d(job):
    t, j, seed, n, rate = job
    if t == "route":
        trains, devs, extra = prep()
        x, y = trains[j, n]
        vd, vy = devs[n]
    else:
        T, Y, b, vd, test = data(t)
        i = b[f"train{j}"][0]
        x = T[i : i + 128]
        y = Y[i : i + 128]
        vy = Y[slice(*b["dev"])]
    k = LEVELS[t]
    torch.manual_seed(seed)
    net = Finite(k)
    optimizer = torch.optim.Adam(net.parameters(), lr=rate, foreach=False)
    gen = torch.Generator().manual_seed(seed + 40100)
    ids = torch.stack([torch.randperm(64, generator=gen)[:16] for _ in range(320)])
    ids = (2 * ids.unsqueeze(-1) + torch.arange(2)).reshape(320, -1)
    start = clock()
    best = 1e30
    for step, ix in enumerate(ids, 1):
        optimizer.zero_grad(set_to_none=True)
        loss = F.nll_loss(net(x[ix]), y[ix])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        if step in (80, 160, 320):
            with torch.no_grad():
                ce = float(F.nll_loss(net.sparse(vd), vy))
                if ce < best:
                    checkpoint = step
                    best = ce
                    state = copy.deepcopy(net.state_dict())
    sec = clock() - start
    with torch.no_grad():
        net.load_state_dict(state)
        T, Y, b, vd, test = data(t)
        z = b["dev"][1]
        pred = net.sparse(test).argmax(-1)
        hit = pred == Y[z:]
        truth = Y[slice(*b["atoms"])]
        tab = net.theta.argmax(-1).flatten()
        rec = dict(
            task=t,
            draw=j,
            seed=seed,
            odd=n,
            lr=rate,
            step=checkpoint,
            dev=best,
            seconds=sec,
            params=net.theta.numel(),
            exact_rule=int(torch.equal(tab, truth)),
            complement=int(k == 2 and torch.equal(tab, 1 - truth)),
            atom_acc=float((tab == truth).float().mean()),
        )
        for s in SHAPES:
            i, e = b[s]
            rec[s] = float(hit[i - z : e - z].reshape(-1, 2).all(1).float().mean())
            i, e = b["blind_" + s]
            rec["blind_" + s] = float(hit[i - z : e - z].float().mean())
        rec["primary"] = (rec["deep"] + rec["far"]) / 2
        rec["balanced_sweep"] = ""
        rec["quartet"] = ""
        ext = torch.zeros(4864, dtype=torch.uint8)
        if t == "route":
            ext = net.sparse(extra[0]).argmax(-1).byte()
            ok = ext == extra[1]
            rec["balanced_sweep"] = float(
                ok[:2560].reshape(-1, 2).all(1).float().mean()
            )
            rec["quartet"] = float(ok[-1024:].reshape(-1, 4).all(1).float().mean())
        return rec, net.theta.numpy(), pred.byte().numpy(), ext.numpy()


if __name__ == "__main__":
    prep()
    for t in TASKS:
        data(t)
    start = clock()
    m = []
    ws = []
    pr = []
    extra = []
    with mp.get_context("fork").Pool(int(os.environ.get("WORKERS", "8"))) as pool:
        trial = [
            r[0]
            for r in pool.map(
                fit_d, [(t, 0, 41, 0, rate) for t in TASKS for rate in LRS]
            )
        ]
        save(
            "finite_tune",
            [{k: r[k] for k in ("task", "lr", "dev", "step")} for r in trial],
        )
        lr = {
            t: min(
                (r for r in trial if r["task"] == t), key=lambda r: (r["dev"], r["lr"])
            )["lr"]
            for t in TASKS
        }
        jobs = [
            (t, j, seed, n, lr[t])
            for t in TASKS
            for n in ([0, 1] if t == "route" else [0])
            for j in ROOTS
            for seed in S
        ]
        for meta, w, p, e in pool.imap(fit_d, jobs):
            m.append(meta)
            ws.append(w.ravel())
            pr.append(p)
            extra.append(e)
            if len(m) % 48 == 0:
                print(len(m), len(jobs), round(clock() - start, 1), flush=True)
    save("finite", m)
    np.savez_compressed(
        R / "finite.npz",
        weights=np.stack([np.pad(w, (0, 250 - len(w))) for w in ws]),
        pred=np.stack(
            [
                np.pad(p, (0, max(map(len, pr)) - len(p)), constant_values=255)
                for p in pr
            ]
        ),
        extra=np.stack(extra),
    )
