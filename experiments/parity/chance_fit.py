"""Frozen four-arm retraining. No checkpoints are selected on the test battery."""

import itertools
import json
import multiprocessing as mp
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from chance_data import ARMS, CONDITIONS, DRAWS, SEEDS, prepare
from finite import Finite
from programs import R

OUT = R / "chance"


def forward(net, codes, d):
    # Vectorized HEAP traversal, identical transition kernel at every node.
    width = 2**d
    s = net.leaf[codes[:, width - 1 : 2 * width - 1]]
    while width > 1:
        width //= 2
        a = codes[:, width - 1 : 2 * width - 1].unsqueeze(-1)
        v = net.cell(s[:, ::2], s[:, 1::2], a == -1)
        s = torch.where(a < 0, v, net.leaf[a[..., 0].clamp_min(0)])
    return net.out(s[:, 0])


def job(args):
    k, d, draw, seed, arm = args
    train, probe, graph, depth, y, _ = prepare(k)
    xt, yt = train[d, draw]
    x = xt.clone()
    target = yt.clone()
    if arm == "anchor":
        x[: 2 * k], target[: 2 * k] = probe
    if arm == "shuffle":
        g = torch.Generator().manual_seed(5937 + 1000 * k + 10 * d + draw)
        target = target[torch.randperm(len(target), generator=g)]
    return optimize(args, x, target, graph, y, k if arm in ("warm", "anchor") else 0)


def optimize(args, x, target, graph, y, warm):
    k, d, draw, seed, arm = args
    torch.manual_seed(seed)
    net = Finite(k)
    opt = torch.optim.Adam(net.parameters(), lr=0.02, foreach=False)
    g = torch.Generator().manual_seed(seed + 40100)
    pairs = torch.stack([torch.randperm(256, generator=g)[:16] for _ in range(320)])
    if warm:
        pairs[:64] = torch.randint(
            warm, (64, 16), generator=torch.Generator().manual_seed(seed + 9010)
        )
    indices = (pairs.unsqueeze(-1) * 2 + torch.arange(2)).reshape(320, -1)
    curve = []
    if arm != "untrained":
        for step, ix in enumerate(indices, 1):
            opt.zero_grad(set_to_none=True)
            loss = F.nll_loss(forward(net, x[ix], d), target[ix])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                net.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
            if step in (64, 160, 320):
                with torch.no_grad():
                    z = forward(net, x, d)
                    curve.append(
                        [
                            float(F.nll_loss(z, target)),
                            float((z.argmax(-1) == target).float().mean()),
                        ]
                    )
    with torch.inference_mode():
        pred = net.sparse(graph)
        assert torch.isfinite(pred).all()
        lp = pred[torch.arange(len(y)), torch.tensor(y)]
        return (
            dict(k=k, d=d, draw=draw, seed=seed, arm=arm, curve=curve),
            net.theta.flatten().numpy(),
            pred.argmax(-1).byte().numpy(),
            lp[:3600].reshape(15, 240).mean(-1).numpy(),
        )


def run():
    OUT.mkdir(exist_ok=True, parents=True)
    t0 = time.monotonic()
    keys = {}
    for k in range(2, 6):
        keys[k] = prepare(k)[-1]
        print("built", k, flush=True)
    (OUT / "data_hashes.json").write_text(json.dumps(keys, indent=2))
    jobs = [
        (k, d, j, s, a)
        for k, d in CONDITIONS
        for j, s, a in itertools.product(DRAWS, SEEDS, ARMS)
    ]
    jobs.extend(
        (k, k if k != 2 else 4, 0, s, "untrained") for k in range(2, 6) for s in SEEDS
    )
    with mp.get_context("fork").Pool(int(os.environ.get("WORKERS", "10"))) as pool:
        out = []
        for i, x in enumerate(pool.imap(job, jobs)):
            out.append(x)
            if (i + 1) % 144 == 0:
                print(
                    "done",
                    i + 1,
                    len(jobs),
                    round(time.monotonic() - t0, 1),
                    flush=True,
                )
    records, weights, pred, scores = zip(*out)
    (OUT / "fits.json").write_text(json.dumps(records, separators=(",", ":")))

    def pad(arr):
        n = max(map(len, arr))
        return np.stack([np.pad(v, (0, n - len(v))) for v in arr])

    np.savez_compressed(
        OUT / "fits.npz", weights=pad(weights), pred=pad(pred), log_p=np.stack(scores)
    )
    print(len(out), "saved", round(time.monotonic() - t0, 1))


if __name__ == "__main__":
    run()
