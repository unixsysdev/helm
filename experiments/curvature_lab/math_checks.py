"""Numerical audit of the loss identities on synthetic and saved fitted coordinates."""

import json
import math

import numpy as np
import torch
from torch.nn.functional import normalize

from estimate import write
from corpus import OUT
from train import RUN, SEEDS, SETS, W, d2, encode, load_file, sp


def loss_grad(x, t, k):
    v = x.detach().requires_grad_()
    D = d2(v, k)
    mask = torch.eye(len(v), dtype=torch.bool)
    D = D.masked_fill(mask, 0)
    scale = (D * t).sum() / D.square().sum()
    loss = (scale * D - t).square().mean()
    g = torch.autograd.grad(loss, v)[0]
    return D.detach(), g.detach()


def error(a, b):
    return ((a - b).norm() / a.norm()).item()


def synthetic():
    torch.manual_seed(2026)
    v = normalize(torch.randn(64, 32, dtype=torch.float64)) * 1.5
    t = d2(normalize(torch.randn(64, 128, dtype=torch.float64)), "flat")
    a, g = loss_grad(v, t, "hyp")
    b, h = loss_grad(v, t, "shell")
    c, i = loss_grad(v, t, "pair")
    tang = lambda y: y - normalize(v) * (normalize(v) * y).sum(1, keepdim=True)
    metrics = {
        "shell_value": error(a, b),
        "shell_tangent": error(tang(g), tang(h)),
        "shell_full": error(g, h),
        "pair_full": error(g, i),
    }
    assert (
        max(metrics[k] for k in ("shell_value", "shell_tangent", "pair_full")) < 1.0e-10
    )
    assert metrics["shell_full"] > 1.0e-3
    v = v * torch.rand(64, 1, dtype=torch.float64) * 1.6
    r = v.norm(dim=1, keepdim=True)
    m = (r + r.T) / 2
    gap = (r - r.T) / 2
    chi = (1 - normalize(v) @ normalize(v).T) / 2
    qh = (torch.sqrt(d2(v, "hyp")) / 2).sinh().square()
    qp = (torch.sqrt(d2(v, "pair")) / 2).sinh().square()
    analytic = (1 - chi) * ((gap * (m.sinh() / m)).square() - gap.sinh().square())
    mask = ~torch.eye(len(v), dtype=torch.bool)
    metrics["residual_max_abs"] = float((qp - qh - analytic)[mask].abs().max())
    assert metrics["residual_max_abs"] < 1.0e-10 and (qp - qh)[mask].min() > -1.0e-10
    # Counterexample. Same query; the longer candidate wins only under Lorentz distance.
    q, r1, r2, c1, c2 = 1.0, 1.5, 2.0, 0.77, 1.0

    def dist(r, c):
        return [
            math.sqrt(q * q + r * r - 2 * q * r * c),
            math.acosh(math.cosh(q) * math.cosh(r) - math.sinh(q) * math.sinh(r) * c),
        ]

    short, long = dist(r1, c1), dist(r2, c2)
    assert short[0] < long[0] and short[1] > long[1]
    metrics.update(short=short, long=long)
    (OUT / "identity.json").write_text(json.dumps(metrics, indent=2))
    print(metrics)


def real():
    torch.set_num_threads(1)
    rows = []
    for ds in SETS:
        X = sp.load_npz(W / f"{ds}-x.npz")
        for m in ["qwen", "mini"]:
            t = load_file(W / f"{ds}-{m}.safetensors")["x"].double()
            idx = np.load(W / f"{ds}-{m}-near.npz")["train"]
            n = len(idx)
            assert abs(t.norm(dim=1) - 1).max() < 2.0e-6
            for seed in SEEDS:
                perm = np.random.default_rng(seed + 471).permutation(n)
                rev = np.argsort(perm)
                shuffled = rev[idx[perm]]
                assert np.array_equal(perm[shuffled], idx[perm])
            w = load_file(RUN / f"{ds}-{m}-hyp.safetensors")["weight"]
            v = torch.from_numpy(encode(X, w, "hyp")).double()
            for b in range(10):
                jj = np.random.default_rng(b + 912).choice(
                    np.flatnonzero(v[:n].norm(dim=1).numpy() > 0), 128, replace=False
                )
                u = v[jj]
                targ = d2(t[jj], "flat")
                D, g = loss_grad(u, targ, "hyp")
                for arm in ["shell", "pair"]:
                    d, h = loss_grad(u, targ, arm)
                    tang = lambda y: (
                        y - normalize(u) * (normalize(u) * y).sum(1, keepdim=True)
                    )
                    rows.append(
                        [
                            ds,
                            m,
                            b,
                            arm,
                            float(u.norm(dim=1).std()),
                            error(D, d),
                            error(g, h),
                            error(tang(g), tang(h)),
                        ]
                    )
    write(
        "gradients",
        "data teacher batch arm radius_sd distance_error gradient_error tangent_error",
        rows,
    )


if __name__ == "__main__":
    synthetic()
    real()
