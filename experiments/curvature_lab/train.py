"""Fit an ordinary text encoder against frozen within-batch distances. CPU only."""

import math
import sys
import time

import numpy as np
import scipy.sparse as sp
import torch
from safetensors.torch import load_file, save_file
from torch.nn import functional as F

import features
from artifacts import temporary_output
from config import SEEDS
from corpus import SETS, W

ARMS = ("flat", "hyp", "shell", "unit", "shuffle")
RUN = W / "fits"
RUN.mkdir(parents=True, exist_ok=True)


def unit_or_cap(z, unit=False):
    if unit:
        return F.normalize(z)
    r = z.norm(dim=1, keepdim=True).clamp_min(1.0e-7)
    return z * (2.5 * torch.tanh(r / 2.5) / r)


def d2(v, mode):
    r2 = (v * v).sum(1)
    if mode == "hyp":
        r = r2.clamp_min(1.0e-12).sqrt()
        u = v * (r.sinh() / r)[:, None]
        c = r.cosh()
        # Using acosh(1+2x)=2 asinh(sqrt(x)).
        s = ((c[:, None] * c[None, :] - u @ u.T) - 1) * 0.5
        return 4 * torch.asinh(s.clamp_min(1e-8).sqrt()).square()
    flat = (r2[:, None] + r2[None, :] - 2 * v @ v.T).clamp_min(0)
    if mode in ("pair", "weighted"):
        r = r2.clamp_min(1.0e-12).sqrt()
        mid = (r[:, None] + r[None, :]) * 0.5
        if mode == "weighted":
            return (mid.sinh() / mid).square() * flat
        return (
            4
            * torch.asinh(
                (mid.sinh() / mid) * flat.clamp_min(1e-8).sqrt() * 0.5
            ).square()
        )
    if mode == "shell":
        radius = r2.mean().clamp_min(1.0e-12).sqrt()
        return (
            4
            * torch.asinh(
                (radius.sinh() / radius) * flat.clamp_min(1e-8).sqrt() * 0.5
            ).square()
        )
    return flat


def torch_top10(cost):
    if cost.shape[1] < 11:
        raise ValueError("Need at least 11 candidates")
    t = torch.from_numpy(np.ascontiguousarray(cost))
    v, idx = torch.topk(t, 11, dim=1, largest=False, sorted=True)
    val = v.numpy()
    ix = idx.numpy()
    sel = np.lexsort((ix, val), axis=1)
    ix = np.take_along_axis(ix, sel, axis=1)
    for r in np.flatnonzero(val[:, 9] == val[:, 10]):
        bound = val[r, 9]
        better = ix[r, :10][val[r, :10] < bound]
        ix[r, len(better) : 10] = np.flatnonzero(cost[r] == bound)[: 10 - len(better)]
    return ix[:, :10].copy()


def init(d, dim, seed):
    return torch.randn(d, dim, generator=torch.Generator().manual_seed(seed)) * (
        1.5 / math.sqrt(dim)
    )


def schedule(n, nearest, seed):
    gen = np.random.default_rng(seed + 552)
    anchor = gen.integers(n, size=(360, 64))
    picked = nearest[anchor, gen.integers(10, size=anchor.shape)]
    return torch.as_tensor(np.concatenate([anchor, picked], axis=1), dtype=torch.long)


def packed(x):
    lens = np.diff(x.indptr)
    big = np.zeros((len(lens), lens.max()), dtype=np.int64)
    weights = np.zeros_like(big, dtype="float32")
    ix, iy = (
        np.repeat(np.arange(len(lens)), lens),
        np.arange(x.nnz) - np.repeat(x.indptr[:-1], lens),
    )
    big[ix, iy] = x.indices
    weights[ix, iy] = x.data
    return torch.from_numpy(big), torch.from_numpy(weights)


def fit(x, bag, teacher, nearest, seed, arm, *, dim=32, steps=360):
    n = len(nearest)
    if arm in ("shuffle", "unit_shuffle"):
        perm = np.random.default_rng(seed + 471).permutation(n)
        inv = np.argsort(perm)
        teacher = teacher[perm]
        nearest = inv[nearest[perm]]
    batches = schedule(n, nearest, seed)
    table = init(x.shape[1], dim, seed).requires_grad_()
    opt = torch.optim.AdamW([table], lr=0.035, weight_decay=0.01)
    cols, weights = bag
    losses = []
    for i, idx in enumerate(batches[:steps]):
        opt.param_groups[0]["lr"] = 0.035 * (
            0.1 + 0.9 * (1 + math.cos(math.pi * i / steps)) * 0.5
        )
        z = F.embedding_bag(
            cols[idx], table, mode="sum", per_sample_weights=weights[idx]
        )
        v = unit_or_cap(z, arm in ("unit", "unit_shuffle"))
        p = d2(v, arm)
        target = d2(teacher[idx], "flat")
        a = (p * target).sum() / p.square().sum().clamp_min(1.0e-12)
        loss = F.mse_loss(p * a, target)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([table], 1.0, error_if_nonfinite=True)
        opt.step()
        losses.append(loss.item())
    return table.detach(), float(np.mean(losses[-20:]))


def encode(x, w, arm):
    return unit_or_cap(
        torch.from_numpy(x @ w.numpy()), arm in ("unit", "unit_shuffle")
    ).numpy()


def evaluate(ds, tname, seed, arms=ARMS):
    x = sp.load_npz(W / f"{ds}-x.npz")
    nearest = np.load(W / f"{ds}-{tname}-near.npz")["train"]
    n = len(nearest)
    teacher = load_file(W / f"{ds}-{tname}.safetensors")["x"][:n].contiguous()
    bag = packed(x[:n])
    path = RUN / f"{ds}-{tname}-{seed}.npz"
    if path.exists():
        return
    start = time.perf_counter()
    feat = {}
    for arm in (*arms, "random"):
        if arm == "random":
            w = init(x.shape[1], 32, seed)
        else:
            w, loss = fit(x, bag, teacher, nearest, seed, arm)
            feat[arm + "_loss"] = loss
        v = encode(x, w, arm)
        assert np.isfinite(v).all()
        feat[arm] = features.near(v, n)
        feat[arm + "_r"] = np.linalg.norm(v, axis=1)
        if arm == "hyp":
            feat["switched"] = features.near(v, n, "hyp")
        if seed == 11 and arm in ("hyp", "flat", "shell", "unit"):
            with temporary_output(RUN / f"{ds}-{tname}-{arm}.safetensors") as temp:
                save_file({"weight": w}, str(temp))
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, **feat)
    tmp.replace(path)
    print(ds, tname, seed, round(time.perf_counter() - start, 2), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    features.top10 = torch_top10
    if len(sys.argv) == 4:
        evaluate(sys.argv[1], sys.argv[2], int(sys.argv[3]))
    else:
        for tname in ("mini", "qwen"):
            for ds in SETS:
                for s in SEEDS:
                    evaluate(ds, tname, s)
