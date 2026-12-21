"""Numerical sensitivity check. Same data, double precision and strict zero handling."""

from artifacts import atomic
from grid import mp, train
from train import (
    RUN,
    F,
    W,
    features,
    init,
    load_file,
    math,
    np,
    packed,
    schedule,
    sp,
    torch,
    unit_or_cap,
)


def fit64(x, bag, teacher, nearest, seed, arm):
    table = init(x.shape[1], 32, seed).double().requires_grad_()
    opt = torch.optim.AdamW([table], lr=0.035, weight_decay=0.01)
    cols, weights = bag
    weights = weights.double()
    teacher = teacher.double()
    for i, idx in enumerate(schedule(len(nearest), nearest, seed)):
        opt.param_groups[0]["lr"] = 0.035 * (
            0.1 + 0.9 * (1 + math.cos(math.pi * i / 360)) * 0.5
        )
        z = F.embedding_bag(
            cols[idx], table, mode="sum", per_sample_weights=weights[idx]
        )
        v = unit_or_cap(z)
        dup = idx[:, None] == idx[None, :]
        p = train.d2(v, arm).masked_fill(dup, 0)
        target = train.d2(teacher[idx], "flat").masked_fill(dup, 0)
        a = (p * target).sum() / p.square().sum().clamp_min(1.0e-12)
        loss = F.mse_loss(p * a, target)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([table], 1.0, error_if_nonfinite=True)
        opt.step()
    return table.detach()


def run(item):
    ds, m, seed = item
    path = RUN / f"{ds}-{m}-{seed}-strict.npz"
    if path.exists():
        return
    torch.set_num_threads(1)
    features.top10 = train.torch_top10
    x = sp.load_npz(W / f"{ds}-x.npz")
    nearest = np.load(W / f"{ds}-{m}-near.npz")["train"]
    n = len(nearest)
    teacher = load_file(W / f"{ds}-{m}.safetensors")["x"][:n].contiguous()
    bag = packed(x[:n])
    out = {}
    for a in ("flat", "hyp", "shell", "pair"):
        table = fit64(x, bag, teacher, nearest, seed, a)
        v = train.encode(x, table, a).astype("float32")
        out[a + "64"] = features.near(v, n)
        out[a + "cos"] = features.near(
            v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1.0e-7), n
        )
    atomic(np.savez, path, **out)
    print(*item, flush=True)


if __name__ == "__main__":
    jobs = [
        (ds, m, s) for m in ["mini", "qwen"] for ds in train.SETS for s in train.SEEDS
    ]
    with mp.get_context("spawn").Pool(4) as cpu:
        cpu.map(run, jobs, chunksize=1)
