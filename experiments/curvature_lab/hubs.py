"""Secondary controls with the same held-out queries. No choice uses the test labels."""

from artifacts import require
from grid import mp, train
from train import (
    RUN,
    W,
    encode,
    features,
    fit,
    load_file,
    np,
    packed,
    sp,
    torch,
    torch_top10,
)


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1.0e-7)


def lift(v):
    r = np.linalg.norm(v, axis=1, keepdims=True).clip(1.0e-7)
    return np.concatenate([v * (np.sinh(r) / r), np.cosh(r)], axis=1)


def exclusion(z, n, metric):
    # Estimate popularity on uniform gallery probes, excluding each probe itself.
    rng = np.random.default_rng(977)
    idx = rng.choice(n, size=min(n, 2048), replace=False)
    norm = np.einsum("ij,ij->i", z, z)
    level = int(np.ceil(0.01 * n))
    rand = rng.choice(n, size=level, replace=False)
    terms = lift(z) if metric == "hyp" else z
    if metric == "hyp":
        query = terms.copy()
        query[:, -1] *= -1
    else:
        query = terms

    def cost(i):
        inner = query[i] @ terms[:n].T
        return (
            -inner if metric == "hyp" else norm[i, None] + norm[:n][None, :] - 2 * inner
        )

    tr = []
    for start in range(0, len(idx), 256):
        ids = idx[start : start + 256]
        c = cost(ids)
        c[np.arange(len(ids)), ids] = np.inf
        tr.append(torch_top10(c))
    count = np.bincount(np.concatenate(tr).ravel(), minlength=n)
    popular = np.argsort(-count, kind="stable")[:level]
    clean = []
    random = []
    for start in range(n, len(z), 320):
        c = cost(np.arange(start, min(start + 320, len(z))))
        orig = c[:, popular].copy()
        c[:, popular] = np.inf
        clean.append(torch_top10(c))
        c[:, popular] = orig
        c[:, rand] = np.inf
        random.append(torch_top10(c))
    return np.concatenate(clean), np.concatenate(random), popular


def run(item):
    ds, m, seed = item
    path = RUN / f"{ds}-{m}-{seed}-hub.npz"
    if path.exists():
        return
    torch.set_num_threads(1)
    features.top10 = train.torch_top10
    x = sp.load_npz(W / f"{ds}-x.npz")
    nearest = np.load(W / f"{ds}-{m}-near.npz")["train"]
    n = len(nearest)
    teacher = load_file(W / f"{ds}-{m}.safetensors")["x"][:n].contiguous()
    bag = packed(x[:n])
    with np.load(RUN / f"{ds}-{m}-{seed}.npz") as f:
        ref = {a: f[a] for a in ("flat", "hyp", "shell", "switched", "unit")}
    ref["pair"] = np.load(RUN / f"{ds}-{m}-{seed}-pair.npz")["pair"]
    results = {}
    for a in ("weighted", "unit_shuffle", "hyp", "flat", "pair", "shell"):
        table, loss = fit(x, bag, teacher, nearest, seed, a)
        v = encode(x, table, a)
        if a in ("weighted", "unit_shuffle"):
            results[a] = features.near(v, n)
            continue
        vnorm = np.linalg.norm(v, axis=1)
        if a == "hyp":
            assert np.array_equal(vnorm, np.load(RUN / f"{ds}-{m}-{seed}.npz")["hyp_r"])
            q_only = np.vstack([v[:n], unit(v[n:])])
            g_only = np.vstack([unit(v[:n]), v[n:]])
            for prefix, metric in [("e", "flat"), ("h", "hyp")]:
                results[prefix + "_query"] = features.near(q_only, n, metric)
                results[prefix + "_gallery"] = features.near(g_only, n, metric)
            results["cos"] = features.near(unit(v), n)
        for variant, metric in (
            [("switched", "hyp"), ("hyp", "flat")] if a == "hyp" else [(a, "flat")]
        ):
            clean, rand, pop = exclusion(v, n, metric)
            results[variant + "_removed"] = clean
            results[variant + "_randomdel"] = rand
            results[variant + "_popular"] = pop
            assert not np.isin(clean, pop).any()
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, **results)
    tmp.replace(path)
    print(*item, flush=True)


if __name__ == "__main__":
    require(
        (
            RUN / f"{ds}-{m}-{s}{suffix}.npz"
            for ds in train.SETS
            for m in ("mini", "qwen")
            for s in train.SEEDS
            for suffix in ("", "-pair")
        ),
        "grid.py and pair.py",
    )
    jobs = [
        (ds, m, s)
        for m in ["mini", "qwen"]
        for ds in train.SETS
        for s in train.SEEDS
        if not (RUN / f"{ds}-{m}-{s}-hub.npz").exists()
    ]
    print("Trial count", len(jobs), flush=True)
    with mp.get_context("spawn").Pool(4) as cpu:
        cpu.map(run, jobs, chunksize=1)
