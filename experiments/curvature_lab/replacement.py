"""Fixed gallery size. Replace only zero rows with independent directions, keeping their labels."""

from artifacts import atomic
from corpus import OUT, sample
from estimate import write
from grid import mp, train
from train import RUN, W, encode, features, fit, load_file, np, packed, sp, torch


def run(item):
    ds, m, seed = item
    torch.set_num_threads(1)
    path = RUN / f"{ds}-{m}-{seed}-replace.npz"
    if path.exists():
        return
    x = sp.load_npz(W / f"{ds}-x.npz")
    nearest = np.load(W / f"{ds}-{m}-near.npz")["train"]
    n = len(nearest)
    teacher = load_file(W / f"{ds}-{m}.safetensors")["x"][:n].contiguous()
    w, loss = fit(x, packed(x[:n]), teacher, nearest, seed, "hyp")
    z = encode(x, w, "hyp").astype(float)
    y = np.load(W / f"{ds}-base.npz")["y"]
    _, ids = np.unique(y, return_inverse=True)
    f = np.load(RUN / f"{ds}-{m}-{seed}-origin.npz")
    empty = np.flatnonzero(f["r"] == 0)
    assert np.array_equal(empty, np.flatnonzero(np.linalg.norm(z[:n], axis=1) == 0))
    ix = f["h_clean"][:, :10]
    q = z[n:]
    qn = np.linalg.norm(q, axis=1)[:, None]
    r = z[:n][ix]
    rn = np.linalg.norm(r, axis=2)
    cq = np.cosh(qn)
    sq = np.sinh(qn) / np.maximum(qn, 1.0e-10)
    base = cq * np.cosh(rn) - sq * (np.sinh(rn) / rn) * np.einsum("ij,ikj->ik", q, r)
    allrows = np.hstack([ix, np.tile(empty, (len(ix), 1))])
    directions = np.random.default_rng(seed + 65777).normal(size=(len(empty), 32))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    dot = q @ directions.T
    middle = np.median(f["r"][f["r"] > 0])
    results = {}
    for rad in [
        0,
        0.05,
        0.25,
        0.5,
        0.75,
        1.0,
        1.25,
        1.5,
        1.75,
        2.0,
        2.25,
        2.5,
        "median",
    ]:
        rho = middle if rad == "median" else rad
        synthetic = cq * np.cosh(rho) - sq * np.sinh(rho) * dot
        rank = np.lexsort((allrows, np.hstack([base, synthetic])), axis=1)[:, :10]
        chosen = np.take_along_axis(allrows, rank, axis=1)
        if rad == 0:
            assert np.array_equal(
                np.sort(chosen, axis=1), np.sort(f["h"][:, :10], axis=1)
            )
        results[str(rad)] = np.stack(
            [(ids[chosen] == ids[n:, None]).sum(1), (rank >= 10).sum(1)], axis=1
        ).astype("uint8")
    atomic(np.savez_compressed, path, **results)
    print(*item, flush=True)


def pack():
    counts = []
    for ds in train.SETS:
        x, vec, y, n = features.matrix(ds)
        texts = sample(ds)[0]
        words = vec.build_analyzer()
        zero = np.flatnonzero(np.diff(x.indptr) == 0)
        counts.append(
            [
                ds,
                int(sum(zero < n)),
                int(sum(zero >= n)),
                sum(not texts[i].strip() for i in zero),
                sum(not words(texts[i]) for i in zero),
                sum(
                    bool(words(texts[i]))
                    and not any(w in vec.vocabulary_ for w in words(texts[i]))
                    for i in zero
                ),
            ]
        )
        if len(zero) == 0:
            continue
        packed = {}
        for m in ["qwen", "mini"]:
            a = {}
            for seed in train.SEEDS:
                with np.load(RUN / f"{ds}-{m}-{seed}-replace.npz") as f:
                    for k in f.files:
                        a.setdefault(k, []).append(f[k])
            for k, v in a.items():
                packed[m + "_" + k] = np.stack(v)
        atomic(np.savez_compressed, OUT / f"{ds}-replace.npz", **packed)
    write("oov", "data gallery_zeros test_zeros blank no_tokens all_terms_oov", counts)


if __name__ == "__main__":
    jobs = [
        (ds, m, s)
        for m in ["mini", "qwen"]
        for ds in ("clinc", "mass", "stack")
        for s in train.SEEDS
    ]
    with mp.get_context("spawn").Pool(4) as cpu:
        cpu.map(run, jobs, chunksize=1)
    pack()
