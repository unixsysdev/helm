"""Reconstruct the original H encoders, independently recompute exact searches and interventions."""

from artifacts import atomic
from grid import mp, train
from train import RUN, W, encode, fit, load_file, np, packed, sp, torch


def closest(d, k=50):
    v, t = torch.from_numpy(d).topk(k + 1, dim=1, largest=False, sorted=True)
    val = v.numpy()
    ix = t.numpy()
    ix = np.take_along_axis(ix, np.lexsort((ix, val), axis=1), axis=1)
    for row in np.flatnonzero(val[:, k - 1] == val[:, k]):
        bound = val[row, k]
        better = ix[row, :k][val[row, :k] < bound]
        ix[row, len(better) : k] = np.flatnonzero(d[row] == bound)[: k - len(better)]
    return ix[:, :k].copy()


def L(t):
    t = np.maximum(t, 1e-8)
    return np.where(t < 1e-4, t / 3, 1 / np.tanh(t) - 1 / t)


def swaps(e, g, A, B, q, r):
    # Full Cartesian product of changed slots. Positive q only.
    enter = ~(B[:, :, None] == A[:, None, :]).any(2)
    leave = ~(A[:, :, None] == B[:, None, :]).any(2)

    def extract(mat, idx):
        return np.take_along_axis(mat, idx, axis=1)

    gap_e = extract(e, B)[:, :, None] - extract(e, A)[:, None, :]
    gap_g = extract(g, A)[:, None, :] - extract(g, B)[:, :, None]
    valid = (
        enter[:, :, None]
        & leave[:, None, :]
        & (gap_e > 1.0e-7)
        & (gap_g > 1.0e-7)
        & (q[:, None, None] > 0)
    )
    rin = r[B][:, :, None]
    rout = r[A][:, None, :]
    R = np.maximum(rin, rout)
    Q = q[:, None, None]
    cert = (R <= Q) | (
        extract(e, A)[:, None, :]
        >= Q * Q + R * R - 2 * Q * R * L(Q) / np.maximum(L(R), 1.0e-12)
    )
    inward = rin < rout
    assert not (valid & cert & ~inward).any()
    return np.stack(
        [
            mask.sum((1, 2))
            for mask in [
                valid,
                valid & inward,
                valid & cert,
                valid & (rin > 0),
                valid & (rin > 0) & inward,
            ]
        ],
        1,
    )


def run(item):
    ds, m, seed = item
    path = RUN / f"{ds}-{m}-{seed}-origin.npz"
    if path.exists():
        return
    torch.set_num_threads(1)
    x = sp.load_npz(W / f"{ds}-x.npz")
    nearest = np.load(W / f"{ds}-{m}-near.npz")["train"]
    n = len(nearest)
    teacher = load_file(W / f"{ds}-{m}.safetensors")["x"][:n].contiguous()
    w, loss = fit(x, packed(x[:n]), teacher, nearest, seed, "hyp")
    z = encode(x, w, "hyp")
    assert np.array_equal(
        np.linalg.norm(z, axis=1), np.load(RUN / f"{ds}-{m}-{seed}.npz")["hyp_r"]
    )
    z = z.astype("float64")
    a = z[:n]
    r = np.linalg.norm(a, axis=1)
    b = z[n:]
    q = np.linalg.norm(b, axis=1)
    assert np.array_equal(np.r_[r, q] == 0, np.diff(x.indptr) == 0)
    zeros = np.flatnonzero(r == 0)
    drop = np.random.default_rng(seed + 5633).choice(
        np.flatnonzero(r > 0), len(zeros), replace=False
    )
    out = {}

    def add(k, v):
        out.setdefault(k, []).append(v)

    for i in range(0, len(q), 192):
        Q = q[i : i + 192, None]
        dot = b[i : i + 192] @ a.T
        cosine = dot / np.maximum(Q * r[None, :], 1.0e-14)

        def dist(t):
            e = t * t + r[None, :] ** 2 - 2 * t * r[None, :] * cosine
            h = (
                np.cosh(t) * np.cosh(r)[None, :]
                - np.sinh(t) * np.sinh(r)[None, :] * cosine
            )
            return e, h

        E, H = dist(Q)
        ii = {}
        for k, C in [("e", E), ("h", H)]:
            all_idx = closest(C)
            ii[k] = all_idx[:, :10]
            add(k, all_idx)
            if len(zeros):
                C[:, zeros] = np.inf
                add(k + "_clean", closest(C))
                C[:, zeros] = Q * Q if k == "e" else np.cosh(Q)
                old = C[:, drop].copy()
                C[:, drop] = np.inf
                add(k + "_drop", closest(C))
                C[:, drop] = old
            else:
                add(k + "_clean", all_idx)
                add(k + "_drop", all_idx)
        add("switch", swaps(E, H, ii["e"], ii["h"], Q[:, 0], r))
        newQ = np.where(Q > 0, 2.5, 0.0)
        EC, HC = dist(newQ)
        add("cap", swaps(EC, HC, closest(EC, 10), closest(HC, 10), newQ[:, 0], r))
        for k, bound in [
            ("e", r[None, :] / np.maximum(2 * Q, 1.0e-12)),
            ("h", np.tanh(r[None, :] / 2) / np.maximum(np.tanh(Q), 1.0e-12)),
        ]:
            beat = (cosine > bound) & (r[None, :] > 0)
            # Count displaced slots and tie exceptions independently of top-k ordering.
            occ = (r[ii[k]] == 0).sum(1)
            ties = ((np.abs(cosine - bound) < 1.0e-9) & (r[None, :] > 0)).any(1)
            pred = np.clip(10 - beat.sum(1), 0, len(zeros))
            assert np.all((occ == pred) | ties | (Q[:, 0] == 0))
            add(k + "_audit", np.stack([occ, pred, ties], 1))
        # Worst-case minimum slots for ten low-norm candidates at most 0.05 from origin.
        keep = H.copy()
        keep[:, zeros] = np.inf
        add("low", np.clip(10 - (keep <= np.cosh(Q + 0.05)).sum(1), 0, 10))
    result = {k: np.concatenate(v).astype("int32") for k, v in out.items()}
    assert result["cap"][:, 0].sum() == result["cap"][:, 1].sum()
    atomic(
        np.savez_compressed,
        path,
        **result,
        q=q.astype("float32"),
        r=r.astype("float32"),
    )
    print(*item, flush=True)


if __name__ == "__main__":
    jobs = [
        (ds, m, s)
        for ds in ("stack", "clinc", "mass", "bank")
        for m in ["mini", "qwen"]
        for s in train.SEEDS
        if not (RUN / f"{ds}-{m}-{s}-origin.npz").exists()
    ]
    with mp.get_context("spawn").Pool(4) as cpu:
        cpu.map(run, jobs, chunksize=1)
