"""No labels needed for feature construction. Exact top ten, ordered by row ID on ties."""

import numpy as np
import scipy.sparse as sp
from safetensors.numpy import load_file
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from threadpoolctl import threadpool_limits

from artifacts import atomic
from corpus import SETS, W, sample


def matrix(ds):
    texts, labels, n = sample(ds)
    vec = TfidfVectorizer(
        token_pattern=r"(?u)\b\w+\b",
        ngram_range=(1, 2),
        max_features=8192,
        sublinear_tf=True,
        dtype=np.float32,
    )
    vec.fit(texts[:n])
    x = vec.transform(texts).tocsr()
    x.sort_indices()
    return x, vec, np.array(labels), n


def top10(cost):
    # First select exact kth cost, then use sorted column IDs to break boundary ties.
    if cost.shape[1] < 11:
        raise ValueError("Need at least 11 candidates")
    idx = np.argpartition(cost, 10, axis=1)[:, :11]
    val = np.take_along_axis(cost, idx, 1)
    i = np.lexsort((idx, val), axis=1)
    idx = np.take_along_axis(idx, i, 1)
    val = np.take_along_axis(val, i, 1)
    for r in np.flatnonzero(val[:, 9] == val[:, 10]):
        bound = val[r, 9]
        better = idx[r, :10][val[r, :10] < bound]
        idx[r, len(better) : 10] = np.flatnonzero(cost[r] == bound)[: 10 - len(better)]
    return idx[:, :10].copy()


def near(x, n, metric="flat", train=False):
    a = x[:n]
    b = x[:n] if train else x[n:]
    if metric == "flat":

        def norm(t):
            return (
                np.asarray(t.multiply(t).sum(1)).ravel()
                if sp.issparse(t)
                else np.einsum("ij,ij->i", t, t)
            )

        left = norm(a)
        right = norm(b)
    elif metric == "hyp":

        def lift(z):
            r = np.linalg.norm(z, axis=1).clip(1.0e-7)
            return z * (np.sinh(r) / r)[:, None], np.cosh(r)

        a, left = lift(a)
        b, right = lift(b)
    result = []
    for i in range(0, b.shape[0], 320):
        part = b[i : i + 320]
        if metric == "length":
            cost = np.abs(part[:, 0, None] - a[None, :, 0])
        else:
            prod = part @ a.T
            if sp.issparse(prod):
                prod = prod.toarray()
            cost = (
                right[i : i + 320, None] * left[None, :] - prod
                if metric == "hyp"
                else right[i : i + 320, None] + left[None, :] - 2 * prod
            )
        if train:
            cost[np.arange(len(cost)), i + np.arange(len(cost))] = np.inf
        result.append(top10(cost))
    return np.concatenate(result).astype(np.int32)


def prepare(ds):
    x, vec, y, n = matrix(ds)
    atomic(sp.save_npz, W / f"{ds}-x.npz", x)
    lengths = np.array([len(t) for t in sample(ds)[0]], dtype=np.int32)
    svd = TruncatedSVD(n_components=32, random_state=11, n_iter=7).fit(x[:n])
    base = {
        "tfidf": near(x, n),
        "length": near(lengths[:, None], n, "length"),
        "svd": near(svd.transform(x), n),
        "lengths": lengths,
        "n": n,
        "y": y,
    }
    atomic(np.savez, W / f"{ds}-base.npz", **base)
    print(ds, "ready", x.shape, "zero rows", np.sum(np.diff(x.indptr) == 0), flush=True)


def teacher(ds, name):
    v = load_file(W / f"{ds}-{name}.safetensors")["x"]
    n = int(np.load(W / f"{ds}-base.npz")["n"])
    tr = near(v, n, train=True)
    assert not (tr == np.arange(n)[:, None]).any()
    atomic(np.savez, W / f"{ds}-{name}-near.npz", train=tr, test=near(v, n))
    print("teacher ready", ds, name, flush=True)


if __name__ == "__main__":
    import sys

    with threadpool_limits(4):
        for ds in SETS:
            if not (W / f"{ds}-base.npz").exists():
                prepare(ds)
            for name in sys.argv[1:] or ["mini", "qwen"]:
                if not (W / f"{ds}-{name}.safetensors").exists():
                    raise FileNotFoundError(f"Run embed.py first for {ds} {name}")
                if not (W / f"{ds}-{name}-near.npz").exists():
                    teacher(ds, name)
