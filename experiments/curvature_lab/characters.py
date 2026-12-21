"""Exploratory representation ablation and a strong lexical baseline."""

from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer

from artifacts import atomic
from corpus import SETS, sample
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


def cosine(x, n):
    out = []
    for i in range(n, x.shape[0], 320):
        out.append(torch_top10(-(x[i : i + 320] @ x[:n].T).toarray()))
    return np.concatenate(out).astype("int32")


def prepare(ds):
    x = sp.load_npz(W / f"{ds}-x.npz")
    texts, _, n = sample(ds)
    z = HashingVectorizer(
        analyzer="char_wb",
        ngram_range=(2, 4),
        n_features=8192,
        alternate_sign=False,
        norm=None,
        dtype=np.float32,
    ).transform(texts)
    tf = TfidfTransformer(sublinear_tf=True).fit(z[:n])
    c = tf.transform(z).tocsr()
    c.sort_indices()
    assert np.all(np.diff(c.indptr) > 0)
    atomic(
        np.savez, W / f"{ds}-lexical.npz", tfidf_cos=cosine(x, n), char_cos=cosine(c, n)
    )
    atomic(sp.save_npz, W / f"{ds}-char.npz", c)
    print(ds, "character baseline ready", flush=True)


def run(item):
    ds, m, seed = item
    torch.set_num_threads(1)
    features.top10 = torch_top10
    path = RUN / f"{ds}-{m}-{seed}-char.npz"
    if path.exists():
        return
    x = sp.load_npz(W / f"{ds}-char.npz")
    nearest = np.load(W / f"{ds}-{m}-near.npz")["train"]
    n = len(nearest)
    teacher = load_file(W / f"{ds}-{m}.safetensors")["x"][:n].contiguous()
    bag = packed(x[:n])
    out = {}
    for a in ("hyp", "unit"):
        table, loss = fit(x, bag, teacher, nearest, seed, a)
        v = encode(x, table, a)
        assert np.linalg.norm(v, axis=1).min() > 0
        out["char_" + a] = features.near(v, n)
        if a == "hyp":
            out["char_switched"] = features.near(v, n, "hyp")
    atomic(np.savez, path, **out)
    print(*item, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    for ds in SETS:
        if not (W / f"{ds}-char.npz").exists():
            prepare(ds)
    jobs = [(ds, m, s) for m in ["mini", "qwen"] for ds in SETS for s in train.SEEDS]
    with mp.get_context("spawn").Pool(3) as cpu:
        cpu.map(run, jobs, chunksize=1)
