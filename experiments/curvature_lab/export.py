"""Reproduce the fixed seed, export teacher-free NumPy weights and verify every query."""

import json

from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer

from artifacts import atomic
from corpus import HERE, SETS, sample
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


def features_for(texts, n):
    h = HashingVectorizer(
        analyzer="char_wb",
        ngram_range=(2, 4),
        n_features=8192,
        alternate_sign=False,
        norm=None,
        dtype=np.float32,
    )
    z = h.transform(texts)
    tf = TfidfTransformer(sublinear_tf=True).fit(z[:n])
    c = tf.transform(z).tocsr()
    c.sort_indices()
    return c, tf.idf_


def run(ds):
    torch.set_num_threads(1)
    features.top10 = torch_top10
    folder = HERE / "students"
    folder.mkdir(exist_ok=True)
    texts, labels, n = sample(ds)
    y, ids = np.unique(labels, return_inverse=True)
    x, idf = features_for(texts, n)
    assert (x != sp.load_npz(W / f"{ds}-char.npz")).nnz == 0
    idx = np.load(W / f"{ds}-qwen-near.npz")["train"]
    teacher = load_file(W / f"{ds}-qwen.safetensors")["x"][:n].contiguous()
    w, loss = fit(x, packed(x[:n]), teacher, idx, 11, "unit")
    v = encode(x, w, "unit")
    hit = features.near(v, n)
    assert np.array_equal(hit, np.load(RUN / f"{ds}-qwen-11-char.npz")["char_unit"])
    atomic(
        np.savez_compressed,
        folder / f"{ds}.npz",
        weight=w.numpy(),
        idf=idf,
        gallery=v[:n],
        labels=ids[:n].astype("uint16"),
        names=y,
    )
    score = (ids[hit] == ids[n:, None]).mean(1)
    groups, c = np.unique(ids[n:], return_inverse=True)
    print(
        ds,
        "macro",
        np.mean(np.bincount(c, weights=score) / np.bincount(c)),
        n,
        len(score),
        flush=True,
    )
    vectors = [
        {"text": s, "x": encode(features_for_simple([s], idf), w, "unit")[0].tolist()}
        for s in [
            "Where is my debit card?",
            "turn down the kitchen lights",
            "when does the train leave",
            "How to reverse a list in Python?",
            "Check my account balance",
            "play music",
            "hello world",
            "What is the weather tomorrow?",
            "reset my password",
            "How can I cancel a transfer?",
            "A  b test 2.5.",
            "résumé déjà vu",
            "¿Qué hora es?",
            "🙂",
        ]
    ]
    (W / f"{ds}-probes.json").write_text(json.dumps(vectors))


def features_for_simple(texts, idf):
    h = HashingVectorizer(
        analyzer="char_wb",
        ngram_range=(2, 4),
        n_features=8192,
        alternate_sign=False,
        norm=None,
        dtype=np.float32,
    )
    z = h.transform(texts)
    tf = TfidfTransformer(sublinear_tf=True)
    tf.idf_ = idf
    return tf.transform(z)


if __name__ == "__main__":
    for ds in SETS:
        run(ds)
