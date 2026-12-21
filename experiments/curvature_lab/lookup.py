"""Use an exported student locally. No PyTorch model or downloads required."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer


def lookup(dataset, query, k=10):
    if dataset not in ("clinc", "bank", "mass", "stack"):
        raise ValueError("Unknown dataset")
    if not query.strip():
        raise ValueError("Enter some text")
    path = Path(__file__).resolve().parent / "students" / f"{dataset}.npz"
    if not path.exists():
        raise FileNotFoundError("Run the export stage before using lookup")
    with np.load(path, allow_pickle=False) as data:
        h = HashingVectorizer(
            analyzer="char_wb",
            ngram_range=(2, 4),
            n_features=8192,
            alternate_sign=False,
            norm=None,
            dtype=np.float32,
        )
        tf = TfidfTransformer(sublinear_tf=True)
        tf.idf_ = data["idf"]
        z = tf.transform(h.transform([query])) @ data["weight"]
        if np.linalg.norm(z) == 0:
            raise ValueError("The query has no usable features")
        z /= np.linalg.norm(z)
        order = np.argsort(np.sum((data["gallery"] - z) ** 2, axis=1), kind="stable")[
            :k
        ]
        return Counter(data["names"][data["labels"][order]]).most_common()


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("dataset", choices=("clinc", "bank", "mass", "stack"))
    p.add_argument("query")
    args = p.parse_args()
    for name, num in lookup(args.dataset, args.query):
        print(num, str(name))
