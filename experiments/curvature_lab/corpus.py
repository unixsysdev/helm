"""Build the three fixed retrieval cohorts and compute their text fingerprints."""

import csv
import gzip
import hashlib
import json

from fetch import HERE, W

PRIMARY = ("clinc", "bank", "mass")
SETS = PRIMARY + ("stack",)
OUT = HERE / "results"
OUT.mkdir(exist_ok=True)


def raw(name, split):
    if name == "stack":
        titles = (W / "stack-title.txt").read_text().splitlines()
        labels = (W / "stack-label.txt").read_text().splitlines()
        assert len(titles) == len(labels) == 20000
        for t, l in zip(titles, labels, strict=True):
            key = " ".join(t.casefold().split())
            test = int(hashlib.sha256(key.encode()).hexdigest(), 16) % 5 == 0
            if test == (split == "test"):
                yield t, l
    elif name == "clinc":
        yield from json.loads((W / "clinc.json").read_text())[split]
    elif name == "bank":
        with (W / f"bank-{split}.csv").open() as f:
            for row in csv.DictReader(f):
                yield row["text"], row["category"]
    else:
        assert name == "mass"
        with gzip.open(W / f"mass-{split}.json.gz", "rt") as f:
            for line in f:
                row = json.loads(line)
                yield row["text"], row["label"]


def sample(name):
    seen = set()
    rows = []
    counts = {}
    for split in ("train", "test"):
        for text, label in raw(name, split):
            key = " ".join(text.casefold().split())
            if key in seen or not key:
                continue
            seen.add(key)
            rows.append((text, label))
        counts[split] = len(rows)
    train = counts["train"]
    x, y = map(list, zip(*rows))
    assert set(y[train:]) <= set(y[:train])
    return x, y, train


def manifest():
    m = {}
    for ds in SETS:
        x, y, n = sample(ds)
        m[ds] = {
            "n": n,
            "q": len(x) - n,
            "classes": len(set(y)),
            "raw": [len(list(raw(ds, s))) for s in ("train", "test")],
            "names": sorted(set(y)),
            "digest": hashlib.sha256(
                json.dumps([x, y], ensure_ascii=False).encode()
            ).hexdigest(),
        }
        print(ds, n, len(x) - n, len(set(y)), m[ds]["raw"])
    path = HERE / "cohorts.json"
    if path.exists():
        assert json.loads(path.read_text()) == m
    else:
        path.write_text(json.dumps(m, indent=2) + "\n")


if __name__ == "__main__":
    manifest()
