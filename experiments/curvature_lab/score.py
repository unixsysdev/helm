"""Pack query-level scores, without including benchmark utterances in the public outputs."""

import csv
import sys

import numpy as np

from artifacts import atomic
from corpus import OUT, W
from corpus import PRIMARY as SETS
from train import RUN, SEEDS


def main(SETS=SETS):
    from artifacts import require

    suffixes = ("", "-char", "-pair", "-strict", "-hub")
    require(
        (
            RUN / f"{d}-{m}-{s}{suffix}.npz"
            for d in SETS
            for m in ("mini", "qwen")
            for s in SEEDS
            for suffix in suffixes
        ),
        "all fitting stages in reproduce.sh",
    )
    require((W / f"{d}-lexical.npz" for d in SETS), "characters.py")
    rows = []
    traffic = []
    for ds in SETS:
        with np.load(W / f"{ds}-base.npz") as data:
            y = data["y"]
            n = int(data["n"])
            _, ids = np.unique(y, return_inverse=True)
            labels = ids[n:]
            lens = data["lengths"]
            common = {k: data[k] for k in ("tfidf", "length", "svd")}
        out = {"labels": labels.astype("uint16"), "lengths": lens[n:]}
        with np.load(W / f"{ds}-lexical.npz") as lexical:
            common.update(dict(lexical))
        for m in ["qwen", "mini"]:
            teacher = np.load(W / f"{ds}-{m}-near.npz")["test"]
            scores = {}
            for seed in SEEDS:
                run = f"{ds}-{m}-{seed}"
                inputs = {**common, "teacher": teacher}
                for suffix in suffixes:
                    with np.load(RUN / f"{run}{suffix}.npz") as saved:
                        for k in saved.files:
                            inputs[k] = saved[k]
                for k, i in inputs.items():
                    if k.endswith(("_loss", "_r", "_popular")):
                        continue
                    assert i.shape == (len(labels), 10) and i.min() >= 0 and i.max() < n
                    assert np.all(np.diff(np.sort(i, axis=1), axis=1) > 0)
                    count = np.bincount(i.ravel(), minlength=n)
                    rkey = (k if k != "switched" else "hyp") + "_r"
                    traffic.append(
                        [
                            ds,
                            m,
                            k,
                            seed,
                            np.sort(count)[-int(np.ceil(n * 0.01)) :].sum() / i.size,
                            (count > 0).mean(),
                            int(count.max()),
                            count[inputs[k + "_popular"]].sum() / i.size
                            if k + "_popular" in inputs
                            else "",
                            (
                                inputs[rkey][:n] @ count / i.size
                                - inputs[rkey][:n].mean()
                            )
                            if rkey in inputs
                            else "",
                        ]
                    )
                    hit = (ids[i] == labels[:, None]).sum(1).astype("uint8")
                    recall = (
                        (i[:, :, None] == teacher[:, None, :])
                        .any(2)
                        .sum(1)
                        .astype("uint8")
                    )
                    for suf, v in [("hit", hit), ("overlap", recall)]:
                        scores.setdefault(f"{m}.{k}.{suf}", []).append(v)
                    if k + "_r" in inputs:
                        r = inputs[k + "_r"][n:]
                        rows.append(
                            [
                                ds,
                                m,
                                k,
                                seed,
                                np.mean(r),
                                np.std(r),
                                np.mean(r == 0),
                                np.corrcoef(r, lens[n:])[0, 1],
                                inputs.get(k + "_loss", ""),
                            ]
                        )
            out.update({k: np.stack(v) for k, v in scores.items()})
        atomic(np.savez_compressed, OUT / f"{ds}.npz", **out)
    prefix = "stack-" if SETS == ["stack"] else ""
    with (OUT / (prefix + "traffic.csv")).open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            "data teacher method seed top1_share coverage max_count train_top_share radius_shift".split()
        )
        w.writerows(traffic)
    with (OUT / (prefix + "radii.csv")).open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            "data teacher method seed mean sd zero length_corr train_loss_tail".split()
        )
        w.writerows(rows)
    print("All required fits checked", SETS, flush=True)


if __name__ == "__main__":
    main(["stack"] if "stack" in sys.argv else SETS)
