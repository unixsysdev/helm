import csv

import numpy as np
from logits import scores
from programs import LEVELS, SHAPES, TASKS, R, load


def evaluate():
    z = scores()
    stats = []
    for t in TASKS:
        rows, b = load(t)
        k = LEVELS[t]

        def pick(block):
            return [j for j in range(*b[block]) if (t, j) in z]

        ids = pick("atoms")
        table = np.argmax([z[t, j] for j in ids], axis=1).reshape(2, k, k)

        def solve(tree):
            if isinstance(tree, int):
                return tree
            o, x, y = tree
            return table[o, solve(x), solve(y)]

        for split in ["train", "atoms", *SHAPES]:
            ids = (
                sum([pick("train" + str(j)) for j in range(4)], [])
                if split == "train"
                else pick(split)
            )
            logits = np.stack([z[t, j] for j in ids]).astype(float)
            labels = np.array([rows[j][2] for j in ids])
            assert len(ids) == dict(train=512, atoms=2 * k * k).get(split, 40)
            correct = logits.argmax(-1) == labels
            if split == "atoms":
                print(
                    "atom misses",
                    t,
                    [
                        (rows[j][1], v.argmax().item(), rows[j][2])
                        for j, v in zip(ids, logits)
                        if v.argmax() != rows[j][2]
                    ],
                )
            p = np.exp(logits - logits.max(1, keepdims=True))
            p /= p.sum(1, keepdims=True)
            margin = -np.diff(np.sort(logits, axis=1)[:, -2:][:, ::-1], axis=1)
            rec = dict(
                task=t,
                split=split,
                n=len(ids),
                acc=correct.mean(),
                pair=correct.reshape(-1, 2).all(1).mean() if split != "atoms" else "",
                margin=margin.mean(),
                entropy=-(p * np.log(p)).sum(1).mean(),
            )
            if split in SHAPES:
                for s in [split, "blind_" + split]:
                    hit = np.array(
                        [solve(tree) == ans for _, tree, ans in rows[slice(*b[s])]]
                    )
                    if s == split:
                        rec.update(
                            table_acc=hit.mean(),
                            table_pair=hit.reshape(-1, 2).all(1).mean(),
                        )
                    else:
                        rec.update(table_blind=hit.mean())
            stats.append(rec)
            if split in ("train", "atoms", "same", "deep", "far"):
                print(
                    t,
                    split,
                    *(
                        round(x, 3) if x != "" else "-"
                        for x in [
                            rec["acc"],
                            rec["pair"],
                            rec.get("table_pair", ""),
                            rec["margin"],
                            rec["entropy"],
                        ]
                    ),
                )
    with (R / "teacher.csv").open("w") as f:
        w = csv.DictWriter(f, lineterminator="\n", fieldnames=stats[-1])
        w.writeheader()
        w.writerows(stats)


if __name__ == "__main__":
    evaluate()
