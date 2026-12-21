"""Fresh copy programs for a separate, post-discovery test of one-letter comments."""

import ast
import itertools
import json
import random
import sys
import numpy as np
from designs import BASE, LETTERS, R, W, prompt, write, digest
from analysis import attribution, save, summarize

NAMES = (
    "plain",
    "unused",
    "rootT",
    "rootX",
    "rootY",
    "midT",
    "midX",
    "midY",
    "endT",
    "endX",
    "endY",
    "firstT",
    "firstX",
    "firstY",
)


def materials():
    g = random.Random(582113)
    finals = list(itertools.permutations(range(3)))
    starts = finals * 24
    g.shuffle(starts)
    cases = list(itertools.product(itertools.permutations(range(4), 3), finals))
    g.shuffle(cases)
    rows = []
    for i, ((digits, last), first) in enumerate(zip(cases, starts, strict=True)):
        names = g.sample(LETTERS, 19)
        rows.append(
            dict(
                group="copy",
                layout=i,
                digits=list(digits),
                names="".join(names[:18]),
                unused=names[-1],
                order=[list(first)]
                + [g.sample([0, 1, 2], 3) for _ in range(4)]
                + [list(last)],
            )
        )
    return rows


def variants(r):
    plain = prompt(r, "base")

    def add(name):
        return plain.replace("print(", "# " + name + "\nprint(")

    return (
        [plain, add(r["unused"])]
        + [add(r["names"][k + i]) for k in (0, 6, 15) for i in range(3)]
        + ["# " + r["names"][i] + "\n" + plain for i in range(3)]
    )


def check():
    for path, val in json.loads((BASE / "comment_lock.json").read_text()).items():
        if digest(path) != val:
            raise ValueError(path)


def prepare():
    check()
    rows = materials()
    assert rows == json.loads((BASE / "comments.json").read_text())
    old = {prompt(r, "base") for r in json.loads((BASE / "layouts.json").read_text())}
    items = []
    for row in rows:
        texts = variants(row)
        assert texts[0] not in old
        for txt in texts:
            assert ast.dump(ast.parse(txt)) == ast.dump(ast.parse(texts[0]))
            output = []
            exec(
                compile(txt, "<generated>", "exec"),
                {"__builtins__": dict(print=output.append)},
            )
            assert output == [row["digits"][0]]
        items.extend(texts)
    assert len(items) == 2016
    write(items, W / "comments.txt")
    print("2016 verified prompts, all program syntax trees match within layout.")


def capture():
    check()
    a = np.fromfile(
        W / "comments.bin",
        dtype=[("i", "<i4"), ("n", "<i4"), ("free", "<i4"), ("z", "<f4", (5,))],
    )
    a.sort(order="i")
    assert np.array_equal(a["i"], np.arange(2016))
    n = a["n"].reshape(-1, 14)
    assert (n[:, 1:11] == n[:, [1]]).all() and (n[:, 11:] == n[:, [11]]).all()
    z = a["z"][:, :4].reshape(-1, 14, 4)
    assert np.isfinite(z).all()
    np.savez_compressed(R / "comments.npz", z=z, n=n, free=a["free"].reshape(-1, 14))


def analyze(folder=R):
    check()
    rows = materials()
    y = np.array([r["digits"] for r in rows])
    with np.load(R / "comments.npz") as f:
        p = f["z"].argmax(2)
        n = f["n"]
        free = f["free"]
    assert p.shape == (144, 14) and (n[:, 1:11] == n[:, [1]]).all()
    assert ((free == -1) | (free == p)).all()
    hit = (p == y[:, [0]]).astype(float)
    values = {"plain": hit[:, 0], "unused": hit[:, 1], "legal": (free >= 0).mean(1)}
    for arm, j in zip(("root", "mid", "end", "first"), (2, 5, 8, 11)):
        values[arm + "_capture"] = attribution(p[:, j + 1 : j + 3], y)
        values[arm + "_target"] = hit[:, j]
        values[arm + "_rival"] = hit[:, j + 1 : j + 3].mean(1)
        values[arm + "_vs_unused"] = hit[:, j] - hit[:, 1]
        values[arm + "_vs_plain"] = hit[:, j] - hit[:, 0]
        values[arm + "_rival_vs_unused"] = values[arm + "_rival"] - hit[:, 1]
        values[arm + "_follow"] = (p[:, j + 1 : j + 3] == y[:, 1:]).all(1)
    out = summarize("q4", "comment", "copy", np.arange(len(rows)), values)
    save("comment_summary", out, folder)
    save(
        "comment_choices",
        [
            dict(
                layout=i,
                target=r["digits"][0],
                X=r["digits"][1],
                Y=r["digits"][2],
                **dict(zip(NAMES, p[i])),
            )
            for i, r in enumerate(rows)
        ],
        folder,
    )
    print(out[:6])


if __name__ == "__main__":
    {"prepare": prepare, "capture": capture, "analyze": analyze}[sys.argv[1]]()
