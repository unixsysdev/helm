"""Generate controlled Python inputs. Recreate all reference outputs independently."""

import ast
import hashlib
import itertools
import json
import os
import random
from collections import Counter
from pathlib import Path

BASE = Path(__file__).resolve().parent
R = BASE / "results"
W = Path(os.environ.get("COMP_WORK", BASE / "scratch"))
W.mkdir(exist_ok=True, parents=True)
R.mkdir(exist_ok=True)
LETTERS = "abcdefghjkmnpqrstuvwxyz"
ORDER = (
    "base",
    "liveX",
    "liveY",
    "deadX",
    "deadY",
    "nearX",
    "nearY",
    "noteX",
    "noteY",
    "trim",
    "liveXX",
    "liveXY",
    "liveYX",
    "liveYY",
)
MODES = tuple(
    (name[:5] if i >= 10 else name, "TXY".index(name[-1]) if i >= 10 else 0)
    for i, name in enumerate(ORDER)
)


def generate():
    g = random.Random(437821)
    rows = []
    for group, blocks in [("copy", 144), ("reflect", 72), ("same", 48)]:
        triples = list(itertools.permutations(range(4), 3))
        finals = list(itertools.permutations(range(3)))
        # Cross all 24 digit triples with six final line orders on the primary task.
        if group == "same":
            cases = [((d, d, d), f) for f in finals for d in range(4)] * 2
        else:
            cases = [(t, f) for t in triples for f in finals]
        if group == "reflect":
            g.shuffle(triples)
            cases = [
                (t, finals[(i + j * 2) % 6])
                for i, t in enumerate(triples)
                for j in range(3)
            ]
        assert len(cases) == blocks
        g.shuffle(cases)
        starts = finals * (blocks // 6)
        g.shuffle(starts)
        for t, first in zip(cases, starts, strict=True):
            digits, last = t
            idx = len(rows)
            names = g.sample(LETTERS, 18)
            order = [first] + [g.sample([0, 1, 2], 3) for _ in range(4)] + [last]
            for flip in range(1 if group == "same" else 2):
                answers = digits if flip == 0 else (digits[0], digits[2], digits[1])
                rows.append(
                    dict(
                        group=group,
                        layout=idx,
                        mirror=flip,
                        names="".join(names),
                        order=[list(p) for p in order],
                        digits=list(answers),
                    )
                )
    assert len(rows) == 480
    return rows


def statements(row, variant):
    # Three rows at each of six rounds. T is never altered.
    names = row["names"]
    out = []
    for k, lanes in enumerate(row["order"]):
        for lane in lanes:
            if variant == "trim" and lane:
                continue
            lhs = names[3 * k + lane]
            if not k:
                literal = row["digits"][lane]
                rhs = str(3 - literal if row["group"] == "reflect" else literal)
            else:
                parent = k - 1
                if lane and variant.endswith("TXY"[lane]):
                    if variant.startswith("live") and k == 5:
                        parent = 0
                    if variant.startswith(("dead", "near")) and k == 4:
                        parent = 0
                    if variant.startswith("dead") and k == 5:
                        parent = 3
                rhs = names[3 * parent + lane]
                if row["group"] == "reflect" and k == 5:
                    rhs = "3 - " + rhs
            line = lhs + (" = " if row["group"] == "reflect" else "=") + rhs
            out.append((lane, k, line))
    return out


def prompt(row, variant, lane=0):
    return (
        "\n".join(s for _, _, s in statements(row, variant))
        + (
            "\n# " + row["names"]["TXY".index(variant[-1])]
            if variant.startswith("note")
            else ""
        )
        + "\nprint("
        + row["names"][15 + lane]
        + ")\n# Output: "
    )


def checked(rows):
    # Only use the closed generator above. Never execute archived or user program text.
    assert rows == generate()
    source = []
    for row in rows:
        t = prompt(row, "trim")
        for a in ("X", "Y"):
            live = prompt(row, "live" + a)
            dead = prompt(row, "dead" + a)
            assert Counter(live) == Counter(dead)
            assert sum(x != y for x, y in zip(live, dead, strict=True)) == 2
        for variant, lane in MODES:
            src = prompt(row, variant, lane)
            assert src.isascii()
            lines = statements(row, variant)
            assert [s for c, _, s in lines if c == 0] == t.splitlines()[:-2]
            # All terminal outputs and every intermediate value are invariant.
            env = {"__builtins__": {}}
            exec(compile("\n".join(s for _, _, s in lines), "<generated>", "exec"), env)
            for c, k, line in lines:
                exp = row["digits"][c]
                if row["group"] == "reflect" and k < 5:
                    exp = 3 - exp
                assert env[line[0]] == exp
            got = []
            exec(
                compile(src, "<generated>", "exec"),
                {"__builtins__": dict(print=got.append)},
            )
            assert got == [row["digits"][lane]]
            if lane == 0:
                tree = ast.parse(src)
                parents = {
                    u.targets[0].id: [
                        n.id for n in ast.walk(u.value) if isinstance(n, ast.Name)
                    ]
                    for u in tree.body[:-1]
                }
                for c in range(1 if variant == "trim" else 3):
                    name = row["names"][15 + c]
                    depth = 0
                    while parents[name]:
                        (name,) = parents[name]
                        depth += 1
                    expected = 5
                    if c and variant.endswith("TXY"[c]):
                        expected = {"live": 1, "dead": 4, "near": 2, "note": 5}[
                            variant[:-1]
                        ]
                    assert depth == expected
            source.append(src)
    return source


def write(source, dest):
    with dest.open("w") as f:
        for i, s in enumerate(source):
            print(i, len(s), file=f)
            print(s, file=f)


def digest(p):
    return hashlib.sha256((BASE / p).read_bytes()).hexdigest()


def verify():
    hashes = json.loads((BASE / "frozen.json").read_text())
    for name, value in hashes.items():
        if digest(name) != value:
            raise ValueError(name)
    print("Verified", len(hashes), "frozen inputs")


if __name__ == "__main__":
    rows = generate()
    inputs = checked(rows)
    text = json.dumps(rows, separators=(",", ":")) + "\n"
    if (BASE / "frozen.json").exists():
        verify()
        assert text == (BASE / "layouts.json").read_text()
    else:
        (BASE / "layouts.json").write_text(text)
    write(inputs, W / "trials.txt")
    print(len(inputs), "prompts checked", digest("layouts.json"))
