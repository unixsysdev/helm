"""Generate interleaved Python programs. No model or model prediction is input."""

import hashlib
import json
import os
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent
R = HERE / "results"
W = Path(os.environ.get("FORECAST_WORK", HERE / "scratch"))
R.mkdir(exist_ok=True)
W.mkdir(exist_ok=True, parents=True)
TASKS = ("record", "copy", "choice", "sum", "position", "symbols", "extrema")
MODELS = ("q3", "q35", "q4")
VARS = "abcdefghjkmnpqrstuvwxyz"


def step(t, name, x, g):
    v = g.randrange(4)
    if t == "record":
        return str(v), v
    if t == "copy":
        return name, x
    if t == "choice":
        return (
            (name + " if True else " + str(v))
            if g.getrandbits(1)
            else (str(v) + " if False else " + name)
        ), x
    if t == "sum":
        sign = g.choice([-1, 1]) if x in (1, 2) else (1 if x == 0 else -1)
        return name + ("+" if sign == 1 else "-") + "1", x + sign
    if t == "position":
        sign = g.choice([-1, 1])
        return "(" + name + ("+" if sign == 1 else "-") + "1)%4", (x + sign) % 4
    if t == "symbols":
        p = g.sample(range(4), 4)
        return "(" + ",".join(map(str, p)) + ")[" + name + "]", p[x]
    if t == "extrema":
        op = g.choice([min, max])
        return f"{op.__name__}({name},{v})", op(x, v)
    raise ValueError(t)


def make(t, h, short, layout, g):
    eq = "=" if layout == "plain" else " = "
    names = g.sample(VARS, 2 * (h + 1))
    vals = [g.randrange(4), g.randrange(4)]
    lines = []
    chain = [[], []]
    for j in range(h + 1):
        for lane in g.sample([0, 1], 2):
            name = names[2 * j + lane]
            if j == 0:
                code = str(vals[lane])
                x = vals[lane]
            else:
                index = 0 if short == lane and j == h else -1
                parent, prior = chain[lane][index]
                code, x = step(t, parent, prior, g)
            chain[lane].append((name, x))
            lines.append(name + eq + code)
    body = "\n".join(lines)
    return body, [u[-1][0] for u in chain], [u[-1][1] for u in chain]


def prompt(row, side):
    return row["body"] + "\nprint(" + row["asks"][side] + ")\n# Output: "


def build():
    g = random.Random(3101212026)
    seen = set()
    sets = {}
    for split, heights, num in [
        ("gate", [1], 48),
        ("fit", [1, 2, 3], 72),
        ("test", [5, 7], 72),
    ]:
        rows = []
        ys = []
        for t in TASKS:
            for h in heights:
                layouts = ["plain", "spaced"] if split == "test" else ["plain"]
                for layout in layouts:
                    modes = [-1, 0, 1] if h > 1 and t != "record" else [-1]
                    n = num // (len(layouts) * len(modes))
                    assert n % 12 == 0
                    for jump in modes:
                        todo = {
                            (a, b): n // 12
                            for a in range(4)
                            for b in range(4)
                            if a != b
                        }
                        while sum(todo.values()) > 0:
                            body, asks, answers = make(t, h, jump, layout, g)
                            key = body.replace(" ", "")
                            if not todo.get(tuple(answers), 0) or key in seen:
                                continue
                            seen.add(key)
                            todo[tuple(answers)] -= 1
                            row = dict(
                                task=t,
                                h=h,
                                layout=layout,
                                jump=jump,
                                body=body,
                                asks=asks,
                            )
                            # Execute only the grammar constructed above.
                            for side, y in enumerate(answers):
                                result = []
                                exec(
                                    compile(prompt(row, side), "<generated>", "exec"),
                                    {
                                        "__builtins__": dict(
                                            print=result.append, min=min, max=max
                                        )
                                    },
                                )
                                assert result == [y]
                            rows.append(row)
                            ys.append(answers)
        order = g.sample(range(len(rows)), len(rows))
        sets[split] = ([rows[i] for i in order], [ys[i] for i in order])
    return sets


def load(split):
    return json.loads((HERE / (split + ".json")).read_text())


def labels(split):
    return json.loads((R / (split + "_answers.json")).read_text())


def write_prompts(rows, dest):
    with dest.open("w") as f:
        for i, row in enumerate(rows):
            for j in (0, 1):
                s = prompt(row, j)
                assert s.isascii()
                print(i * 2 + j, len(s), file=f)
                print(s, file=f)


if __name__ == "__main__":
    for s, (xs, y) in build().items():
        z = json.dumps(xs, separators=(",", ":"))
        (HERE / (s + ".json")).write_text(z)
        (R / (s + "_answers.json")).write_text(json.dumps(y))
        write_prompts(xs, W / (s + ".txt"))
        print(s, len(xs) * 2, hashlib.sha256(z.encode()).hexdigest())
