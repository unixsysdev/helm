"""Fresh paired programs for the second edition of Failure Forecast."""

import json
import random

from forecast import parse
from programs import HERE, R, VARS, W, load, prompt, step
from treatment import rewrite

FAMILIAR = ("copy", "choice", "sum", "position", "extrema")
NEW = ("reflect", "distance")
TAGS = ("q4", "q3")


def operation(task, ref, x, rng):
    if task == "reflect":
        return f"3-{ref}", 3 - x
    if task == "distance":
        v = rng.randrange(4)
        return f"abs({ref}-{v})", abs(x - v)
    return step(task, ref, x, rng)


def example(task, h, levels, layout, last, rng):
    names = rng.sample(VARS, 2 * (h + 1))
    eq = "=" if layout == "plain" else " = "
    lines, lanes = [], [[], []]
    for j in range(h + 1):
        for lane in [1 - last, last] if j == h else rng.sample([0, 1], 2):
            name = names[2 * j + lane]
            if j:
                ref, x = lanes[lane][0 if j == 1 + h - levels[lane] else -1]
                expr, v = operation(task, ref, x, rng)
            else:
                v = rng.randrange(4)
                expr = str(v)
            lanes[lane].append((name, v))
            lines.append(name + eq + expr)
    return dict(
        body="\n".join(lines),
        asks=[a[-1][0] for a in lanes],
        task=task,
        h=h,
        layout=layout,
        depth=list(levels),
    ), [a[-1][1] for a in lanes]


def generate():
    rng = random.Random(920261221)
    seen = {
        r["body"].replace(" ", "")
        for split in ("fit", "gate", "test", "stress")
        for r in load(split)
    }
    entries = []
    for task in FAMILIAR + NEW:
        for h in (6, 8):
            for layout in ("plain", "spaced"):
                for cell, levels in enumerate(((h, h), (4, 4), (1, h), (3, h - 1))):
                    answers = [(a, b) for a in range(4) for b in range(4) if a != b]
                    rng.shuffle(answers)
                    for i, pair in enumerate(answers):
                        order = levels if i % 2 else levels[::-1]
                        for attempt in range(5000):
                            r, y = example(task, h, order, layout, (i // 2) % 2, rng)
                            key = r["body"].replace(" ", "")
                            if tuple(y) == pair and key not in seen:
                                break
                        else:
                            raise RuntimeError("could not fill cell")
                        seen.add(key)
                        r["cell"] = cell
                        assert [parse(r, j)[2][0] for j in (0, 1)] == r["depth"]
                        entries.append((r, y))
    rng.shuffle(entries)
    a, b = zip(*entries)
    assert len(a) == 1344
    return list(a), list(b)


def checked_inputs():
    # Only execute code assembled by the closed generator above.
    rows, ys = generate()
    texts = []
    for row, pair in zip(rows, ys, strict=True):
        for j, y in enumerate(pair):
            src = prompt(row, j)
            trim = rewrite(row, j)[0]
            assert len(trim) < len(src)
            for s in (src, trim):
                result = []
                exec(
                    compile(s, "<generated>", "exec"),
                    {
                        "__builtins__": dict(
                            print=result.append, abs=abs, min=min, max=max
                        )
                    },
                )
                assert result == [y] and s.isascii()
                texts.append(s)
    return rows, ys, texts


def write():
    rows, ys, texts = checked_inputs()
    (HERE / "repair.json").write_text(json.dumps(rows, separators=(",", ":")) + "\n")
    (R / "repair_answers.json").write_text(json.dumps(ys) + "\n")
    with (W / "repair.txt").open("w") as f:
        for i, s in enumerate(texts):
            print(i, len(s), file=f)
            print(s, file=f)
    print(len(rows), "programs,", len(texts), "verified original and trimmed prompts")


if __name__ == "__main__":
    write()
