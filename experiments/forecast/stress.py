"""Fresh seven-round challenge with shorter depth differences and matched controls."""

import json
import random
import sys

import numpy as np

from evaluate import save
from forecast import digest, features, logit, normalize, parse, verify
from programs import HERE, VARS, R, W, load, prompt, step, write_prompts

TASKS = ("copy", "choice", "sum", "position", "extrema")
CELLS = ((1, 7), (2, 3), (3, 5), (5, 7), (1, 1), (2, 2), (3, 3), (5, 5), (7, 7))


def synth(t, levels, last, g):
    names = g.sample(VARS, 16)
    lines = []
    chains = [[], []]
    for j in range(8):
        for lane in [1 - last, last] if j == 7 else g.sample([0, 1], 2):
            name = names[2 * j + lane]
            if j == 0:
                x = g.randrange(4)
                code = str(x)
            else:
                parent, prior = chains[lane][0 if j == 8 - levels[lane] else -1]
                code, x = step(t, parent, prior, g)
            chains[lane].append((name, x))
            lines.append(name + "=" + code)
    return dict(
        task=t,
        h=7,
        layout="plain",
        jump=-1,
        levels=levels,
        body="\n".join(lines),
        asks=[s[-1][0] for s in chains],
    ), [s[-1][1] for s in chains]


def generate():
    g = random.Random(31019318)
    seen = {
        r["body"].replace(" ", "")
        for split in ("gate", "fit", "test")
        for r in load(split)
    }
    groups = []
    for t in TASKS:
        for a, b in CELLS:
            for lv in [(a, b)] if a == b else [(a, b), (b, a)]:
                choices = [(x, y) for x in range(4) for y in range(4) if x != y]
                while choices:
                    flag = len(choices) % 2
                    r, ys = synth(t, lv, flag, g)
                    if tuple(ys) not in choices or r["body"] in seen:
                        continue
                    seen.add(r["body"])
                    choices.remove(tuple(ys))
                    for j in range(2):
                        ans = []
                        exec(
                            compile(prompt(r, j), "<generated>", "exec"),
                            {"__builtins__": dict(print=ans.append, min=min, max=max)},
                        )
                        assert ans == [ys[j]] and parse(r, j)[2][0] == lv[j]
                    groups.append((r, ys))
    g.shuffle(groups)
    assert len(groups) == 780
    return list(zip(*groups))


def predict(test):
    a, _, tasks = features(load("fit"))
    b, _, _ = features(test)
    m = tasks != "record"
    z = np.load(R / "q4_fit.npz")["z"]
    y = (
        z.argmax(1)
        != np.array(json.loads((R / "fit_answers.json").read_text())).ravel()
    ).astype(float)
    x, v = normalize(a["P"][m], b["P"])
    return logit(x, y[m], v, 0.04)


def freeze():
    verify()
    assert not (R / "stress_lock.json").exists()
    rows, y = generate()
    (HERE / "stress.json").write_text(json.dumps(rows, separators=(",", ":")))
    (R / "stress_answers.json").write_text(json.dumps(y))
    write_prompts(rows, W / "stress.txt")
    scores = predict(rows)
    save(
        "stress_forecasts",
        [
            dict(
                program=i // 2, side=i % 2, risk=v, steps=rows[i // 2]["levels"][i % 2]
            )
            for i, v in enumerate(scores)
        ],
    )
    lock = {
        s: digest(s)
        for s in (
            "stress.py",
            "stress.json",
            "stress_plan.md",
            "results/stress_forecasts.csv",
            "results/lock.json",
        )
    }
    (R / "stress_lock.json").write_text(json.dumps(lock, indent=2))


def check():
    verify()
    for path, h in json.loads((R / "stress_lock.json").read_text()).items():
        assert digest(path) == h
    rows, y = generate()
    assert json.dumps(rows, separators=(",", ":")) == (HERE / "stress.json").read_text()
    write_prompts(rows, W / "stress.txt")
    (R / "stress_answers.json").write_text(json.dumps(y))


if __name__ == "__main__":
    if len(sys.argv) == 1:
        freeze()
    else:
        check()
