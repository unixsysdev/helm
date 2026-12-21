"""Generate ordered binary programs with strict counterfactual and blind test sets."""

import copy
import hashlib
import json
import os
import random
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent

W = Path(os.environ.get("PARITY_WORK", HERE / "scratch"))
W.mkdir(parents=True, exist_ok=True)
R = HERE / "results"
R.mkdir(exist_ok=True)
TASKS = ("route", "extrema", "residue")
SHAPES = {
    "same": (8, 4),
    "skew": (8, 6),
    "wide": (16, 4),
    "deep": (16, 8),
    "balanced": (32, 5),
    "far": (32, 12),
}
LEVELS = {"route": 2, "extrema": 2, "residue": 5}
ROOTS = range(6)
TEACH_DRAWS = 4
TEACH_PAIRS = 64
TEACH_EVAL = 20
NTEST = 256
PRE = "def f(x,y): return (2*x+y)%5\ndef g(x,y): return (x+3*y)%5\n"


def op(task, i, x, y):
    if task == "route":
        return (x, y)[i]
    if task == "extrema":
        return (min, max)[i](x, y)
    return ((2 * x + y) % 5, (x + 3 * y) % 5)[i]


def value(t, task):
    if isinstance(t, int):
        return t
    return op(task, t[0], value(t[1], task), value(t[2], task))


def text(t, task):
    if isinstance(t, int):
        return str(t + (task != "residue"))
    i, a, b = t
    x = text(a, task)
    y = text(b, task)
    if task == "route":
        return f"({x},{y})[{i}]"
    tag = ("min", "max")[i] if task == "extrema" else ("f", "g")[i]
    return f"{tag}({x},{y})"


def prompt(t, task):
    return (
        (PRE if task == "residue" else "") + "print(" + text(t, task) + ")\n# Output: "
    )


def check(t, task):
    # Only the constrained integer/operation grammar generated here is executed.
    answers = []
    env = {"__builtins__": dict(min=min, max=max, print=answers.append)}
    exec(compile(prompt(t, task), "<generated>", "exec"), env)
    assert answers == [value(t, task) + (task != "residue")]


def key(t, task, canonical=False):
    if isinstance(t, int):
        return str(t)
    i, a, b = t
    x = key(a, task, canonical)
    y = key(b, task, canonical)
    if canonical and task == "extrema" and x > y:
        x, y = y, x
    return ("a", "b")[i] + x + y


@lru_cache(None)
def options(n, d):
    out = []
    for nl in range(1, n):
        for dl in range(d):
            for dr in range(d):
                if max(dl, dr) + 1 != d:
                    continue
                if dl + 1 <= nl <= 2**dl and dr + 1 <= n - nl <= 2**dr:
                    out.append((nl, dl, dr))
    return out


def generate(n, d, task, rng):
    if n == 1:
        assert d == 0
        return rng.randrange(LEVELS[task])
    a, b, c = rng.choice(options(n, d))
    return [rng.randrange(2), generate(a, b, task, rng), generate(n - a, c, task, rng)]


def addresses(t, p=()):
    if isinstance(t, int):
        return [p]
    return addresses(t[1], p + (1,)) + addresses(t[2], p + (2,))


def at(t, p):
    for j in p:
        t = t[j]
    return t


def setval(t, p, v):
    at(t, p[:-1])[p[-1]] = v


def causal_pair(t, task, rng):
    paths = addresses(t)
    depth = max(map(len, paths))
    p = rng.choice([a for a in paths if len(a) == depth])
    for level, j in enumerate(p):
        node = at(t, p[:level])
        if task == "route":
            node[0] = j - 1
        if task == "extrema":
            node[0] = 1 - value(node[3 - j], task)
    choices = [q for q in paths if at(t, p) != at(t, q)]
    if not choices:
        return
    rng.shuffle(choices)
    for q in choices:
        u = copy.deepcopy(t)
        setval(u, p, at(t, q))
        assert value(u, task) != value(t, task)
        setval(u, q, at(t, p))
        if value(u, task) != value(t, task):
            pair = [t, u]
            rng.shuffle(pair)
            return pair


def build(task):
    rng = random.Random(920710 + TASKS.index(task))
    seen = set()
    rows = []
    summ = {}

    def block(label, n, d, num, paired=True):
        start = len(rows)
        attempts = 0
        while len(rows) - start < num * (1 + int(paired)):
            attempts += 1
            if attempts > max(10000, num * 1000):
                raise RuntimeError((task, label, len(rows) - start))
            t = generate(n, d, task, rng)
            items = causal_pair(t, task, rng) if paired else [t]
            if not items:
                continue
            ids = [key(t, task) for t in items]
            if any(i in seen for i in ids):
                continue
            if paired:
                assert sorted(ids[0]) == sorted(ids[1]) and value(
                    items[0], task
                ) != value(items[1], task)
            seen.update(ids)
            for t in items:
                check(t, task)
                assert len(addresses(t)) == n and max(map(len, addresses(t))) == d
                rows.append([label, t, value(t, task)])
        summ[label] = [start, len(rows)]

    for j in ROOTS:
        block(f"train{j}", 8, 4, 256)
    block("dev", 8, 4, 128)
    for label, (n, d) in SHAPES.items():
        block(label, n, d, NTEST)
        block("blind_" + label, n, d, NTEST, False)
    n = LEVELS[task]
    a = len(rows)
    for i in range(2):
        for x in range(n):
            for y in range(n):
                t = [i, x, y]
                check(t, task)
                rows.append(["atoms", t, op(task, i, x, y)])
    summ["atoms"] = [a, len(rows)]
    return rows, summ


def load(task):
    d = json.loads((HERE / (task + ".json")).read_text())
    return d["rows"], d["blocks"]


def main():
    allprompts = []
    manifest = {}
    for task in TASKS:
        rows, b = build(task)
        base = {key(t, task, True) for s, t, _ in rows if s.startswith("train")}
        dup = {
            k: sum(key(t, task, True) in base for s, t, y in rows[i:j])
            for k, (i, j) in b.items()
            if not k.startswith("train")
        }
        obj = json.dumps(dict(rows=rows, blocks=b), separators=(",", ":"))
        path = HERE / (task + ".json")
        if path.exists():
            assert obj == path.read_text()
        else:
            path.write_text(obj)
        manifest[task] = dict(
            sha256=hashlib.sha256(obj.encode()).hexdigest(),
            blocks=b,
            unordered_overlap=dup,
        )
        print(task, len(rows), dup, flush=True)

        def add(s, limit):
            a, z = b[s]
            for j in range(a, min(z, a + limit)):
                allprompts.append([task, j, prompt(rows[j][1], task)])

        for j in range(TEACH_DRAWS):
            add("train" + str(j), TEACH_PAIRS * 2)
        add("atoms", 100)
        for s in SHAPES:
            add(s, TEACH_EVAL * 2)
    (HERE / "cohorts.json").write_text(json.dumps(manifest, indent=2))
    (HERE / "teacher_ids.json").write_text(
        json.dumps([[t, i] for t, i, _ in allprompts])
    )
    with (W / "teacher.txt").open("w") as f:
        for i, (_, _, s) in enumerate(allprompts):
            assert s.isascii()
            print(i, len(s), file=f)
            print(s, file=f)
    print(len(allprompts), "prompts", sum(len(s) for _, _, s in allprompts), "chars")


if __name__ == "__main__":
    main()
