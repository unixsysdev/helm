"""Fresh, controlled paths. No teacher, original examples or labels are imported."""

import copy
import hashlib
import json
import random
from functools import lru_cache

import numpy as np
import torch

from model import compile_trees
from programs import addresses, at, key, options, setval, value

CONDITIONS = ((4, 4), (2, 4), (3, 3), (5, 5), (3, 4), (5, 4))
SEEDS = range(2000, 2024)
DRAWS = range(6)
ARMS = ("fixed", "shuffle", "warm", "anchor")
PAIRS = 120
CONTEXTS = 32
LENGTHS = range(1, 16)


def build(n, d, k, g):
    if n == 1:
        return g.randrange(k)
    j, h, z = g.choice(options(n, d))
    return [g.randrange(2), build(j, h, k, g), build(n - j, z, k, g)]


def chase(t):
    step = 0
    while isinstance(t, list):
        t = t[t[0] + 1]
        step += 1
    return step, t


def assign(t, p):
    for i, side in enumerate(p):
        at(t, p[:i])[0] = side - 1


def make_pair(t, p, q, x, y):
    assign(t, p)
    setval(t, p, x)
    setval(t, q, y)
    u = copy.deepcopy(t)
    setval(u, p, y)
    setval(u, q, x)
    assert sorted(key(t, "route")) == sorted(key(u, "route")) and x != y
    assert chase(t) == (len(p), x) and chase(u) == (len(p), y)
    return [t, u]


def clean(trees, seen):
    ids = set(key(t, "route") for t in trees)
    if len(ids) != len(trees) or not seen.isdisjoint(ids):
        return False
    seen.update(ids)
    return True


def samples(k, d, draw, seen, offset=0):
    g = random.Random(920031 + offset + 1000 * k + 10 * d + draw)
    trees = []
    while len(trees) < 512:
        t = build(8, d, k, g)
        ps = addresses(t)
        p = g.choice([p for p in ps if len(p) == d])
        q = g.choice([q for q in ps if p != q])
        x, y = g.sample(range(k), 2)
        pair = make_pair(t, p, q, x, y)
        if clean(pair, seen):
            trees += pair
    return trees


def anchors(k):
    return sum(
        [
            make_pair([0, 0, 0], (1 + x % 2,), (2 - x % 2,), x, (x + 1) % k)
            for x in range(k)
        ],
        [],
    )


def test_sets(k, offset=0, exclude=()):
    g = random.Random(552901 + k + offset)
    seen = set(exclude)
    pairs = []
    contexts = []
    blind = []
    for h in LENGTHS:
        order = [(x, y) for x in range(k) for y in range(k) if x != y] * (
            PAIRS // (k * (k - 1))
        )
        assert len(order) == PAIRS
        g.shuffle(order)
        for x, y in order:
            while True:
                t = build(16, 15, k, g)
                ps = addresses(t)
                p = g.choice([p for p in ps if len(p) == h])
                q = g.choice([q for q in ps if q != p])
                pair = make_pair(t, p, q, x, y)
                if clean(pair, seen):
                    pairs.extend(pair)
                    break
        for _ in range(CONTEXTS):
            while True:
                t = build(16, 15, k, g)
                p = g.choice([p for p in addresses(t) if len(p) == h])
                assign(t, p)
                block = []
                for x in range(k):
                    setval(t, p, x)
                    block.append(copy.deepcopy(t))
                if clean(block, seen):
                    contexts.extend(block)
                    break
    while len(blind) < 1024:
        t = build(16, g.randint(4, 13), k, g)
        if clean([t], seen):
            blind.append(t)
    return pairs + contexts + blind


def fingerprint(trees):
    return hashlib.sha256(json.dumps(trees, separators=(",", ":")).encode()).hexdigest()


def pack(trees):
    # All training expressions are at most five layers deep.
    a = np.zeros((len(trees), 63), dtype=np.int64)

    def visit(i, t, j):
        if isinstance(t, int):
            a[i, j] = t
        else:
            a[i, j] = -1 - t[0]
            visit(i, t[1], j * 2 + 1)
            visit(i, t[2], j * 2 + 2)

    for i, t in enumerate(trees):
        visit(i, t, 0)
    return torch.from_numpy(a), torch.tensor([chase(t)[1] for t in trees])


@lru_cache(None)
def prepare(k):
    tests = test_sets(k)
    depth, y = np.array([chase(t) for t in tests]).T
    assert all(value(t, "route") == v for t, v in zip(tests, y))
    assert np.array_equal(depth[:3600].reshape(15, 240)[:, 0], np.arange(1, 16))
    assert np.all(depth[:3600] == np.repeat(np.arange(1, 16), 240))
    assert np.array_equal(y[3600:-1024], np.tile(np.arange(k), 15 * CONTEXTS))
    known = {key(t, "route") for t in tests}
    assert len(known) == len(tests)
    train = {}
    fingerprints = {"test": fingerprint(tests), "anchors": fingerprint(anchors(k))}
    for a, d in CONDITIONS:
        if a != k:
            continue
        for j in DRAWS:
            trees = samples(k, d, j, known)
            train[d, j] = pack(trees)
            fingerprints[f"{d}_{j}"] = fingerprint(trees)
    return train, pack(anchors(k)), compile_trees(tests, k), depth, y, fingerprints
