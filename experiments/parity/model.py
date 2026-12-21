"""Small neural interpreters. Only inputs are operator IDs, links and leaf tokens."""

import os
from functools import lru_cache

from programs import LEVELS, load

for name in "OMP_NUM_THREADS OPENBLAS_NUM_THREADS MKL_NUM_THREADS".split():
    os.environ[name] = "1"
import numpy as np
import torch
from torch import nn

torch.set_num_threads(1)


def bounded(x):
    return x * torch.rsqrt(1 + (x * x).sum(-1, True) / 0.81)


def mobius(x, y, c=1.0):
    xx = (x * x).sum(-1, True)
    yy = (y * y).sum(-1, True)
    xy = (x * y).sum(-1, True)
    return ((1 + 2 * c * xy + c * yy) * x + (1 - c * xx) * y) / (
        1 + 2 * c * xy + c * c * xx * yy
    )


class Student(nn.Module):
    def __init__(self, k, d, arm):
        super().__init__()
        self.d = d
        self.arm = arm
        self.leaf = nn.Parameter(torch.randn(k, d) * 0.45)
        self.left = nn.Linear(d, 2 * d)
        self.right = nn.Linear(d, 2 * d, bias=False)
        self.out = nn.Linear(d, k)

    def cell(self, l, r, op):
        u = torch.where(op, *self.left(l).chunk(2, -1))
        v = torch.where(op, *self.right(r).chunk(2, -1))
        if self.arm == "E":
            return torch.tanh(u + v)
        x = bounded(u)
        y = bounded(v)
        if self.arm == "F":
            z = x + y
        elif self.arm == "H":
            z = mobius(x, y)
        elif self.arm == "R":
            z = mobius(y, x)
        else:
            raise ValueError(self.arm)
        return torch.tanh(z)

    def forward(self, codes):
        s = self.leaf[codes[:, 15:]]
        for n in (8, 4, 2, 1):
            a = codes[:, n - 1 : 2 * n - 1].unsqueeze(-1)
            t = self.cell(s[:, ::2], s[:, 1::2], a == -1)
            s = torch.where(a < 0, t, self.leaf[a[..., 0].clamp_min(0)])
        return self.out(s[:, 0])

    def sparse(self, graph):
        layers, root = graph
        s = self.leaf
        for l, r, op in layers:
            s = torch.cat([s, self.cell(s[l], s[r], op)])
        return self.out(s[root])


def heap(trees):
    x = np.zeros((len(trees), 31), dtype="int64")

    def put(i, t, j):
        if isinstance(t, int):
            x[i, j] = t
        else:
            x[i, j] = -1 - t[0]
            put(i, t[1], 2 * j + 1)
            put(i, t[2], 2 * j + 2)

    for i, t in enumerate(trees):
        put(i, t, 0)
    return torch.from_numpy(x)


def compile_trees(trees, k, reuse=True):
    # Topological order, optional sharing of syntactically identical subtrees.
    cache = {}
    layers = [[]]
    heights = [0] * k

    def visit(t):
        if isinstance(t, int):
            return t
        o = t[0]
        l = visit(t[1])
        r = visit(t[2])
        key = (l, r, o)
        if reuse and key in cache:
            return cache[key]
        h = max(heights[l], heights[r]) + 1
        if len(layers) <= h:
            layers.append([])
        idx = len(heights)
        heights.append(h)
        cache[key] = idx
        layers[h].append((idx, l, r, o))
        return idx

    roots = [visit(t) for t in trees]
    perm = np.empty(len(heights), dtype="int64")
    perm[:k] = np.arange(k)
    cum = k
    graph = []
    for level in layers[1:]:
        ids, l, r, o = np.array(level).T
        perm[ids] = np.arange(cum, cum + len(level))
        cum += len(level)
        graph.append(
            (
                torch.from_numpy(perm[l]),
                torch.from_numpy(perm[r]),
                torch.from_numpy((o == 0)[:, None]),
            )
        )
    return graph, torch.from_numpy(perm[roots])


@lru_cache(None)
def data(task):
    rows, b = load(task)
    k = LEVELS[task]
    Y = torch.tensor([y for _, _, y in rows])
    trees = [t for _, t, _ in rows]
    train = heap(trees[: b["dev"][1]])
    a, z = b["dev"]
    dev = compile_trees(trees[a:z], k)
    return train, Y, b, dev, compile_trees(trees[z:], k)


def discrete(tree, table):
    if isinstance(tree, int):
        return tree
    return int(table[tree[0], discrete(tree[1], table), discrete(tree[2], table)])
