"""Constrained decoding. The decoder sees only logits and a visibility mask."""

from functools import lru_cache
from itertools import permutations

import numpy as np

PERMS = np.array(list(permutations(range(5))))


@lru_cache(None)
def latin():
    # Enumerate 56 reduced squares, permute rows 1..4 and relabel all symbols.
    reduced = []

    def visit(rows):
        i = len(rows)
        if i == 5:
            reduced.append(rows)
            return
        for p in PERMS:
            if p[0] == i and np.all(p != np.asarray(rows)):
                visit(rows + [p])

    visit([np.arange(5)])
    assert len(reduced) == 56
    expanded = np.stack(
        [np.asarray(reduced)[:, (0,) + tail, :] for tail in permutations(range(1, 5))]
    ).reshape(-1, 25)
    all_ids = PERMS[:, expanded].reshape(-1, 25)
    assert all_ids.shape == (161280, 25)
    return all_ids


def decode(scores, visible):
    # Unobserved cells are deliberately uninformative for every decoder.
    s = np.asarray(scores, dtype=float).reshape(25, 5).copy()
    mask = np.zeros(25, dtype=bool)
    mask[visible] = True
    s[~mask] = 0
    raw = s.argmax(1)
    match = (np.arange(5) == raw[:, None]) * mask[:, None]

    def row(u):
        r = u.reshape(5, 5, 5)[:, np.arange(5), PERMS].sum(-1)
        return PERMS[r.argmax(-1)].reshape(25), r.max(-1).sum()

    def both(u):
        t = latin()
        z = u[np.arange(25), t].sum(1)
        return t[z.argmax()], z.max()

    r, _ = row(s)
    l, _ = both(s)
    _, mr = row(match)
    _, ml = both(match)
    gate = bool(mr - ml <= 1)
    return (
        {
            k: x.reshape(5, 5)
            for k, x in dict(raw=raw, rows=r, latin=l, gate=l if gate else r).items()
        },
        gate,
        int(mr - ml),
    )
