"""Finite permutation tests, all-tree lower bounds, and path counterexamples."""

import csv
import itertools
import json
from fractions import Fraction as Q

import numpy as np

from chance_fit import OUT
from chance_stats import classify, period, rigorous
from programs import R

# Over a probability simplex the expected value of a vector cannot decrease
# below the minimum over the possible operator and sibling-symbol choices.
SCALE = 10**14


def exp_interval(t):
    if t < 0:
        l, h = exp_interval(-t)
        return 1 / h, 1 / l
    assert t < 32
    z = u = Q(1)
    for i in range(1, 65):
        u *= t / i
        z += u
    return z, z + (u * t / 65) / (1 - t / 66)


def lower_matrix(theta):
    # All entries are certified lower bounds. No renormalization is applied.
    k = len(theta[0])
    out = np.empty(theta.shape, dtype=object)
    for idx in np.ndindex(2, k, k):
        intervals = [exp_interval(Q(float(v))) for v in theta[idx]]
        upper = sum(h for _, h in intervals)
        out[idx] = [int(SCALE * lo / upper) for lo, _ in intervals]
        assert SCALE - 2 * k <= sum(out[idx]) <= SCALE
    return np.concatenate([out[0].transpose(1, 0, 2), out[1]])


def break_path(theta, m, p, depth=220, width=48):
    # Beam search on chains with one-hot siblings. A miss does not prove a bound.
    k = len(p)
    t = theta.astype(float)
    pr = np.exp(t - t.max(-1, keepdims=True))
    pr /= pr.sum(-1, keepdims=True)
    ops = np.concatenate([pr[0].transpose(1, 0, 2), pr[1]])
    x = np.eye(k)
    states = x.copy()
    starts = np.arange(k)
    path = np.empty((k, 0), int)
    expected = starts.copy()
    for i in range(1, depth + 1):
        current = (states[:, None, None, :] @ ops[None, :, :, :]).reshape(-1, k)
        src = np.repeat(np.arange(len(states)), 2 * k)
        targets = p[expected[src]]
        truth = current[np.arange(len(src)), targets]
        rival = current.copy()
        rival[np.arange(len(src)), targets] = -1
        difference = truth - rival.max(1)
        if difference.min() < -1e-7:
            j = difference.argmin()
            initial = starts[src[j]]
            sequence = path[src[j]].tolist() + [int(j % (2 * k))]
            v = np.eye(k, dtype=object)[initial] * SCALE
            for b in sequence:
                v = (v @ m[b]) // SCALE
            win = int(current[j].argmax())
            wrong = int(targets[j])
            gap = int(v[win] - (SCALE - sum(v) + v[wrong]))
            assert gap > 0 and win != wrong
            return dict(
                length=i,
                input=int(initial),
                rule=wrong,
                winner=win,
                margin_scaled=gap,
                path=[[int(b // k), int(b % k)] for b in sequence],
            )
        # Preserve a beam per starting symbol.
        keep = []
        for a in range(k):
            candidates = np.where(starts[src] == a)[0]
            keep.extend(
                candidates[np.argsort(difference[candidates], kind="stable")[:width]]
            )
        keep = np.array(keep)
        states = current[keep]
        starts = starts[src[keep]]
        expected = targets[keep]
        path = np.column_stack((path[src[keep]], keep % (2 * k)))
    return None


def hull(candidates, k):
    """Extreme points on the one- or two-dimensional probability simplex."""

    def cross(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    pts = sorted(set(candidates))
    if len(pts) < 3:
        return pts
    if k == 2:
        return [pts[0], pts[-1]]
    assert k == 3

    def half(points):
        q = []
        for p in points:
            while len(q) > 1 and cross(q[-2], q[-1], p) <= 0:
                q.pop()
            q.append(p)
        return q[:-1]

    return half(pts) + half(pts[::-1])


def certify_path(m, p, initial, path):
    """Lower bound the actual winning class against every competing symbol."""
    k = len(p)
    v = np.eye(k, dtype=object)[initial] * SCALE
    target = initial
    history = []
    for b in path:
        target = int(p[target])
        v = (v @ m[b]) // SCALE
        win = int(v.argmax())
        gap = int(v[win] - (SCALE - sum(v) + max(v[j] for j in range(k) if j != win)))
        assert min(v) >= 0 and sum(v) <= SCALE
        history.append(
            dict(rule=target, winner=win, lower=[int(q) for q in v], margin=gap)
        )
    assert win != target and gap > 0
    return dict(
        length=len(path),
        input=int(initial),
        rule=target,
        winner=win,
        margin_scaled=gap,
        path=[[int(b // k), int(b % k)] for b in path],
        trace=history,
    )


def hull_certificate(m, p, cap=600):
    """Bound the support functions of all reachable distributions by induction."""
    k = len(p)
    states = [{tuple(row): ()} for row in np.eye(k, dtype=object) * SCALE]
    expected = np.arange(k)
    steps = []
    # lower_matrix discards at most 2k/S per row. First k-1 coordinates
    # are rounded down again, last absorbs any residual. Markov updates
    # do not expand l1. This covers every convex combination of siblings.
    eps = 2 * (k - 1) * (2 * k + 1)
    for length in range(1, cap + 1):
        expected = p[expected]
        best = 2 * SCALE
        for x in range(k):
            q = states[x]
            probs = np.array(list(q), dtype=object)
            a = (probs[None] @ m) // SCALE
            a[:, :, -1] = SCALE - a[:, :, :-1].sum(-1)
            nxt = {}
            for t, v in enumerate(q.values()):
                for j in range(len(m)):
                    u = tuple(a[j, t])
                    nxt[u] = v + (j,)
            states[x] = {a: nxt[a] for a in hull(nxt, k)}
            for row, path in states[x].items():
                gap = row[expected[x]] - max(
                    row[y] for y in range(k) if y != expected[x]
                )
                if gap < best:
                    best = gap
                    ww = (x, path)
        if best <= eps * length:
            return steps, certify_path(m, p, *ww)
        steps.append(int(best - eps * length))
    raise AssertionError("No counterexample within the configured search")


def suffix_certificate(m, p, h):
    """Prove every length-h path by splitting only unresolved suffixes."""
    k = len(p)
    rivals = list(itertools.permutations(range(k), 2))
    candidates = (
        np.array(
            [[1 + int(j == t) - int(j == u) for t, u in rivals] for j in range(k)],
            dtype=object,
        )
        * SCALE
    )
    ids = np.array([t for t, u in rivals])
    for _ in range(h):
        ids = np.argsort(p)[ids]
    lower = SCALE
    for step in range(h + 1):
        # Each column fixes a competitor and a suffix. Minimize over every
        # remaining operator and sibling symbol, even allowing state dependence.
        v = candidates.copy()
        for _ in range(h - step):
            v = (m @ v).min(0) // SCALE
        scores = v[ids, np.arange(len(ids))] - SCALE
        if np.any(scores > 0):
            lower = min(lower, int(min(scores[scores > 0])))
        rem = scores <= 0
        if not rem.any():
            return lower
        if step == h:
            raise AssertionError("unresolved end state")
        # Branch into all possible preceding transitions. A mixture is
        # covered by proving each extreme choice separately.
        candidates = (
            ((m @ candidates[:, rem]) // SCALE).transpose(1, 0, 2).reshape(k, -1)
        )
        ids = np.tile(ids[rem], len(m))
    raise AssertionError("bad certificate")


def analyze_example(theta, idx):
    k = theta.shape[-1]
    p, err, gap, minimum = classify(theta)
    assert period(p) == k and err == 0 and gap > 0
    m = lower_matrix(theta)
    if k <= 3:
        rows, witness = hull_certificate(m, p)
    else:
        candidate = break_path(theta, m, p)
        witness = certify_path(
            m, p, candidate["input"], [a * k + b for a, b in candidate["path"]]
        )
        rows = [suffix_certificate(m, p, h) for h in range(1, witness["length"])]
    certified = len(rows)
    assert min(rows) > 0 and witness["length"] == certified + 1
    lower = rigorous(theta, p)
    length = 0
    while lower ** (length + 1) > Q(1, 2):
        length += 1
    assert certified >= length
    assert witness is None or witness["length"] > certified
    return dict(
        index=idx,
        k=k,
        permutation=p.tolist(),
        margin_scale=SCALE,
        min_row=float(lower),
        product_through=length,
        margin_through=certified,
        margins_scaled=rows,
        exception=witness,
    )


def run():
    rows = list(csv.DictReader((OUT / "runs.csv").open()))
    w = np.load(OUT / "fits.npz")["weights"]
    cases = [
        analyze_example(
            np.load(R / "finite.npz")["weights"][7, :16].reshape(2, 2, 2, 2), "v1-7"
        )
    ]
    for k, arm in [(3, "fixed"), (4, "warm")]:
        i = next(
            i
            for i, r in enumerate(rows)
            if int(r["k"]) == int(r["d"]) == k and r["cycle"] == "1" and r["arm"] == arm
        )
        cases.append(analyze_example(w[i, : 2 * k**3].reshape(2, k, k, k), i))
    for c in cases:
        print(
            c["index"],
            c["permutation"],
            c["min_row"],
            c["product_through"],
            c["margin_through"],
            (c["exception"] or {}).get("length"),
        )
    (OUT / "certificates.json").write_text(json.dumps(cases, indent=2))


if __name__ == "__main__":
    run()
