"""Reproduce the counterexample from saved binary32 weights, with an exact lower bound."""

import csv
import json
from fractions import Fraction as Q

import numpy as np
from programs import HERE, R, value


def bound(m):
    # Positive rational margin m is a difference of two binary32 logits.
    # A finite Taylor sum underestimates exp(m). This proof uses rational arithmetic.
    assert m > 0
    term = total = Q(1)
    for n in range(1, 25):
        term *= m / n
        total += term
    return total / (1 + total)


def prove():
    d = np.load(R / "finite.npz")
    meta = list(csv.DictReader((R / "finite.csv").open()))
    ids = [
        i
        for i, r in enumerate(meta)
        if (r["task"], r["odd"], r["complement"]) == ("route", "0", "1")
    ]
    assert ids == [7, 15, 39, 47] and {meta[i]["seed"] for i in ids} == {"307"}
    tests = json.loads((HERE / "parity.json").read_text())["test"]
    trees = sum(tests.values(), [])
    y = np.array([value(t, "route") for t in trees])
    summary = []
    for i in ids:
        w = d["weights"][i, :16].reshape(2, 2, 2, 2)
        prob = np.exp(w.astype(float))
        prob /= prob.sum(-1, keepdims=True)
        rows = []
        lower = Q(1)
        for op in [0, 1]:
            for a in [0, 1]:
                for b in [0, 1]:
                    v = w[op, a, b]
                    target = 1 - (a, b)[op]
                    margin = Q(float(v[target])) - Q(float(v[1 - target]))
                    lo = bound(margin)
                    lower = min(lower, lo)
                    rows.append(
                        [op, a, b, target, float(prob[op, a, b, target]), str(margin)]
                    )
        hit = d["extra"][i] == y
        strict = hit[:2560].reshape(10, 128, 2).all(-1).mean(1)
        assert np.array_equal(strict, [1, 0] * 5) and np.array_equal(
            hit[-1024:].reshape(256, 4), np.tile([1, 1, 0, 0], (256, 1))
        )
        cert = lower > Q(9968, 10000)
        summary.append(
            dict(
                run=i,
                draw=int(meta[i]["draw"]),
                seed=307,
                local_rows=rows,
                bound=float(lower),
                rational_lower=str(lower),
                through_150=cert,
                scores=strict.tolist(),
            )
        )
        if i == 7:
            assert cert and 1 - 150 * Q(32, 10000) > Q(1, 2)
    # Empirical stress test using the saved PyTorch kernel, without any depth-150 training.
    import torch
    from finite import Finite

    with torch.inference_mode():
        net = Finite(2)
        net.theta.copy_(torch.from_numpy(d["weights"][7, :16].reshape(2, 4, 2)))
        g = torch.Generator().manual_seed(759)
        count = 4096
        y = torch.arange(count) % 2
        states = net.leaf[y]
        profile = []
        for h in range(1, 151):
            l = torch.rand((count, 1), generator=g) < 0.5
            sibling = net.leaf[torch.randint(0, 2, (count,), generator=g)]
            states = net.cell(
                torch.where(l, states, sibling), torch.where(l, sibling, states), l
            )
            want = (y + h) % 2
            p = states[torch.arange(count), want]
            assert torch.equal(states.argmax(1), want)
            profile.append(
                dict(
                    hops=h,
                    min_probability=float(p.min()),
                    max_mass_drift=float((states.sum(-1) - 1).abs().max()),
                    programs=count,
                )
            )
    summary = dict(cases=summary, comb_stress=profile)
    (R / "certificate.json").write_text(json.dumps(summary, indent=1))
    print(
        "lower bounds",
        [(s["draw"], s["bound"], s["through_150"]) for s in summary["cases"]],
    )
    print("150-hop stress", profile[-1])


if __name__ == "__main__":
    prove()
