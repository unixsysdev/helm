"""Cross-check the minimum lengths with different exponential bounds at 10^16."""

import json
from fractions import Fraction as Q

import numpy as np

import chance_proof as proof
from chance_fit import OUT
from programs import R


def other_weights(theta, scale):
    # Independently range-reduce: exp(|x|) = exp(|x|/64)^64.
    # After term 20 the geometric tail is less than twice the first omitted term.
    def bracket(v):
        v = Q(float(v))
        z = abs(v) / 64
        assert z < 1
        total = term = Q(1)
        for i in range(1, 21):
            term = term * z / i
            total += term
        lo, hi = total**64, (total + 2 * term * z / 21) ** 64
        return (lo, hi) if v >= 0 else (1 / hi, 1 / lo)

    k = theta.shape[-1]
    result = np.empty((2 * k, k, k), dtype=object)
    for side in range(2):
        for other in range(k):
            for selected in range(k):
                w = (
                    theta[side, selected, other]
                    if not side
                    else theta[side, other, selected]
                )
                rows = [bracket(q) for q in w]
                upper = sum(h for _, h in rows)
                a = [int(scale * l / upper) for l, _ in rows]
                assert scale - 2 * k <= sum(a) <= scale
                result[side * k + other, selected] = a
    return result


def verify():
    cases = json.loads((OUT / "certificates.json").read_text())
    weights = np.load(OUT / "fits.npz")["weights"]
    old = proof.SCALE
    try:
        proof.SCALE = 10**16
        for c in cases:
            k = c["k"]
            m = c["index"]
            h = c["margin_through"]
            w = (
                np.load(R / "finite.npz")["weights"][7, :16]
                if k == 2
                else weights[m, : 2 * k**3]
            )
            t = w.reshape(2, k, k, k)
            matrices = other_weights(t, proof.SCALE)
            p = np.array(c["permutation"])
            for i in range(2 * k):
                assert np.array_equal(matrices[i].argmax(1), p)
            if k < 4:
                steps, z = proof.hull_certificate(matrices, p)
                assert len(steps) == h and min(steps) > 0
            else:
                steps = [
                    proof.suffix_certificate(matrices, p, n) for n in range(1, h + 1)
                ]
                assert min(steps) > 0
            e = c["exception"]
            result = proof.certify_path(
                matrices, p, e["input"], [a * k + b for a, b in e["path"]]
            )
            assert (
                result["length"] == h + 1
                and result["winner"] == e["winner"] != e["rule"]
            )
            print(k, h, min(steps) / proof.SCALE, result["margin_scaled"] / proof.SCALE)
    finally:
        proof.SCALE = old


if __name__ == "__main__":
    verify()
