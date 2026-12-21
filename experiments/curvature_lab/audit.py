"""Audit top-k exposure to zero rows in normal coordinates at curvature -1.

Run with no arguments for a deterministic NumPy-only example, or pass two
.npy files containing a gallery and query matrix. No data are transmitted.
"""

import json
from argparse import ArgumentParser

import numpy as np


def audit(gallery, queries, k=10):
    """Count zeros in the first k positions, with row ID as the tie-break."""
    x, y = np.asarray(gallery, dtype=float), np.asarray(queries, dtype=float)
    if x.ndim != 2 or y.ndim != 2 or x.shape[1] != y.shape[1] or not x.shape[1]:
        raise ValueError("Expected two matrices with compatible nonempty columns")
    if not 1 <= k <= len(x) or not len(y):
        raise ValueError("Require at least one query and 1 <= k <= gallery size")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Input contains nonfinite coordinates")
    r = np.linalg.norm(x, axis=1)
    q = np.linalg.norm(y, axis=1)
    if max(r.max(), q.max()) > 15:
        raise ValueError("Direct double-precision audit is for radii at most 15")
    zeros = r == 0
    z = int(zeros.sum())
    selected = np.flatnonzero(q > 0)
    if not len(selected):
        raise ValueError("No nonzero queries to audit")
    result = {
        "gallery": len(x),
        "gallery_zeros": z,
        "queries": len(y),
        "zero_queries_excluded": int((q == 0).sum()),
        "k": k,
    }
    for metric in ("flat", "lorentz"):
        counts = []
        predicted = []
        tied = 0
        for start in range(0, len(selected), 128):
            idx = selected[start : start + 128]
            a = q[idx, None]
            dot = y[idx] @ x.T
            cosine = dot / np.where(zeros, 1, a * r)
            if metric == "flat":
                dist = a * a + r * r - 2 * dot
                bound = r / (2 * a)
            else:
                dist = np.cosh(a) * np.cosh(r) - np.sinh(a) * np.sinh(r) * cosine
                bound = np.tanh(r / 2) / np.tanh(a)
            if not np.isfinite(cosine).all():
                raise ValueError("Nonfinite direction")
            nearest = np.argsort(dist, axis=1, kind="stable")[:, :k]
            hits = zeros[nearest].sum(1)
            beats = ((cosine > bound) & ~zeros).sum(1)
            exact = np.clip(k - beats, 0, z)
            ties = ((np.abs(cosine - bound) < 1.0e-9) & ~zeros).any(1)
            tied += int(ties.sum())
            if ((hits != exact) & ~ties).any():
                raise ArithmeticError("Cutoff disagrees with direct ranking")
            counts.extend(hits.tolist())
            predicted.extend(exact[~ties].tolist())
        result[metric] = {
            "empty_slot_fraction": sum(counts) / (k * len(counts)),
            "exposed_queries": sum(int(t > 0) for t in counts),
            "near_threshold_queries": tied,
            "strict_checks": len(predicted),
        }
    return result


def example():
    rng = np.random.default_rng(42)
    a = rng.standard_normal((1024, 24))
    a = 2.2 * a / np.linalg.norm(a, axis=1, keepdims=True)
    return np.vstack([a[:960], np.zeros((10, 24))]), a[960:]


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--gallery")
    parser.add_argument("--queries")
    parser.add_argument("-k", type=int, default=10)
    args = parser.parse_args()
    if bool(args.gallery) != bool(args.queries):
        parser.error("Pass both --gallery and --queries")
    if args.gallery:
        x, y = (np.load(p, allow_pickle=False) for p in (args.gallery, args.queries))
    else:
        x, y = example()
    print(json.dumps(audit(x, y, args.k), indent=2))
