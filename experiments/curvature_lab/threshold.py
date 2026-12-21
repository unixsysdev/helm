"""Diagnostic curves under a controlled addition of ten uninformative gallery rows."""

import numpy as np

from estimate import R, write


def main():
    stats = []
    for ds in ["clinc", "bank", "mass", "stack"]:
        z = np.load(R / f"{ds}-dense.npz")
        for m in ["qwen", "mini"]:
            c = z[m]
            hit = z[m + "_hit"]
            for level in range(1, 61):
                r = level / 20.0
                limit = np.cosh(r) / (1 + np.cosh(r))
                dist = np.arccosh(np.maximum(1, np.cosh(r) ** 2 - np.sinh(r) ** 2 * c))
                stats.append(
                    [
                        ds,
                        m,
                        r,
                        limit,
                        100 * (c <= limit).mean(),
                        100 * (c <= 0.5).mean(),
                        100 * (dist > r + 0.05).mean(),
                        100 * (dist > max(r - 0.05, 0)).mean(),
                        100 * hit.mean(),
                        100 * (hit & (c > limit)).mean(),
                    ]
                )
    write(
        "threshold",
        "data teacher radius threshold zero_share flat_zero_share lower_eps05 upper_eps05 original_micro_p10 with_placeholders",
        stats,
    )


if __name__ == "__main__":
    main()
