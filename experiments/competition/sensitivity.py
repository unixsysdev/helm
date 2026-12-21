"""Tie sensitivity, using fractional credit over all maximizers as a diagnostic."""

import numpy as np
from analysis import GROUPS, retrieve, save, matrix
from designs import R


def maxima(z):
    return z == z.max(axis=-1, keepdims=True)


def report(folder=R):
    output = []
    for tag in ("q4", "q3"):
        rows, z, n, free = retrieve(tag)
        for group in GROUPS:
            ix = [i for i, r in enumerate(rows) if r["group"] == group]
            a = np.array([rows[i]["digits"] for i in ix])
            targets = a[:, None, :, None]
            d = matrix(z[ix])
            for readout, h in (("raw", d), ("center", d - d.mean(2, keepdims=True))):
                hits = maxima(h)
                prob = hits / hits.sum(-1, keepdims=True)
                both = prob[:, :, 0, :]
                score = ""
                if group != "same":
                    delta = np.take_along_axis(
                        both, a[:, 1:, None], axis=-1
                    ) - np.take_along_axis(both, a[:, [2, 1], None], axis=-1)
                    score = delta.mean()
                output.append(
                    dict(
                        model=tag,
                        group=group,
                        rule=readout,
                        n=h[..., 0].size,
                        ties=(hits.sum(-1) > 1).sum(),
                        accuracy=(h.argmax(3) == a[:, None, :]).mean(),
                        fractional=np.take_along_axis(prob, targets, axis=3).mean(),
                        fractional_capture=score,
                    )
                )
    save("ties", output, folder)


if __name__ == "__main__":
    report()
