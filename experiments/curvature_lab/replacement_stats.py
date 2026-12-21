"""Recompute the equal-count replacement curves and the nonzero exchange totals."""

import numpy as np

from estimate import R, write


def main():
    rows = []
    counts = []
    for ds in ("clinc", "mass", "stack", "bank"):
        data = dict(np.load(R / f"{ds}-origin.npz"))
        keep = data["keep"]
        _, ids = np.unique(data["labels"][keep], return_inverse=True)
        den = np.bincount(ids)
        for m in ["qwen", "mini"]:
            s = data[m + ".switch"].sum(axis=(0, 1))
            counts.append([ds, m, *s])
        if ds == "bank":
            continue
        packed = dict(np.load(R / f"{ds}-replace.npz"))
        for k in packed.keys():
            if not k.startswith("qwen_"):
                continue
            v = np.concatenate([packed[k], packed[k.replace("qwen", "mini")]])[:, keep]
            p = (
                np.mean(
                    [
                        np.mean(np.bincount(ids, weights=x, minlength=len(den)) / den)
                        for x in v[:, :, 0]
                    ]
                )
                * 10
            )
            rows.append([ds, k.split("_")[1], p, 10 * v[:, :, 1].mean()])
    write("replacement", "data radius precision10 occupied_pct", rows)
    write(
        "exchange_counts",
        "data teacher strict inward certified nonzero_entry nonzero_inward",
        counts,
    )


if __name__ == "__main__":
    main()
