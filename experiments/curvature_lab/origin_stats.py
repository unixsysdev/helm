"""Nonzero-query exposure audit, paired by teacher, seed and topic."""

import numpy as np

from estimate import R, write


def main():
    stats = []
    direct = []
    unc = []
    radial = []
    for ds in ("clinc", "bank", "mass", "stack"):
        rng = np.random.default_rng(34922)
        f = dict(np.load(R / f"{ds}-origin.npz"))
        keep = f["keep"]
        groups, ids = np.unique(f["labels"][keep], return_inverse=True)
        den = np.bincount(ids)
        nc = len(groups)
        ss = rng.multinomial(10, np.ones(10) * 0.1, 10000) / 10
        cs = rng.multinomial(nc, np.full(nc, 1 / nc), 10000) / nc

        def macro(x):
            return np.stack(
                [np.bincount(ids, weights=t[keep], minlength=nc) / den for t in x]
            )

        for teacher in ("qwen", "mini", "both"):
            names = ("qwen", "mini") if teacher == "both" else (teacher,)

            def a(k):
                return np.stack([f[m + "." + k].astype(float) for m in names])

            def mix(k):
                return a(k).mean(0)

            for method in ("e", "h"):
                audit = a(method + "_audit")[:, :, keep, :]
                observed, predicted, ties = audit.transpose(3, 0, 1, 2)
                assert np.all((observed == predicted) | (ties == 1))
                recovered = (
                    a(method + "_clean10")[:, :, keep]
                    - a(method + "10")[:, :, keep]
                    + a(method + "_empty_hits")[:, :, keep]
                )
                assert (recovered >= 0).all() and (recovered <= observed).all()
                traffic = a(method + "_count")
                top = int(np.ceil(traffic.shape[-1] * 0.01))
                stats.append(
                    [
                        ds,
                        teacher,
                        method,
                        int(f["N"]),
                        int(f["num_zero"]),
                        len(keep),
                        int(keep.sum()),
                        100 * observed.mean() / 10,
                        100 * (observed > 0).mean(),
                        100 * (observed == 10).mean(),
                        100 * recovered.sum() / observed.sum()
                        if observed.sum()
                        else "",
                        100
                        * a(method + "_empty_hits")[:, :, keep].sum()
                        / observed.sum()
                        if observed.sum()
                        else "",
                        (observed != predicted).sum(),
                        ties.sum(),
                        100
                        * np.sort(traffic, axis=2)[:, :, -top:].sum()
                        / traffic.sum(),
                        100 * (traffic > 0).mean(),
                        100 * a("low")[:, :, keep].mean() / 10 if method == "h" else "",
                    ]
                )
                for k in (1, 10, 50):
                    p = []
                    for flag in ("", "_clean", "_drop"):
                        g = macro(mix(method + flag + str(k))) * (100 / k)
                        p.append(g)
                    direct.append([ds, teacher, method, k, *[v.mean() for v in p]])
                    for title, diff in [
                        ("clean_minus_raw", p[1] - p[0]),
                        ("clean_minus_random", p[1] - p[2]),
                        ("random_minus_raw", p[2] - p[0]),
                    ]:
                        bootstrap = np.einsum("ij,ij->i", ss @ diff, cs)
                        unc.append(
                            [
                                ds,
                                teacher,
                                method,
                                k,
                                title,
                                diff.mean(),
                                *np.quantile(bootstrap, [0.025, 0.975]),
                            ]
                        )
            for key in ("switch", "cap"):
                raw = a(key)[:, :, keep]
                total, smaller, cert, nonzero, trunc = raw.transpose(3, 0, 1, 2)

                def rate(m, n):
                    valid = n > 0
                    pct = (100 * m / np.maximum(n, 1)).sum(axis=-1) / np.maximum(
                        valid.sum(-1), 1
                    )
                    return pct.mean()

                radial.append(
                    [
                        ds,
                        teacher,
                        key,
                        100 * (total > 0).mean(),
                        int(total.sum()),
                        int((total - smaller).sum()),
                        rate(smaller, total),
                        rate(cert, total),
                        rate(trunc, nonzero),
                        float((a("h_radius") - a("e_radius"))[:, :, keep].mean())
                        if key == "switch"
                        else "",
                    ]
                )
    write(
        "origin_audit",
        "data teacher metric N zeros queries nonzero slot_pct exposed_pct all_slots_pct exposed_precision removed_precision prediction_errors ties top1_traffic coverage min_low_radius_pct",
        stats,
    )
    write("origin_precision", "data teacher metric k raw clean random", direct)
    write("origin_effects", "data teacher metric k contrast delta_pp lo hi", unc)
    write(
        "reversals",
        "data teacher radius changed_query_pct strict_pairs outward_pairs inward_pct certified_pct inward_nonzero_pct mean_delta_radius",
        radial,
    )


if __name__ == "__main__":
    main()
