"""Secondary decomposition and an independent arithmetic audit for the repair extension."""

import sys

import numpy as np

from evaluate import read, save
from programs import HERE, labels, load
from repair_inputs import TAGS, checked_inputs
from repair_policy import check, predictions
from repair_public import packed
from repair_score import POOLS, choose, draws, observed, prefix, subset


def allocation(tags=TAGS):
    """Average over random assignment at the chosen count per task. Ex post diagnostic."""
    rows = []
    positive = []
    for model in tags:
        raw = observed(model)
        for pool in ("familiar", "new"):
            a = subset(raw, pool)
            # No quota. Compare the frozen zero threshold with unconditional trimming.
            d = ((choose(a, "positive") - 1) * a["delta"]).reshape(-1, 2).mean(1)
            lo, hi = np.quantile(draws(a) @ d / len(d), [0.025, 0.975])
            positive.append(dict(model=model, pool=pool, adv=d.mean(), lo=lo, hi=hi))
            for rule in ("gain", "risk", "gap", "family", "depth"):
                pick = choose(a, rule)
                for t in POOLS[pool]:
                    ix = a["task"] == t
                    take = pick[ix]
                    delta = a["delta"][ix]
                    avg = take.sum() * delta.mean()
                    net = take @ delta
                    rows.append(
                        dict(
                            model=model,
                            pool=pool,
                            rule=rule,
                            task=t,
                            n=len(take),
                            selected=take.sum(),
                            fix=take @ (delta == 1),
                            harm=take @ (delta == -1),
                            net=net,
                            random_within_task=avg,
                            excess=net - avg,
                        )
                    )
    save("repair_allocation", rows)
    save("repair_positive", positive)


def verify():
    check()
    new = read("repair_forecasts")
    ref = predictions()
    assert len(ref) == len(new) == 5376
    for i, r in enumerate(ref):
        assert r["model"] == new[i]["model"]
    for k in ref[0]:
        if k != "model":
            np.testing.assert_allclose(
                [float(r[k]) for r in ref],
                [float(r[k]) for r in new],
                rtol=1e-6,
                atol=2e-8,
            )
    bodies, answers, texts = checked_inputs()
    assert (
        bodies == load("repair") and answers == labels("repair") and len(texts) == 5376
    )
    print(
        "New source, paired reference answers, rewrites and pre-call probabilities verified."
    )
    policy = read("repair_policies")
    for model in TAGS:
        raw = observed(model)
        for pool in POOLS:
            s = subset(raw, pool)
            assert len(s["before"]) == 384 * len(POOLS[pool])
            for row in [r for r in policy if r["model"] == model and r["pool"] == pool]:
                rule = row["rule"]
                if rule.startswith("within_"):
                    use = np.zeros(len(s["actual"]))
                    for t in POOLS[pool]:
                        k = rule[7:]
                        ix = sorted(
                            np.where(s["task"] == t)[0],
                            key=lambda i: (-s[k][i], -s["tie"][i]),
                        )
                        use[ix[: len(ix) // 2]] = 1
                else:
                    use = choose(s, rule, int(row["quota"] or 50))
                assert np.isclose(use.sum(), float(row["selected"]))
                c0 = s["before"] == s["actual"]
                c1 = s["after"] == s["actual"]
                assert np.isclose(
                    (c0 * (1 - use) + c1 * use).mean(), float(row["accuracy"])
                )
                assert np.isclose((use * ~c0 * c1).sum(), float(row["fix"]))
                assert np.isclose((use * c0 * ~c1).sum(), float(row["harm"]))
                assert np.isclose(
                    (s["n0"] * (1 - use) + s["n1"] * use).sum(), float(row["tokens"])
                )
            # Explicitly materialize duplicate bodies as a check on weighted re-ranking.
            w = draws(s, 19)
            for k in ("gain", "risk"):
                got = prefix(w, s, k, (25, 50, 75))
                for j, weight in enumerate(w):
                    ix = np.repeat(np.arange(len(s[k])), weight.repeat(2))
                    order = ix[np.lexsort((-s["tie"][ix], -s[k][ix]))]
                    for q in got:
                        assert (
                            s["delta"][order[: len(ix) * q // 100]].sum() == got[q][j]
                        )
        for rule in ("gain", "risk", "gap", "family", "depth"):
            a = [
                r
                for r in read("repair_allocation")
                if r["model"] == model and r["pool"] == "familiar" and r["rule"] == rule
            ]
            (r,) = [
                r
                for r in policy
                if r["model"] == model
                and r["pool"] == "familiar"
                and r["rule"] == rule
                and r["quota"] == "50"
            ]
            assert sum(int(x["net"]) for x in a) == int(r["net"])
        print(
            model, "coverage, scores, allocation, tokens and quota resampling verified."
        )
    assert (HERE / "demo/repair-data.js").read_text() == packed()
    print("Static policy explorer matches the archived outcomes.")


if __name__ == "__main__":
    if sys.argv[1:] == ["--tables"]:
        allocation()
    else:
        verify()
