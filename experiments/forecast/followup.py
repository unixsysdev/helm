"""Interventions and fixed-budget policies. No outcome is used to allocate rewrites."""

import sys

import numpy as np

from evaluate import read, save
from programs import MODELS, TASKS, R, labels, load
from scoring import fields, inputs, interval, resamples


def patch():
    f = np.load(R / "patch.npz")
    ids = f["ids"]
    z = f["z"].astype(float)
    y = np.array(labels("test"))[ids]
    base = np.load(R / "q3_test.npz")["z"].reshape(-1, 2, 4)[ids]
    replay = dict(
        equal_top=float((base.argmax(-1) == z[:, 0].argmax(-1)).mean()),
        max_logit=float(np.abs(base - z[:, 0]).max()),
    )
    print("baseline replay", replay)
    meta = fields(load("test"))
    weights = resamples(meta, np.isin(np.arange(len(meta["h"])), ids))
    assert np.array_equal(ids, np.where(meta["task"] == "copy")[0])

    def contrast(logits):
        return (
            np.take_along_axis(logits, y[..., None], -1)[..., 0]
            - np.take_along_axis(logits, y[:, ::-1, None], -1)[..., 0]
        )

    scores = []
    effects = {}
    for i, kind in enumerate(("baseline", "half", "swap", "control")):
        current = z[:, i]
        move = (contrast(z[:, 0]) - contrast(current)).mean(1)
        effects[kind] = move
        lo, hi = interval(weights @ move / len(ids))
        rec = dict(
            condition=kind,
            acc=(current.argmax(-1) == y).mean(),
            donor_acc=(current.argmax(-1) == y[:, ::-1]).mean(),
            move=move.mean(),
            lo=lo,
            hi=hi,
            **replay,
        )
        scores.append(rec)
        print(
            kind,
            *[round(rec[key], 4) for key in ("acc", "donor_acc", "move", "lo", "hi")],
        )
    delta = effects["swap"] - effects["control"]
    lo, hi = interval(weights @ delta / len(ids))
    scores.append(
        dict(
            condition="swap-control",
            acc="",
            donor_acc="",
            move=delta.mean(),
            lo=lo,
            hi=hi,
            **replay,
        )
    )
    save("patch_summary", scores)


def probes():
    items = read("probe_scores")
    out = []
    for target in ["answer", "error"]:
        for kind in ["linear", "flat", "curved"]:
            rows = [r for r in items if r["arm"] == kind and r["target"] == target]
            rec = dict(
                target=target,
                arm=kind,
                block=rows[0]["block"],
                parameters=rows[0]["params"],
                seeds=len(rows),
            )
            for key in ["acc", "joint", "ce", "brier", "auc", "rank"]:
                vals = [float(r[key]) for r in rows if r[key] != ""]
                rec[key] = np.mean(vals) if vals else ""
                rec[key + "_sd"] = np.std(vals, ddof=1) if vals else ""
            out.append(rec)
    save("probe_summary", out)


def costs():
    records = []
    for m in MODELS:
        for split in ["gate", "fit", "test", "rewrite"]:
            d = np.load(R / (m + "_" + split + ".npz"))
            record = dict(
                model=m,
                split=split,
                count=d["n"].size,
                tokens=d["n"].sum(),
                mean=d["n"].mean(),
                max=d["n"].max(),
                mass="",
                digit_top="",
            )
            if "mass" in d:
                record["mass"] = d["mass"].mean()
                record["digit_top"] = np.isin(d["top"], d["digits"]).mean()
            records.append(record)
    save("token_counts", records)


def policy(z, after, p, elig, kind):
    # Break ties by the frozen program order. Use the same items for both interventions.
    scores = p[kind][elig].reshape(-1)
    selected = np.zeros(len(scores), bool)
    selected[np.argsort(-scores, kind="stable")[: len(scores) // 2]] = True
    return np.where(selected.reshape(-1, 2), after[elig], z[elig])


def interventions(tags):
    rows = []
    policies = []
    details = []
    for tag in tags:
        raw, meta, y, z, wrong, p, eligible = inputs(tag)
        rewrite = np.load(R / (tag + "_rewrite.npz"))
        orig = np.load(R / (tag + "_test.npz"))["n"].reshape(-1, 2)
        assert np.array_equal(orig, rewrite["n"][:, 1].reshape(-1, 2))
        for mode, kind in enumerate(("slice", "order")):
            newz = rewrite["z"][:, mode].reshape(-1, 2, 4)
            post = newz.argmax(-1)
            after = post == y
            before = wrong == 0
            nt = rewrite["n"][:, mode].reshape(-1, 2)
            groups = {t: meta["task"] == t for t in TASKS}
            if eligible.any():
                groups.update(
                    primary=eligible,
                    balanced=eligible & (meta["jump"] == -1),
                    mixed=eligible & (meta["jump"] != -1),
                    plain=eligible & (meta["layout"] == "plain"),
                    spaced=eligible & (meta["layout"] == "spaced"),
                )
            for group, mask in groups.items():
                a = before[mask]
                b = after[mask]
                delta = b.mean(1) - a.mean(1)
                weights = resamples(meta, mask)
                lo, hi = interval(weights @ delta / len(delta))
                rec = dict(
                    tag=tag,
                    mode=kind,
                    group=group,
                    n=a.size,
                    before=a.mean(),
                    after=b.mean(),
                    gain=delta.mean(),
                    lo=lo,
                    hi=hi,
                    corrected=(~a & b).sum(),
                    harmed=(a & ~b).sum(),
                    tokens_before=orig[mask].sum(),
                    tokens_after=nt[mask].sum(),
                )
                rows.append(rec)
                if group == "primary":
                    print(tag, kind, rec)
            if eligible.any():
                methods = {
                    h: policy(before, after, p, eligible, h)
                    for h in ("P", "L", "R", "T", "transfer", "C")
                }
                methods["uniform"] = before[eligible] * 0.5 + after[eligible] * 0.5
                weights = resamples(meta, eligible)
                for name, val in methods.items():
                    diff = methods["P"].mean(1) - val.mean(1)
                    lo, hi = interval(weights @ diff / len(diff))
                    policies.append(
                        dict(
                            tag=tag,
                            mode=kind,
                            policy=name,
                            budget=eligible.sum(),
                            acc=val.mean(),
                            advantage=diff.mean(),
                            lo=lo,
                            hi=hi,
                        )
                    )
            for i in range(len(y)):
                for j in (0, 1):
                    details.append(
                        dict(
                            model=tag,
                            mode=kind,
                            program=i,
                            side=j,
                            before=int(z[i, j].argmax()),
                            actual=y[i, j],
                            after=post[i, j],
                            tokens=int(nt[i, j]),
                        )
                    )
    if list(tags) == list(MODELS):
        save("rewrite_summary", rows)
        save("policies", policies)
        save("rewrite_predictions", details)
        costs()


if __name__ == "__main__":
    if len(sys.argv) > 1:
        if sys.argv[1] == "patch":
            patch()
        elif sys.argv[1] == "probe":
            probes()
        else:
            interventions(sys.argv[1:])
    else:
        probes()
        patch()
        interventions(MODELS)
