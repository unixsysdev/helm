import json

import numpy as np
from parity import ODD, chosen, get
from programs import R
from repair import save


def evaluate():
    meta = json.loads((R / "parity.json").read_text())
    predictions = np.load(R / "parity.npz")["pred"]
    tests = get()["test"]
    summary = []
    samples = []
    detailed = []
    for ci, checkpoint in enumerate(["dev", "final"]):
        for n in ODD:
            for arm in "EFHG":
                ids = [
                    i for i, r in enumerate(meta) if r["arm"] == arm and r["odd"] == n
                ]
                preds = predictions[ids, ci]
                assert len(preds) == 48
                record = dict(arm=arm, odd=n, checkpoint=checkpoint)
                fields = {}
                start = 0
                paired = []
                for group, trees in tests.items():
                    y = np.array([chosen(t)[1] for t in trees])
                    hit = preds[:, start : start + len(trees)] == y
                    start += len(trees)
                    if group == "quartet":
                        h = hit.reshape(48, -1, 4)
                        fields.update(
                            q4=h[:, :, :2].all(2).mean(1),
                            q5=h[:, :, 2:].all(2).mean(1),
                            quartet=h.all(2).mean(1),
                            parity=(h[:, :, :2].all(2) & ~h[:, :, 2:].any(2)).mean(1),
                        )
                    elif group.startswith("blind"):
                        fields[group] = hit.mean(1)
                    else:
                        pair = hit.reshape(48, -1, 2).all(2)
                        fields["d" + group] = pair.mean(1)
                        paired.append(pair)
                fields["even"] = np.stack(paired[::2]).mean((0, 2))
                fields["odd_acc"] = np.stack(paired[1::2]).mean((0, 2))
                fields["balanced"] = np.stack(paired).mean((0, 2))
                fields["blind"] = np.stack(
                    [fields["blind" + str(d)] for d in range(4, 14)]
                ).mean(0)
                for i, ident in enumerate(ids):
                    detailed.append(
                        dict(
                            **record,
                            draw=meta[ident]["draw"],
                            seed=meta[ident]["seed"],
                            **{k: v[i] for k, v in fields.items()},
                        )
                    )
                summary.append(
                    dict(**record, **{k: v.mean() for k, v in fields.items()})
                )
                samples.append(
                    (record, np.stack(paired).reshape(10, 6, 8, 128).mean(2))
                )
                if ci == 0:
                    print(
                        n,
                        arm,
                        *[
                            round(fields[k].mean() * 100, 1)
                            for k in [
                                "d4",
                                "d5",
                                "d6",
                                "d12",
                                "even",
                                "odd_acc",
                                "balanced",
                                "blind",
                                "q4",
                                "q5",
                                "quartet",
                                "parity",
                            ]
                        ],
                    )
    save("route_runs", detailed)
    save("route_summary", summary)
    np.savez_compressed(R / "route_pairs.npz", pairs=np.stack([a for _, a in samples]))


if __name__ == "__main__":
    evaluate()
