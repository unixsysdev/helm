"""Fixed-layer probe control. Same frozen representation for both metrics."""

import numpy as np
import torch

from evaluate import save
from probes import DEPTHS, bundle, features, fit
from programs import R
from scoring import point


def run():
    x, y, d = bundle("fit")
    a, b, _ = bundle("test")
    results = []
    pred = {}
    for layer in (8, 16, 28):
        train, test = features(x[DEPTHS.index(layer)], a[DEPTHS.index(layer)])
        for task, k in enumerate([4, 2]):
            for arm in ("linear", "flat", "curved"):
                for seed in range(110, 122):
                    z, n = fit(train, torch.tensor(y[task]), test, k, seed, arm)
                    p = z.softmax(-1).numpy()
                    yy = b[task]
                    pred[f"{layer}_{task}_{arm}_{seed}"] = p
                    result = (
                        point(yy.reshape(-1, 2), p[:, 1].reshape(-1, 2))
                        if task
                        else None
                    )
                    results.append(
                        dict(
                            target=("answer", "error")[task],
                            layer=layer,
                            arm=arm,
                            seed=seed,
                            accuracy=(p.argmax(-1) == yy).mean(),
                            brier=((p - np.eye(k)[yy]) ** 2).sum(1).mean() / k,
                            rank=result["rank"] if task else "",
                            auc=result["auc"] if task else "",
                        )
                    )
    np.savez_compressed(R / "layer_control.npz", **pred)
    save("layer_control", results)


if __name__ == "__main__":
    run()
