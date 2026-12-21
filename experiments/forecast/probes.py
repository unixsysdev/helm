"""Exploratory Qwen3-copy frozen-state readouts. All model selection uses shallow states."""

import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.decomposition import PCA

from evaluate import save
from forecast import verify
from programs import R, W, labels, load
from scoring import point

torch.set_num_threads(1)
DEPTHS = (4, 8, 12, 16, 20, 24, 28)


def extract(split):
    ids = np.array([i for i, r in enumerate(load(split)) if r["task"] == "copy"])
    ix = (ids[:, None] * 2 + np.arange(2)).ravel()
    f = np.load(W / ("states_" + split + ".npz"))
    states = np.stack([f["h" + str(idx)][ix] for idx in DEPTHS])
    assert np.isfinite(states).all()
    np.savez_compressed(R / ("copy_states_" + split + ".npz"), ids=ids, states=states)


def bundle(split):
    data = np.load(R / ("copy_states_" + split + ".npz"))
    ids = data["ids"]
    x = data["states"].astype("float32")
    y = np.array(labels(split))[ids].ravel()
    pred = (
        np.load(R / ("q3_" + split + ".npz"))["z"]
        .reshape(-1, 2, 4)[ids]
        .reshape(-1, 4)
        .argmax(-1)
    )
    rows = load(split)
    d = np.repeat([rows[j]["h"] for j in ids], 2)
    return x, np.stack([y, (y != pred).astype(int)]), d


def features(a, b):
    # Identical feature map for both geometries, learned on training data.
    norm = lambda z: z / np.maximum(np.linalg.norm(z, axis=-1, keepdims=True), 1e-8)
    p = PCA(n_components=64, svd_solver="full")
    x = p.fit_transform(norm(a))
    y = p.transform(norm(b))
    scale = np.sqrt(np.mean(x * x)) + 1e-8
    return torch.tensor(x / scale), torch.tensor(y / scale)


class Probe(nn.Module):
    def __init__(self, k, kind):
        super().__init__()
        self.kind = kind
        if kind == "linear":
            self.dense = nn.Linear(64, k)
        else:
            self.projection = nn.Linear(64, 8)
            self.proto = nn.Parameter(torch.randn(k, 8) * 0.1)
            self.bias = nn.Parameter(torch.zeros(k))

    def forward(self, x):
        if self.kind == "linear":
            return self.dense(x)

        def ball(t):
            return 0.9 * t / (1 + t.square().sum(-1, True)).sqrt()

        u = ball(self.projection(x))[:, None, :]
        v = ball(self.proto)[None, :, :]
        d = (u - v).square().sum(-1)
        if self.kind == "curved":
            denom = (1 - u.square().sum(-1)) * (1 - v.square().sum(-1))
            d = torch.acosh(1 + (2 * d / denom).clamp_min(1e-6)).square() / 4
        return -4 * d + self.bias


def fit(x, y, test, k, seed, kind):
    torch.manual_seed(seed)
    m = Probe(k, kind)
    opt = torch.optim.AdamW(m.parameters(), lr=0.01, weight_decay=0.01, foreach=False)
    for _ in range(100):
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(m(x), y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
    with torch.inference_mode():
        return m(test), sum(p.numel() for p in m.parameters())


def run():
    verify()
    x, y, d = bundle("fit")
    a, b, _ = bundle("test")
    val = d == 3
    cv = [features(v[~val], v[val]) for v in x]
    full = [features(v, t) for v, t in zip(x, a)]
    tuning = []
    measures = []
    outputs = {}
    for task, k in enumerate([4, 2]):
        target = ("answer", "error")[task]
        for kind in ("linear", "flat", "curved"):
            scores = []
            for h, (train, dev) in enumerate(cv):
                vv = [
                    fit(train, torch.tensor(y[task, ~val]), dev, k, s, kind)[0]
                    for s in (41, 73)
                ]
                scores.append(
                    float(
                        np.mean(
                            [
                                F.cross_entropy(z, torch.tensor(y[task, val])).item()
                                for z in vv
                            ]
                        )
                    )
                )
                tuning.append(
                    dict(target=target, arm=kind, block=DEPTHS[h], ce=scores[-1])
                )
            h = int(np.argmin(scores))
            train, test = full[h]
            for s in range(110, 122):
                logits, n = fit(train, torch.tensor(y[task]), test, k, s, kind)
                p = logits.softmax(-1).numpy()
                yy = b[task]
                outputs[f"{target}_{kind}_{s}"] = p
                err = (p.argmax(1) != yy).reshape(-1, 2)
                rec = dict(
                    target=target,
                    arm=kind,
                    block=DEPTHS[h],
                    seed=s,
                    params=n,
                    acc=1 - err.mean(),
                    joint=(~err).all(1).mean(),
                    ce=float(F.cross_entropy(logits, torch.tensor(yy))),
                    brier=np.mean(np.sum((p - np.eye(k)[yy]) ** 2, axis=1)) / k,
                    auc="",
                    rank="",
                )
                if task:
                    q = point(yy.reshape(-1, 2), p[:, 1].reshape(-1, 2))
                    rec.update(auc=q["auc"], rank=q["rank"])
                measures.append(rec)
            print(
                target,
                kind,
                DEPTHS[h],
                np.mean([r["acc"] for r in measures[-12:]]),
                flush=True,
            )
    save("probe_tuning", tuning)
    save("probe_scores", measures)
    np.savez_compressed(R / "probes.npz", **outputs)


if __name__ == "__main__":
    if "--extract" in sys.argv:
        for s in ("fit", "test"):
            extract(s)
    run()
