"""Recompute saved predictions, check the held-out design, and verify first exceptions."""

import csv
import json
from decimal import Decimal as D
from decimal import localcontext

import numpy as np
import torch

from chance_bridge import banks
from chance_control import controls
from chance_data import CONDITIONS, prepare, test_sets
from chance_fit import OUT, forward
from chance_proof import analyze_example
from finite import Finite
from programs import R, addresses


def read(stem):
    with (OUT / (stem + ".csv")).open() as f:
        return list(csv.DictReader(f))


def traces():
    # Forward check independent of the integer proof. Also run the original
    # binary32 PyTorch cell, including the saved softmax and both operands.
    raw = np.load(OUT / "fits.npz")["weights"]
    cases = json.loads((OUT / "certificates.json").read_text())
    for c in cases:
        k = c["k"]
        idx = c["index"]
        ex = c["exception"]
        w = (
            raw[idx, : 2 * k**3]
            if k > 2
            else np.load(R / "finite.npz")["weights"][7, :16]
        )
        th = w.reshape(2, k, k, k)
        assert analyze_example(th, idx) == c
        net = Finite(k)
        net.theta.copy_(torch.from_numpy(w.reshape(2, k * k, k)))
        x = ex["input"]
        v = net.leaf[[x]]
        p = c["permutation"]
        S = c["margin_scale"]
        with localcontext() as ctx:
            ctx.prec = 80
            prob = {}
            for op, a, b in np.ndindex(2, k, k):
                vals = [D.from_float(float(z)).exp() for z in th[op, a, b]]
                prob[op, a, b] = [q / sum(vals) for q in vals]
            z = [D(int(i == x)) for i in range(k)]
            for j, ((op, b), entry) in enumerate(
                zip(ex["path"], ex["trace"], strict=True), start=1
            ):
                v = net.cell(
                    *([v, net.leaf[[b]]] if op == 0 else [net.leaf[[b]], v]),
                    torch.tensor([[op == 0]]),
                )
                z = [
                    sum(
                        z[a] * prob[op, a, b][t]
                        if op == 0
                        else z[a] * prob[op, b, a][t]
                        for a in range(k)
                    )
                    for t in range(k)
                ]
                x = p[x]
                top = z.index(max(z))
                assert top == entry["winner"] == int(v.argmax())
                assert all(z[t] * S >= entry["lower"][t] for t in range(k))
                assert x == entry["rule"] and (x != top) == (j == ex["length"])
        print(
            "verified path",
            k,
            ex["length"],
            "expected",
            ex["rule"],
            "actual",
            ex["winner"],
            "true",
            ex["input"],
        )


def check_inputs():
    dig = json.loads((OUT / "data_hashes.json").read_text())
    new = json.loads((OUT / "control_hashes.json").read_text())
    extra = json.loads((OUT / "bridge_hashes.json").read_text())
    for k in range(2, 6):
        assert dig[str(k)] == prepare(k)[-1]
        if k >= 4:
            assert new[str(k)] == controls(k)[-1] and extra[str(k)] == banks(k)[1]
        trees = test_sets(k)
        assert all(
            len(addresses(t)) == 16 and max(map(len, addresses(t))) == 15
            for t in trees[:-1024]
        )
        for obj in [prepare(k)] + ([controls(k)] if k >= 4 else []):
            ys = obj[-2]
            for group in ys[:3600].reshape(15, 120, 2):
                counts = np.zeros((k, k), int)
                np.add.at(counts, (group[:, 0], group[:, 1]), 1)
                assert np.array_equal(
                    counts, (1 - np.eye(k, dtype=int)) * (120 // (k * (k - 1)))
                )
        for a, d in CONDITIONS:
            if k != a:
                continue
            # Verify the dense training layout against direct recursive scoring.
            x, y = prepare(k)[0][d, 0]
            net = Finite(k)
            theta = net.theta.softmax(-1).numpy().reshape(2, k, k, k)

            def visit(row, i=0):
                if row[i] >= 0:
                    return np.eye(k)[row[i]]
                return np.einsum(
                    "a,b,abc->c",
                    visit(row, 2 * i + 1),
                    visit(row, 2 * i + 2),
                    theta[-1 - row[i]],
                )

            np.testing.assert_allclose(
                forward(net, x[:12], d).exp().numpy(),
                np.array([visit(row) for row in x[:12].numpy()]),
                atol=2e-6,
            )
    print("training layouts, test shapes, class balance, and input hashes OK")


def replay(full):
    total = 0
    for stem, measures in [
        ("fits", "runs"),
        ("controls", "control_runs"),
        ("bridge", "bridge_runs"),
    ]:
        meta = json.loads((OUT / (stem + ".json")).read_text())
        f = np.load(OUT / (stem + ".npz"))
        pred = f["pred"]
        w = f["weights"]
        logs = f["log_p"]
        rows = read(measures)
        assert (
            len(rows)
            == len(meta)
            == {"fits": 3552, "controls": 3024, "bridge": 1728}[stem]
        )
        for i, (r, result) in enumerate(zip(meta, rows, strict=True)):
            k = r["k"]
            if not full and i % 137 and i not in (1160, 294):
                continue
            graph, depth, y = prepare(k)[2:5] if stem == "fits" else controls(k)[1:4]
            net = Finite(k)
            net.theta.copy_(torch.from_numpy(w[i, : 2 * k**3].reshape(2, k * k, k)))
            z = net.sparse(graph)
            assert np.array_equal(z.argmax(1).numpy(), pred[i, : len(y)])
            np.testing.assert_allclose(
                z[torch.arange(3600), torch.tensor(y[:3600])]
                .reshape(15, 240)
                .mean(1)
                .numpy(),
                logs[i],
                atol=2e-6,
            )
            hit = pred[i, : len(y)] == y
            assert np.isclose(
                hit[:3600].reshape(-1, 2).all(1).mean(), float(result["pairs"])
            )
            assert np.isclose(hit[-1024:].mean(), float(result["blind"]))
            assert all(
                str(r[key]) == result[key] for key in ["k", "d", "draw", "seed", "arm"]
            )
            total += 1
        print(stem, "checked", flush=True)
    print(total, "additional records replayed")


if __name__ == "__main__":
    import sys

    with torch.inference_mode():
        torch.manual_seed(130)
        check_inputs()
        traces()
        replay("--full" in sys.argv)
