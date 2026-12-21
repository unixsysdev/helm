"""Audit saved weights and scores offline. Optional full replay never uses a network."""

import hashlib
import json
import sys

import numpy as np
import torch
from certificate import prove
from decoder import latin
from finite import Finite
from model import Student, bounded, data, mobius
from parity import Gate, chosen
from parity import prep as route_data
from programs import HERE, LEVELS, SHAPES, TASKS, R, addresses, at, key, load, value
from web_data import payload, read


def check_data():
    for task, m in json.loads((HERE / "cohorts.json").read_text()).items():
        assert (
            m["sha256"]
            == hashlib.sha256((HERE / (task + ".json")).read_bytes()).hexdigest()
        )
        rows, b = load(task)
        assert len({key(t, task) for _, t, _ in rows}) == len(rows)
        for s, (i, e) in b.items():
            for _, t, y in rows[i:e]:
                assert y == value(t, task)
                if s in SHAPES:
                    paths = addresses(t)
                    assert SHAPES[s] == (len(paths), max(map(len, paths)))
            if s == "atoms" or s.startswith("blind"):
                continue
            for j in range(i, e, 2):
                _, t, y = rows[j]
                _, u, z = rows[j + 1]
                assert y != z and sorted(key(t, task)) == sorted(key(u, task))
                p = addresses(t)
                q = addresses(u)
                assert p == q
                changes = [a for a in p if at(t, a) != at(u, a)]
                assert len(changes) == 2 and max(map(len, changes)) == max(map(len, p))
                assert "".join(a for a in key(t, task) if a.isalpha()) == "".join(
                    a for a in key(u, task) if a.isalpha()
                )
    print("Three unique ordered corpora, matched pairs and labels OK.")


def check_geom():
    torch.manual_seed(803)
    a, b = [
        torch.randn(100, 16, dtype=torch.float64, requires_grad=True) for _ in range(2)
    ]
    x, y = bounded(a), bounded(b)
    assert torch.all(torch.linalg.norm(mobius(x, y), dim=-1) < 1)
    assert torch.allclose(x + y, mobius(x, y, 0), atol=1e-14)
    f = lambda v: torch.autograd.grad(v.square().sum(), (a, b), retain_graph=True)
    for g, h in zip(f(x + y), f(mobius(x, y, 1e-10))):
        assert torch.allclose(g, h, atol=1e-8)
    assert torch.autograd.gradcheck(mobius, (x[:2, :4], y[:2, :4]))
    for task in TASKS:
        X, Y, b, dev, test = data(task)
        for arm in "EFHR":
            net = Student(LEVELS[task], 4, arm)
            torch.testing.assert_close(net(X[slice(*b["dev"])]), net.sparse(dev))
    print("Ball bound, flat limit, gradients and both batching schemes OK.")


def replay(full):
    runs = 0
    for kind in [
        "exact",
        "soft",
        "reverse",
        "fresh",
        "parity",
        "boost",
        "finite",
        "finite_extra",
        "finite_mixed",
    ]:
        categorical = kind.startswith("finite")
        m = (
            read(kind)
            if categorical
            else json.loads((R / (kind + ".json")).read_text())
        )
        f = np.load(R / (kind + ".npz"))
        pred = f["pred"]
        weights = f["weights"] if "weights" in f else None
        for i, r in enumerate(m):
            if not full and i not in (0, 1, 2, 7, len(m) - 1):
                continue
            t = r.get("task", "route")
            k = LEVELS[t]
            if categorical:
                net = Finite(k)
            elif r["arm"] == "G":
                net = Gate()
            else:
                net = Student(k, r.get("width", 4), r["arm"])
            n = sum(p.numel() for p in net.parameters())
            torch.nn.utils.vector_to_parameters(
                torch.tensor(weights[i, :n] if weights is not None else r["weights"]),
                net.parameters(),
            )
            if kind in ("parity", "boost"):
                assert np.array_equal(
                    net.sparse(route_data()[2][0]).argmax(-1).numpy(), pred[i, 0]
                )
            else:
                out = net.sparse(data(t)[4]).argmax(-1).numpy()
                assert np.array_equal(out, pred[i, : len(out)]), (kind, i)
                if categorical and t == "route":
                    assert np.array_equal(
                        net.sparse(route_data()[2][0]).argmax(-1).numpy(), f["extra"][i]
                    )
            runs += 1
        print(kind, "replayed", len(m) if full else "sample", flush=True)
    print(runs, "validation-selected weight sets match saved predictions.")


def extra():
    p = payload()
    assert p["cases"][7][2] == [128, 0] * 5
    assert [u["flip"] for u in p["fits"]] == [23, 23, 2, 0]
    assert [u["true"] for u in p["fits"]] == [115, 115, 98, 99]
    assert all(
        r["ids"] == ([53, 202] if not r["odd"] else [53])
        for r in json.loads((R / "rules.json").read_text())
    )
    assert np.array_equal(np.load(R / "teacher.npz")["lengths"].sum(), 129532)
    assert np.load(R / "probes.npz")["lengths"].sum() == 47360
    for r in p["quartets"]:
        for j in range(4):
            t = r["trees"][j]
            d, v = chosen(t)
            assert (
                r["answers"][j] == v and d == 4 + j // 2 and r["pred"][j] == (v + d) % 2
            )
            assert len(addresses(t)) == 16 and max(map(len, addresses(t))) == 8
        assert (
            sum(
                a != b
                for a, b in zip(
                    key(r["trees"][0], "route"), key(r["trees"][2], "route")
                )
            )
            == 1
        )
    for task in ("exact", "fresh"):
        lines = read("runs_" + task)
        averages = {
            h: np.mean(
                [
                    float(r["primary"])
                    for r in lines
                    if r["width"] == "4"
                    and r["pairs"] == "64"
                    and (r["arm"] == h or h == "V" and r["chosen_flat"] == "1")
                ]
            )
            for h in "EFHV"
        }
        for c in read("contrast_" + task):
            if c["target"] == "all" and c["width"] == "4" and c["pairs"] == "64":
                assert (
                    abs(float(c["delta"]) - (averages["H"] - averages[c["ref"]])) < 1e-6
                )
    a = latin().reshape(-1, 5, 5)
    assert np.all(np.sort(a, axis=1) == np.arange(5)[None, :, None]) and np.all(
        np.sort(a, axis=2) == np.arange(5)
    )
    print(
        "Saved contrasts, browser cases, candidate tables, teacher sizes and interventions OK."
    )


if __name__ == "__main__":
    check_data()
    check_geom()
    extra()
    prove()
    with torch.inference_mode():
        replay("--full" in sys.argv)
