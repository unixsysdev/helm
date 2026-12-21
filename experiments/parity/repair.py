import copy
import csv
import json
import random

import numpy as np
from decoder import decode
from logits import scores
from programs import HERE, SHAPES, R, W, addresses, at, generate, key, load, setval


def save(name, lines):
    with (R / (name + ".csv")).open("w") as f:
        w = csv.DictWriter(f, lineterminator="\n", fieldnames=lines[0])
        w.writeheader()
        w.writerows(lines)


def parse():
    a = np.fromfile(
        W / "probes.bin", dtype=[("id", "<i4"), ("length", "<i4"), ("z", "<f4", (5,))]
    )
    a.sort(order="id")
    assert (
        len(a) == 640
        and np.array_equal(a["id"], np.arange(640))
        and np.isfinite(a["z"]).all()
    )
    np.savez(R / "probes.npz", logits=a["z"].reshape(32, 20, 5), lengths=a["length"])


def ev(t, table, mask):
    if isinstance(t, int):
        return t, False
    o, l, r = t
    x, hx = ev(l, table, mask)
    y, hy = ev(r, table, mask)
    return int(table[o, x, y]), bool(hx or hy or not mask[o, x, y])


def examples(truth, mask, idx):
    rng = random.Random(938312 + idx)
    seen = set()

    def gen(n, d, paired):
        trees = []
        while len(trees) < (256 if paired else 128):
            t = generate(n, d, "residue", rng)
            k = key(t, "residue")
            if k in seen:
                continue
            if not paired:
                trees.append(t)
                seen.add(k)
                continue
            paths = addresses(t)
            p = rng.choice([p for p in paths if len(p) == d])
            other = [q for q in paths if at(t, p) != at(t, q)]
            if not other:
                continue
            q = rng.choice(other)
            u = copy.deepcopy(t)
            setval(u, p, at(t, q))
            setval(u, q, at(t, p))
            j = key(u, "residue")
            if j in seen:
                continue
            y, h = ev(t, truth, mask)
            z, g = ev(u, truth, mask)
            if y == z or not (h or g):
                continue
            seen.update([k, j])
            trees.extend([t, u])
        return trees

    return {
        s: (gen(n, d, True), gen(n, d, False))
        for s, (n, d) in SHAPES.items()
        if s in ("same", "deep", "far")
    }


def compare():
    logits = np.load(R / "probes.npz")["logits"]
    meta = json.loads((HERE / "probes.json").read_text())
    rng = random.Random(381)
    z = scores()
    rows, b = load("residue")
    a, e = b["atoms"]
    main = [
        dict(
            table=np.array([v for _, _, v in rows[a + 25 * j : a + 25 * (j + 1)]])
            .reshape(5, 5)
            .tolist(),
            visible=list(range(25)),
        )
        for j in [0, 1]
    ]
    cells = []
    lines = []
    recovered = []
    for j in range(-1, 16):
        grp = main if j == -1 else meta[2 * j : 2 * j + 2]
        family = "original" if j == -1 else "latin" if j < 8 else "row"
        truth = np.array([v["table"] for v in grp])
        mask = np.zeros((2, 25), bool)
        for op, item in enumerate(grp):
            mask[op, item["visible"]] = True
        mask = mask.reshape(2, 5, 5)
        tests = (
            examples(truth, mask, j)
            if j >= 0
            else {
                s: (
                    [t for _, t, _ in rows[slice(*b[s])]],
                    [t for _, t, _ in rows[slice(*b["blind_" + s])]],
                )
                for s in SHAPES
            }
        )
        for source in ["teacher"] if j < 0 else ["teacher", "clean", "noise"]:
            out = []
            for op, item in enumerate(grp):
                ids = item["visible"]
                idx = j * 2 + op
                score = np.zeros((25, 5))
                if source == "teacher":
                    score[ids] = (
                        logits[idx]
                        if j >= 0
                        else np.stack(
                            [
                                z["residue", i]
                                for i in range(a + 25 * op, a + 25 * (op + 1))
                            ]
                        )
                    )
                else:
                    label = truth[op].reshape(25).copy()
                    if source == "noise":
                        for u in rng.sample(ids, 2):
                            label[u] = (label[u] + rng.randrange(1, 5)) % 5
                    score[ids] = np.eye(5)[label[ids]]
                decoded, flag, gap = decode(score, ids)
                out.append(decoded)
                for name, p in decoded.items():
                    hit = p == truth[op]
                    cells.append(
                        dict(
                            family=family,
                            grammar=j,
                            op=op,
                            source=source,
                            mode=name,
                            gate=int(flag),
                            gap=gap,
                            visible=hit[mask[op]].mean(),
                            missing=hit[~mask[op]].mean() if j >= 0 else "",
                            all=hit.mean(),
                            perfect=int(hit.all()),
                        )
                    )
                    recovered.append(
                        dict(
                            grammar=j,
                            op=op,
                            source=source,
                            mode=name,
                            decoded=p.tolist(),
                        )
                    )
            for name in out[0]:
                tab = np.stack([u[name] for u in out])
                for s, (trees, blind) in tests.items():

                    def hits(ts):
                        return np.array(
                            [ev(t, tab, mask)[0] == ev(t, truth, mask)[0] for t in ts]
                        )

                    acc = hits(trees)
                    lines.append(
                        dict(
                            family=family,
                            grammar=j,
                            source=source,
                            mode=name,
                            split=s,
                            acc=acc.mean(),
                            pair=acc.reshape(-1, 2).all(1).mean(),
                            blind=hits(blind).mean(),
                        )
                    )
    save("cells", cells)
    save("transfer", lines)
    (R / "decoded.json").write_text(json.dumps(recovered))
    for family in ["original", "latin", "row"]:
        for source in ["teacher", "clean", "noise"]:
            for mode in ["raw", "rows", "latin", "gate"]:
                c = [
                    r
                    for r in cells
                    if (r["family"], r["source"], r["mode"]) == (family, source, mode)
                ]
                if not c:
                    continue
                print(
                    family,
                    source,
                    mode,
                    *[
                        round(np.mean([r[k] for r in c if r[k] != ""] or [-1]), 3)
                        for k in ("visible", "missing", "perfect", "gate")
                    ],
                    round(
                        np.mean(
                            [
                                r["pair"]
                                for r in lines
                                if (r["family"], r["source"], r["mode"], r["split"])
                                == (family, source, mode, "far")
                            ]
                        ),
                        3,
                    ),
                )


if __name__ == "__main__":
    if (W / "probes.bin").exists():
        parse()
    compare()
