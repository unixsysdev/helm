"""Static case and treatment summaries for revision 2. Never runs a model."""

import csv
import json
from pathlib import Path

from programs import HERE, R


def read(name):
    with (R / "chance" / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def payload():
    cases = json.loads((R / "chance/certificates.json").read_text())
    rows = read("runs")
    out = []
    for c in cases:
        k = c["k"]
        ex = c["exception"]
        info = read("original")[0] if k == 2 else rows[c["index"]]
        assert float(info["agreement"]) == 1 and ex["length"] == c["margin_through"] + 1
        series = [
            [
                int(u["rule"]),
                int(u["winner"]),
                *[round(z / c["margin_scale"], 9) for z in u["lower"]],
            ]
            for u in ex["trace"]
        ]
        out.append(
            dict(
                k=k,
                perm=c["permutation"],
                length=ex["length"],
                leaf=ex["input"],
                trace=series,
                choices=ex["path"],
                case=info["arm"],
                seed=info["seed"],
                draw=info["draw"],
                sample=[float(info["item" + str(i)]) for i in range(1, 13)],
                bits=round(float(info["balanced_bits"]), 3),
            )
        )
    controls = read("control_summary") + read("bridge_summary")
    arms = {}
    for r in controls:
        key = r["k"] + r["d"]
        arms.setdefault(key, {})[r["arm"]] = [
            round(100 * float(r[z]), 2) for z in ("pairs", "items", "blind")
        ]
    return dict(models=out, arms=arms)


if __name__ == "__main__":
    import sys

    root = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "demo"
    root.mkdir(exist_ok=True)
    (root / "cycles.js").write_text(
        "const CYCLES=" + json.dumps(payload(), separators=(",", ":")) + ";\n"
    )
