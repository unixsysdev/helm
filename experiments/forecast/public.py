"""Generate compact browser data from actual, committed case and result records."""

import json
from pathlib import Path

import numpy as np

from evaluate import read
from forecast import parse
from programs import HERE, R
from scoring import inputs


def cases():
    rows, meta, y, z, fail, p, ok = inputs("q4")
    after = (
        np.load(R / "q4_rewrite.npz")["z"].reshape(len(y), 2, 2, 4).argmax(-1)
        if (R / "q4_rewrite.npz").exists()
        else None
    )
    out = []
    for i, r in enumerate(rows):
        if not ok[i]:
            continue
        item = dict(
            id=i,
            task=r["task"],
            h=r["h"],
            code=r["body"],
            asks=r["asks"],
            layout=r["layout"],
            y=y[i].tolist(),
            pred=z[i].argmax(-1).tolist(),
            score=p["P"][i].round(5).tolist(),
            confidence=p["raw"][i].round(5).tolist(),
            depth=[int(parse(r, j)[2][0]) for j in (0, 1)],
            wrong=fail[i].astype(int).tolist(),
            treated=after[i].tolist() if after is not None else None,
        )
        out.append(item)
    assert len(out) == 720
    return out


def data():
    info = dict(
        cases=cases(),
        screen=read("gate"),
        heads=read("heads"),
        patch=read("patch_summary"),
        scores=read("scores"),
        contrast=read("contrasts"),
    )
    for key in [
        "challenge",
        "rewrite_summary",
        "policies",
        "patch_repeat_summary",
        "probe_summary",
        "layer_summary",
    ]:
        if (R / (key + ".csv")).exists():
            info[key] = read(key)
    return info


if __name__ == "__main__":
    import sys

    dst = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "demo"
    dst.mkdir(parents=True, exist_ok=True)
    obj = data()
    (dst / "data.js").write_text(
        "const LAB=" + json.dumps(obj, separators=(",", ":")) + ";\n"
    )
