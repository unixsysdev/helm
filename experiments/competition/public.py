"""Small static browser payload with the exact logits and design rows."""

import json
import numpy as np
from designs import BASE, ORDER, generate, R
from analysis import read


def payload(folder=R):
    data = dict(order=ORDER, rows=generate(), models={})
    for tag in ("q4", "q3"):
        with np.load(folder / f"{tag}.npz") as f:
            data["models"][tag] = f["z"].astype(float).tolist()
    data["summary"] = read("summary", folder)
    data["comments"] = json.loads((BASE / "comments.json").read_text())
    data["choices"] = read("comment_choices", folder)
    data["heads"] = read("heads", folder)
    return "const EXP=" + json.dumps(data, separators=(",", ":")) + ";\n"


if __name__ == "__main__":
    (BASE / "demo/data.js").write_text(payload())
