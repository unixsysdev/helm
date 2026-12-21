"""Store restricted digit logits for the prospective repair trial."""

import sys
import time
import numpy as np
from programs import R, W, labels, load
from repair_inputs import checked_inputs
from repair_policy import check


def prepare():
    rows, ys, texts = checked_inputs()
    assert rows == load("repair") and ys == labels("repair")
    with (W / "repair.txt").open("w") as f:
        for i, s in enumerate(texts):
            print(i, len(s), file=f)
            print(s, file=f)
    return texts


def small_run(texts):
    from capture import small

    torch, net, tok, digits = small()
    tokens = [tok.encode(t, add_special_tokens=False) for t in texts]
    n = np.array(list(map(len, tokens)))
    ix = np.argsort(n, kind="stable")
    z = np.empty((len(ix), 4), dtype="float32")
    t = time.monotonic()
    with torch.inference_mode():
        for i in range(0, len(ix), 24):
            k = ix[i : i + 24]
            m = n[k].max()
            x = torch.tensor([tokens[j] + [0] * (m - n[j]) for j in k])
            h = net.model(x, use_cache=False).last_hidden_state[
                torch.arange(len(k)), torch.tensor(n[k] - 1)
            ]
            z[k] = net.lm_head(h).float()[:, digits].numpy()
            if i % 240 == 0 or i + 24 >= len(ix):
                print(i + len(k), len(ix), round(time.monotonic() - t, 2), flush=True)
    return n, z


def process(tag):
    dest = R / (tag + "_repair.npz")
    if dest.exists():
        raise FileExistsError("Use a fresh copy for recapture")
    if tag == "q4":
        raw = np.fromfile(
            W / "q4_repair.bin", dtype=[("i", "<i4"), ("n", "<i4"), ("z", "<f4", (5,))]
        )
        raw.sort(order="i")
        assert np.array_equal(raw["i"], np.arange(len(raw)))
        n, z = raw["n"], raw["z"][:, :4]
    elif tag == "q3":
        n, z = small_run(prepare())
    else:
        raise ValueError(tag)
    assert len(n) == 5376 and np.isfinite(z).all() and (n > 0).all()
    np.savez_compressed(dest, n=n.reshape(-1, 2), z=z.reshape(-1, 2, 4))
    print(tag, len(n), n.sum(), "tokens")


if __name__ == "__main__":
    check()
    if sys.argv[1] == "prepare":
        prepare()
    else:
        process(sys.argv[1])
