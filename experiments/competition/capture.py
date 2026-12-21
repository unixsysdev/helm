"""One recorded answer position per prompt, with a check of unrestricted top tokens."""

import sys
import time
import numpy as np
from designs import W, R, ORDER, generate, checked, verify


def small():
    import os
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_num_threads(int(os.environ.get("THREADS", "11")))
    src = os.environ["MODEL_Q3"]
    tok = AutoTokenizer.from_pretrained(src, local_files_only=True)
    net = AutoModelForCausalLM.from_pretrained(
        src,
        local_files_only=True,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
    ).eval()
    ids = [tok.encode(str(v), add_special_tokens=False) for v in range(4)]
    assert all(len(q) == 1 for q in ids)
    return torch, net, tok, torch.tensor(ids).ravel()


def q3():
    torch, net, tok, digits = small()
    texts = checked(generate())
    tokens = [tok.encode(t, add_special_tokens=False) for t in texts]
    for i in range(0, len(tokens), len(ORDER)):
        for j in (1, 2):
            assert sorted(tokens[i + j]) == sorted(tokens[i + j + 2])
    n = np.array(list(map(len, tokens)))
    ix = np.argsort(n, kind="stable")
    z = np.empty((len(ix), 4), dtype="float32")
    free = np.full(len(n), -1, dtype=np.int32)
    t = time.monotonic()
    with torch.inference_mode():
        for i in range(0, len(ix), 24):
            k = ix[i : i + 24]
            m = n[k].max()
            x = torch.tensor([tokens[j] + [0] * (m - n[j]) for j in k])
            h = net.model(x, use_cache=False).last_hidden_state[
                torch.arange(len(k)), torch.tensor(n[k] - 1)
            ]
            full = net.lm_head(h).float()
            z[k] = full[:, digits].numpy()
            top = full.argmax(1)
            for d, ident in enumerate(digits):
                free[k[(top == ident).numpy()]] = d
            if i % 240 == 0 or i + 24 >= len(ix):
                print(i + len(k), len(ix), round(time.monotonic() - t, 2), flush=True)
    return n, z, free


def collect(tag):
    verify()
    dest = R / (tag + ".npz")
    if dest.exists():
        raise FileExistsError("Keep archived data. Use a fresh directory.")
    if tag == "q4":
        raw = np.fromfile(
            W / "q4.bin",
            dtype=[("i", "<i4"), ("n", "<i4"), ("free", "<i4"), ("z", "<f4", (5,))],
        )
        raw.sort(order="i")
        assert np.array_equal(raw["i"], np.arange(len(raw)))
        n, z, free = raw["n"], raw["z"][:, :4], raw["free"]
    elif tag == "q3":
        n, z, free = q3()
    else:
        raise ValueError(tag)
    shape = (len(generate()), len(ORDER))
    assert len(n) == np.prod(shape) and np.isfinite(z).all() and (n > 0).all()
    assert ((free == -1) | (free == z.argmax(1))).all()
    np.savez_compressed(
        dest, n=n.reshape(shape), z=z.reshape(*shape, 4), free=free.reshape(shape)
    )
    print(tag, len(n), n.sum(), "tokens")


if __name__ == "__main__":
    collect(sys.argv[1])
