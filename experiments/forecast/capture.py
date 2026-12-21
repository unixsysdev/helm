"""Qwen3 direct digit readout, plus final-position states after each block."""

import os
import sys
import time

import numpy as np

from programs import MODELS, R, W, load, prompt


def gguf(tag, split):
    data = np.fromfile(
        W / (tag + "_" + split + ".bin"),
        dtype=[("id", "<i4"), ("n", "<i4"), ("v", "<f4", (5,))],
    )
    data.sort(order="id")
    assert (
        np.array_equal(data["id"], np.arange(len(load(split)) * 2))
        and np.isfinite(data["v"]).all()
    )
    assert np.array_equal(data["n"][::2], data["n"][1::2])
    np.savez_compressed(
        R / (tag + "_" + split + ".npz"), z=data["v"][:, :4], n=data["n"]
    )


def small():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_num_threads(int(os.environ.get("THREADS", "14")))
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
    print(type(net).__name__, sum(p.numel() for p in net.parameters()), ids, flush=True)
    return torch, net, tok, torch.tensor(ids).view(-1)


def encode(tok, rows):
    return [
        tok.encode(prompt(r, j), add_special_tokens=False) for r in rows for j in (0, 1)
    ]


def q3(split):
    torch, net, tok, digits = small()
    tokens = encode(tok, load(split))
    n = np.array(list(map(len, tokens)))
    assert np.all(n[::2] == n[1::2])
    desc = np.argsort(n, kind="stable")
    z = np.zeros((len(tokens), 4), np.float32)
    top = np.zeros(len(tokens), np.int32)
    mass = np.zeros(len(tokens), np.float32)
    states = {}
    start = time.monotonic()
    with torch.inference_mode():
        for i in range(0, len(tokens), 24):
            ix = desc[i : i + 24]
            size = n[ix].max()
            x = torch.tensor([tokens[j] + [0] * (size - n[j]) for j in ix])
            rows = torch.arange(len(ix))
            last = torch.tensor(n[ix] - 1)
            out = net.model(x, output_hidden_states=True, use_cache=False)
            last_state = out.last_hidden_state[rows, last]
            full = net.lm_head(last_state).float()
            z[ix] = full[:, digits].numpy()
            top[ix] = full.argmax(1).numpy()
            mass[ix] = full.softmax(1)[:, digits].sum(1).numpy()
            for h in (4, 8, 12, 16, 20, 24, 28):
                if h not in states:
                    states[h] = np.empty(
                        (len(tokens), last_state.shape[-1]), np.float16
                    )
                states[h][ix] = (
                    out.hidden_states[h][rows, last].float().numpy().astype(np.float16)
                )
            if i % 240 == 0 or i + 24 >= len(tokens):
                print(
                    split,
                    i + len(ix),
                    len(tokens),
                    round(time.monotonic() - start, 2),
                    flush=True,
                )
    assert np.isfinite(z).all() and all(np.isfinite(a).all() for a in states.values())
    np.savez_compressed(
        R / ("q3_" + split + ".npz"),
        z=z,
        n=n,
        top=top,
        mass=mass,
        digits=digits.numpy(),
    )
    np.savez(
        W / ("states_" + split + ".npz"), **{"h" + str(h): v for h, v in states.items()}
    )
    print("tokens", n.sum(), "seconds", time.monotonic() - start)


if __name__ == "__main__":
    tag, split = sys.argv[1:3]
    assert tag in MODELS and split in ["gate", "fit", "test"]
    if tag == "q3":
        q3(split)
    else:
        gguf(tag, split)
