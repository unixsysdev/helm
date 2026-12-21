"""Frozen Qwen3 head swap. The donor changes rival wiring, keeping query and truth fixed."""

import time
import numpy as np
from designs import BASE, R, generate, prompt, verify
from capture import small
from analysis import read, save, summarize


def sites():
    heads = read("head_selection", BASE)
    return {
        role: [(int(r["layer"]), int(r["head"])) for r in heads if r["role"] == role]
        for role in ("target", "control")
    }


def collect():
    verify()
    if (R / "patch.npz").exists():
        raise FileExistsError("Use a fresh destination.")
    torch, net, tok, digits = small()
    layers = net.model.layers
    H, A = net.config.num_attention_heads, net.config.head_dim
    assert (len(layers), H, A) == (28, 16, 128)
    rows = [r for r in generate() if r["group"] == "copy"]
    texts = [prompt(r, k) for r in rows for k in ("liveX", "liveY")]
    ids = [tok.encode(t, add_special_tokens=False) for t in texts]
    assert len(set(map(len, ids))) == 1
    x = torch.tensor(ids)
    groups = sites()
    assert sorted(i for i, _ in groups["target"]) == sorted(
        i for i, _ in groups["control"]
    )
    output = []
    t = time.monotonic()
    with torch.inference_mode():
        for start in range(0, len(ids), 24):
            batch = x[start : start + 24]
            donor = torch.arange(len(batch)) ^ 1
            keep = {}
            scores = []
            for mode in ("original", "target", "control"):
                group = (
                    groups["target"] + groups["control"]
                    if mode == "original"
                    else groups[mode]
                )

                def hook_for(layer, heads):
                    def replace(module, args):
                        v = args[0]
                        a = v[:, -1].reshape(len(batch), H, A).clone()
                        if mode == "original":
                            keep[layer] = a.clone()
                            return
                        edited = v.clone()
                        a[:, heads] = keep[layer][donor][:, heads]
                        edited[:, -1] = a.flatten(1)
                        return (edited,)

                    return replace

                hooks = []
                for layer in sorted(set(i for i, _ in group)):
                    heads = [h for i, h in group if i == layer]
                    hooks.append(
                        layers[layer].self_attn.o_proj.register_forward_pre_hook(
                            hook_for(layer, heads)
                        )
                    )
                try:
                    final = net.model(batch, use_cache=False).last_hidden_state[:, -1]
                    scores.append(net.lm_head(final).float()[:, digits].numpy())
                finally:
                    for h in hooks:
                        h.remove()
            output.append(np.stack(scores, 1))
            if start % 120 == 0:
                print(start + len(batch), len(ids), time.monotonic() - t, flush=True)
    z = np.concatenate(output).reshape(len(rows), 2, 3, 4)
    assert np.isfinite(z).all()
    np.savez_compressed(R / "patch.npz", z=z)


def analyze(folder=R):
    rows = [r for r in generate() if r["group"] == "copy"]
    layouts = np.array([r["layout"] for r in rows])
    answers = np.array([r["digits"] for r in rows])
    z = np.load(R / "patch.npz")["z"].astype(float)
    ix = np.arange(len(rows))
    assert z.shape == (288, 2, 3, 4)
    old = np.load(R / "q3.npz")["z"][: len(rows), 1:3]
    assert np.isfinite(z).all() and old.shape == (288, 2, 4)
    res = {}
    for i, role in enumerate(("original", "target", "control")):
        scores = z[:, :, i]
        margin = (
            (scores[ix, 0, answers[:, 1]] - scores[ix, 0, answers[:, 2]])
            + (scores[ix, 1, answers[:, 2]] - scores[ix, 1, answers[:, 1]])
        ) / 2
        res[role + "_margin"] = margin
        res[role + "_accuracy"] = (scores.argmax(-1) == answers[:, [0]]).mean(1)
        if i:
            res[role + "_shift"] = res["original_margin"] - margin
    res["shift_difference"] = res["target_shift"] - res["control_shift"]
    res["original_agreement"] = (old.argmax(2) == z[:, :, 0].argmax(2)).mean(1)
    stats = summarize("q3", "head_swap", "copy", layouts, res)
    save("heads", stats, folder)
    print(stats[-2:])


if __name__ == "__main__":
    collect()
    analyze()
