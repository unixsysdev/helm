"""Exploratory paired head interventions at the final prompt position on Qwen3-copy."""

import time

import numpy as np

from capture import encode, small
from evaluate import read, save
from forecast import verify
from programs import R, labels, load


def run(repeat=False):
    verify()
    torch, net, tok, digits = small()
    net.requires_grad_(False)
    layers = net.model.layers
    H = net.config.num_attention_heads
    A = net.config.head_dim
    assert (len(layers), H, A) == (28, 16, 128)
    start = time.monotonic()

    def batches(split):
        allrows = load(split)
        ix = np.array([i for i, r in enumerate(allrows) if r["task"] == "copy"])
        rows = [allrows[i] for i in ix]
        y = np.asarray(labels(split))[ix]
        toks = encode(tok, rows)
        ns = np.array(list(map(len, toks)))
        assert np.all(ns[::2] == ns[1::2])
        assert all(
            sum(a != b for a, b in zip(u, v)) == 1
            for u, v in zip(toks[::2], toks[1::2])
        )
        order = np.argsort(ns[::2], kind="stable")
        for s in range(0, len(order), 10):
            p = order[s : s + 10]
            idx = (p[:, None] * 2 + np.arange(2)).ravel()
            n = ns[idx].max()
            yield (
                ix[p],
                torch.tensor([toks[i] + [0] * (n - ns[i]) for i in idx]),
                torch.tensor(ns[idx] - 1),
                torch.tensor(y[p].reshape(-1)),
            )

    if repeat:
        heads = read("heads")
        chosen, ctrl = (
            [[int(r["layer"]), int(r["head"])] for r in heads if r["role"] == tag]
            for tag in ("target", "control")
        )
        assert len(chosen) == len(ctrl) == 4
    else:
        attr = np.zeros((len(layers), H))
        size = np.zeros_like(attr)
        N = 0
        for ids, x, last, y in batches("fit"):
            b = torch.arange(len(y))
            donor = b ^ 1
            sites = {}
            hooks = []

            def record(i):
                def hook(module, args):
                    v = args[0]
                    v.retain_grad()
                    sites[i] = v

                return hook

            for i, layer in enumerate(layers):
                hooks.append(
                    layer.self_attn.o_proj.register_forward_pre_hook(record(i))
                )
            emb = net.model.embed_tokens(x).detach().requires_grad_()
            o = net.model(inputs_embeds=emb, use_cache=False).last_hidden_state[b, last]
            z = net.lm_head(o)[:, digits].float()
            gap = z[b, y] - z[b, y[donor]]
            gap.sum().backward()
            for h in hooks:
                h.remove()
            for i, v in sites.items():
                a = v.detach()[b, last].reshape(len(y), H, A).float()
                g = v.grad[b, last].reshape(len(y), H, A).float()
                attr[i] += (g * (a - a[donor])).sum((0, 2)).numpy()
                size[i] += a.norm(dim=-1).sum(0).numpy()
            N += len(y)
            sites.clear()
        attr /= N
        size /= N
        chosen = sorted(
            [
                tuple(map(int, np.unravel_index(i, attr.shape)))
                for i in np.argsort(-attr.ravel())[:4]
            ]
        )
        ctrl = []
        for layer, h in chosen:
            heads = [(layer, u) for u in range(H) if (layer, u) not in chosen + ctrl]
            ctrl.append(min(heads, key=lambda t: abs(size[t] - size[layer, h])))
        print(
            "fit",
            N,
            "selected",
            chosen,
            "matched",
            ctrl,
            "elapsed",
            time.monotonic() - start,
            flush=True,
        )
        table = [
            dict(
                layer=i,
                head=j,
                attribution=attr[i, j],
                norm=size[i, j],
                role=(
                    "target"
                    if (i, j) in chosen
                    else "control"
                    if (i, j) in ctrl
                    else "other"
                ),
            )
            for i in range(len(layers))
            for j in range(H)
        ]
        save("heads", table)
    out = {}
    with torch.inference_mode():
        for ids, x, last, y in batches("stress" if repeat else "test"):
            b = torch.arange(len(y))
            donor = b ^ 1
            keep = {}
            allz = []
            modes = [
                ("baseline", chosen + ctrl, 0),
                ("half", chosen, 0.5),
                ("swap", chosen, 1),
                ("control", ctrl, 1),
            ]
            if repeat:
                modes.extend(
                    [("amplify", chosen, -1.0), ("amplify_control", ctrl, -1.0)]
                )
            for kind, group, alpha in modes:
                hooks = []

                def patch(i, heads):
                    def hook(module, args):
                        v = args[0]
                        a = v[b, last].reshape(len(y), H, A)
                        if not alpha:
                            keep[i] = a.clone()
                            return
                        edited = v.clone()
                        a[:, heads] = (
                            (1 - alpha) * a[:, heads].float()
                            + alpha * keep[i][donor][:, heads].float()
                        ).to(a.dtype)
                        edited[b, last] = a.flatten(1)
                        return (edited,)

                    return hook

                for i in sorted(set(h[0] for h in group)):
                    heads = [u for l, u in group if l == i]
                    hooks.append(
                        layers[i].self_attn.o_proj.register_forward_pre_hook(
                            patch(i, heads)
                        )
                    )
                state = net.model(x, use_cache=False).last_hidden_state[b, last]
                z = net.lm_head(state).float()[:, digits]
                allz.append(z.numpy().reshape(-1, 2, 4))
                for h in hooks:
                    h.remove()
            for i, j in enumerate(ids):
                out[j] = np.stack(allz)[:, i]
    arr = np.stack([out[j] for j in sorted(out)])
    assert np.isfinite(arr).all() and len(arr) == (156 if repeat else 144)
    np.savez_compressed(
        R / ("patch_repeat.npz" if repeat else "patch.npz"), ids=sorted(out), z=arr
    )
    print("patched", arr.shape, "seconds", time.monotonic() - start, flush=True)


if __name__ == "__main__":
    import sys

    run("--repeat" in sys.argv)
