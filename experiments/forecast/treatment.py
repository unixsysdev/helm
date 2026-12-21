"""Static backward slicing and order controls. Transformations require no answer."""

import ast
import sys
import time

import numpy as np

from forecast import verify
from programs import R, W, build, load, prompt


def rewrite(row, j):
    lines = row["body"].splitlines()
    used = {row["asks"][j]}
    keep = []
    drop = []
    for line in reversed(lines):
        node = ast.parse(line).body[0]
        if node.targets[0].id in used:
            keep.append(line)
            used.update(t.id for t in ast.walk(node.value) if isinstance(t, ast.Name))
        else:
            drop.append(line)
    causal = list(reversed(keep))
    # Some discarded assignments still refer to the active chain's root.
    # Preserve the dependency order of those shared ancestors.
    needed = set()
    for line in reversed(lines):
        node = ast.parse(line).body[0]
        if line in drop or node.targets[0].id in needed:
            needed.update(t.id for t in ast.walk(node.value) if isinstance(t, ast.Name))
    shared = [
        line for line in causal if ast.parse(line).body[0].targets[0].id in needed
    ]
    deferred = [line for line in causal if line not in shared]
    ordered = shared + list(reversed(drop)) + deferred
    assert sorted(ordered) == sorted(lines)
    end = "\nprint(" + row["asks"][j] + ")\n# Output: "
    return ["\n".join(causal) + end, "\n".join(ordered) + end]


def stimuli():
    # Re-generate the constrained grammar, so downloaded instructions never run.
    source, answers = build()["test"]
    assert load("test") == source
    texts = []
    for row, ys in zip(source, answers, strict=True):
        for j, y in enumerate(ys):
            a, b = rewrite(row, j)
            assert len(a) < len(b) == len(prompt(row, j))
            for s in (a, b):
                hits = []
                exec(
                    compile(s, "<generated>", "exec"),
                    {"__builtins__": dict(print=hits.append, min=min, max=max)},
                )
                assert hits == [y]
                texts.append(s)
    return texts


def gather(tag):
    a = np.fromfile(
        W / (tag + "_rewrite.bin"),
        dtype=[("id", "<i4"), ("n", "<i4"), ("z", "<f4", (5,))],
    )
    a.sort(order="id")
    assert np.array_equal(a["id"], np.arange(len(load("test")) * 4))
    return a["z"][:, :4], a["n"]


def small_run():
    from capture import small

    torch, net, tok, digits = small()
    texts = stimuli()
    tokens = [tok.encode(t, add_special_tokens=False) for t in texts]
    n = np.array(list(map(len, tokens)))
    ids = np.argsort(n, kind="stable")
    pred = np.empty((len(n), 4), dtype="float32")
    start = time.monotonic()
    with torch.inference_mode():
        for i in range(0, len(ids), 24):
            js = ids[i : i + 24]
            size = n[js].max()
            x = torch.tensor([tokens[j] + [0] * (size - n[j]) for j in js])
            state = net.model(x, use_cache=False).last_hidden_state[
                torch.arange(len(js)), torch.tensor(n[js] - 1)
            ]
            pred[js] = net.lm_head(state).float()[:, digits].numpy()
            if i % 480 == 0:
                print(i, len(ids), time.monotonic() - start, flush=True)
    return pred, n


def write():
    texts = stimuli()
    with (W / "rewrite.txt").open("w") as f:
        for i, s in enumerate(texts):
            print(i, len(s), file=f)
            print(s, file=f)
    print(len(texts), "checked transformed prompts")


if __name__ == "__main__":
    verify()
    tag = sys.argv[1]
    if tag == "write":
        write()
    else:
        z, n = small_run() if tag == "q3" else gather(tag)
        assert np.isfinite(z).all()
        before = np.load(R / (tag + "_test.npz"))["n"]
        assert np.array_equal(n[1::2], before)
        np.savez_compressed(
            R / (tag + "_rewrite.npz"), z=z.reshape(-1, 2, 4), n=n.reshape(-1, 2)
        )
        print(tag, n.sum(), len(z))
