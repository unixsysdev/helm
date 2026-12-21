"""One more fixed arm, scored separately from the original grid."""

import numpy as np
from safetensors.torch import save_file

from artifacts import atomic, temporary_output
from grid import mp, train
from train import RUN, W, encode, features, fit, load_file, packed, sp, torch_top10


def run(item):
    ds, m, seed = item
    path = RUN / f"{ds}-{m}-{seed}-pair.npz"
    if path.exists():
        return
    train.torch.set_num_threads(1)
    features.top10 = torch_top10
    x = sp.load_npz(W / f"{ds}-x.npz")
    nearest = np.load(W / f"{ds}-{m}-near.npz")["train"]
    n = len(nearest)
    teacher = load_file(W / f"{ds}-{m}.safetensors")["x"][:n].contiguous()
    w, loss = fit(x, packed(x[:n]), teacher, nearest, seed, "pair")
    v = encode(x, w, "pair")
    if seed == 11:
        with temporary_output(RUN / f"{ds}-{m}-pair.safetensors") as temp:
            save_file({"weight": w}, str(temp))
    atomic(
        np.savez,
        path,
        pair=features.near(v, n),
        pair_loss=loss,
        pair_r=np.linalg.norm(v, axis=1),
    )
    print(*item, flush=True)


if __name__ == "__main__":
    jobs = [
        (ds, m, s) for m in ["mini", "qwen"] for ds in train.SETS for s in train.SEEDS
    ]
    with mp.get_context("spawn").Pool(4) as cpu:
        cpu.map(run, jobs, chunksize=1)
