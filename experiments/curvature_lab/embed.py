"""Generate frozen local reference vectors with no external service."""

import json
import sys
import time

import torch
from safetensors.torch import load_file, save_file
from torch.nn.functional import normalize
from transformers import AutoModel, AutoTokenizer

from artifacts import temporary_output
from corpus import SETS, W, manifest, sample


@torch.inference_mode()
def encode(name):
    q = name == "qwen"
    model = AutoModel.from_pretrained(
        W / name,
        local_files_only=True,
        use_safetensors=True,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
    ).eval()
    tok = AutoTokenizer.from_pretrained(
        W / name, local_files_only=True, padding_side="left" if q else "right"
    )
    print("loaded", name, sum(p.numel() for p in model.parameters()), flush=True)
    for ds in SETS:
        f = W / f"{ds}-{name}.safetensors"
        if f.exists():
            cached = load_file(f)["x"]
            if (
                cached.shape != (len(sample(ds)[0]), model.config.hidden_size)
                or not torch.isfinite(cached).all()
                or (cached.norm(dim=1) - 1).abs().max() > 2.0e-6
            ):
                raise ValueError(f"Bad cached teacher features: {f}")
            print("Using validated features", f.name)
            continue
        start = time.monotonic()
        texts, _, n = sample(ds)
        ids = tok(texts, truncation=True, max_length=128, padding=False)["input_ids"]
        order = sorted(range(len(ids)), key=lambda i: len(ids[i]))
        vectors = torch.empty(len(ids), model.config.hidden_size)

        def embed(batch):
            a = tok.pad(
                {"input_ids": [ids[i] for i in batch]},
                padding=True,
                return_tensors="pt",
            )
            h = model(
                **a, **({"use_cache": False} if q else {})
            ).last_hidden_state.float()
            mask = a.attention_mask.float().unsqueeze(2)
            pooled = h[:, -1] if q else (h * mask).sum(1) / mask.sum(1)
            return normalize(pooled)

        for step in range(0, len(ids), 128):
            idx = order[step : step + 128]
            vectors[idx] = embed(idx)
            if step % 4096 == 0:
                print(
                    name,
                    ds,
                    step,
                    len(ids),
                    round(time.monotonic() - start, 1),
                    flush=True,
                )
        checks = [0, n - 1, n, len(ids) - 1]
        cs = (embed(checks) * vectors[checks]).sum(1)
        assert cs.min() > 0.97 and torch.isfinite(vectors).all()
        log = dict(
            teacher=name,
            corpus=ds,
            rows=len(ids),
            width=vectors.size(1),
            tokens=sum(map(len, ids)),
            at_cap=sum(len(x) == 128 for x in ids),
            min_rebatch_cosine=cs.min().item(),
            seconds=time.monotonic() - start,
        )
        print(log, flush=True)
        (W / f"{ds}-{name}.json").write_text(json.dumps(log))
        with temporary_output(f) as temp:
            save_file({"x": vectors}, str(temp))


if __name__ == "__main__":
    torch.set_num_threads(12)
    torch.set_num_interop_threads(1)
    manifest()
    for name in sys.argv[1:] or ["mini", "qwen"]:
        encode(name)
