"""Public inputs pinned by revision. No Hugging Face login or remote Python code."""

import hashlib
import json
import os
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
W = Path(os.environ.get("CURVATURE_CACHE", HERE.parents[1] / "work/study3")).resolve()
MODELS = {
    "qwen": ("Qwen/Qwen3-Embedding-0.6B", "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"),
    "mini": (
        "sentence-transformers/all-MiniLM-L6-v2",
        "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
    ),
}
BANK = "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/57ec275d8078af65b7731c2a98be812d844a6d6b/banking_data/"
MASS = "https://huggingface.co/datasets/mteb/amazon_massive_intent/resolve/940fd47a81eaa7f2cc7b129674d945d618ac38c2/"
FILES = {
    "clinc.json": "https://raw.githubusercontent.com/clinc/oos-eval/828f8093932c8fe6ca7936c3d2e52903b1c523de/data/data_full.json",
    **{f"bank-{s}.csv": BANK + s + ".csv" for s in ("train", "test")},
    **{f"mass-{s}.json.gz": MASS + s + "/en.json.gz" for s in ("train", "test")},
}
for name in ("label", "title"):
    FILES[f"stack-{name}.txt"] = (
        f"https://raw.githubusercontent.com/jacoxu/StackOverflow/7c207f51e649fff9e4736610b9d44431bb7ccf00/rawText/{name}_StackOverflow.txt"
    )
for model, (repo, ref) in MODELS.items():
    for f in (
        "config.json",
        "tokenizer_config.json",
        "tokenizer.json",
        "model.safetensors",
    ):
        FILES[f"{model}/{f}"] = f"https://huggingface.co/{repo}/resolve/{ref}/{f}"


def get(name):
    dest = W / name
    dest.parent.mkdir(exist_ok=True, parents=True)
    if not dest.exists():
        temp = dest.with_suffix(dest.suffix + ".part")
        subprocess.run(
            [
                "curl",
                "-sSfL",
                "--retry",
                "3",
                "--max-time",
                "1800",
                "-o",
                str(temp),
                FILES[name],
            ],
            check=True,
        )
        temp.replace(dest)
    with dest.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    print(name, dest.stat().st_size, digest, flush=True)
    return digest


if __name__ == "__main__":
    path = HERE / "sources.json"
    expected = json.loads(path.read_text())
    if set(expected) != set(FILES):
        raise ValueError("Source manifest and URL list disagree")
    for name, url in FILES.items():
        if expected[name]["url"] != url:
            raise ValueError(f"Unexpected URL for {name}")
        if get(name) != expected[name]["sha256"]:
            raise ValueError(
                f"Input checksum mismatch for {name}. Remove the mismatching cached input and retry."
            )
