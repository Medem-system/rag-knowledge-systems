"""Fetch only the listed public model assets. Inference uses local paths."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile
from urllib.request import urlopen
import shutil

MODELS = {
    "encoder": (
        "sentence-transformers/all-MiniLM-L6-v2",
        "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
        ["tokenizer.json", "onnx/model.onnx"],
    ),
    "generator": (
        "mlx-community/Qwen2.5-0.5B-Instruct-4bit",
        "a5339a4131f135d0fdc6a5c8b5bbed2753bbe0f3",
        [
            "config.json",
            "model.safetensors",
            "model.safetensors.index.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "merges.txt",
            "vocab.json",
            "added_tokens.json",
        ],
    ),
}


def verified(path, expected):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() == expected


def download(root):
    checks = json.loads(Path(__file__).with_name("model-files.json").read_text())
    for group, (repo, revision, files) in MODELS.items():
        for name in files:
            dest = root / group / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            expected = checks[group + "/" + name]
            if dest.is_file() and verified(dest, expected):
                continue
            url = f"https://huggingface.co/{repo}/resolve/{revision}/{name}"
            with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as tmp:
                try:
                    with urlopen(url, timeout=150) as response:
                        shutil.copyfileobj(response, tmp)
                except BaseException:
                    Path(tmp.name).unlink(missing_ok=True)
                    raise
            if not verified(Path(tmp.name), expected):
                Path(tmp.name).unlink()
                raise ValueError(f"Model file checksum mismatch: {name}")
            os.replace(tmp.name, dest)
            print(group, name, dest.stat().st_size, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dest", type=Path, default=Path(".models"))
    download(parser.parse_args().dest)
