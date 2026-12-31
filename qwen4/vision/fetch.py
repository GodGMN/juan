"""Read only vision tensors from immutable upstream Safetensors shards."""

import json
import struct
import subprocess
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from safetensors.torch import save_file

RELEASES = {
    "clef": "Cloudflare/clef-2/resolve/0fe0dd34811ce7402715d7f37ea48ae3147394df",
    "mega": "Qwen/Qwen4-35B-A3B/resolve/c93e56b88723044caa5fb44d752795e41f7a0cc8",
}


def fetch(model, root):
    root.mkdir(exist_ok=True, parents=True)

    def read(file, offset=0, size=None):
        opts = (
            [
                "-r",
                f"{offset}-{offset + size - 1}",
                "--max-filesize",
                str(max(size, 65536)),
            ]
            if size
            else []
        )
        data = subprocess.check_output(
            [
                "curl",
                "-fsSL",
                "--retry",
                "3",
                *opts,
                f"https://huggingface.co/{RELEASES[model]}/{file}",
            ]
        )
        if size and len(data) != size:
            raise ValueError(f"short range for {file}")
        return data

    index = json.loads(read("model.safetensors.index.json"))["weight_map"]
    files = defaultdict(list)
    for k, f in index.items():
        if k.startswith("model.visual."):
            files[f].append(k)
    if not files:
        raise ValueError("missing visual encoder")

    def extract(file):
        n = struct.unpack("<Q", read(file, 0, 8))[0]
        if n > 16777216:
            raise ValueError("unexpected header size")
        h = json.loads(read(file, 8, n))
        groups = []
        for k in sorted(files[file], key=lambda k: h[k]["data_offsets"][0]):
            a, b = h[k]["data_offsets"]
            if not groups or a != groups[-1][1]:
                groups.append([a, b, []])
            groups[-1][1] = b
            groups[-1][2].append(k)
        print(file, len(groups), sum(b - a for a, b, _ in groups), flush=True)
        weights = {}
        for start, end, keys in groups:
            data = bytearray(read(file, n + 8 + start, end - start))
            for k in keys:
                a, b = h[k]["data_offsets"]
                dtype = {
                    "BF16": torch.bfloat16,
                    "F32": torch.float32,
                    "F16": torch.float16,
                }[h[k]["dtype"]]
                weights[k.removeprefix("model.visual.")] = torch.frombuffer(
                    memoryview(data)[a - start : b - start], dtype=dtype
                ).reshape(h[k]["shape"])
        return weights

    with ThreadPoolExecutor(4) as pool:
        weights = {k: v for part in pool.map(extract, files) for k, v in part.items()}
    save_file(weights, root / "visual.safetensors")
    (root / "config.json").write_bytes(read("config.json"))


if __name__ == "__main__":
    fetch(sys.argv[1], Path(sys.argv[2]))
