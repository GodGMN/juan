"""Prepare the pinned Juan checkpoints once, before the Blood process starts."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import time

import numpy as np
from ml_dtypes import bfloat16
import requests
from safetensors.numpy import load_file

HERE = Path(__file__).parent
HEADER = 256 * 1024


def fetch(spec, dst):
    path, size, digest = spec["path"], spec["size"], spec["digest"]
    headers = {"Accept-Encoding": "identity"}
    if path.startswith("sergiogmn/") and os.getenv("HF_TOKEN"):
        headers["Authorization"] = "Bearer " + os.environ["HF_TOKEN"]
    start = dst.tell()
    for attempt in range(4):
        dst.seek(start)
        dst.truncate()
        checksum = (hashlib.sha256() if len(digest) == 64 else
                    hashlib.sha1(f"blob {size}\0".encode()))
        print("Downloading", path)
        try:
            with requests.get("https://huggingface.co/" + path, headers=headers,
                              stream=True, timeout=(15, 120)) as response:
                if response.status_code in (401, 403, 404):
                    raise RuntimeError(f"Check access to {path} and HF_TOKEN")
                response.raise_for_status()
                for block in response.iter_content(2**20):
                    dst.write(block)
                    checksum.update(block)
            if dst.tell() == start + size and checksum.hexdigest() == digest:
                return
        except requests.RequestException:
            pass
        time.sleep(2**attempt)
    raise RuntimeError(f"Could not download and verify {path}")


def merge(folder, shards):
    # Stream each verified shard into its final position. Only q/v matrices
    # need to enter RAM. Both pinned adapters have alpha == rank == 32.
    factors = load_file(folder / "adapter_model.safetensors")
    tensors = {}
    with (folder / "model.safetensors").open("w+b") as dst:
        dst.seek(HEADER)
        for spec in shards:
            start = dst.tell()
            fetch(spec, dst)
            end = dst.tell()
            dst.seek(start)
            length, = struct.unpack("<Q", dst.read(8))
            meta = json.loads(dst.read(length))
            meta.pop("__metadata__", None)
            # Close the gap left by the source header, in bounded chunks.
            src, pos = dst.tell(), start
            while src < end:
                dst.seek(src)
                chunk = dst.read(min(end-src, 8 << 20))
                dst.seek(pos)
                dst.write(chunk)
                src += len(chunk)
                pos += len(chunk)
            dst.truncate(pos)
            for name, info in meta.items():
                if name in tensors or info["dtype"] != "BF16":
                    raise ValueError(name)
                a, b = info["data_offsets"]
                info["data_offsets"] = [start-HEADER+a, start-HEADER+b]
                tensors[name] = info
                if name.endswith((".q_proj.weight", ".v_proj.weight")):
                    key = "base_model.model." + name.removesuffix("weight")
                    left = factors.pop(key + "lora_B.weight")
                    right = factors.pop(key + "lora_A.weight")
                    dst.seek(start+a)
                    base = np.frombuffer(dst.read(b-a), dtype=bfloat16).reshape(info["shape"])
                    delta = left @ right
                    dst.seek(start+a)
                    dst.write((base.astype(np.float32) + delta).astype(bfloat16).tobytes())
            dst.seek(pos)
        if factors:
            raise ValueError("Unmatched LoRA tensors")
        tensors["__metadata__"] = {"format": "pt"}
        header = json.dumps(tensors, separators=(",", ":")).encode()
        if len(header) > HEADER-8:
            raise ValueError("Oversized tensor index")
        dst.seek(0)
        dst.write(struct.pack("<Q", HEADER-8) + header.ljust(HEADER-8))


def install(horse, root):
    files = json.loads((HERE / "models.json").read_text())[horse]
    version = hashlib.sha256(b"merge-v2:" + json.dumps(files).encode()).hexdigest()[:16]
    folder = root / (horse + "-" + version)
    folder.mkdir(exist_ok=True)
    ready = folder / "ready.json"
    if ready.exists():
        for name, size in json.loads(ready.read_text()).items():
            if (folder / name).stat().st_size != size:
                raise RuntimeError(f"Damaged cache at {folder}")
        print("Using cached", folder)
    else:
        shards = []
        for name, spec in files.items():
            if name.startswith("model-"):
                shards.append(spec)
                continue
            with (folder / name).open("wb") as dst:
                fetch(spec, dst)
        if horse == "mega":
            first = next(folder.glob("*00001-of-00002.gguf"))
            (folder / "Qwen4-35B-A3B-ngram-Q8_0.gguf").replace(
                folder / first.name.replace("00001-of", "00002-of"))
            with (folder / "tokenizer.json").open("wb") as out:
                subprocess.run([sys.executable, HERE / "tokenizer.py", first], stdout=out, check=True)
        elif shards:
            merge(folder, shards)
        tmp = folder / "ready.tmp"
        sizes = {p.name: p.stat().st_size for p in folder.iterdir() if p != tmp}
        tmp.write_text(json.dumps(sizes))
        tmp.replace(ready)
    link = root / (horse + ".tmp")
    link.unlink(missing_ok=True)
    link.symlink_to(folder.name)
    link.replace(root / horse)


if __name__ == "__main__":
    root = Path("/models")
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        install(os.environ["JUAN_HORSE"], root)
