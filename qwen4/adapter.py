"""Pack the Juan v5 PEFT adapter for the fused Qwen4 IQ3_XXS GGUF."""
import argparse
import json
from pathlib import Path
import struct


def projections(layer):
    if layer % 4 == 3:
        for name, target, rows in (("q", "q", 8192), ("k", "k", 512),
                                   ("v", "v", 512), ("o", "output", 2048)):
            yield "attn_" + target, 4096 if name == "o" else 2048, [(f"self_attn.{name}_proj", rows)]
    else:
        yield "attn_qkv_gate", 2048, [("linear_attn.in_proj_qkv", 8192), ("linear_attn.in_proj_z", 4096)]
        yield "ssm_beta_alpha", 2048, [("linear_attn.in_proj_b", 32), ("linear_attn.in_proj_a", 32)]
        yield "ssm_out", 4096, [("linear_attn.out_proj", 2048)]
    for name in ("gate", "up", "down"):
        yield f"ffn_{name}_shexp", 512 if name == "down" else 2048, [
            (f"mlp.shared_expert.{name}_proj", 2048 if name == "down" else 512)]


def string(text):
    data = text.encode()
    return struct.pack("<Q", len(data)) + data


def convert(folder, output):
    cfg = json.loads((folder / "adapter_config.json").read_text())
    if (cfg["r"] != 32 or cfg["lora_alpha"] != 32 or cfg["bias"] != "none"
            or any(cfg.get(k) for k in ("use_rslora", "use_dora", "rank_pattern", "alpha_pattern", "fan_in_fan_out"))):
        raise ValueError("Expected Juan v5 rank 32 with unit LoRA scale")
    with (folder / "adapter_model.safetensors").open("rb") as src:
        header = json.loads(src.read(struct.unpack("<Q", src.read(8))[0]))
        start = src.tell()
        header.pop("__metadata__", None)

        def factor(name, shape):
            info = header.pop(name)
            lo, hi = info["data_offsets"]
            if info["dtype"] != "F32" or info["shape"] != shape or lo < 0 or hi-lo != 4*shape[0]*shape[1]:
                raise ValueError(f"Unexpected tensor layout for {name}")
            src.seek(start+lo)
            data = src.read(hi-lo)
            if len(data) != hi-lo:
                raise ValueError(f"Truncated {name}")
            return data

        tensors = []
        for i in range(40):
            for target, width, parts in projections(i):
                rank = 32 * len(parts)
                rows = sum(n for _, n in parts)
                a = bytearray()
                # B is block diagonal so each projection only sees its own A.
                b = bytearray(rows*rank*4)
                row = 0
                for j, (module, n) in enumerate(parts):
                    prefix = f"base_model.model.model.layers.{i}.{module}.lora_"
                    a.extend(factor(prefix+"A.weight", [32, width]))
                    values = factor(prefix+"B.weight", [n, 32])
                    for r in range(n):
                        pos = 4*((row+r)*rank+j*32)
                        b[pos:pos+128] = values[r*128:(r+1)*128]
                    row += n
                name = f"blk.{i}.{target}.weight.lora_"
                tensors.extend([(name+"a", width, rank, a), (name+"b", rank, rows, b)])
        if header:
            raise ValueError(f"Unmapped tensor {next(iter(header))}")

    # Omit alpha. Both rank-32 and fused rank-64 projections have scale 1.
    with output.open("xb") as dst:
        dst.write(struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), 3))
        for key, value in (("general.type", "adapter"), ("general.architecture", "qwen4exp"), ("adapter.type", "lora")):
            dst.write(string(key) + struct.pack("<I", 8) + string(value))
        offset = 0
        for name, cols, rows, data in tensors:
            dst.write(string(name) + struct.pack("<IQQIQ", 2, cols, rows, 0, offset))
            offset += len(data)
        dst.write(bytes(-dst.tell() % 32))
        for _, _, _, data in tensors:
            dst.write(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    convert(args.folder, args.output)
