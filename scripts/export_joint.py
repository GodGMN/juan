"""Export a Juan v5 joint checkpoint for the CPU head in qwen4/joint.hpp."""
import argparse
from pathlib import Path
import struct
import sys

import torch

if __package__:
    from .joint_head import JointHead, LABELS
else:
    from joint_head import JointHead, LABELS

# Qwen4 single-token IDs, in the same order as the training embedding table.
TOKEN_IDS = (13602, 8725, 13421, 30, *range(32, 42))


def export(checkpoint: Path, output: Path):
    data = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if data["hidden"] != 2048 or data["labels"] != LABELS or LABELS != ["YES", "NO", "SI", "?", *"ABCDEFGHIJ"]:
        raise ValueError("Expected the Juan v5 vocabulary and 2048 hidden features")
    if sys.byteorder != "little":
        raise ValueError("JUANJH01 requires a little-endian host")
    model = JointHead(2048)
    model.load_state_dict(data["state"], strict=True)
    state = model.state_dict()
    blob = bytearray(struct.pack("<8s14i", b"JUANJH01", *TOKEN_IDS))
    # Row-major [input, output] supports vectorized native multiply-adds.
    for name in ("query.0", "query.1", "label", "score", "mix.self_attn.in_proj",
                 "mix.self_attn.out_proj", "mix.linear1", "mix.linear2", "mix.norm1",
                 "mix.norm2", "delta"):
        prefix = name + ("_" if name.endswith("in_proj") else ".")
        for key in ("weight",) if name == "label" else ("weight", "bias"):
            value = state.pop(prefix + key)
            if value.ndim == 2 and name != "label":
                value = value.T
            if not torch.isfinite(value).all():
                raise ValueError(f"Nonfinite tensor {prefix}{key}")
            blob.extend(value.contiguous().numpy().tobytes())
    if state:
        raise ValueError(f"Unmapped tensors {list(state)}")
    with output.open("xb") as dst:
        dst.write(blob)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    export(args.checkpoint, args.output)
