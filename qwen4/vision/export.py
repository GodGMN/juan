"""Export the fixed 448px, single-frame Qwen4 encoder for native LibTorch."""

import json
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file
from transformers.models.qwen4_moe.modeling_qwen4_moe import (
    Qwen4MoeVisionConfig,
    Qwen4MoeVisionModel,
)


class Visual(torch.nn.Module):
    def __init__(self, root):
        super().__init__()
        cfg = Qwen4MoeVisionConfig(
            **json.loads((root / "config.json").read_text())["vision_config"]
        )
        cfg._attn_implementation = "sdpa"
        self.model = Qwen4MoeVisionModel(cfg)
        self.model.load_state_dict(load_file(root / "visual.safetensors"), strict=True)
        self.register_buffer("grid", torch.tensor([[1, 28, 28]]))

    def forward(self, rgb):
        x = rgb.float() / 127.5 - 1
        x = x.view(14, 2, 16, 14, 2, 16, 3).permute(0, 3, 1, 4, 6, 2, 5)
        patches = (
            x.reshape(784, 3, 1, 16, 16).expand(-1, -1, 2, -1, -1).reshape(784, -1)
        )
        return self.model(patches, grid_thw=self.grid).pooler_output


@torch.no_grad()
def export(root):
    model = Visual(root).eval()
    x = torch.zeros(448, 448, 3, dtype=torch.uint8)
    compiled = torch.jit.trace(model, x, check_trace=False)
    y = torch.randint(256, x.shape, dtype=torch.uint8)
    expected = model(y)
    assert expected.shape == (196, 2048)
    torch.testing.assert_close(compiled(y), expected)
    assert not torch.equal(compiled(x), expected)
    compiled.save(str(root / "vision.pt"))
    print("verified", root, expected.shape)


if __name__ == "__main__":
    export(Path(sys.argv[1]))
