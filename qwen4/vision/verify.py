"""Check PNG/JPEG decoding and native features against the Qwen4 encoder."""

import base64
import ctypes as C
import io
import os
import sys
from pathlib import Path

import torch
from export import Visual
from PIL import Image

root = Path(sys.argv[1])
os.environ["JUAN_VISION"] = str(root / "vision.pt")
lib = C.CDLL(sys.argv[2])
rgb = torch.empty((448, 448, 3), dtype=torch.uint8)
output = torch.empty((196, 2048))


def prepare(fmt, color):
    buf = io.BytesIO()
    Image.new("RGB", (448, 448), color).save(buf, fmt)
    return base64.b64encode(buf.getvalue())


with torch.inference_mode():
    reference = Visual(root).eval()
    prev = None
    for fmt, color in [("PNG", "red"), ("JPEG", "blue")]:
        b = prepare(fmt, color)
        assert lib.juan_rgb(b, len(b), C.c_void_p(rgb.data_ptr())) == 0
        assert rgb[0, 0].argmax().item() == (0 if color == "red" else 2)
        assert lib.juan_image(b, len(b), C.c_void_p(output.data_ptr())) == 0
        expected = reference(rgb)
        torch.testing.assert_close(output, expected, rtol=1e-4, atol=2e-5)
        if prev is not None:
            assert not torch.equal(prev, output)
        prev = output.clone()
        print(fmt, output.shape, (expected - output).abs().max().item(), flush=True)
    for b in [b"bad", b"https://example.org/image", base64.b64encode(b"invalid")]:
        assert lib.juan_image(b, len(b), C.c_void_p(output.data_ptr())) == 1
