"""Run with python3 -m unittest qwen4.test_adapter."""
import json
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

from qwen4 import adapter


class AdapterTest(unittest.TestCase):
    def test_fused_factors_preserve_order_and_scale(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "adapter_config.json").write_text(json.dumps(dict(r=32, lora_alpha=32, bias="none")))
            header = {}
            payload = bytearray()
            for module, factor, value in (("beta", "A", 2), ("alpha", "A", 3),
                                          ("beta", "B", 5), ("alpha", "B", 7)):
                key = f"base_model.model.model.layers.0.{module}.lora_{factor}.weight"
                shape = [32, 1] if factor == "A" else [1, 32]
                header[key] = dict(dtype="F32", shape=shape, data_offsets=[len(payload), len(payload)+128])
                payload.extend(struct.pack("<32f", *([value]*32)))
            meta = json.dumps(header).encode()
            (root / "adapter_model.safetensors").write_bytes(struct.pack("<Q", len(meta)) + meta + payload)
            output = root / "adapter.gguf"
            parts = [("ssm_beta_alpha", 1, [("beta", 1), ("alpha", 1)])]
            with patch.object(adapter, "projections", side_effect=lambda i: parts if i == 0 else []):
                adapter.convert(root, output)
            data = output.read_bytes()
            self.assertNotIn(b"adapter.lora.alpha", data)
            self.assertEqual(struct.unpack_from("<4sIQQ", data), (b"GGUF", 3, 2, 3))
            weights = list(struct.unpack("<192f", data[-768:]))
            self.assertEqual(weights, [2]*32 + [3]*32 + [5]*32 + [0]*64 + [7]*32)

    def test_recurrent_layout(self):
        pairs = list(adapter.projections(0))
        self.assertEqual(pairs[0][2], [("linear_attn.in_proj_qkv", 8192), ("linear_attn.in_proj_z", 4096)])
        self.assertEqual(pairs[1][2], [("linear_attn.in_proj_b", 32), ("linear_attn.in_proj_a", 32)])
        self.assertEqual(sum(len(parts) for i in range(40) for _, _, parts in adapter.projections(i)), 310)
