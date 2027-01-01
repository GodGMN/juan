from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from ml_dtypes import bfloat16
from safetensors.numpy import load_file, save, save_file

import install


class SetupTests(unittest.TestCase):
    def test_merge_two_shards(self):
        shard1 = save({"model.embed_tokens.weight": np.ones((8, 2), dtype=bfloat16)})
        name = "model.layers.0.self_attn.q_proj."
        key = "base_model.model." + name
        shard2 = save({name + "weight": np.ones((2, 2), dtype=bfloat16)})
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            save_file({key + "lora_A.weight": np.array([[2, 0.00391]], dtype=np.float32),
                       key + "lora_B.weight": np.array([[1], [2]], dtype=np.float32)},
                      root / "adapter_model.safetensors")
            with patch.object(install, "fetch", lambda spec, dst: dst.write(spec)):
                install.merge(root, [shard1, shard2])
            weights = load_file(root / "model.safetensors")
            np.testing.assert_array_equal(weights[name + "weight"].astype(float), [[3, 1.0078125], [5, 1.0078125]])
            np.testing.assert_array_equal(weights["model.embed_tokens.weight"].astype(float), 1)

    def test_nano_keeps_complete_checkpoint_and_restarts_offline(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch.object(install, "fetch", lambda spec, dst: dst.write(Path(spec["path"]).name.encode())):
                install.install("nano", root)
            with patch.object(install, "fetch", side_effect=AssertionError):
                install.install("nano", root)
            for name in ("config.json", "tokenizer.json", "model.safetensors"):
                self.assertEqual((root / "nano" / name).read_bytes(), name.encode())

    def test_failure_does_not_activate_partial_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch.object(install, "fetch", side_effect=RuntimeError("interrupted")):
                with self.assertRaises(RuntimeError):
                    install.install("medio", root)
            self.assertFalse((root / "medio").is_symlink())
            self.assertFalse(list(root.glob("*/ready.json")))

    def test_mega_uses_matching_second_shard_and_restarts_offline(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch.object(install, "fetch", lambda spec, dst: dst.write(b"weight")), \
                 patch.object(install.subprocess, "run") as process:
                install.install("mega", root)
                first = next((root / "mega").glob("*00001-of*"))
                self.assertEqual(first.with_name(first.name.replace("00001-of", "00002-of")).read_bytes(), b"weight")
                process.assert_called_once()
            with patch.object(install, "fetch", side_effect=AssertionError):
                install.install("mega", root)


if __name__ == "__main__":
    unittest.main()
