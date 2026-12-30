import json
import random
import tempfile
import unittest
from pathlib import Path

import torch

from scripts.build_joint import expand
from scripts.joint_head import MappedEmbedding, JointHead, encode, features, schemas


class Tokens:
    def encode(self, text, add_special_tokens):
        return list(text.encode())


class JointTests(unittest.TestCase):
    def test_followups_do_not_reveal_answer(self):
        def make(target):
            question = "Question: Pick one.\nOptions:\nA) Test\nB) Example\n?) Unknown"
            return expand(("en", "Context: test", [(question, ([4, 5, 3], target))]), random.Random(42))
        groups = [make(i) for i in range(3)]
        self.assertEqual(len({tuple(q for q, _ in g[2]) for g in groups}), 1)
        for key, group in zip("AB?", groups):
            for q, (labels, y) in group[2][1:]:
                self.assertEqual(labels, [0, 1])
                self.assertEqual(y == 0, key in q.split("(")[1].split(")")[0])

    def test_sparse_ngram_matches_eager_quantization(self):
        weights = torch.randn(19, 16, dtype=torch.bfloat16)
        weights[3].zero_()
        table = MappedEmbedding(19, 16, "cpu")
        table.load_shard(7, weights[7:])
        table.load_shard(0, weights[:7])
        scale = weights.float().abs().amax(-1, keepdim=True).clamp(min=1e-6) / 127
        quant = (weights.float()/scale).round().clamp(-127,127).to(torch.int8)
        eager = quant.bfloat16() * scale.bfloat16()
        ids = torch.tensor([[[7, 3, 5], [18, 7, 0]]])
        torch.testing.assert_close(table(ids), eager[ids], rtol=0, atol=0)

    def test_only_shared_state_is_packed(self):
        with tempfile.TemporaryDirectory() as d:
            data = Path(d) / "train.jsonl"
            def line(state, question, target):
                text = f"{state}Question: {question}\nOptions: YES, NO"
                return json.dumps({"messages": [{"content": text}, {"content": target}]})
            data.write_text("\n".join(line(state, q, y) for state in ("Context: Madrid\n\n", "")
                                      for q, y in (("Spain?", "YES"), ("France?", "NO"))))
            groups = list(schemas(data))
        self.assertEqual([len(g[2]) for g in groups], [2, 1, 1])
        ids, positions = encode(Tokens(), groups[0], {"en": "sys"})
        self.assertEqual(bytes(ids).count(b"Madrid"), 1)
        self.assertEqual(len(positions), 2)
        for pos in positions:
            self.assertTrue(bytes(ids[:pos+1]).endswith(b"<think></think>"))
        lang, ctx, pairs = groups[0]
        flipped = [(q, (keys, 1-y)) for q, (keys, y) in pairs]
        self.assertEqual(encode(Tokens(), (lang, ctx, flipped), {"en": "sys"}), (ids, positions))

    def test_initial_logits_masks_joint_gradient_and_option_order(self):
        torch.manual_seed(4)
        head = JointHead(8, 16)
        hidden = torch.randn(2, 8, requires_grad=True)
        weights = torch.randn(14, 8)
        x, prior, labels, owner, gold = features(hidden, weights,
            [("q1", ([0, 1], 0)), ("q2", ([4, 5, 3], 2))])
        logits = head(x, prior, labels, owner)
        torch.testing.assert_close(logits, prior)
        self.assertEqual(logits.softmax(-1)[0, 3].item(), 0.)
        loss = torch.nn.functional.cross_entropy(logits, gold)
        opt = torch.optim.AdamW(head.parameters(), lr=.01)
        loss.backward()
        self.assertIsNone(hidden.grad)
        opt.step()
        x.requires_grad_()
        logits = head(x, prior, labels, owner)
        self.assertLess(torch.nn.functional.cross_entropy(logits, gold).item(), loss.item())
        torch.testing.assert_close(logits, head(x, prior, labels.flip(0), owner.flip(0)))
        logits[0, 0].backward()
        self.assertGreater(x.grad[1].abs().sum().item(), 0.)
