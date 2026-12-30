import unittest

import torch

from scripts.train_joint_lora import JointHead, LABELS, decision_loss, training_indices


class JointTrainingTests(unittest.TestCase):
    def test_updates_both_paths_without_training_output_projection(self):
        torch.manual_seed(42)
        head = JointHead(8, width=8)
        adapter = torch.nn.Linear(8, 8)
        lm = torch.nn.Linear(8, 32).requires_grad_(False)
        questions = [("one", ([0, 1, 3], 2)), ("two", ([4, 5], 0))]
        hidden = adapter(torch.randn(2, 8))
        decision_loss(head, hidden, lm, torch.arange(len(LABELS)), questions).backward()
        for p in (adapter.weight, head.delta.weight):
            self.assertTrue(torch.isfinite(p.grad).all())
            self.assertGreater(p.grad.norm().item(), 0)
        self.assertIsNone(lm.weight.grad)

    def test_excludes_head_validation_indices(self):
        report = dict(validation_indices=[2, 0], validation_states=2, training_states=2)
        self.assertEqual(training_indices(range(4), report), [1, 3])
        with self.assertRaises(ValueError):
            training_indices(range(4), dict(report, validation_indices=[2, 2]))
