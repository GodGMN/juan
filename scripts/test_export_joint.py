"""Parity of the production C++ head with the PyTorch training implementation."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

import torch

from scripts.export_joint import TOKEN_IDS, export
from scripts.joint_head import JointHead, LABELS

ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT / "target/joint/pilot.pt"

# A tiny executable keeps this test independent of the GPU build and of a Python C ABI.
DRIVER = r"""
#include "qwen4/joint.hpp"
#include <iostream>

int main(int argc, char** argv) {
    try {
        juan_joint::Head head(argv[1]);
        if (argc == 2) return 0;
        int n, width;
        std::cin >> n >> width;
        std::vector<std::vector<int>> choices(n);
        std::vector<double> scores;
        for (auto& row : choices) {
            int m;
            std::cin >> m;
            for (int j = 0; j < m; ++j) {
                int token;
                double score;
                std::cin >> token >> score;
                row.push_back(token);
                scores.push_back(score);
            }
        }
        std::vector<float> hidden(n*width);
        for (float& x : hidden) std::cin >> x;
        if (!std::cin) return 2;
        head.apply(hidden.data(), width, choices, scores);
        std::cout.precision(17);
        for (double score : scores) std::cout << score << ' ';
    } catch (const std::exception& e) {
        std::cerr << e.what();
        return 1;
    }
}
"""


class ExportTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.folder = Path(tmp.name)
        cls.exe = cls.folder / "native"
        subprocess.run([os.environ.get("CXX", "c++"), "-std=c++20", "-O3", "-I", ROOT,
                        "-x", "c++", "-", "-o", cls.exe], input=DRIVER, text=True, check=True)

    def setUp(self):
        torch.manual_seed(38)
        self.model = JointHead(2048).eval()
        with torch.no_grad():
            self.model.delta.weight.normal_(std=.03)
        self.src = self.folder / (self._testMethodName + ".pt")
        self.bin = self.src.with_suffix(".bin")

    def save(self):
        torch.save(dict(state=self.model.state_dict(), labels=LABELS, hidden=2048), self.src)
        export(self.src, self.bin)

    def compare(self, h, prior, labels, owner):
        with torch.no_grad():
            adjusted = self.model(h, prior, labels, owner)
        scores = prior.double().log_softmax(-1)
        # Include low valid mass and very small scores.
        mass = -torch.linspace(.01, 70., len(h), dtype=torch.double)
        scores += mass[:, None]
        expected = adjusted.double().log_softmax(-1) + mass[:, None]
        vals = [len(h), h.size(1)]
        for i in range(len(h)):
            indices = labels[owner == i].tolist()
            vals.append(len(indices))
            for k in indices:
                vals.extend([TOKEN_IDS[k], scores[i, k].item()])
        vals.extend(h.flatten().tolist())
        result = subprocess.run([self.exe, self.bin, "apply"], input=" ".join(map(str, vals)),
                                capture_output=True, text=True, check=True)
        actual = torch.tensor(list(map(float, result.stdout.split())), dtype=torch.double)
        torch.testing.assert_close(actual, expected[owner, labels], atol=2e-5, rtol=0.)
        for i in range(len(h)):
            torch.testing.assert_close(actual[owner == i].logsumexp(0), mass[i], atol=1e-12, rtol=0.)

    def test_ragged_options(self):
        self.save()
        for n in (1, 3, 8):
            keys = [torch.randperm(len(LABELS))[:2+i] for i in range(n)]
            labels = torch.cat(keys)
            owner = torch.cat([torch.full_like(k, i) for i, k in enumerate(keys)])
            prior = torch.full((n, len(LABELS)), -torch.inf)
            prior[owner, labels] = torch.randn(len(labels)) * 4
            self.compare(torch.randn(n, 2048), prior, labels, owner)

    @unittest.skipUnless(PILOT.exists(), "Local training pilot checkpoint unavailable")
    def test_trained_pilot(self):
        data = torch.load(PILOT, map_location="cpu", weights_only=True)
        self.model.load_state_dict(data["state"])
        export(PILOT, self.bin)
        sample = PILOT.parent / "cached/000000.pt"
        if sample.exists():
            self.compare(*torch.load(sample, weights_only=True)[:-1])
        else:
            self.compare(torch.randn(1, 2048), torch.randn(1, len(LABELS)),
                         torch.arange(len(LABELS)), torch.zeros(len(LABELS), dtype=torch.long))

    def test_bad_checkpoint_and_tokens(self):
        self.save()
        for text in ("1 1 1 32 -1 0", "1 2048 1 999 -1 " + "0 " * 2048,
                     "1 2048 2 32 -2 32 -3 " + "0 " * 2048):
            result = subprocess.run([self.exe, self.bin, "apply"], input=text, capture_output=True, text=True)
            self.assertEqual(result.returncode, 1)
        good = self.bin.read_bytes()
        for broken in (good[:500], good+b"x", good[:8]+bytes(4)+good[12:],
                       good[:-4]+b"\x00\x00\xc0\x7f"):
            self.bin.write_bytes(broken)
            self.assertEqual(subprocess.run([self.exe, self.bin], capture_output=True).returncode, 1)
