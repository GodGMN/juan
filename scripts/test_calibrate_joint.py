import unittest

from scripts.calibrate_joint import fit_family


class CalibrationTests(unittest.TestCase):
    def test_saturated_probe_fits_positive_temperature_without_bias(self):
        rows = [{"expected": "YES" if i%7 else "NO", "result": {"probs": {"YES": 1., "NO": 0.}}}
                for i in range(300)]
        t, bias, losses = fit_family(rows, 1.2, False)
        self.assertGreater(t, 1.2)
        self.assertEqual(bias, 0)
        self.assertLess(losses["temp"], losses["default"])

    def test_explicit_unknown_bias(self):
        rows = [{"expected": "?" if i%3 else "NO", "result": {"probs": {"SI": .34, "NO": .33, "?": .33}}}
                for i in range(300)]
        _, bias, losses = fit_family(rows, 1.55, True)
        self.assertGreater(bias, 0)
        self.assertLess(losses["bias"], losses["temp"])

    def test_wrong_schema_rejected(self):
        with self.assertRaises(ValueError):
            fit_family([{"result":{"probs":{"YES":.5,"NO":.5}}}], 1., True)
