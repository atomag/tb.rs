"""Regression tests for the method-layout performance comparison."""
import importlib.util
from pathlib import Path
import unittest

SPEC = importlib.util.spec_from_file_location(
    "method_layout_compare", Path(__file__).with_name("method-layout-compare.py")
)
PROBE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PROBE)


def observation(seconds):
    return {"steady_s": seconds, "first_s": seconds * 2, "peak_rss_bytes": 1024}


class MethodLayoutCompareTests(unittest.TestCase):
    def test_unchanged_runtime_passes(self):
        pairs = [(observation(1), observation(1)) for _ in range(12)]
        result = PROBE.compare_pairs(pairs, 3)
        self.assertTrue(result["noninferiority_pass"])
        self.assertEqual(result["paired_ratio_ci95"], [1, 1])

    def test_slowdown_fails(self):
        pairs = [(observation(1), observation(1.1)) for _ in range(12)]
        result = PROBE.compare_pairs(pairs, 3)
        self.assertFalse(result["noninferiority_pass"])
        self.assertAlmostEqual(result["paired_change_pct"], 10)

    def test_speedup_passes(self):
        pairs = [(observation(1), observation(0.95)) for _ in range(12)]
        self.assertTrue(PROBE.compare_pairs(pairs, 3)["noninferiority_pass"])

    def test_numerical_comparison_excludes_only_timing_and_repetition(self):
        row = {"energy": -1.0, "iterations": 7, "converged": True,
               "gradient": [0.1, 0.0, -0.1], "wall_s": 2.0, "repetition": 0}
        original = PROBE.numerical_payload(row)
        self.assertEqual(original, PROBE.numerical_payload({**row, "wall_s": 3, "repetition": 1}))
        self.assertNotEqual(original, PROBE.numerical_payload({**row, "iterations": 8}))
        self.assertNotEqual(original, PROBE.numerical_payload({**row, "energy": -1.01}))
        self.assertNotEqual(original, PROBE.numerical_payload({**row, "gradient": [0, 0, 0]}))


if __name__ == "__main__":
    unittest.main()
