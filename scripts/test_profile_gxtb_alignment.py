from __future__ import annotations

import copy
import tempfile
import unittest
from pathlib import Path

from scripts.profile_gxtb_alignment import (
    classify_runtime_comparison,
    median_mad,
    parse_released_result,
    parse_rust_result,
    validate_provenance,
)


class GxtbAlignmentProfileTests(unittest.TestCase):
    def valid_provenance(self) -> dict[str, object]:
        return {
            "architecture": "x86_64",
            "cpu_identity": "GenuineIntel test CPU",
            "threads": 1,
            "base_image": "ubuntu@sha256:" + "a" * 64,
            "builder_image_id": "sha256:" + "b" * 64,
            "rustc": (
                "rustc 1.98.0-nightly (f20a92ec0 2026-06-07)\n"
                "commit-hash: f20a92ec01483dc5c58e90e246f266bdad822d86"
            ),
            "cargo": "cargo 1.98.0-nightly (0b1123a48 2026-06-01)",
            "rust_toolchain": "nightly-2026-06-08",
            "cargo_lock_sha256": "c" * 64,
            "rust_binary_sha256": "d" * 64,
            "released_binary_sha256": "1b4e30b68ed4e88b4075f60d97f4756ee440fe92d3294cc20826d53f8121cd26",
            "rust_elf_machine": "Advanced Micro Devices X86-64",
            "released_elf_machine": "Advanced Micro Devices X86-64",
        }

    def test_provenance_requires_pinned_native_x86_build(self) -> None:
        validate_provenance(self.valid_provenance())
        for key, value in [
            ("architecture", "aarch64"),
            ("base_image", "ubuntu:24.04"),
            ("builder_image_id", "gxtb-alignment:latest"),
            ("rustc", ""),
            ("rustc", "rustc 1.99.0-nightly (wrong)"),
            ("cargo", ""),
            ("rust_toolchain", "nightly"),
            ("cargo_lock_sha256", ""),
            ("rust_elf_machine", "AArch64"),
            ("released_elf_machine", "AArch64"),
        ]:
            bad = copy.deepcopy(self.valid_provenance())
            bad[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_provenance(bad)

    def test_result_parsers_recover_cycles_energy_and_convergence(self) -> None:
        rust = parse_rust_result(
            "Total Energy: -76.437513057414 Ha\nConverged: true\nIterations: 9\n"
        )
        self.assertEqual(rust.cycles, 9)
        self.assertTrue(rust.converged)
        self.assertAlmostEqual(rust.energy_ha, -76.437513057414)

        released = parse_released_result(
            "  cycle        total energy    energy error   density error\n"
            "      1       -76.0  1.0E+00  0.0E+00\n"
            "      9       -76.437513057  -1.0E-09  1.0E-06\n"
            "total energy                  -7.6437513057414E+01 Eh\n"
        )
        self.assertEqual(released.cycles, 9)
        self.assertTrue(released.converged)
        self.assertAlmostEqual(released.energy_ha, -76.437513057414)

    def test_median_mad_is_deterministic(self) -> None:
        median, mad = median_mad([1.0, 1.1, 0.9, 1.0, 8.0])
        self.assertEqual(median, 1.0)
        self.assertAlmostEqual(mad, 0.1)

    def test_same_value_makes_runtime_comparison_valid_across_cycle_counts(self) -> None:
        rust = {
            "elapsed_s_median": 12.0,
            "cycles": [31],
            "energies_ha": [-2589.0],
            "all_converged": True,
        }
        released = {
            "elapsed_s_median": 10.0,
            "cycles": [37],
            "energies_ha": [-2589.0 + 4.0e-8],
            "all_converged": True,
        }
        comparison = classify_runtime_comparison(rust, released, 1.0e-6)
        self.assertTrue(comparison["total_runtime_ratio_valid"])
        self.assertFalse(comparison["cycles_match"])
        self.assertEqual(comparison["rust_cycle_delta"], -6)
        self.assertAlmostEqual(comparison["rust_over_released_time_ratio"], 1.2)


if __name__ == "__main__":
    unittest.main()
