#!/usr/bin/env python3

from __future__ import annotations

import importlib.util
import math
import sys
import unittest
from pathlib import Path


SCRIPT = Path(__file__).with_name("run_stda_gxtb_color_validation.py")
SPEC = importlib.util.spec_from_file_location("stda_gxtb_color_validation", SCRIPT)
validation = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
sys.modules[SPEC.name] = validation
SPEC.loader.exec_module(validation)


class ProtocolTests(unittest.TestCase):
    def test_protocol_is_frozen_before_results(self) -> None:
        self.assertEqual(validation.REQUESTED_STATES, 40)
        self.assertEqual(validation.MATCH_WINDOW_NM, (190.0, 780.0))
        self.assertEqual(validation.BRIGHT_THRESHOLD, 1.0e-3)
        self.assertEqual(validation.GAUSSIAN_WIDTH_EV, 0.20)
        self.assertEqual(validation.WIDTH_SENSITIVITY_EV, (0.10, 0.20, 0.30))
        self.assertEqual(validation.COLOR_WINDOW_NM, (380, 780))
        self.assertEqual(validation.CHROMATIC_DIAGNOSTIC_THRESHOLD_DE00, 2.0)

    def test_nm_ev_conversion_is_reciprocal(self) -> None:
        self.assertAlmostEqual(validation.nm_to_ev(500.0), 2.479683968664005, places=12)
        self.assertAlmostEqual(validation.ev_to_nm(validation.nm_to_ev(612.3)), 612.3, places=12)
        with self.assertRaises(ValueError):
            validation.nm_to_ev(0.0)

    def test_cli_command_is_exact_and_has_no_fallback(self) -> None:
        command = validation.tb_command(Path("/tmp/tb"), Path("molecule.xyz"), 0, 0)
        self.assertEqual(
            command,
            [
                "/tmp/tb", "property", "molecule.xyz", "--method", "gxtb",
                "--kind", "excitations", "--states", "40", "--charge", "0",
                "--unpaired", "0",
            ],
        )

    def test_checked_in_manifest_is_complete_and_hash_pinned(self) -> None:
        manifest = validation.load_manifest(
            SCRIPT.parents[1] / "validation/stda_gxtb_color/manifest.json"
        )
        self.assertEqual(len(manifest["cases"]), 20)
        self.assertEqual(sum("spectrum" in case for case in manifest["cases"]), 8)
        self.assertTrue(all(case["charge"] == 0 for case in manifest["cases"]))


class ParserTests(unittest.TestCase):
    def test_parse_tb_excitations(self) -> None:
        stdout = """# property: excitations
# method: StdaGxtb
# columns: state energy_ev oscillator_strength transition_dipole_au
    1       2.0000000000       0.0010000000       0.1 0.0 0.0
    2       3.0000000000       0.2000000000       0.0 0.2 0.0
"""
        roots = validation.parse_tb_excitations(stdout)
        self.assertEqual(len(roots), 2)
        self.assertEqual(roots[1]["state"], 2)
        self.assertAlmostEqual(roots[1]["energy_ev"], 3.0)
        self.assertAlmostEqual(roots[1]["oscillator_strength"], 0.2)

    def test_parse_tb_excitations_rejects_wrong_method_and_nonfinite(self) -> None:
        with self.assertRaises(ValueError):
            validation.parse_tb_excitations("# method: Stda\n1 2.0 0.1 0 0 0\n")
        with self.assertRaises(ValueError):
            validation.parse_tb_excitations("# method: StdaGxtb\n1 nan 0.1 0 0 0\n")

    def test_parse_photochemcad_absorption(self) -> None:
        values = validation.parse_photochemcad_absorption(
            "Wavelength (nm)\tC02 abs e\n380.00\t-0.5\n380.25\t20.0\n"
        )
        self.assertEqual(values, [(380.0, -0.5), (380.25, 20.0)])
        self.assertEqual(validation.peak_normalize([value for _, value in values]), [0.0, 1.0])


class SpectrumTests(unittest.TestCase):
    def test_dominant_and_lowest_bright_rules_are_distinct(self) -> None:
        roots = [
            {"state": 1, "energy_ev": 2.0, "oscillator_strength": 0.002},
            {"state": 2, "energy_ev": 3.0, "oscillator_strength": 0.2},
            {"state": 3, "energy_ev": 8.0, "oscillator_strength": 1.0},
        ]
        dominant = validation.dominant_root(roots)
        lowest = validation.lowest_bright_root(roots)
        self.assertEqual(dominant["state"], 2)
        self.assertEqual(lowest["state"], 1)

    def test_nearest_bright_assigns_the_reported_experimental_band(self) -> None:
        roots = [
            {"state": 1, "energy_ev": validation.nm_to_ev(500.0), "oscillator_strength": 0.01},
            {"state": 2, "energy_ev": validation.nm_to_ev(300.0), "oscillator_strength": 1.0},
            {"state": 3, "energy_ev": validation.nm_to_ev(510.0), "oscillator_strength": 0.0009},
        ]
        self.assertEqual(validation.nearest_bright_root(roots, 520.0)["state"], 1)

    def test_gaussian_width_is_half_width_at_one_over_e(self) -> None:
        roots = [{"state": 1, "energy_ev": 2.0, "oscillator_strength": 1.0}]
        wavelengths = [validation.ev_to_nm(2.0), validation.ev_to_nm(2.2)]
        spectrum = validation.broaden_sticks(roots, wavelengths, 0.2)
        self.assertAlmostEqual(spectrum[0], 1.0, places=12)
        self.assertAlmostEqual(spectrum[1], math.exp(-1.0), places=12)

    def test_peak_normalization_and_cosine(self) -> None:
        self.assertEqual(validation.peak_normalize([0.0, 2.0, 1.0]), [0.0, 1.0, 0.5])
        self.assertAlmostEqual(validation.cosine_similarity([1.0, 2.0], [2.0, 4.0]), 1.0)
        with self.assertRaises(ValueError):
            validation.peak_normalize([0.0, 0.0])

    def test_linear_interpolation_has_no_extrapolation(self) -> None:
        source = [(400.0, 0.0), (500.0, 2.0), (600.0, 0.0)]
        self.assertEqual(validation.interpolate_spectrum(source, [400.0, 450.0, 600.0]), [0.0, 1.0, 0.0])
        with self.assertRaises(ValueError):
            validation.interpolate_spectrum(source, [399.0])


class ColorTests(unittest.TestCase):
    def test_absorbance_to_transmittance(self) -> None:
        self.assertAlmostEqual(validation.absorbance_to_transmittance(0.0), 1.0)
        self.assertAlmostEqual(validation.absorbance_to_transmittance(1.0), 0.1)

    def test_xyz_to_srgb_reference_points(self) -> None:
        self.assertEqual(validation.xyz_to_srgb((0.0, 0.0, 0.0)), (0, 0, 0))
        white = validation.xyz_to_srgb((0.95047, 1.0, 1.08883))
        self.assertTrue(all(abs(channel - 255) <= 1 for channel in white))

    def test_ciede2000_matches_sharma_reference_pair(self) -> None:
        left = (50.0000, 2.6772, -79.7751)
        right = (50.0000, 0.0000, -82.7485)
        self.assertAlmostEqual(validation.ciede2000(left, right), 2.0425, places=4)

    def test_color_integral_returns_white_for_unit_transmittance(self) -> None:
        wavelengths = list(range(380, 781))
        observer = [(float(w), 1.0, 1.0, 1.0) for w in wavelengths]
        illuminant = [(float(w), 1.0) for w in wavelengths]
        xyz = validation.transmittance_to_xyz(
            [1.0 for _ in wavelengths], wavelengths, observer, illuminant
        )
        self.assertEqual(xyz, (1.0, 1.0, 1.0))


if __name__ == "__main__":
    unittest.main()
