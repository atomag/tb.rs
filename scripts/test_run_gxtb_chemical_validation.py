#!/usr/bin/env python3

from __future__ import annotations

import importlib.util
import math
import sys
import unittest
from pathlib import Path


SCRIPT = Path(__file__).with_name("run_gxtb_chemical_validation.py")
SPEC = importlib.util.spec_from_file_location("chemical_validation", SCRIPT)
cv = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
sys.modules[SPEC.name] = cv
SPEC.loader.exec_module(cv)


class ExperimentDefinitionTests(unittest.TestCase):
    def test_balanced_scan_grids_are_exact(self) -> None:
        self.assertEqual(
            cv.HF_DISTANCES_ANGSTROM,
            [0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00, 1.05, 1.10,
             1.15, 1.20, 1.25, 1.30, 1.50, 2.00, 2.50, 3.00],
        )
        self.assertEqual(
            cv.CO_DISTANCES_ANGSTROM,
            [0.85, 0.90, 0.95, 1.00, 1.05, 1.10, 1.15, 1.20,
             1.25, 1.30, 1.35, 1.40, 1.45, 1.60, 2.00, 2.50],
        )
        self.assertEqual(cv.UO2CL2_SCALE_FACTORS, [0.88, 0.91, 0.94, 0.97, 1.0, 1.03, 1.06, 1.09, 1.12])
        self.assertEqual(cv.FE3O4_VOLUME_RATIOS, [0.94, 0.97, 1.0, 1.03, 1.06])

    def test_reaction_stoichiometry_is_exact(self) -> None:
        self.assertEqual(cv.REACTIONS["hf_formation"], {"HF": 2, "H2": -1, "F2": -1})
        self.assertEqual(cv.REACTIONS["water_gas_shift"], {"CO2": 1, "H2": 1, "CO": -1, "H2O": -1})

    def test_diatomic_xyz_uses_requested_distance(self) -> None:
        text = cv.diatomic_xyz("H", "F", 0.917)
        self.assertIn("H 0.0000000000 0.0000000000 0.0000000000", text)
        self.assertIn("F 0.0000000000 0.0000000000 0.9170000000", text)


class ParserTests(unittest.TestCase):
    def test_parse_released_energy(self) -> None:
        text = "$energy\n 1 -76.43250214643 -76.4 -76.4\n$end\n"
        self.assertAlmostEqual(cv.parse_released_energy(text), -76.43250214643)

    def test_parse_released_engrad(self) -> None:
        text = """#
# Number of atoms
#
2
#
# The current total energy in Eh
#
-100.25
#
# The current gradient in Eh/bohr
#
0.1
0.2
0.3
-0.1
-0.2
-0.3
#
# The atomic numbers and current coordinates in Bohr
#
1 0 0 0
9 0 0 2
"""
        parsed = cv.parse_released_engrad(text, 2)
        self.assertEqual(parsed["energy"], -100.25)
        self.assertEqual(parsed["gradient"], [0.1, 0.2, 0.3, -0.1, -0.2, -0.3])

    def test_parse_released_wbo(self) -> None:
        parsed = cv.parse_released_wbo("1 2 0.884698586\n1 3 0.884698587\n", 3)
        self.assertAlmostEqual(parsed[0][1], 0.884698586)
        self.assertAlmostEqual(parsed[1][0], 0.884698586)
        self.assertEqual(parsed[2][2], 0.0)

    def test_parse_rust_probe(self) -> None:
        text = """converged=true
iterations=11
total_energy_hartree=-100.25
atomic_gradient=1.0e-2,-2.0e-2
raw_sigma=1,2,3,4,5,6,7,8,9
public_lattice_gradient=9,8,7,6,5,4,3,2,1
qat_charge=-0.4,0.4
orbital_energies=-1.0,-0.5,0.2
mayer_bond_orders=0,0.9,0.9,0
"""
        parsed = cv.parse_rust_probe(text)
        self.assertTrue(parsed["converged"])
        self.assertEqual(parsed["iterations"], 11)
        self.assertEqual(parsed["charges"], [-0.4, 0.4])
        self.assertEqual(parsed["mayer_bond_orders"], [0.0, 0.9, 0.9, 0.0])

    def test_parse_released_stdout_and_molden_orbitals(self) -> None:
        stdout = """  cycle total energy energy error density error
 1 -100.0 -1.0 0.0
 9 -100.4 -2e-10 4e-6
 total energy -1.004E+02 Eh
 normal termination of xtb
"""
        parsed = cv.parse_released_stdout(stdout)
        self.assertTrue(parsed["converged"])
        self.assertEqual(parsed["iterations"], 9)
        summary_without_banner = stdout.replace(" normal termination of xtb\n", " TOTAL ENERGY -100.4 Eh\n")
        self.assertTrue(cv.parse_released_stdout(summary_without_banner)["converged"])
        molden = """[Molden Format]
[MO]
Sym= 1a
Ene= -1.3240954
Spin= Alpha
Occup= 2.00000000
 1 0.1
Sym= 2a
Ene= 0.1855360
Spin= Alpha
Occup= 0.00000000
 1 0.2
"""
        orbitals = cv.parse_molden_orbitals(molden)
        self.assertEqual(orbitals["energies"], [-1.3240954, 0.185536])
        self.assertEqual(orbitals["occupations"], [2.0, 0.0])

    def test_parse_gradlatt_uses_derivative_rows(self) -> None:
        text = """1 0 0
0 1 0
0 0 1
0.1 0.2 0.3
0.4 0.5 0.6
0.7 0.8 0.9
"""
        self.assertEqual(cv.parse_gradlatt(text), [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])


class GeometryTests(unittest.TestCase):
    def test_scale_poscar_preserves_fractional_coordinates(self) -> None:
        source = """cell
1.0
2 0 0
0 2 0
0 0 2
Fe O
1 1
Direct
0 0 0
0.5 0.5 0.5
"""
        scaled = cv.scale_poscar_volume(source, 1.06)
        lines = scaled.splitlines()
        factor = 1.06 ** (1.0 / 3.0)
        self.assertAlmostEqual(float(lines[2].split()[0]), 2.0 * factor, places=10)
        self.assertEqual(lines[-2:], ["0 0 0", "0.5 0.5 0.5"])

    def test_scale_uo2cl2_changes_only_uo_vectors(self) -> None:
        atoms = [
            ("U", [0.0, 0.0, 0.0]),
            ("O", [0.0, 0.0, 1.8]),
            ("O", [0.0, 0.0, -1.8]),
            ("Cl", [2.4, 0.0, 0.0]),
            ("Cl", [-2.4, 0.0, 0.0]),
        ]
        scaled = cv.scale_uo_vectors(atoms, 1.1)
        self.assertAlmostEqual(scaled[1][1][2], 1.98)
        self.assertAlmostEqual(scaled[2][1][2], -1.98)
        self.assertEqual(scaled[3], atoms[3])


class CommandTests(unittest.TestCase):
    def test_backend_commands_keep_native_on_host_and_released_in_docker(self) -> None:
        native = cv.native_command(Path("/native/probe"), Path("input.xyz"), 0, 0, True)
        released = cv.released_shell_command(Path("input.xyz"), 0, 0, True)
        self.assertEqual(native[0], "/native/probe")
        self.assertNotIn("docker", native)
        self.assertIn("qemu-x86_64", released)
        self.assertIn("--gxtb", released)
        self.assertIn("--grad", released)
        self.assertIn("--molden 1000000", released)


class NumericalSummaryTests(unittest.TestCase):
    def test_parity_is_relative_or_absolute(self) -> None:
        relative = cv.parity_metrics([100.0], [100.4])
        absolute = cv.parity_metrics([0.0, 0.0], [4e-5, -4e-5])
        zero_reference = cv.parity_metrics([1e-12, -1e-12], [0.0, 0.0])
        failure = cv.parity_metrics([1.0], [1.01])
        self.assertTrue(relative["passed"])
        self.assertTrue(absolute["passed"])
        self.assertIsNone(zero_reference["relative_l2"])
        self.assertTrue(zero_reference["passed"])
        self.assertFalse(failure["passed"])

    def test_local_quadratic_finds_minimum_and_curvature(self) -> None:
        fit = cv.fit_local_quadratic([0.9, 1.0, 1.1], [0.04, 0.0, 0.04])
        self.assertAlmostEqual(fit["minimum_x"], 1.0, places=12)
        self.assertAlmostEqual(fit["curvature"], 8.0, places=10)

    def test_frequency_conversion_uses_reduced_mass(self) -> None:
        value = cv.diatomic_wavenumber_cm1(1.0, 2.0, 2.0)
        self.assertAlmostEqual(value, 2720.2286494, places=5)

    def test_reaction_delta_uses_signed_stoichiometry(self) -> None:
        energies = {"HF": -2.0, "H2": -1.0, "F2": -2.5}
        self.assertAlmostEqual(cv.reaction_delta(energies, cv.REACTIONS["hf_formation"]), -0.5)

    def test_smoothness_reports_largest_adjacent_jump(self) -> None:
        result = cv.max_adjacent_jump([[0.0, 1.0], [0.1, 0.8], [0.4, 0.7]])
        self.assertAlmostEqual(result, 0.3)

    def test_scan_summary_excludes_nonconverged_energy(self) -> None:
        points = [
            {"panel": "hf", "coordinate": 0.8, "rust": {"energy": -1.0, "converged": False}, "released": {}},
            {"panel": "hf", "coordinate": 0.9, "rust": {"energy": -2.0, "converged": True}, "released": {}},
        ]
        summary = cv.local_scan_summary(points, "hf")
        self.assertEqual(summary["backends"]["rust"]["available_points"], 1)
        self.assertEqual(summary["backends"]["rust"]["discrete_minimum_coordinate"], 0.9)
        self.assertEqual(
            cv.compare_backends(
                {"energy": -1.0, "converged": False},
                {"energy": -1.0, "converged": True},
                1,
            ),
            {},
        )


class ReportTests(unittest.TestCase):
    def test_svg_plot_is_standalone_and_report_names_all_panels(self) -> None:
        svg = cv.line_plot_svg("test", "x", "y", [("Rust", [0, 1], [0, 1])])
        self.assertTrue(svg.startswith("<svg"))
        self.assertIn("Rust", svg)
        report = cv.render_report({"scan_summaries": {}, "reaction_summaries": {}, "status": {}}, "2026-07-16")
        for name in ("HF", "CO", "UO2Cl2", "Fe3O4", "H2 + F2", "water-gas shift"):
            self.assertIn(name, report)


if __name__ == "__main__":
    unittest.main()
