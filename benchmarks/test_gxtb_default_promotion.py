"""The default gate must reject faster convergence to a worse electronic root."""
import copy
import json
from pathlib import Path
import unittest

import gxtb_default_promotion as gate


def record(energy=-10.0):
    return {
        "case": "synthetic", "input_sha256": "1" * 64,
        "producer_sha256": "2" * 64, "natoms": 2, "nao": 4,
        "nspin": 1, "nominal_electrons": [1.0, 1.0], "temperature_hartree": 0.0,
        "options": ("ScfOptions { energy_threshold: 1e-11, gxtb_periodic_pulay: None, "
                    "gxtb_execution: ExecutionPolicy { one_electron: CpuF64, scf: CpuF64 }, }"),
        "measurements": [{"converged": True, "cycles": 20, "energy": energy, "seconds": 0.1}],
        "physical": [{"spin": 0, "electrons": 2.0, "commutator_max": 1e-12,
                      "projector_frobenius": 1e-11}],
        "restart": {"converged": True, "cycles": 2, "energy": energy, "energy_difference": 0.0},
    }


class DefaultPromotionTests(unittest.TestCase):
    def test_matched_root_passes_screen_only(self):
        result = gate.compare(record(), record())
        self.assertTrue(result["screen_passed"])
        self.assertIn("paired_speed_and_peak_rss", result["additional_required_gates"])

    def test_faster_higher_root_is_rejected(self):
        candidate = record(-9.9)
        candidate["measurements"][0].update(cycles=5, seconds=0.01)
        result = gate.compare(record(), candidate)
        self.assertFalse(result["screen_passed"])
        self.assertIn("higher_qualified_root", result["reasons"])

    def test_lower_qualified_root_can_proceed_to_wider_checks(self):
        self.assertTrue(gate.compare(record(), record(-10.1))["screen_passed"])

    def test_lost_convergence_cannot_hide_in_process_success(self):
        candidate = record()
        candidate["measurements"][0]["converged"] = False
        self.assertIn("lost_solver_convergence", gate.compare(record(), candidate)["reasons"])

    def test_missing_physical_evidence_is_rejected(self):
        for missing in ([], None):
            candidate = record()
            candidate["physical"] = missing
            self.assertFalse(gate.compare(record(), candidate)["screen_passed"])

    def test_nonfinite_and_negative_metrics_are_rejected(self):
        for bad in (float("nan"), float("inf"), -1e-12, True, None):
            with self.subTest(bad=bad):
                candidate = record()
                candidate["physical"][0]["projector_frobenius"] = bad
                self.assertFalse(gate.compare(record(), candidate)["screen_passed"])

    def test_invalid_and_missing_provenance_is_rejected(self):
        for key in ("producer_sha256", "input_sha256", "options", "case"):
            candidate = record()
            del candidate[key]
            self.assertFalse(gate.compare(record(), candidate)["screen_passed"])

    def test_only_explicit_solver_option_may_differ(self):
        candidate = record()
        candidate["options"] = candidate["options"].replace(
            "gxtb_periodic_pulay: None", "gxtb_periodic_pulay: Some(ScfGxtbPeriodicPulay { interval: 3, mixing: 0.2 })")
        self.assertTrue(gate.compare(record(), candidate)["screen_passed"])
        candidate["options"] = candidate["options"].replace("1e-11", "1e-5")
        self.assertFalse(gate.compare(record(), candidate)["screen_passed"])

    def test_restart_and_particle_count_are_checked(self):
        candidate = record()
        candidate["restart"]["energy"] += 0.1
        self.assertFalse(gate.compare(record(), candidate)["screen_passed"])
        candidate = record()
        candidate["physical"][0]["electrons"] += 0.1
        self.assertFalse(gate.compare(record(), candidate)["screen_passed"])

    def test_restricted_density_uses_sum_of_raw_populations(self):
        candidate = record()
        candidate["nominal_electrons"] = [0.75, 1.25]
        self.assertEqual(gate.physical_issues(candidate, 1e-8, 1e-8), [])
        candidate["physical"][0]["electrons"] = 0.75
        self.assertIn("spin_0_electron_count", gate.physical_issues(candidate, 1e-8, 1e-8))

    def test_huge_integer_is_invalid_numeric_input(self):
        self.assertFalse(gate.finite(10 ** 1000))

    def test_duplicate_spin_channel_fails(self):
        candidate = record()
        candidate["nspin"] = 2
        candidate["nominal_electrons"] = [2.0, 2.0]
        candidate["physical"].append(copy.deepcopy(candidate["physical"][0]))
        self.assertFalse(gate.compare(candidate, candidate)["screen_passed"])

    def test_malformed_measurements_fail_closed(self):
        for value in (None, {}, [], [None], [True]):
            candidate = record()
            candidate["measurements"] = value
            self.assertFalse(gate.compare(record(), candidate)["screen_passed"])

    def test_invalid_identity_numbers_are_rejected(self):
        for key, value in (("natoms", 0), ("nao", True), ("nspin", 1.0),
                           ("temperature_hartree", False), ("case", "")):
            candidate = record()
            candidate[key] = value
            self.assertFalse(gate.compare(candidate, candidate)["screen_passed"])

    def test_other_execution_policy_is_outside_cpu_scope(self):
        candidate = record()
        candidate["options"] = candidate["options"].replace("scf: CpuF64", "scf: ResidentGpu")
        self.assertFalse(gate.compare(candidate, candidate)["screen_passed"])

    def test_nonpositive_bounds_fail(self):
        for bound in (0, -1.0, float("nan"), True):
            with self.assertRaises(ValueError):
                gate.compare(record(), record(), energy_bound=bound)

    def test_real_strict_lic6_branch_regression(self):
        path = Path(__file__).with_name("fixtures") / "gxtb-default-root-regression.json"
        data = json.loads(path.read_text())
        result = gate.compare(data["baseline"], data["candidate"])
        self.assertEqual(result["baseline_physical_issues"], [])
        self.assertEqual(result["candidate_physical_issues"], [])
        self.assertIn("higher_qualified_root", result["reasons"])
        self.assertAlmostEqual(result["energy_increase_ha"], 0.06702594172006116, places=13)


if __name__ == "__main__":
    unittest.main()
