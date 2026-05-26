import pathlib
import sys
import unittest


ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from parity_case_args import (  # noqa: E402
    case_config_for,
    ctb_run_rust_args_for,
    fortran_args_for,
    parity_properties_rust_args_for,
)


class ParityCaseArgsTest(unittest.TestCase):
    def test_special_cases_match_shared_semantic_config(self) -> None:
        self.assertEqual(
            case_config_for("Fe3O4_magnetite_primitive.poscar"),
            {
                "charge": 0,
                "unpaired": 4,
                "spin_polarized": True,
                "max_iterations": None,
                "accuracy": 0.001,
            },
        )
        self.assertEqual(
            case_config_for("NH4_plus.xyz"),
            {
                "charge": 1,
                "unpaired": 0,
                "spin_polarized": False,
                "max_iterations": None,
                "accuracy": 0.001,
            },
        )
        self.assertEqual(
            case_config_for("CeCl3.xyz"),
            {
                "charge": 0,
                "unpaired": 0,
                "spin_polarized": True,
                "max_iterations": 1000,
                "accuracy": 0.001,
            },
        )
        self.assertEqual(
            case_config_for("CeCl3_crystal.poscar"),
            {
                "charge": 0,
                "unpaired": 0,
                "spin_polarized": True,
                "max_iterations": 1000,
                "accuracy": 0.001,
            },
        )

    def test_rust_and_fortran_helpers_translate_flags_per_tool(self) -> None:
        self.assertEqual(
            parity_properties_rust_args_for("H2O_plus.xyz"),
            ["--charge=1", "--unpaired", "1", "--spin-polarized", "--accuracy", "0.001"],
        )
        self.assertEqual(
            ctb_run_rust_args_for("H2O_plus.xyz"),
            ["--charge=1", "--spin", "1", "--spin-polarized", "--accuracy", "0.001"],
        )
        self.assertEqual(
            fortran_args_for("H2O_plus.xyz"),
            ["--charge", "1", "--spin", "1", "--spin-polarized", "--acc", "0.001"],
        )
        self.assertEqual(
            parity_properties_rust_args_for("CeCl3.xyz"),
            ["--spin-polarized", "--iterations", "1000", "--accuracy", "0.001"],
        )
        self.assertEqual(
            ctb_run_rust_args_for("CeCl3.xyz"),
            ["--spin-polarized", "--iterations", "1000", "--accuracy", "0.001"],
        )
        self.assertEqual(
            fortran_args_for("CeCl3.xyz"),
            ["--spin-polarized", "--iterations", "1000", "--acc", "0.001"],
        )
        self.assertEqual(
            ctb_run_rust_args_for("NO3_minus.xyz"),
            ["--charge=-1", "--accuracy", "0.001"],
        )
        self.assertEqual(ctb_run_rust_args_for("BF3.xyz"), ["--accuracy", "0.001"])
        self.assertEqual(fortran_args_for("BF3.xyz"), ["--acc", "0.001"])
        self.assertEqual(
            case_config_for("BF3.xyz"),
            {
                "charge": 0,
                "unpaired": 0,
                "spin_polarized": False,
                "max_iterations": None,
                "accuracy": 0.001,
            },
        )
        self.assertEqual(
            ctb_run_rust_args_for("Fe3O4_magnetite_primitive.poscar"),
            ["--spin", "4", "--spin-polarized", "--accuracy", "0.001"],
        )


if __name__ == "__main__":
    unittest.main()
