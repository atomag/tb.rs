#!/usr/bin/env python3

from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = REPO_ROOT / "scripts"
SCRIPT = SCRIPT_DIR / "generate_gxtb_reference_fixtures.py"


def load_module():
    if str(SCRIPT_DIR) not in sys.path:
        sys.path.insert(0, str(SCRIPT_DIR))
    spec = importlib.util.spec_from_file_location("generate_gxtb_reference_fixtures", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class GenerateGxtbReferenceFixturesTests(unittest.TestCase):
    def test_methane_fixture_spec_uses_reference_population_run(self) -> None:
        module = load_module()

        methane = module.MOLECULES["methane"]

        self.assertEqual(methane.name, "methane")
        self.assertEqual(methane.xyz_file, "methane.xyz")
        self.assertIn("C  0.0000000000", methane.xyz_text)
        self.assertEqual(len(methane.runs), 1)
        self.assertEqual(methane.runs[0].name, "reference")
        self.assertEqual(
            methane.runs[0].args,
            ("--gxtb", "--sp", "--json", "--pop", "--wbo"),
        )

    def test_water_cation_fixture_spec_records_charge_and_spin(self) -> None:
        module = load_module()

        water_cation = module.MOLECULES["water_cation"]

        self.assertEqual(water_cation.name, "water_cation")
        self.assertEqual(water_cation.charge, 1)
        self.assertEqual(water_cation.unpaired, 1)
        self.assertEqual(water_cation.xyz_file, "water.xyz")
        self.assertEqual(
            water_cation.runs[0].args,
            (
                "--gxtb",
                "--sp",
                "--json",
                "--pop",
                "--wbo",
                "--chrg",
                "1",
                "--uhf",
                "1",
            ),
        )

    def test_hydroxyl_radical_fixture_spec_records_neutral_open_shell_state(self) -> None:
        module = load_module()

        self.assertIn("hydroxyl_radical", module.MOLECULES)
        hydroxyl = module.MOLECULES["hydroxyl_radical"]

        self.assertEqual(hydroxyl.name, "hydroxyl_radical")
        self.assertEqual(hydroxyl.charge, 0)
        self.assertEqual(hydroxyl.unpaired, 1)
        self.assertEqual(hydroxyl.xyz_file, "hydroxyl.xyz")
        self.assertIn("hydroxyl radical", hydroxyl.xyz_text)
        self.assertEqual(
            hydroxyl.runs[0].args,
            (
                "--gxtb",
                "--sp",
                "--json",
                "--pop",
                "--wbo",
                "--chrg",
                "0",
                "--uhf",
                "1",
            ),
        )

    def test_parse_shell_populations_from_stdout_block(self) -> None:
        module = load_module()
        stdout = """
Atomic charges and shell populations (in atomic units):
------------------------------------------------------
     #    Z                q          p(s)       p(p)
------------------------------------------------------
     1    8 O      -0.655308      1.789177   4.866131
     2    1 H       0.327654      0.672346
     3    1 H       0.327654      0.672346
------------------------------------------------------


Wiberg/Mayer (AO) data.
"""

        self.assertEqual(
            module.parse_shell_populations(stdout),
            [
                {
                    "atom": 1,
                    "atomic_number": 8,
                    "symbol": "O",
                    "charge": -0.655308,
                    "shell_populations": [1.789177, 4.866131],
                },
                {
                    "atom": 2,
                    "atomic_number": 1,
                    "symbol": "H",
                    "charge": 0.327654,
                    "shell_populations": [0.672346],
                },
                {
                    "atom": 3,
                    "atomic_number": 1,
                    "symbol": "H",
                    "charge": 0.327654,
                    "shell_populations": [0.672346],
                },
            ],
        )

    def test_parse_shell_populations_returns_empty_when_block_is_absent(self) -> None:
        module = load_module()

        self.assertEqual(module.parse_shell_populations("normal xtb output"), [])

    def test_parse_shell_magnetizations_from_open_shell_stdout_block(self) -> None:
        module = load_module()
        stdout = """
Atomic and shell magnetization (in atomic units):
------------------------------------------------------
     #    Z                m          m(s)       m(p)
------------------------------------------------------
     1    8 O       1.184646      0.025435   1.159212
     2    1 H      -0.092323     -0.092323
     3    1 H      -0.092323     -0.092323
------------------------------------------------------
"""

        self.assertEqual(
            module.parse_shell_magnetizations(stdout),
            [
                {
                    "atom": 1,
                    "atomic_number": 8,
                    "symbol": "O",
                    "magnetization": 1.184646,
                    "shell_magnetizations": [0.025435, 1.159212],
                },
                {
                    "atom": 2,
                    "atomic_number": 1,
                    "symbol": "H",
                    "magnetization": -0.092323,
                    "shell_magnetizations": [-0.092323],
                },
                {
                    "atom": 3,
                    "atomic_number": 1,
                    "symbol": "H",
                    "magnetization": -0.092323,
                    "shell_magnetizations": [-0.092323],
                },
            ],
        )


if __name__ == "__main__":
    unittest.main()
