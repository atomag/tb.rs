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


if __name__ == "__main__":
    unittest.main()
