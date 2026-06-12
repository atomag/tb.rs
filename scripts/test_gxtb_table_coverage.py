#!/usr/bin/env python3

from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = REPO_ROOT / "scripts"
SCRIPT = SCRIPT_DIR / "gxtb_table_coverage.py"


def load_module():
    if str(SCRIPT_DIR) not in sys.path:
        sys.path.insert(0, str(SCRIPT_DIR))
    spec = importlib.util.spec_from_file_location("gxtb_table_coverage", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class GxtbTableCoverageTests(unittest.TestCase):
    def test_manifest_covers_every_supported_gxtb_table_family(self) -> None:
        module = load_module()

        manifest = module.coverage_manifest()
        families = {entry["family"]: entry for entry in manifest}

        self.assertEqual(
            set(families),
            {
                "closed-eeqbc2025",
                "one-center-exchange",
                "open-eeqbc2025",
                "q-vszp-effective-charge",
                "repulsion",
                "xtb-module",
            },
        )
        for entry in manifest:
            with self.subTest(family=entry["family"]):
                self.assertEqual(entry["supported_elements"], module.SUPPORTED_MAX_ELEM)
                self.assertGreater(entry["table_count"], 0)
                self.assertEqual(entry["table_count"], len(entry["tables"]))
                self.assertTrue(entry["source"])
                for table in entry["tables"]:
                    self.assertTrue(table["name"])
                    self.assertGreater(table["total_values"], 0)
                    if "elements" in table:
                        self.assertEqual(table["elements"], module.SUPPORTED_MAX_ELEM)

        self.assertEqual(families["xtb-module"]["table_count"], 44)
        xtb_tables = {table["name"]: table for table in families["xtb-module"]["tables"]}
        self.assertEqual(xtb_tables["ACP_EXPONENT"]["shape"], "element_shell")
        self.assertEqual(xtb_tables["ACP_EXPONENT"]["total_values"], 103 * 4)
        self.assertEqual(xtb_tables["H0_DIAT_SCALE"]["shape"], "element_three")
        self.assertEqual(xtb_tables["H0_DIAT_SCALE"]["total_values"], 103 * 3)

        self.assertEqual(families["repulsion"]["pair_table_values"], 103 * 104 // 2)
        repulsion_tables = {table["name"]: table for table in families["repulsion"]["tables"]}
        self.assertEqual(repulsion_tables["REP_ZEFF"]["shape"], "element")
        self.assertEqual(repulsion_tables["VDW_RAD_PAIR"]["shape"], "element_pair_upper")
        self.assertEqual(repulsion_tables["VDW_RAD_PAIR"]["total_values"], 103 * 104 // 2)

        self.assertEqual(families["closed-eeqbc2025"]["table_count"], 9)
        self.assertEqual(families["open-eeqbc2025"]["table_count"], 9)
        self.assertEqual(families["q-vszp-effective-charge"]["table_count"], 4)
        self.assertEqual(families["one-center-exchange"]["channels"], 10)
        self.assertEqual(
            families["one-center-exchange"]["tables"][0]["total_values"],
            103 * 10,
        )


if __name__ == "__main__":
    unittest.main()
