#!/usr/bin/env python3

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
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
                "d4s-rev",
                "one-center-exchange",
                "open-eeqbc2025",
                "q-vszp-basis",
                "q-vszp-effective-charge",
                "repulsion",
                "spin-polarization",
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
        charge_law = families["xtb-module"]["repulsion_charge_law"]
        self.assertEqual(
            charge_law["expected_linear_symbol"],
            "tblite_xtb_gxtb_mp_pa_rep_q_",
        )
        self.assertTrue(charge_law["linear_symbol_present"])
        self.assertEqual(charge_law["quadratic_symbol_hits"], [])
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
        self.assertGreaterEqual(families["d4s-rev"]["table_count"], 20)
        self.assertEqual(families["open-eeqbc2025"]["table_count"], 9)
        self.assertEqual(families["q-vszp-basis"]["table_count"], 1)
        self.assertEqual(families["q-vszp-basis"]["basis_shells"], 318)
        self.assertEqual(families["q-vszp-basis"]["basis_primitives"], 1598)
        self.assertEqual(families["q-vszp-effective-charge"]["table_count"], 4)
        self.assertEqual(families["one-center-exchange"]["channels"], 10)
        self.assertEqual(
            families["one-center-exchange"]["tables"][0]["total_values"],
            103 * 10,
        )
        self.assertEqual(families["spin-polarization"]["channels"], 10)
        self.assertEqual(
            families["spin-polarization"]["tables"][0]["total_values"],
            103 * 10,
        )

    def test_all_element_value_cache_materializes_every_table_family(self) -> None:
        module = load_module()

        cache = module.all_element_value_cache()
        families = {entry["family"]: entry for entry in cache["families"]}

        self.assertEqual(cache["supported_elements"], module.SUPPORTED_MAX_ELEM)
        self.assertEqual(
            set(families),
            {
                "closed-eeqbc2025",
                "d4s-rev",
                "one-center-exchange",
                "open-eeqbc2025",
                "q-vszp-basis",
                "q-vszp-effective-charge",
                "repulsion",
                "spin-polarization",
                "xtb-module",
            },
        )

        for family in cache["families"]:
            with self.subTest(family=family["family"]):
                self.assertEqual(family["supported_elements"], module.SUPPORTED_MAX_ELEM)
                self.assertEqual(family["table_count"], len(family["tables"]))
                for table in family["tables"]:
                    self.assertIn("values", table)
                    values = table["values"]
                    shape = table["shape"]
                    if "elements" in table:
                        self.assertEqual(len(values), module.SUPPORTED_MAX_ELEM)
                    if shape == "element_shell":
                        self.assertEqual(len(values[0]), 4)
                    elif shape == "element_three":
                        self.assertEqual(len(values[0]), 3)
                    elif shape == "element_channel":
                        self.assertEqual(len(values[0]), table["channels"])
                    elif shape == "element_basis":
                        self.assertEqual(values[0]["atomic_number"], 1)
                        self.assertIn("shells", values[0])
                    elif shape == "element_pair_upper":
                        self.assertEqual(len(values), module.SUPPORTED_MAX_ELEM * 104 // 2)
                    elif shape == "global_shell":
                        self.assertEqual(len(values), 4)

        xtb_tables = {
            table["name"]: table for table in families["xtb-module"]["tables"]
        }
        charge_law = families["xtb-module"]["repulsion_charge_law"]
        self.assertTrue(charge_law["linear_symbol_present"])
        self.assertEqual(charge_law["quadratic_symbol_hits"], [])
        self.assertEqual(len(xtb_tables["ACP_EXPONENT"]["values"]), 103)
        self.assertEqual(len(xtb_tables["ACP_EXPONENT"]["values"][0]), 4)
        self.assertEqual(len(xtb_tables["H0_DIAT_SCALE"]["values"][0]), 3)
        self.assertEqual(len(xtb_tables["H0_KSHELL_GLOBAL"]["values"]), 4)

        repulsion_tables = {
            table["name"]: table for table in families["repulsion"]["tables"]
        }
        self.assertEqual(len(repulsion_tables["REP_ZEFF"]["values"]), 103)
        self.assertEqual(len(repulsion_tables["VDW_RAD_PAIR"]["values"]), 103 * 104 // 2)

        onecenter = families["one-center-exchange"]["tables"][0]
        self.assertEqual(len(onecenter["values"]), 103)
        self.assertEqual(len(onecenter["values"][0]), 10)

        spin = families["spin-polarization"]["tables"][0]
        self.assertEqual(len(spin["values"]), 103)
        self.assertEqual(len(spin["values"][0]), 10)

        d4s_rev = {table["name"]: table for table in families["d4s-rev"]["tables"]}
        self.assertEqual(len(d4s_rev["REFN"]["values"]), 103)
        self.assertEqual(len(d4s_rev["REFQ"]["values"][0]), 7)
        self.assertEqual(len(d4s_rev["ALPHAIW"]["values"][0]), 7)
        self.assertEqual(len(d4s_rev["ALPHAIW"]["values"][0][0]), 23)
        self.assertEqual(len(d4s_rev["TANH_PARAMS"]["values"][0]), 4)
        self.assertEqual(len(d4s_rev["WEIGHT_FACTORS"]["values"]), 103)
        self.assertEqual(len(d4s_rev["WEIGHT_FACTORS"]["values"][0]), 103)

        basis = families["q-vszp-basis"]["tables"][0]
        self.assertEqual(len(basis["values"]), 103)
        self.assertEqual(basis["values"][7]["atomic_number"], 8)
        self.assertEqual([shell["angular"] for shell in basis["values"][7]["shells"]], [0, 1])

    def test_write_all_element_value_cache_round_trips_json(self) -> None:
        module = load_module()

        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "all_element_tables.json"
            module.write_all_element_value_cache(output)
            payload = json.loads(output.read_text(encoding="utf-8"))

        self.assertEqual(payload, module.all_element_value_cache())


if __name__ == "__main__":
    unittest.main()
