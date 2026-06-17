#!/usr/bin/env python3

from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "extract_gxtb_r2pipe_recovery.py"


def load_module():
    spec = importlib.util.spec_from_file_location("extract_gxtb_r2pipe_recovery", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class ExtractGxtbR2pipeRecoveryTests(unittest.TestCase):
    def test_symbol_matching_covers_current_recovery_priorities(self) -> None:
        module = load_module()

        symbols = [
            {"name": "tblite_exchange_fock_mp_get_kfock_.a", "type": "FUNC"},
            {"name": "tblite_repulsion_gxtb_mp_get_scaled_zeff_.a", "type": "FUNC"},
            {"name": "tblite_xtb_gxtb_mp_add_acp_.a", "type": "FUNC"},
            {"name": "dftd4_model_d4srev_mp_new_d4srev_model_.a", "type": "FUNC"},
            {"name": "unrelated_lapack_helper", "type": "FUNC"},
        ]

        matched = module.symbol_matches(symbols)

        self.assertEqual(
            [symbol["name"] for symbol in matched],
            [
                "tblite_exchange_fock_mp_get_kfock_.a",
                "tblite_repulsion_gxtb_mp_get_scaled_zeff_.a",
                "tblite_xtb_gxtb_mp_add_acp_.a",
                "dftd4_model_d4srev_mp_new_d4srev_model_.a",
            ],
        )

    def test_string_matching_keeps_repulsion_quadratic_audit_visible(self) -> None:
        module = load_module()

        strings = [
            {"string": "rep_q"},
            {"string": "Cannot read revision flag for dispersion (D4Srev)"},
            {"string": "not relevant"},
            {"string": "q-vSZP shell not available for element with Z >"},
        ]

        matched = module.string_matches(strings)

        self.assertEqual(
            [item["string"] for item in matched],
            [
                "rep_q",
                "Cannot read revision flag for dispersion (D4Srev)",
                "q-vSZP shell not available for element with Z >",
            ],
        )

    def test_summary_reports_absent_rep_q2_but_present_rep_q(self) -> None:
        module = load_module()

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            module.build_summary(
                out_dir=out_dir,
                binary=Path("ref/xtb-gxtb/gxtb_x64/bin/xtb"),
                matched_symbols=[
                    {"name": "tblite_repulsion_gxtb_mp_get_scaled_zeff_.a"},
                    {"name": "tblite_xtb_gxtb_mp_add_repulsion_.a"},
                ],
                matched_strings=[
                    {"string": "rep_q"},
                    {"string": "DFTD4_MODEL_D4SREV#D4SREV_MODEL"},
                ],
                dumped_functions=[
                    {"name": "tblite_repulsion_gxtb_mp_get_scaled_zeff_.a", "size": 1424}
                ],
                dumped_data=[
                    {
                        "name": "tblite_repulsion_gxtb_mp_new_repulsion_gxtb_$blk.var$1270",
                        "size": 904,
                    }
                ],
            )

            notes = (out_dir / "RADARE2_R2PIPE_RECOVERY_NOTES.md").read_text(
                encoding="utf-8"
            )

        self.assertIn("`rep_q` strings found: 1", notes)
        self.assertIn("`rep_q2`/`kq2` symbol matches: 0", notes)
        self.assertIn("`rep_q2`/`kq2` string matches: 0", notes)
        self.assertIn("SI Eq. 53", notes)


if __name__ == "__main__":
    unittest.main()
