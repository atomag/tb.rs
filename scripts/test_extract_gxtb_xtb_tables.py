#!/usr/bin/env python3

from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = REPO_ROOT / "scripts"
SCRIPT = SCRIPT_DIR / "extract_gxtb_xtb_tables.py"


def load_module():
    if str(SCRIPT_DIR) not in sys.path:
        sys.path.insert(0, str(SCRIPT_DIR))
    spec = importlib.util.spec_from_file_location("extract_gxtb_xtb_tables", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class ExtractGxtbXtbTablesTests(unittest.TestCase):
    def test_all_x64_parameter_symbols_are_mapped(self) -> None:
        module = load_module()
        obj = module.read_archive_member(module.DEFAULT_ARCHIVE, module.DEFAULT_MEMBER)
        sections = module.parse_elf_sections(obj)
        symbols = module.parse_elf_symbols(obj, sections)

        self.assertEqual(
            module.discover_parameter_table_symbols(symbols),
            module.expected_parameter_symbols(),
        )

    def test_repulsion_eq53_quadratic_charge_table_is_absent_from_x64_symbols(self) -> None:
        module = load_module()
        obj = module.read_archive_member(module.DEFAULT_ARCHIVE, module.DEFAULT_MEMBER)
        sections = module.parse_elf_sections(obj)
        symbols = module.parse_elf_symbols(obj, sections)

        audit = module.audit_repulsion_quadratic_charge_symbols(symbols)

        self.assertEqual(audit["expected_linear_symbol"], "tblite_xtb_gxtb_mp_pa_rep_q_")
        self.assertTrue(audit["linear_symbol_present"])
        self.assertEqual(audit["quadratic_symbol_hits"], [])
        self.assertIn("tblite_xtb_gxtb_mp_pa_rep_q2_", audit["checked_candidates"])
        self.assertIn("tblite_xtb_gxtb_mp_pa_rep_kq2_", audit["checked_candidates"])

    def test_generate_extracts_all_supported_element_tables(self) -> None:
        module = load_module()
        generated = module.generate(module.DEFAULT_ARCHIVE.resolve(), module.DEFAULT_MEMBER)

        self.assertIn("pub const MAX_ELEM: usize = 103;", generated)
        self.assertIn("pub const EXTRACTED_XTB_PARAMETER_SYMBOLS", generated)
        self.assertIn("pub const AES_DIPOLE_SCALE: [Real; MAX_ELEM]", generated)
        self.assertIn("pub const REP_ZEFF: [Real; MAX_ELEM]", generated)
        self.assertIn("pub const REP_RVDW_SCALE: [Real; MAX_ELEM]", generated)
        self.assertIn("pub const TB3_HUBBARD_DERIVS: [Real; MAX_ELEM]", generated)
        self.assertIn("pub const WLL_SCALE: [Real; MAX_ELEM]", generated)
        self.assertIn("pub const TB3_KSHELL_GLOBAL: [Real; MAX_SHELL]", generated)
        self.assertIn("pub const TB4_KSHELL_GLOBAL: [Real; MAX_SHELL]", generated)

    def test_checked_in_rust_table_module_matches_generator_output(self) -> None:
        module = load_module()
        generated = module.generate(module.DEFAULT_ARCHIVE.resolve(), module.DEFAULT_MEMBER)
        checked_in = module.DEFAULT_OUTPUT.read_text(encoding="utf-8")

        self.assertEqual(generated, checked_in)

    def test_every_mapped_symbol_has_exact_supported_element_extent(self) -> None:
        module = load_module()
        obj = module.read_archive_member(module.DEFAULT_ARCHIVE, module.DEFAULT_MEMBER)
        sections = module.parse_elf_sections(obj)
        symbols = module.parse_elf_symbols(obj, sections)

        specs = module.parameter_table_specs()
        self.assertEqual(len(specs), len(module.expected_parameter_symbols()))
        self.assertTrue(specs)

        for spec in specs:
            with self.subTest(spec=spec.const_name):
                symbol = symbols[spec.symbol]
                self.assertEqual(symbol.size, spec.expected_symbol_size)
                if spec.element_extent:
                    self.assertEqual(spec.element_extent, module.MAX_ELEM)

    def test_x64_repulsion_tables_match_arm64_reference_for_all_supported_elements(self) -> None:
        module = load_module()
        repulsion = module.load_sibling_module("extract_gxtb_repulsion_tables")
        obj = module.read_archive_member(module.DEFAULT_ARCHIVE, module.DEFAULT_MEMBER)
        sections = module.parse_elf_sections(obj)
        symbols = module.parse_elf_symbols(obj, sections)
        binary = (
            module.REPO_ROOT
            / "ref/xtb-gxtb/gxtb_arm64_parity_test/lib/libxtb.6.dylib"
        )

        x64_symbols = {
            "REP_ZEFF": "tblite_xtb_gxtb_mp_pa_rep_zeff_",
            "REP_ROFFSET": "tblite_xtb_gxtb_mp_pa_rep_roffset_",
            "REP_Q": "tblite_xtb_gxtb_mp_pa_rep_q_",
            "REP_K1": "tblite_xtb_gxtb_mp_pa_rep_k1_",
            "REP_CN": "tblite_xtb_gxtb_mp_pa_rep_cn_",
            "REP_ALPHA": "tblite_xtb_gxtb_mp_pa_rep_alpha_",
            "REP_RVDW_SCALE": "tblite_xtb_gxtb_mp_pa_rvdw_scale_",
        }
        arm_specs = {
            name: (offset, length)
            for name, offset, length in repulsion.ARM64_FIXTURE_TABLES
        }

        for const_name, symbol_name in x64_symbols.items():
            with self.subTest(table=const_name):
                x64 = module.read_f64_array(
                    obj, sections, symbols, symbol_name, module.MAX_ELEM
                )
                offset, length = arm_specs[const_name]
                arm64 = list(repulsion.read_table(binary, offset, length))
                self.assertEqual(len(x64), module.MAX_ELEM)
                self.assertEqual(x64, arm64)


if __name__ == "__main__":
    unittest.main()
