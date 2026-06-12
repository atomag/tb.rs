#!/usr/bin/env python3

from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = REPO_ROOT / "scripts"
SCRIPT = SCRIPT_DIR / "extract_gxtb_repulsion_tables.py"


def load_module():
    if str(SCRIPT_DIR) not in sys.path:
        sys.path.insert(0, str(SCRIPT_DIR))
    spec = importlib.util.spec_from_file_location("extract_gxtb_repulsion_tables", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class ExtractGxtbRepulsionTablesTests(unittest.TestCase):
    def test_render_table_rejects_partial_supported_element_table(self) -> None:
        module = load_module()

        with self.assertRaisesRegex(ValueError, "103"):
            module.render_table(
                "REP_ZEFF",
                "tblite_xtb_gxtb_mp_pa_rep_zeff_",
                tuple([0.0] * 102),
            )

    def test_x64_symbols_have_exact_supported_extent(self) -> None:
        module = load_module()
        xtb_obj = module.read_archive_member(
            module.DEFAULT_ARCHIVE, module.DEFAULT_XTB_MEMBER
        )
        xtb_sections = module.parse_elf_sections(xtb_obj)
        xtb_symbols = module.parse_elf_symbols(xtb_obj, xtb_sections)
        vdw_obj = module.read_archive_member(
            module.DEFAULT_ARCHIVE, module.DEFAULT_VDW_MEMBER
        )
        vdw_sections = module.parse_elf_sections(vdw_obj)
        vdw_symbols = module.parse_elf_symbols(vdw_obj, vdw_sections)

        module.validate_x64_symbol_sizes(xtb_symbols, vdw_symbols)
        for _const_name, symbol_name in module.ELEMENT_TABLES:
            with self.subTest(symbol=symbol_name):
                self.assertEqual(xtb_symbols[symbol_name].size, module.MAX_ELEM * 8)
        self.assertEqual(
            vdw_symbols[module.VDW_RAD_PAIR_SYMBOL].size,
            module.MAX_ELEM_PAIR * 8,
        )

    def test_x64_tables_match_arm64_reference_for_all_supported_elements(self) -> None:
        module = load_module()
        binary = (
            module.REPO_ROOT
            / "ref/xtb-gxtb/gxtb_arm64_parity_test/lib/libxtb.6.dylib"
        )
        x64_tables = module.extract_x64_tables(
            module.DEFAULT_ARCHIVE.resolve(),
            module.DEFAULT_XTB_MEMBER,
            module.DEFAULT_VDW_MEMBER,
        )

        for const_name, offset, length in module.ARM64_FIXTURE_TABLES:
            with self.subTest(table=const_name):
                _source, x64 = x64_tables[const_name]
                arm64 = module.read_table(binary, offset, length)
                self.assertEqual(len(x64), length)
                self.assertEqual(x64, arm64)

    def test_checked_in_repulsion_table_matches_generator_output(self) -> None:
        module = load_module()
        output = module.DEFAULT_OUTPUT

        self.assertEqual(
            module.render(
                module.DEFAULT_ARCHIVE.resolve(),
                module.DEFAULT_XTB_MEMBER,
                module.DEFAULT_VDW_MEMBER,
            ),
            output.read_text(encoding="utf-8"),
        )


if __name__ == "__main__":
    unittest.main()
