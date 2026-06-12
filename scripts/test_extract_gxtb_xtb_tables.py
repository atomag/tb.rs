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


if __name__ == "__main__":
    unittest.main()
