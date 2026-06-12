#!/usr/bin/env python3

from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = REPO_ROOT / "scripts"
SCRIPT = SCRIPT_DIR / "extract_gxtb_onecxints_data.py"


def load_module():
    if str(SCRIPT_DIR) not in sys.path:
        sys.path.insert(0, str(SCRIPT_DIR))
    spec = importlib.util.spec_from_file_location("extract_gxtb_onecxints_data", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class ExtractGxtbOnecxintsDataTests(unittest.TestCase):
    def test_generate_extracts_all_supported_element_rows(self) -> None:
        module = load_module()
        generated = module.generate(module.DEFAULT_ARCHIVE.resolve(), module.DEFAULT_MEMBER)

        self.assertIn("pub const MAX_ELEM: usize = 103;", generated)
        self.assertIn("pub const N_CHANNELS: usize = 10;", generated)
        self.assertIn("pub const MAX_ANGULAR: usize = 4;", generated)
        self.assertIn("pub const ONECENTER_EXCHANGE_INTEGRALS", generated)
        self.assertEqual(
            generated.count("    ["),
            module.MAX_ELEM,
            "one-center exchange table must contain one row for every supported element",
        )

    def test_checked_in_onecenter_table_matches_generator_output(self) -> None:
        module = load_module()
        generated = module.generate(module.DEFAULT_ARCHIVE.resolve(), module.DEFAULT_MEMBER)
        checked_in = module.DEFAULT_OUTPUT.read_text(encoding="utf-8")

        self.assertEqual(generated, checked_in)

    def test_rejects_partial_supported_element_table(self) -> None:
        module = load_module()

        with self.assertRaisesRegex(ValueError, "103"):
            module.render_onecenter_table([0.0] * ((module.MAX_ELEM - 1) * module.N_CHANNELS))

    def test_x64_symbols_have_expected_supported_extent(self) -> None:
        module = load_module()
        obj = module.read_archive_member(module.DEFAULT_ARCHIVE, module.DEFAULT_MEMBER)
        sections = module.parse_elf_sections(obj)
        symbols = module.parse_elf_symbols(obj, sections)

        self.assertEqual(
            symbols[module.ONECENTER_SYMBOL].size,
            module.MAX_ELEM * module.N_CHANNELS * 8,
        )
        self.assertEqual(
            symbols[module.LIDX_SYMBOL].size,
            module.MAX_ANGULAR * module.MAX_ANGULAR * 4,
        )


if __name__ == "__main__":
    unittest.main()
