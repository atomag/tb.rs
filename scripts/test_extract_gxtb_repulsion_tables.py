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
            module.render_table("REP_ZEFF", "pa_rep_zeff", 0x1234, tuple([0.0] * 102))

    def test_checked_in_repulsion_table_matches_generator_output(self) -> None:
        module = load_module()
        binary = (
            module.pathlib.Path(module.__file__).resolve().parents[1]
            / "ref/xtb-gxtb/gxtb_arm64_parity_test/lib/libxtb.6.dylib"
        )
        output = (
            module.pathlib.Path(module.__file__).resolve().parents[1]
            / "crates/tblite/src/xtb/gxtb_param_data.rs"
        )

        self.assertEqual(module.render(binary), output.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
