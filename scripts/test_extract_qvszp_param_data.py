#!/usr/bin/env python3

from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = REPO_ROOT / "scripts"
SCRIPT = SCRIPT_DIR / "extract_qvszp_param_data.py"


def load_module():
    if str(SCRIPT_DIR) not in sys.path:
        sys.path.insert(0, str(SCRIPT_DIR))
    spec = importlib.util.spec_from_file_location("extract_qvszp_param_data", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class ExtractQvszpParamDataTests(unittest.TestCase):
    def test_rejects_missing_element_headers(self) -> None:
        module = load_module()
        path = module.REPO_ROOT / "tmp" / "missing-qvszp-basis-test"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("*\n  1  0.1  0.2  0.3\n", encoding="utf-8")
        try:
            with self.assertRaisesRegex(ValueError, "missing parameter headers"):
                module.parse_basis_header_parameters(path)
        finally:
            path.unlink(missing_ok=True)

    def test_checked_in_qvszp_table_matches_generator_output(self) -> None:
        module = load_module()
        generated = module.generate(module.DEFAULT_BASIS.resolve())
        checked_in = module.DEFAULT_OUTPUT.read_text(encoding="utf-8")

        self.assertEqual(generated, checked_in)


if __name__ == "__main__":
    unittest.main()
