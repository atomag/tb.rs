#!/usr/bin/env python3

from __future__ import annotations

import importlib.util
import json
import sys
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = REPO_ROOT / "scripts"
SCRIPT = SCRIPT_DIR / "extract_gxtb_eeqbc_params.py"


def load_module():
    if str(SCRIPT_DIR) not in sys.path:
        sys.path.insert(0, str(SCRIPT_DIR))
    spec = importlib.util.spec_from_file_location("extract_gxtb_eeqbc_params", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class ExtractGxtbEeqbcParamsTests(unittest.TestCase):
    def test_rust_source_rejects_partial_supported_element_arrays(self) -> None:
        module = load_module()
        arrays = {name: [0.0] * 102 for name in module.PARAM_SYMBOLS}

        with self.assertRaisesRegex(ValueError, "103"):
            module.rust_source(arrays, max_elem=103)

    def test_cached_binary_dump_has_every_supported_element_for_each_table(self) -> None:
        module = load_module()
        payload = json.loads(module.DEFAULT_JSON_OUT.read_text(encoding="utf-8"))

        self.assertEqual(payload["symbols"], module.PARAM_SYMBOLS)
        self.assertEqual(set(payload["arrays"]), set(module.PARAM_SYMBOLS))
        for name, values in payload["arrays"].items():
            with self.subTest(table=name):
                self.assertEqual(len(values), 103)

    def test_checked_in_gxtb_eeqbc_table_matches_cached_binary_dump(self) -> None:
        module = load_module()
        payload = json.loads(module.DEFAULT_JSON_OUT.read_text(encoding="utf-8"))

        generated = module.rust_source(payload["arrays"], max_elem=103)
        checked_in = module.DEFAULT_RUST_OUT.read_text(encoding="utf-8")

        self.assertEqual(generated, checked_in)


if __name__ == "__main__":
    unittest.main()
