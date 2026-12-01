#!/usr/bin/env python3

from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = REPO_ROOT / "scripts"
SCRIPT = SCRIPT_DIR / "extract_qvszp_basis_data.py"


def load_module():
    if str(SCRIPT_DIR) not in sys.path:
        sys.path.insert(0, str(SCRIPT_DIR))
    spec = importlib.util.spec_from_file_location("extract_qvszp_basis_data", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class ExtractQvszpBasisDataTests(unittest.TestCase):
    def test_parse_basisq_gxtb_covers_all_supported_elements(self) -> None:
        module = load_module()
        table = module.parse_qvszp_basis(module.DEFAULT_BASIS)

        self.assertEqual(len(table), module.MAX_ELEM)
        self.assertEqual([element["atomic_number"] for element in table], list(range(1, 104)))

        hydrogen = table[0]
        self.assertEqual(hydrogen["shells"][0]["angular"], 0)
        self.assertEqual(len(hydrogen["shells"][0]["primitives"]), 8)
        self.assertAlmostEqual(hydrogen["scaling"]["sqrt_cn"], 0.423798991900)
        self.assertAlmostEqual(
            hydrogen["shells"][0]["primitives"][0]["exponent"],
            337.005012218500,
        )

        oxygen = table[7]
        self.assertEqual([shell["angular"] for shell in oxygen["shells"]], [0, 1])
        self.assertEqual(len(oxygen["shells"][1]["primitives"]), 6)

    def test_checked_in_qvszp_basis_table_matches_generator_output(self) -> None:
        module = load_module()
        generated = module.generate(module.DEFAULT_BASIS.resolve())
        checked_in = module.DEFAULT_OUTPUT.read_text(encoding="utf-8")

        self.assertEqual(generated, checked_in)

    def test_large_user_basis_counts_fit_generated_types(self) -> None:
        module = load_module()
        table = module.parse_qvszp_basis(module.DEFAULT_BASIS)
        first = table[0]["shells"][0]
        first["primitives"] = [first["primitives"][0]] * 256
        table[1]["shells"] *= 256
        generated = module.render_basis(table)
        self.assertIn("static SHELLS: [(u8, usize);", generated)
        self.assertIn("static ELEMENTS: [(QvszpStandaloneScalingParameters, usize);", generated)


if __name__ == "__main__":
    unittest.main()
