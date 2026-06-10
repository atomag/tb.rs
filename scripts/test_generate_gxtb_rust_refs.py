#!/usr/bin/env python3
"""Tests for generated g-xTB Rust reference artifacts."""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "generate_gxtb_rust_refs.py"


def load_module():
    spec = importlib.util.spec_from_file_location("generate_gxtb_rust_refs", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class GenerateGxtbRustRefsTests(unittest.TestCase):
    def test_generates_safe_formula_functions_with_source_metadata(self) -> None:
        module = load_module()
        report = {
            "name": "eeqbc_scaled_zeff",
            "helper_count": 2,
            "recognized_formulas": {
                "scaled_effective_charges": "scaled_zeff[i] = rep_zeff[z_i] * (1.0 - rep_q[z_i] * eeqbc_charge[i]);",
                "reduced_pair_alpha": "pair_alpha = alpha_i * alpha_j / (alpha_i + alpha_j);",
            },
            "ops": [],
        }

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            json_path = tmp_path / "eeqbc_scaled_zeff.slice.json"
            source_path = tmp_path / "eeqbc_scaled_zeff.revng.c"
            out_dir = tmp_path / "rust"
            json_path.write_text(json.dumps(report), encoding="utf-8")
            source_path.write_text("helper_fma4sd_wrapper();\n", encoding="utf-8")

            out_path = module.generate_one(json_path, out_dir, source_path=source_path)
            generated = out_path.read_text(encoding="utf-8")

        self.assertIn("Generated review artifact", generated)
        self.assertIn("Source slice JSON:", generated)
        self.assertIn("Source C:", generated)
        self.assertIn("pub fn scaled_effective_charges", generated)
        self.assertIn("pub fn reduced_pair_alpha", generated)
        self.assertNotIn("unsafe", generated)

    def test_unknown_slice_emits_review_stub_without_formula_code(self) -> None:
        module = load_module()
        report = {
            "name": "eeqbc_update",
            "helper_count": 0,
            "recognized_formulas": {},
            "ops": [],
        }

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            json_path = tmp_path / "eeqbc_update.slice.json"
            out_dir = tmp_path / "rust"
            json_path.write_text(json.dumps(report), encoding="utf-8")

            out_path = module.generate_one(json_path, out_dir)
            generated = out_path.read_text(encoding="utf-8")

        self.assertIn("pub fn unresolved_slice", generated)
        self.assertIn("no recognized formulas", generated)
        self.assertNotIn("scaled_effective_charges", generated)

    def test_generates_qvszp_effective_charge_reference(self) -> None:
        module = load_module()
        report = {
            "name": "qvszp_get_qeff",
            "helper_count": 7,
            "recognized_formulas": {
                "qvszp_effective_charge": "q_eff[i] = k0[z_i] * (q[i] + k1[z_i] * q[i] * q[i]) + k2[z_i] * cn[i].sqrt() + k3[z_i] * eeqbc_charge[i];",
            },
            "ops": [],
        }

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            json_path = tmp_path / "qvszp_get_qeff.slice.json"
            out_dir = tmp_path / "rust"
            json_path.write_text(json.dumps(report), encoding="utf-8")

            out_path = module.generate_one(json_path, out_dir)
            generated = out_path.read_text(encoding="utf-8")

        self.assertIn("pub fn qvszp_effective_charge", generated)
        self.assertIn("qvszp_k0", generated)
        self.assertNotIn("unsafe", generated)

    def test_generates_qvszp_normalized_contraction_reference(self) -> None:
        module = load_module()
        report = {
            "name": "qvszp_get_coeffs",
            "helper_count": 0,
            "recognized_formulas": {
                "qvszp_normalized_contraction_coefficients": "coeff[i] = normalization * (base_coeff[i] + qeff * qcoeff[i]);",
            },
            "ops": [],
        }

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            json_path = tmp_path / "qvszp_get_coeffs.slice.json"
            out_dir = tmp_path / "rust"
            json_path.write_text(json.dumps(report), encoding="utf-8")

            out_path = module.generate_one(json_path, out_dir)
            generated = out_path.read_text(encoding="utf-8")

        self.assertIn("pub fn qvszp_normalized_contraction_coefficients", generated)
        self.assertIn("normalization * (base_coeff", generated)
        self.assertNotIn("unsafe", generated)

    def test_finds_nested_revng_source_by_slice_label(self) -> None:
        module = load_module()

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "per_function" / "qvszp_get_qeff.emit-c" / "0x412f10:Code_x86_64.revng.c"
            source.parent.mkdir(parents=True)
            source.write_text("helper_addsd_wrapper();\n", encoding="utf-8")
            json_path = root / "slices" / "qvszp_get_qeff.slice.json"
            json_path.parent.mkdir()
            json_path.write_text("{}", encoding="utf-8")

            self.assertEqual(module.find_source_path(json_path, root / "per_function"), source)


if __name__ == "__main__":
    unittest.main()
