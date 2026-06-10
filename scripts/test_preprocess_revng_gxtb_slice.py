#!/usr/bin/env python3
"""Tests for the rev.ng g-xTB slice preprocessor."""

from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "preprocess_revng_gxtb_slice.py"


def load_module():
    spec = importlib.util.spec_from_file_location("preprocess_revng_gxtb_slice", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class RevngSlicePreprocessorTests(unittest.TestCase):
    def test_extracts_helper_ops_and_recognizes_alpha_formula(self) -> None:
        module = load_module()
        source = "\n".join(
            [
                "helper_addsd_wrapper((void *) 0UL, (void *) &var_1);",
                "helper_sqrtsd_wrapper((void *) 0UL, (void *) &var_2);",
                "helper_subsd_wrapper((void *) 0UL, (void *) &var_3);",
                "helper_addsd_wrapper((void *) 0UL, (void *) &var_4);",
                "helper_mulsd_wrapper((void *) 0UL, (void *) &var_5);",
                "helper_fma4sd_wrapper((void *) 0UL, (void *) &var_6);",
                "helper_mulsd_wrapper((void *) 0UL, (void *) &var_7);",
                "helper_mulsd_wrapper((void *) 0UL, (void *) &var_8);",
                "helper_divsd_wrapper((void *) 0UL, (void *) &var_9);",
            ]
        )
        ops = module.extract_helper_ops(source)
        self.assertEqual(
            [op.mnemonic for op in ops],
            ["add", "sqrt", "sub", "add", "mul", "fma", "mul", "mul", "div"],
        )

        report = module.build_report("get_scaled_alpha", source)

        self.assertIn("coordination_dependent_alpha", report.recognized_formulas)
        self.assertIn("reduced_pair_alpha", report.recognized_formulas)
        self.assertNotIn("scaled_effective_charges", report.recognized_formulas)

    def test_qvszp_get_qeff_recognizes_effective_charge_not_alpha(self) -> None:
        module = load_module()
        source = "\n".join(
            [
                "helper_addsd_wrapper((void *) 0UL, (void *) &var_1);",
                "helper_sqrtsd_wrapper((void *) 0UL, (void *) &var_2);",
                "helper_subsd_wrapper((void *) 0UL, (void *) &var_3);",
                "helper_mulsd_wrapper((void *) 0UL, (void *) &var_4);",
                "helper_fma4sd_wrapper((void *) 0UL, (void *) &var_5);",
                "helper_fma4sd_wrapper((void *) 0UL, (void *) &var_6);",
                "helper_fma4sd_wrapper((void *) 0UL, (void *) &var_7);",
            ]
        )

        report = module.build_report("qvszp_get_qeff", source)

        self.assertIn("qvszp_effective_charge", report.recognized_formulas)
        self.assertNotIn("coordination_dependent_alpha", report.recognized_formulas)

    def test_qvszp_get_coeffs_recognizes_normalized_contraction_coefficients(self) -> None:
        module = load_module()
        source = "\n".join(
            [
                "*(double *)(out + i * stride) =",
                "    (*(double *)(cgto + 200 + i * 8) * qeff + *(double *)(cgto + 0x68 + i * 8)) * normalization;",
            ]
        )

        report = module.build_report("qvszp_get_coeffs", source)

        self.assertIn("qvszp_normalized_contraction_coefficients", report.recognized_formulas)

    def test_normalizes_vector_helper_suffixes(self) -> None:
        module = load_module()
        source = "\n".join(
            [
                "helper_addpd_xmm_wrapper((void *) 0UL, (void *) &var_1);",
                "helper_fma4pd_xmm_wrapper((void *) 0UL, (void *) &var_2);",
                "helper_sqrtpd_xmm_wrapper((void *) 0UL, (void *) &var_3);",
            ]
        )

        ops = module.extract_helper_ops(source)

        self.assertEqual([op.mnemonic for op in ops], ["add", "fma", "sqrt"])

    def test_writes_compact_markdown_and_json_reports(self) -> None:
        module = load_module()
        source = "\n".join(
            [
                "helper_fma4sd_wrapper((void *) 0UL, (void *) &var_1);",
                "helper_mulsd_wrapper((void *) 0UL, (void *) &var_2);",
            ]
        )
        with tempfile.TemporaryDirectory() as tmp:
            input_path = Path(tmp) / "get_scaled_zeff.revng.c"
            out_dir = Path(tmp) / "slices"
            input_path.write_text(source, encoding="utf-8")

            result = module.run_preprocess(
                input_path=input_path,
                name="get_scaled_zeff",
                out_dir=out_dir,
            )

            markdown = out_dir / "get_scaled_zeff.slice.md"
            json_report = out_dir / "get_scaled_zeff.slice.json"
            self.assertEqual(result.markdown_path, markdown)
            self.assertTrue(markdown.exists())
            self.assertTrue(json_report.exists())
            self.assertIn("scaled_effective_charges", markdown.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
