#!/usr/bin/env python3
"""Tests for g-xTB pre-SCF decompile pipeline helpers."""

from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "gxtb_prescf_pipeline.py"


def load_module():
    spec = importlib.util.spec_from_file_location("gxtb_prescf_pipeline", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class GxtbPrescfPipelineTests(unittest.TestCase):
    def test_parse_nm_symbols_keeps_text_functions_only(self) -> None:
        module = load_module()
        nm_output = "\n".join(
            [
                "0000000000000010 T multicharge_model_eeqbc_mp_get_xvec_",
                "0000000000001230 t multicharge_model_eeqbc_mp_get_xvec_.a",
                "0000000000002220 D multicharge_model_eeqbc_mp_get_xvec_$blk.var$1",
                "                 U multicharge_model_type_mp_solve_",
            ]
        )

        symbols = module.parse_nm_symbols(nm_output)

        self.assertEqual(
            [(symbol.address, symbol.kind, symbol.name) for symbol in symbols],
            [
                ("0x10:Code_x86_64", "T", "multicharge_model_eeqbc_mp_get_xvec_"),
                ("0x1230:Code_x86_64", "t", "multicharge_model_eeqbc_mp_get_xvec_.a"),
            ],
        )

    def test_parse_nm_symbols_applies_revng_base(self) -> None:
        module = load_module()

        symbols = module.parse_nm_symbols(
            "0000000000012f10 T tblite_basis_qvszp_mp_get_qeff_",
            revng_base=0x400000,
        )

        self.assertEqual(symbols[0].address, "0x412f10:Code_x86_64")

    def test_manifest_roundtrip_uses_relative_input_paths(self) -> None:
        module = load_module()
        targets = [
            module.Target(
                group="eeqbc",
                input_path=Path("tmp/decomp/revng/prescf/objects/src_multicharge_model_eeqbc.f90.o"),
                address="0x10:Code_x86_64",
                name="multicharge_model_eeqbc_mp_get_xvec_",
            )
        ]

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "targets.tsv"
            module.write_manifest(path, targets)
            parsed = module.parse_manifest(path)

        self.assertEqual(parsed, targets)

    def test_image_name_replaces_only_object_suffix(self) -> None:
        module = load_module()

        self.assertEqual(
            module.image_name_for_member("src_multicharge_model_type.F90.o"),
            "src_multicharge_model_type.F90.so",
        )

    def test_required_members_include_generic_h0_object(self) -> None:
        module = load_module()

        self.assertIn("src_tblite_xtb_h0.f90.o", module.required_members())

    def test_required_members_include_xtb_spec_shpoly_accessor(self) -> None:
        module = load_module()

        self.assertIn("src_tblite_xtb_spec.f90.o", module.required_members())
        self.assertIn(
            "tblite_xtb_spec_mp_get_shpoly_",
            module.PRE_SCF_SYMBOLS["src_tblite_xtb_spec.f90.o"]["h0-spec"],
        )

    def test_gxtb_symbols_include_calculator_basis_and_hamiltonian_callers(self) -> None:
        module = load_module()

        gxtb_symbols = module.PRE_SCF_SYMBOLS["src_tblite_xtb_gxtb.f90.o"]
        self.assertEqual(
            gxtb_symbols["gxtb-build"],
            [
                "tblite_xtb_gxtb_mp_new_gxtb_calculator_",
                "tblite_xtb_gxtb_mp_add_basis_",
                "tblite_xtb_gxtb_mp_add_hamiltonian_",
            ],
        )

    def test_gxtb_symbols_include_one_electron_and_repulsion_callers(self) -> None:
        module = load_module()

        gxtb_symbols = module.PRE_SCF_SYMBOLS["src_tblite_xtb_gxtb.f90.o"]
        self.assertEqual(
            gxtb_symbols["gxtb-component"],
            [
                "tblite_xtb_gxtb_mp_add_acp_",
                "tblite_xtb_gxtb_mp_add_repulsion_",
            ],
        )

    def test_select_targets_filters_group_and_name(self) -> None:
        module = load_module()
        targets = [
            module.Target("eeqbc", Path("a.o"), "0x10:Code_x86_64", "get_xvec"),
            module.Target("qvszp", Path("b.o"), "0x20:Code_x86_64", "get_qeff"),
            module.Target("qvszp", Path("b.o"), "0x30:Code_x86_64", "basis_update"),
        ]

        selected = module.select_targets(targets, group="qvszp", name_regex="qeff")

        self.assertEqual(selected, [targets[1]])

    def test_parse_args_accepts_filters_after_subcommand(self) -> None:
        module = load_module()

        args = module.parse_args(["list", "--group", "qvszp", "--name-regex", "qeff"])

        self.assertEqual(args.command, "list")
        self.assertEqual(args.group, "qvszp")
        self.assertEqual(args.name_regex, "qeff")

    def test_safe_label_strips_binary_artifact_noise(self) -> None:
        module = load_module()

        label = module.safe_label("eeqbc", "multicharge_model_eeqbc_mp_get_cmat_0d_.a")

        self.assertEqual(label, "eeqbc_get_cmat_0d_a")

    def test_safe_label_distinguishes_uppercase_compiler_variants(self) -> None:
        module = load_module()

        lower = module.safe_label("eeqbc", "multicharge_model_eeqbc_mp_get_xvec_.a")
        upper = module.safe_label("eeqbc", "multicharge_model_eeqbc_mp_get_xvec_.A")

        self.assertEqual(lower, "eeqbc_get_xvec_a")
        self.assertEqual(upper, "eeqbc_get_xvec_cap_a")

    def test_safe_label_strips_generic_h0_prefix(self) -> None:
        module = load_module()

        label = module.safe_label("h0-generic", "tblite_xtb_h0_mp_get_hamiltonian_.V")

        self.assertEqual(label, "h0_generic_get_hamiltonian_cap_v")

    def test_safe_label_strips_gxtb_builder_prefix(self) -> None:
        module = load_module()

        label = module.safe_label("gxtb-build", "tblite_xtb_gxtb_mp_add_basis_.V")

        self.assertEqual(label, "gxtb_build_add_basis_cap_v")

    def test_slice_report_name_uses_target_directory_label(self) -> None:
        module = load_module()
        source = Path("tmp/decomp/revng/prescf/per_function/qvszp_get_qeff.emit-c/0x412f10:Code_x86_64.revng.c")

        self.assertEqual(module.slice_report_name(source), "qvszp_get_qeff")

    def test_rizin_address_removes_revng_base_and_code_suffix(self) -> None:
        module = load_module()

        self.assertEqual(
            module.rizin_address_for_target(
                module.Target(
                    "qvszp",
                    Path("tmp/decomp/revng/prescf/images/src_tblite_basis_q-vszp.f90.so"),
                    "0x412f10:Code_x86_64",
                    "tblite_basis_qvszp_mp_get_qeff_",
                ),
                revng_base=0x400000,
            ),
            "0x12f10",
        )

    def test_select_local_variants_keeps_public_and_compiler_variants(self) -> None:
        module = load_module()
        target = module.Target(
            "eeqbc",
            Path("tmp/decomp/revng/prescf/images/src_multicharge_model_eeqbc.f90.so"),
            "0x429eb0:Code_x86_64",
            "multicharge_model_eeqbc_mp_get_xvec_",
        )
        symbols = [
            module.Symbol("0x29eb0:Code_x86_64", "T", "multicharge_model_eeqbc_mp_get_xvec_"),
            module.Symbol("0x29f00:Code_x86_64", "t", "multicharge_model_eeqbc_mp_get_xvec_.a"),
            module.Symbol("0x2b160:Code_x86_64", "t", "multicharge_model_eeqbc_mp_get_xvec_.V"),
            module.Symbol("0x2c3a0:Code_x86_64", "t", "multicharge_model_eeqbc_mp_get_xvec_.A"),
            module.Symbol("0x2d540:Code_x86_64", "T", "multicharge_model_eeqbc_mp_get_xvec_derivs_"),
        ]

        variants = module.select_rizin_variants(target, symbols)

        self.assertEqual([variant.name for variant in variants], [symbol.name for symbol in symbols[:4]])

    def test_preprocess_outputs_includes_rizin_c(self) -> None:
        module = load_module()

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "slice.revng.c").write_text("helper_addsd_wrapper(&var_1, &var_2);\n")
            (root / "slice.rz-ghidra.c").write_text("helper_mulsd_wrapper(&var_1, &var_2);\n")

            sources = module.collect_preprocess_sources(root)

        self.assertEqual(
            [source.name for source in sources],
            ["slice.revng.c", "slice.rz-ghidra.c"],
        )


if __name__ == "__main__":
    unittest.main()
