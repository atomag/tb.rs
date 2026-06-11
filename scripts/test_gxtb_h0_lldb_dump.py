#!/usr/bin/env python3
"""Tests for the g-xTB H0 LLDB dump helper."""

from __future__ import annotations

import importlib.util
import struct
import sys
import tempfile
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "gxtb_h0_lldb_dump.py"


def load_module():
    spec = importlib.util.spec_from_file_location("gxtb_h0_lldb_dump", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class GxtbH0LldbDumpTests(unittest.TestCase):
    def test_parse_nm_symbol_selects_exact_global_text_symbol(self) -> None:
        module = load_module()
        nm_output = "\n".join(
            [
                "00000001001a4700 T ___tblite_xtb_h0_MOD_get_hamiltonian_gradient",
                "00000001001a5a20 T ___tblite_xtb_h0_MOD_get_hamiltonian",
                "00000001001a5a20 t ___tblite_xtb_h0_MOD_get_hamiltonian.local",
            ]
        )

        self.assertEqual(
            module.parse_h0_symbol_address(nm_output),
            0x1001A5A20,
        )

    def test_parse_nm_text_symbol_selects_requested_global_symbol(self) -> None:
        module = load_module()
        nm_output = "\n".join(
            [
                "0000000100192424 T ___tblite_xtb_gxtb_MOD_get_diat_scale",
                "0000000100192dc0 T ___tblite_xtb_gxtb_MOD_get_hscale",
                "0000000100192dc0 t ___tblite_xtb_gxtb_MOD_get_hscale.local",
            ]
        )

        self.assertEqual(
            module.parse_text_symbol_address(
                nm_output, "___tblite_xtb_gxtb_MOD_get_hscale"
            ),
            0x100192DC0,
        )

    def test_probe_symbol_name_maps_hscale_and_diat_scale(self) -> None:
        module = load_module()

        self.assertEqual(
            module.probe_symbol_name("diat-scale"),
            "___tblite_xtb_gxtb_MOD_get_diat_scale",
        )
        self.assertEqual(
            module.probe_symbol_name("hscale"),
            "___tblite_xtb_gxtb_MOD_get_hscale",
        )
        self.assertEqual(
            module.probe_symbol_name("h0-object"),
            "___tblite_xtb_h0_MOD_get_hamiltonian",
        )
        self.assertEqual(
            module.probe_symbol_name("qvszp-get-coeffs"),
            "___tblite_xtb_h0_MOD_get_hamiltonian",
        )
        self.assertEqual(
            module.probe_symbol_name("qvszp-get-qeff"),
            "___tblite_basis_qvszp_MOD_get_qeff",
        )
        self.assertEqual(
            module.probe_symbol_name("qvszp-cgto-update"),
            "___tblite_basis_qvszp_MOD_cgto_update",
        )
        self.assertEqual(
            module.probe_symbol_name("multicharge-get-charges"),
            "___multicharge_charge_MOD_get_charges",
        )
        self.assertEqual(
            module.probe_symbol_name("multicharge-get-eeqbc-charges"),
            "___multicharge_charge_MOD_get_eeqbc_charges",
        )
        self.assertEqual(
            module.probe_symbol_name("mctc-ncoord-get-coordination-number"),
            "___mctc_ncoord_type_MOD_get_coordination_number",
        )
        self.assertEqual(
            module.probe_symbol_name("eeqbc-param-functions"),
            "___multicharge_param_eeqbc2025_MOD_get_eeqbc_chi_num",
        )
        self.assertEqual(
            module.probe_symbol_name("repulsion-get-energy"),
            "___tblite_repulsion_gxtb_MOD_get_energy",
        )
        self.assertEqual(
            module.probe_symbol_name("repulsion-get-potential"),
            "___tblite_repulsion_gxtb_MOD_get_potential",
        )
        self.assertEqual(
            module.probe_symbol_name("acp-get-acp"),
            "___tblite_acp_type_MOD_get_acp",
        )
        self.assertEqual(
            module.probe_symbol_name("mfx-get-kfock"),
            "___tblite_exchange_fock_MOD_get_kfock",
        )

    def test_select_h0_object_slots_defaults_to_confirmed_arm64_runtime_views(self) -> None:
        module = load_module()

        slots = module.select_h0_object_slots("arm64-runtime")

        self.assertEqual(slots["selfenergy"], 0x000)
        self.assertEqual(slots["hscale"], 0x1B8)
        self.assertEqual(slots["rad"], 0x348)
        self.assertNotIn("shpoly2", slots)

    def test_select_h0_object_slots_rejects_unknown_slot(self) -> None:
        module = load_module()

        with self.assertRaisesRegex(ValueError, "shpoly2"):
            module.select_h0_object_slots("arm64-runtime", ["selfenergy", "shpoly2"])

    def test_parse_nm_symbol_rejects_missing_symbol(self) -> None:
        module = load_module()

        with self.assertRaisesRegex(ValueError, "get_hamiltonian"):
            module.parse_h0_symbol_address("00000001001a4700 T other_symbol\n")

    def test_square_matrix_rows_keeps_lldb_flat_order(self) -> None:
        module = load_module()

        self.assertEqual(
            module.square_matrix_rows([1.0, 2.0, 3.0, 4.0], 2),
            [[1.0, 2.0], [3.0, 4.0]],
        )

    def test_classify_overlap_and_hamiltonian_descriptors(self) -> None:
        module = load_module()
        descriptors = [
            {
                "name": "stack0",
                "first_doubles": [
                    1.0,
                    0.0,
                    0.0,
                    0.2,
                    0.0,
                    1.0,
                    0.3,
                    0.0,
                    0.0,
                    0.3,
                    1.0,
                    0.0,
                    0.2,
                    0.0,
                    0.0,
                    1.0,
                ],
            },
            {
                "name": "stack3",
                "first_doubles": [
                    -0.5,
                    0.0,
                    -0.1,
                    -0.2,
                    0.0,
                    -0.4,
                    0.0,
                    0.0,
                    -0.1,
                    0.0,
                    -0.4,
                    0.1,
                    -0.2,
                    0.0,
                    0.1,
                    -0.2,
                ],
            },
        ]

        classified = module.classify_square_descriptors(descriptors, 4)

        self.assertEqual(classified["overlap_descriptor"], "stack0")
        self.assertEqual(classified["hamiltonian_descriptor"], "stack3")
        self.assertEqual(classified["overlap"][0][3], 0.2)
        self.assertEqual(classified["hamiltonian"][3][3], -0.2)

    def test_build_lldb_commands_tags_raw_descriptor_sections(self) -> None:
        module = load_module()

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            commands = module.build_lldb_commands(
                plugin_path=tmp_path / "plugin.py",
                output_path=tmp_path / "dump.json",
                symbol_address=0x1001A5A20,
                xtb_share=Path("/share/xtb"),
                xyz=Path("/fixtures/water.xyz"),
                nao=6,
                descriptor_words=12,
                stack_slots=4,
            )

        text = "\n".join(commands)
        self.assertIn("breakpoint set --name main", text)
        self.assertIn("settings set target.env-vars XTBPATH=/share/xtb", text)
        self.assertIn("run --gxtb --sp --molden 0.0 /fixtures/water.xyz", text)
        self.assertIn("breakpoint set --address 0x1001a5a20", text)
        self.assertIn("GXTB_H0_DUMP_DESC stack0 HEADER", text)
        self.assertIn("GXTB_H0_DUMP_DESC stack3 DOUBLES", text)

    def test_build_lldb_subroutine_output_commands_preserves_requested_registers(
        self,
    ) -> None:
        module = load_module()

        commands = module.build_lldb_subroutine_output_commands(
            symbol_address=0x100192424,
            xtb_share=Path("/share/xtb"),
            xyz=Path("/fixtures/water.xyz"),
            output_registers=["x3", "x4", "x5"],
            double_count=16,
            descriptor_words=12,
        )

        text = "\n".join(commands)
        self.assertIn("run --gxtb --sp --molden 0.0 /fixtures/water.xyz", text)
        self.assertIn("breakpoint set --address 0x100192424", text)
        self.assertIn("expression unsigned long $d_x3 = (unsigned long)$x3", text)
        self.assertIn("thread step-out", text)
        self.assertIn("GXTB_H0_DUMP_DESC x3 HEADER", text)
        self.assertIn("GXTB_H0_DUMP_DESC x5 DOUBLES", text)

    def test_build_lldb_repulsion_energy_commands_capture_atomwise_delta(self) -> None:
        module = load_module()

        commands = module.build_lldb_repulsion_energy_commands(
            symbol_address=0x100145588,
            xtb_share=Path("/share/xtb"),
            xyz=Path("/fixtures/water.xyz"),
            energy_register="x4",
            double_count=8,
            descriptor_words=12,
            capture_limit=2,
        )

        text = "\n".join(commands)
        self.assertIn("run --gxtb --sp --molden 0.0 /fixtures/water.xyz", text)
        self.assertIn("breakpoint set --address 0x100145588", text)
        self.assertIn("energy_register = \"x4\"", text)
        self.assertIn("gxtb_repulsion_energy_entry()", text)
        self.assertIn("gxtb_repulsion_energy_return()", text)
        self.assertIn("GXTB_REPULSION_ENERGY", text)
        self.assertIn('"atomwise_delta"', text)
        self.assertIn("cache_descriptor_offsets", text)
        self.assertIn("scaled_zeff_post_values", text)

    def test_build_lldb_repulsion_potential_commands_capture_vat_delta(self) -> None:
        module = load_module()

        commands = module.build_lldb_repulsion_potential_commands(
            symbol_address=0x100145470,
            xtb_share=Path("/share/xtb"),
            xyz=Path("/fixtures/water.xyz"),
            potential_register="x4",
            double_count=64,
            descriptor_words=12,
            capture_limit=2,
        )

        text = "\n".join(commands)
        self.assertIn("run --gxtb --sp --molden 0.0 /fixtures/water.xyz", text)
        self.assertIn("breakpoint set --address 0x100145470", text)
        self.assertIn("gxtb_repulsion_potential_entry()", text)
        self.assertIn("gxtb_repulsion_potential_return()", text)
        self.assertIn("GXTB_REPULSION_POTENTIAL", text)
        self.assertIn('"potential_descriptor_deltas"', text)
        self.assertIn('"vat"', text)
        self.assertIn("potential_register = \"x4\"", text)

    def test_build_lldb_acp_get_acp_commands_capture_output_delta(self) -> None:
        module = load_module()

        commands = module.build_lldb_acp_get_acp_commands(
            symbol_address=0x10007C240,
            xtb_share=Path("/share/xtb"),
            xyz=Path("/fixtures/water.xyz"),
            double_count=64,
            descriptor_words=12,
            capture_limit=2,
            output_offset=0xB0,
        )

        text = "\n".join(commands)
        self.assertIn("run --gxtb --sp --molden 0.0 /fixtures/water.xyz", text)
        self.assertIn("breakpoint set --address 0x10007c240", text)
        self.assertIn("gxtb_acp_get_acp_entry()", text)
        self.assertIn("gxtb_acp_get_acp_return()", text)
        self.assertIn("GXTB_ACP_GET_ACP", text)
        self.assertIn('"hamiltonian_delta"', text)
        self.assertIn("x6_plus_0xb0", text)
        self.assertIn("register_values_entry", text)

    def test_build_lldb_mfx_get_kfock_commands_capture_fock_delta(self) -> None:
        module = load_module()

        commands = module.build_lldb_mfx_get_kfock_commands(
            symbol_address=0x10034ED20,
            xtb_share=Path("/share/xtb"),
            xyz=Path("/fixtures/water.xyz"),
            double_count=64,
            descriptor_words=12,
            capture_limit=2,
            stack_slots=16,
            cache_scan_bytes=0x600,
        )

        text = "\n".join(commands)
        self.assertIn("run --gxtb --sp --molden 0.0 /fixtures/water.xyz", text)
        self.assertIn("breakpoint set --address 0x10034ed20", text)
        self.assertIn("gxtb_mfx_get_kfock_entry()", text)
        self.assertIn("gxtb_mfx_get_kfock_return()", text)
        self.assertIn("GXTB_MFX_GET_KFOCK", text)
        self.assertIn('"fock_descriptor_deltas"', text)
        self.assertIn('"cache_descriptors_entry"', text)
        self.assertIn('"cache_descriptor_deltas"', text)
        self.assertIn('"cache_scan_descriptors_entry"', text)
        self.assertIn('"cache_scan_descriptor_deltas"', text)
        self.assertIn("cache_scan_bytes = 1536", text)
        self.assertIn("0x3b0", text)
        self.assertIn("0x428", text)
        self.assertIn('"base_word_index"', text)
        self.assertIn("gxtb_descriptor_base", text)
        self.assertIn('"stack_descriptors_entry"', text)
        self.assertIn('"stack_descriptor_deltas"', text)
        self.assertIn("stack_slots = 16", text)
        self.assertIn("register_values_entry", text)

    def test_build_lldb_h0_object_commands_dumps_named_slots(self) -> None:
        module = load_module()

        commands = module.build_lldb_h0_object_commands(
            symbol_address=0x1001A5A20,
            xtb_share=Path("/share/xtb"),
            xyz=Path("/fixtures/water.xyz"),
            object_register="x5",
            slots={"hscale": 0x1E0, "rad": 0x390},
            descriptor_words=16,
            double_count=8,
        )

        text = "\n".join(commands)
        self.assertIn("breakpoint set --address 0x1001a5a20", text)
        self.assertIn("expression unsigned long $obj = (unsigned long)$x5", text)
        self.assertIn("expression unsigned long $d_object_hscale = $obj + 0x1e0", text)
        self.assertIn("GXTB_H0_DUMP_DESC object_hscale HEADER", text)
        self.assertIn("GXTB_H0_DUMP_DESC object_rad DOUBLES", text)

    def test_build_lldb_h0_object_scan_commands_scans_descriptor_views(self) -> None:
        module = load_module()

        commands = module.build_lldb_h0_object_scan_commands(
            symbol_address=0x1001A5A20,
            xtb_share=Path("/share/xtb"),
            xyz=Path("/fixtures/water.xyz"),
            object_register="x5",
            scan_bytes=0x680,
            descriptor_words=16,
            double_count=8,
        )

        text = "\n".join(commands)
        self.assertIn("breakpoint set --address 0x1001a5a20", text)
        self.assertIn("object_register = \\'x5\\'", text)
        self.assertIn("scan_bytes = 1664", text)
        self.assertIn("GXTB_H0_OBJECT_SCAN", text)

    def test_parse_lldb_object_scan_dump_reads_json_lines(self) -> None:
        module = load_module()
        transcript = "\n".join(
            [
                "noise",
                'GXTB_H0_OBJECT_SCAN {"base_address": 8192, "first_doubles": [1.0, 2.0], "offset": 432, "offset_hex": "0x1b0"}',
            ]
        )

        descriptors = module.parse_lldb_object_scan_dump(transcript)

        self.assertEqual(descriptors[0]["offset"], 432)
        self.assertEqual(descriptors[0]["offset_hex"], "0x1b0")
        self.assertEqual(descriptors[0]["base_address"], 8192)
        self.assertEqual(descriptors[0]["first_doubles"], [1.0, 2.0])

    def test_build_lldb_h0_diat_trafo_commands_hooks_runtime_transform(self) -> None:
        module = load_module()

        commands = module.build_lldb_h0_diat_trafo_commands(
            symbol_address=0x1001A5A20,
            diat_trafo_address=0x1000E8970,
            xtb_share=Path("/share/xtb"),
            xyz=Path("/fixtures/water.xyz"),
            descriptor_words=12,
            double_count=16,
            capture_limit=4,
        )

        text = "\n".join(commands)
        self.assertIn("breakpoint set --address 0x1001a5a20", text)
        self.assertIn("OMP_NUM_THREADS=1", text)
        self.assertIn("___tblite_integral_diat_trafo_MOD_diat_trafo", text)
        self.assertIn("diat_trafo_address = 0x1000e8970", text)
        self.assertIn("breakpoint set --address 0x1000e8970", text)
        self.assertIn("script gxtb_diat_entry()", text)
        self.assertIn('commands.AppendString("script gxtb_diat_return()")', text)
        self.assertIn("GXTB_H0_DIAT_TRAFO", text)
        self.assertIn("capture_limit = 4", text)

    def test_build_lldb_h0_multipole_cgto_commands_hooks_runtime_integral(self) -> None:
        module = load_module()

        commands = module.build_lldb_h0_multipole_cgto_commands(
            symbol_address=0x1001A5A20,
            multipole_cgto_address=0x1000D76E0,
            xtb_share=Path("/share/xtb"),
            xyz=Path("/fixtures/water.xyz"),
            descriptor_words=12,
            double_count=16,
            cgto_words=10,
            capture_limit=4,
        )

        text = "\n".join(commands)
        self.assertIn("breakpoint set --address 0x1001a5a20", text)
        self.assertIn("OMP_NUM_THREADS=1", text)
        self.assertIn("___tblite_integral_multipole_MOD_multipole_cgto", text)
        self.assertIn("multipole_cgto_address = 0x1000d76e0", text)
        self.assertIn("breakpoint set --address 0x1000d76e0", text)
        self.assertIn("script gxtb_multipole_entry()", text)
        self.assertIn('commands.AppendString("script gxtb_multipole_return()")', text)
        self.assertIn('"overlap_buffer_address"', text)
        self.assertIn("gxtb_read_stack_candidates", text)
        self.assertIn("GXTB_H0_MULTIPOLE_CGTO", text)
        self.assertIn("cgto_words = 10", text)
        self.assertIn("capture_limit = 4", text)

    def test_build_lldb_h0_overlap_cgto_commands_hooks_runtime_overlap(self) -> None:
        module = load_module()

        commands = module.build_lldb_h0_overlap_cgto_commands(
            symbol_address=0x1001A5A20,
            overlap_cgto_address=0x1000D2CA0,
            xtb_share=Path("/share/xtb"),
            xyz=Path("/fixtures/water.xyz"),
            descriptor_words=12,
            double_count=16,
            cgto_words=10,
            capture_limit=4,
        )

        text = "\n".join(commands)
        self.assertIn("breakpoint set --address 0x1001a5a20", text)
        self.assertIn("OMP_NUM_THREADS=1", text)
        self.assertIn("___tblite_integral_overlap_MOD_overlap_cgto", text)
        self.assertIn("overlap_cgto_address = 0x1000d2ca0", text)
        self.assertIn("breakpoint set --address 0x1000d2ca0", text)
        self.assertIn("script gxtb_overlap_entry()", text)
        self.assertIn('commands.AppendString("script gxtb_overlap_return()")', text)
        self.assertIn('"overlap_buffer_address"', text)
        self.assertIn("gxtb_read_cgto_argument", text)
        self.assertIn("gxtb_decode_cgto_words", text)
        self.assertIn('"cgtoj_pointer_candidates"', text)
        self.assertIn("GXTB_H0_OVERLAP_CGTO", text)
        self.assertIn("cgto_words = 10", text)
        self.assertIn("capture_limit = 4", text)

    def test_build_lldb_qvszp_get_coeffs_commands_hooks_callback_state(self) -> None:
        module = load_module()

        commands = module.build_lldb_qvszp_get_coeffs_commands(
            symbol_address=0x1001A5A20,
            qvszp_get_coeffs_address=0x10007FBAC,
            xtb_share=Path("/share/xtb"),
            xyz=Path("/fixtures/water.xyz"),
            cgto_words=40,
            capture_limit=4,
        )

        text = "\n".join(commands)
        self.assertIn("breakpoint set --address 0x1001a5a20", text)
        self.assertIn("OMP_NUM_THREADS=1", text)
        self.assertIn("qvszp_get_coeffs_address = 0x10007fbac", text)
        self.assertIn("breakpoint set --address 0x10007fbac", text)
        self.assertIn("script gxtb_qvszp_get_coeffs_entry()", text)
        self.assertIn('"qeff"', text)
        self.assertIn('"normalization"', text)
        self.assertIn("GXTB_QVSZP_GET_COEFFS", text)

    def test_build_lldb_qvszp_get_qeff_commands_hooks_callback_state(self) -> None:
        module = load_module()

        commands = module.build_lldb_qvszp_get_qeff_commands(
            qvszp_get_qeff_address=0x1000803A0,
            xtb_share=Path("/share/xtb"),
            xyz=Path("/fixtures/water.xyz"),
            double_count=8,
            descriptor_words=12,
            capture_limit=4,
        )

        text = "\n".join(commands)
        self.assertIn("OMP_NUM_THREADS=1", text)
        self.assertIn("qvszp_get_qeff_address = 0x1000803a0", text)
        self.assertIn("breakpoint set --address 0x1000803a0", text)
        self.assertIn("script gxtb_qvszp_get_qeff_entry()", text)
        self.assertIn('commands.AppendString("script gxtb_qvszp_get_qeff_return()")', text)
        self.assertIn('"charge_values"', text)
        self.assertIn('"coordination_number_values"', text)
        self.assertIn('"qeff_post_values"', text)
        self.assertIn('"return_float_registers"', text)
        self.assertIn('"qeff_return_register"', text)
        self.assertIn('"arg1_scalar"', text)
        self.assertIn('"arg2_scalar"', text)
        self.assertIn('"qvszp_parameter_slots"', text)
        self.assertIn('"qeff_return_candidate"', text)
        self.assertIn("GXTB_QVSZP_GET_QEFF", text)

    def test_build_lldb_qvszp_cgto_update_commands_hooks_charge_router_state(self) -> None:
        module = load_module()

        commands = module.build_lldb_qvszp_cgto_update_commands(
            qvszp_cgto_update_address=0x10007FC08,
            xtb_share=Path("/share/xtb"),
            xyz=Path("/fixtures/water.xyz"),
            double_count=8,
            descriptor_words=12,
            capture_limit=4,
        )

        text = "\n".join(commands)
        self.assertIn("OMP_NUM_THREADS=1", text)
        self.assertIn("qvszp_cgto_update_address = 0x10007fc08", text)
        self.assertIn("breakpoint set --address 0x10007fc08", text)
        self.assertIn("script gxtb_qvszp_cgto_update_entry()", text)
        self.assertIn('"arg3_scalar"', text)
        self.assertIn('"arg4_scalar"', text)
        self.assertIn('"qvszp_parameter_slots"', text)
        self.assertIn('"k0"', text)
        self.assertIn('"register_descriptors_pre"', text)
        self.assertIn("GXTB_QVSZP_CGTO_UPDATE", text)

    def test_build_lldb_multicharge_charge_commands_hooks_qvec_output(self) -> None:
        module = load_module()

        commands = module.build_lldb_multicharge_charge_commands(
            charge_symbol_address=0x100201670,
            xtb_share=Path("/share/xtb"),
            xyz=Path("/fixtures/water.xyz"),
            result_register="x2",
            tag="GXTB_MULTICHARGE_EEQBC_CHARGES",
            double_count=8,
            descriptor_words=12,
            capture_limit=4,
        )

        text = "\n".join(commands)
        self.assertIn("OMP_NUM_THREADS=1", text)
        self.assertIn("charge_symbol_address = 0x100201670", text)
        self.assertIn('result_register = "x2"', text)
        self.assertIn('record_tag = "GXTB_MULTICHARGE_EEQBC_CHARGES"', text)
        self.assertIn("breakpoint set --address 0x100201670", text)
        self.assertIn("script gxtb_multicharge_charge_entry()", text)
        self.assertIn('commands.AppendString("script gxtb_multicharge_charge_return()")', text)
        self.assertIn('"qvec_descriptor_pre"', text)
        self.assertIn('"qvec_descriptor_post"', text)
        self.assertIn('"qvec_values_post"', text)

    def test_parse_lldb_multicharge_charge_dump_reads_ncoord_records(self) -> None:
        module = load_module()
        transcript = (
            'noise\n'
            'GXTB_MCTC_NCOORD {"call_index": 1, "qvec_values_post": [1.0, 2.0]}\n'
        )

        records = module.parse_lldb_multicharge_charge_dump(transcript)

        self.assertEqual(records, [{"call_index": 1, "qvec_values_post": [1.0, 2.0]}])

    def test_build_lldb_eeqbc_param_commands_hooks_scalar_helpers(self) -> None:
        module = load_module()

        commands = module.build_lldb_eeqbc_param_commands(
            param_symbol_addresses={"chi": 0x1001FE2A0, "rvdw_scale": 0x1001FDFA0},
            xtb_share=Path("/share/xtb"),
            xyz=Path("/fixtures/water.xyz"),
            capture_limit=16,
        )

        text = "\n".join(commands)
        self.assertIn("OMP_NUM_THREADS=1", text)
        self.assertIn("breakpoint set --address 0x1001fe2a0", text)
        self.assertIn("breakpoint set --address 0x1001fdfa0", text)
        self.assertIn("breakpoint command add 2", text)
        self.assertIn("breakpoint command add 3", text)
        self.assertIn("script gxtb_eeqbc_param_entry('chi', 0x1001fe2a0)", text)
        self.assertIn("script gxtb_eeqbc_param_entry('rvdw_scale', 0x1001fdfa0)", text)
        self.assertIn('"return_register"] = "d0"', text)
        self.assertIn("GXTB_EEQBC_PARAM", text)

    def test_parse_lldb_eeqbc_param_dump_reads_json_lines(self) -> None:
        module = load_module()
        transcript = "\n".join(
            [
                "noise",
                'GXTB_EEQBC_PARAM {"call_index": 2, "name": "chi", "element_number": 8, "return_value": 2.0}',
            ]
        )

        records = module.parse_lldb_eeqbc_param_dump(transcript)

        self.assertEqual(records[0]["name"], "chi")
        self.assertEqual(records[0]["element_number"], 8)
        self.assertEqual(records[0]["return_value"], 2.0)

    def test_decode_fortran_cgto_type_words_parses_packed_header_and_arrays(self) -> None:
        module = load_module()

        def f64_word(value: float) -> int:
            return struct.unpack("<Q", struct.pack("<d", value))[0]

        alpha = [0.7, 0.2, 0.05] + [0.0] * 9
        coeff = [1.1, -0.4, 0.03] + [0.0] * 9
        words = [(3 << 32) | 1]
        words.extend(f64_word(value) for value in alpha)
        words.extend(f64_word(value) for value in coeff)

        decoded = module.decode_fortran_cgto_type_words(words)

        self.assertEqual(decoded["ang"], 1)
        self.assertEqual(decoded["nprim"], 3)
        self.assertEqual(decoded["alpha"], alpha[:3])
        self.assertEqual(decoded["coeff"], coeff[:3])
        self.assertEqual(decoded["alpha_all"], alpha)
        self.assertEqual(decoded["coeff_all"], coeff)

    def test_build_lldb_h0_writeback_commands_hooks_scaled_h0_cas_loop(self) -> None:
        module = load_module()

        commands = module.build_lldb_h0_writeback_commands(
            symbol_address=0x1001A5A20,
            writeback_address=0x1001A4050,
            reverse_writeback_address=0x1001A4088,
            xtb_share=Path("/share/xtb"),
            xyz=Path("/fixtures/water.xyz"),
            capture_limit=6,
            hamiltonian_stack_slot=3,
            nao=6,
            source_window_radius=2,
            register_names=["x0", "x1", "x2", "x25", "x26", "d29"],
        )

        text = "\n".join(commands)
        self.assertIn("breakpoint set --address 0x1001a5a20", text)
        self.assertIn("OMP_NUM_THREADS=1", text)
        self.assertIn("writeback_address = 0x1001a4050", text)
        self.assertIn("reverse_writeback_address = 0x1001a4088", text)
        self.assertIn("hamiltonian_stack_slot = 3", text)
        self.assertIn("script gxtb_h0_capture_hamiltonian_descriptor()", text)
        self.assertIn("gxtb_h0_writeback_hit", text)
        self.assertIn("forward", text)
        self.assertIn("reverse", text)
        self.assertIn("source_window_radius = 2", text)
        self.assertIn("GXTB_H0_WRITEBACK", text)
        self.assertIn('"source_window_values"', text)
        self.assertIn('"register_snapshot"', text)
        self.assertIn('"target_linear_index"', text)

    def test_parse_lldb_diat_trafo_dump_reads_json_lines(self) -> None:
        module = load_module()
        transcript = "\n".join(
            [
                "noise",
                'GXTB_H0_DIAT_TRAFO {"call_index": 2, "ksig": 2.5, "pre_first_doubles": [0.2], "post_first_doubles": [0.5]}',
            ]
        )

        records = module.parse_lldb_diat_trafo_dump(transcript)

        self.assertEqual(records[0]["call_index"], 2)
        self.assertEqual(records[0]["ksig"], 2.5)
        self.assertEqual(records[0]["pre_first_doubles"], [0.2])
        self.assertEqual(records[0]["post_first_doubles"], [0.5])

    def test_parse_lldb_multipole_cgto_dump_reads_json_lines(self) -> None:
        module = load_module()
        transcript = "\n".join(
            [
                "noise",
                'GXTB_H0_MULTIPOLE_CGTO {"call_index": 3, "r2": 2.0, "vector": [1.0, 0.0, 0.0], "overlap_post_first_doubles": [0.4]}',
            ]
        )

        records = module.parse_lldb_multipole_cgto_dump(transcript)

        self.assertEqual(records[0]["call_index"], 3)
        self.assertEqual(records[0]["r2"], 2.0)
        self.assertEqual(records[0]["vector"], [1.0, 0.0, 0.0])
        self.assertEqual(records[0]["overlap_post_first_doubles"], [0.4])

    def test_parse_lldb_overlap_cgto_dump_reads_json_lines(self) -> None:
        module = load_module()
        transcript = "\n".join(
            [
                "noise",
                'GXTB_H0_OVERLAP_CGTO {"call_index": 5, "r2": 2.0, "vector": [1.0, 0.0, 0.0], "overlap_post_first_doubles": [0.4]}',
            ]
        )

        records = module.parse_lldb_overlap_cgto_dump(transcript)

        self.assertEqual(records[0]["call_index"], 5)
        self.assertEqual(records[0]["r2"], 2.0)
        self.assertEqual(records[0]["vector"], [1.0, 0.0, 0.0])
        self.assertEqual(records[0]["overlap_post_first_doubles"], [0.4])

    def test_parse_lldb_qvszp_get_coeffs_dump_reads_json_lines(self) -> None:
        module = load_module()
        transcript = "\n".join(
            [
                "noise",
                'GXTB_QVSZP_GET_COEFFS {"call_index": 2, "qeff": -0.1, "normalization": 1.2, "output_length": 6}',
            ]
        )

        records = module.parse_lldb_qvszp_get_coeffs_dump(transcript)

        self.assertEqual(records[0]["call_index"], 2)
        self.assertEqual(records[0]["qeff"], -0.1)
        self.assertEqual(records[0]["normalization"], 1.2)
        self.assertEqual(records[0]["output_length"], 6)

    def test_parse_lldb_qvszp_get_qeff_dump_reads_json_lines(self) -> None:
        module = load_module()
        transcript = "\n".join(
            [
                "noise",
                'GXTB_QVSZP_GET_QEFF {"call_index": 2, "charge_values": [0.1, -0.2], "coordination_number_values": [1.5, 2.5], "qeff_post_values": [-0.03, 0.31], "return_address_hex": "0x1000"}',
            ]
        )

        records = module.parse_lldb_qvszp_get_qeff_dump(transcript)

        self.assertEqual(records[0]["call_index"], 2)
        self.assertEqual(records[0]["charge_values"], [0.1, -0.2])
        self.assertEqual(records[0]["coordination_number_values"], [1.5, 2.5])
        self.assertEqual(records[0]["qeff_post_values"], [-0.03, 0.31])
        self.assertEqual(records[0]["return_address_hex"], "0x1000")

    def test_parse_lldb_h0_writeback_dump_reads_json_lines(self) -> None:
        module = load_module()
        transcript = "\n".join(
            [
                "noise",
                'GXTB_H0_WRITEBACK {"call_index": 4, "side": "forward", "target_linear_index": 28, "target_row": 4, "target_col": 4, "source_value": 0.6, "scale_factor_text": "0x3ff0000000000000"}',
            ]
        )

        records = module.parse_lldb_h0_writeback_dump(transcript)

        self.assertEqual(records[0]["call_index"], 4)
        self.assertEqual(records[0]["side"], "forward")
        self.assertEqual(records[0]["target_linear_index"], 28)
        self.assertEqual(records[0]["target_row"], 4)
        self.assertEqual(records[0]["target_col"], 4)
        self.assertEqual(records[0]["source_value"], 0.6)

    def test_parse_lldb_mfx_get_kfock_dump_reads_json_lines(self) -> None:
        module = load_module()
        transcript = "\n".join(
            [
                "noise",
                'GXTB_MFX_GET_KFOCK {"call_index": 1, "fock_descriptor_deltas": {"x4": [0.1, -0.2]}, "return_address_hex": "0x1000"}',
            ]
        )

        records = module.parse_lldb_mfx_get_kfock_dump(transcript)

        self.assertEqual(records[0]["call_index"], 1)
        self.assertEqual(records[0]["fock_descriptor_deltas"]["x4"], [0.1, -0.2])
        self.assertEqual(records[0]["return_address_hex"], "0x1000")

    def test_parse_tagged_lldb_dump_sections(self) -> None:
        module = load_module()
        transcript = "\n".join(
            [
                "GXTB_H0_DUMP_DESC stack0 HEADER",
                "0x1000: 0x0000000000002000 0xfffffffffffffff9",
                "0x1010: 0x0000000000000008 0x0000030200000000",
                "GXTB_H0_DUMP_DESC stack0 DOUBLES",
                "0x2000: 1 0 0",
                "0x2018: 0 1 0",
            ]
        )

        descriptors = module.parse_lldb_descriptor_dump(transcript)

        self.assertEqual(descriptors[0]["name"], "stack0")
        self.assertEqual(descriptors[0]["base_address"], 0x2000)
        self.assertEqual(descriptors[0]["header_words"][1], 0xFFFFFFFFFFFFFFF9)
        self.assertEqual(descriptors[0]["first_doubles"], [1.0, 0.0, 0.0, 0.0, 1.0, 0.0])

    def test_parse_molden_shell_map_expands_s_and_p_shells(self) -> None:
        module = load_module()
        molden = "\n".join(
            [
                "[Molden Format]",
                "[Atoms] AU",
                "O 1 8 0.0 0.0 0.0",
                "H 2 1 1.0 0.0 0.0",
                "[GTO]",
                "1 0",
                "s 1 1.00",
                " 1.0 1.0",
                "p 1 1.00",
                " 1.0 1.0",
                "",
                "2 0",
                "s 1 1.00",
                " 1.0 1.0",
                "[MO]",
            ]
        )

        shell_map = module.parse_molden_shell_map(molden)

        self.assertEqual(shell_map["atom_symbols"], ["O", "H"])
        self.assertEqual(shell_map["ao_to_atom"], [0, 0, 0, 0, 1])
        self.assertEqual(shell_map["ao_to_shell"], [0, 1, 1, 1, 2])
        self.assertEqual(shell_map["shell_angular"], ["s", "p", "s"])

    def test_ao_ratio_report_groups_binary_h_over_s_by_shell_pair(self) -> None:
        module = load_module()
        shell_map = {
            "atom_symbols": ["O", "H", "H"],
            "ao_to_atom": [0, 0, 0, 0, 1, 2],
            "ao_to_shell": [0, 1, 1, 1, 2, 3],
            "shell_angular": ["s", "p", "s", "s"],
        }
        overlap = [
            [1.0, 0.0, 0.0, 0.0, 0.50, 0.50],
            [0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0, 0.25, 0.25],
            [0.0, 0.0, 0.0, 1.0, 0.40, -0.40],
            [0.50, 0.0, 0.25, 0.40, 1.0, 0.20],
            [0.50, 0.0, 0.25, -0.40, 0.20, 1.0],
        ]
        hamiltonian = [
            [-0.5, 0.0, 0.0, 0.0, -0.36, -0.36],
            [0.0, -0.4, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, -0.4, 0.0, -0.16, -0.16],
            [0.0, 0.0, 0.0, -0.4, -0.264, 0.264],
            [-0.36, 0.0, -0.16, -0.264, -0.2, -0.13],
            [-0.36, 0.0, -0.16, 0.264, -0.13, -0.2],
        ]

        report = module.ao_ratio_report(overlap, hamiltonian, shell_map)

        self.assertEqual(report["shell_pairs"]["O:s-H:s"]["count"], 2)
        self.assertAlmostEqual(report["shell_pairs"]["O:s-H:s"]["mean_ratio"], -0.72)
        self.assertEqual(report["shell_pairs"]["O:p-H:s"]["count"], 4)
        self.assertAlmostEqual(report["shell_pairs"]["O:p-H:s"]["mean_ratio"], -0.65)
        self.assertEqual(report["shell_pairs"]["H:s-H:s"]["count"], 1)
        self.assertAlmostEqual(report["shell_pairs"]["H:s-H:s"]["mean_ratio"], -0.65)


if __name__ == "__main__":
    unittest.main()
