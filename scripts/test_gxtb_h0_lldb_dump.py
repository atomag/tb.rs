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
        self.assertEqual(
            module.probe_symbol_name("mfx-get-bocorr-kmatrix"),
            "___tblite_exchange_fock_MOD_get_bocorr_kmatrix",
        )

    def test_parse_args_accepts_mfx_get_kfock_internal_snapshot_addresses(self) -> None:
        module = load_module()

        args = module.parse_args(
            [
                "--probe",
                "mfx-get-kfock",
                "--mfx-get-kfock-internal-snapshot-address",
                "0x100353470",
                "--mfx-get-kfock-internal-snapshot-address",
                "0x1003537f0",
            ]
        )

        self.assertEqual(
            args.mfx_get_kfock_internal_snapshot_addresses,
            [0x100353470, 0x1003537F0],
        )

    def test_parse_args_accepts_mfx_get_kfock_shell_scale_callsites(self) -> None:
        module = load_module()

        args = module.parse_args(
            [
                "--probe",
                "mfx-get-kfock",
                "--mfx-get-kfock-shell-scale-callsite",
                "cluster1=0x1000cb8b0",
                "--mfx-get-kfock-shell-scale-callsite",
                "cluster2=0x1000cbbcc",
                "--mfx-get-kfock-shell-scale-callsite",
                "cluster3=0x1000cbcc0",
            ]
        )

        self.assertEqual(
            args.mfx_get_kfock_shell_scale_callsites,
            [
                {"cluster": "cluster1", "address": 0x1000CB8B0},
                {"cluster": "cluster2", "address": 0x1000CBBCC},
                {"cluster": "cluster3", "address": 0x1000CBCC0},
            ],
        )

        with self.assertRaisesRegex(ValueError, "cluster=address"):
            module.parse_mfx_get_kfock_shell_scale_callsite("cluster1:0x1000cb8b0")

        with self.assertRaisesRegex(ValueError, "unsupported get_kfock shell-scale cluster"):
            module.parse_mfx_get_kfock_shell_scale_callsite("cluster4=0x1000cb8b0")

    def test_parse_args_accepts_mfx_get_kfock_atom_hadamard_callsites(self) -> None:
        module = load_module()

        args = module.parse_args(
            [
                "--probe",
                "mfx-get-kfock",
                "--mfx-get-kfock-atom-hadamard-callsite",
                "cluster1=0x1000cb8d8",
                "--mfx-get-kfock-atom-hadamard-callsite",
                "cluster1=0x1000cb8d8,after=0x1000cb8dc",
            ]
        )

        self.assertEqual(
            args.mfx_get_kfock_atom_hadamard_callsites,
            [
                {"cluster": "cluster1", "address": 0x1000CB8D8},
                {
                    "cluster": "cluster1",
                    "address": 0x1000CB8D8,
                    "after_address": 0x1000CB8DC,
                },
            ],
        )

        with self.assertRaisesRegex(ValueError, "cluster=address"):
            module.parse_mfx_get_kfock_atom_hadamard_callsite("cluster1:0x1000cb8d8")

        with self.assertRaisesRegex(ValueError, "unsupported get_kfock atom cluster"):
            module.parse_mfx_get_kfock_atom_hadamard_callsite("cluster2=0x1000cb8d8")

        with self.assertRaisesRegex(ValueError, "atom Hadamard after-callsite address"):
            module.parse_mfx_get_kfock_atom_hadamard_callsite(
                "cluster1=0x1000cb8d8,after=not-an-address"
            )

    def test_parse_args_accepts_mfx_get_kfock_bo_scale_producer_snapshots(self) -> None:
        module = load_module()

        args = module.parse_args(
            [
                "--probe",
                "mfx-get-kfock",
                "--mfx-get-kfock-bo-scale-producer-snapshot",
                "cluster1:atom_x6=0x1000cb850",
            ]
        )

        self.assertEqual(
            args.mfx_get_kfock_bo_scale_producer_snapshots,
            [
                {
                    "cluster": "cluster1",
                    "label": "atom_x6",
                    "object_slot": "AtomBondOrderCorrectionScaleDescriptor",
                    "address": 0x1000CB850,
                }
            ],
        )

        with self.assertRaisesRegex(ValueError, "cluster:label=address"):
            module.parse_mfx_get_kfock_bo_scale_producer_snapshot(
                "cluster1=0x1000cb850"
            )

        with self.assertRaisesRegex(ValueError, "unsupported get_kfock BO scale producer"):
            module.parse_mfx_get_kfock_bo_scale_producer_snapshot(
                "cluster1:unknown=0x1000cb850"
            )

        with self.assertRaisesRegex(ValueError, "BO scale producer snapshot address"):
            module.parse_mfx_get_kfock_bo_scale_producer_snapshot(
                "cluster1:atom_x6=not-an-address"
            )

    def test_parse_args_accepts_mfx_get_bocorr_kmatrix_probe_options(self) -> None:
        module = load_module()

        args = module.parse_args(
            [
                "--probe",
                "mfx-get-bocorr-kmatrix",
                "--mfx-get-bocorr-kmatrix-limit",
                "3",
                "--mfx-get-bocorr-kmatrix-result-offset",
                "0x310",
                "--mfx-get-bocorr-kmatrix-reference-offset",
                "0x2d8",
                "--mfx-get-bocorr-kmatrix-strength-offset",
                "0x388",
                "--mfx-get-bocorr-kmatrix-steepness-offset",
                "0x3e0",
                "--mfx-get-bocorr-kmatrix-width-offset",
                "0x3e8",
                "--mfx-get-bocorr-kmatrix-charge-exchange-scale-offset",
                "0x330",
            ]
        )

        self.assertEqual(args.probe, "mfx-get-bocorr-kmatrix")
        self.assertEqual(args.mfx_get_bocorr_kmatrix_limit, 3)
        self.assertEqual(args.mfx_get_bocorr_kmatrix_result_offset, 0x310)
        self.assertEqual(args.mfx_get_bocorr_kmatrix_reference_offset, 0x2D8)
        self.assertEqual(args.mfx_get_bocorr_kmatrix_strength_offset, 0x388)
        self.assertEqual(args.mfx_get_bocorr_kmatrix_steepness_offset, 0x3E0)
        self.assertEqual(args.mfx_get_bocorr_kmatrix_width_offset, 0x3E8)
        self.assertEqual(
            args.mfx_get_bocorr_kmatrix_charge_exchange_scale_offset, 0x330
        )

    def test_parse_args_accepts_mfx_get_kfock_onsite_hadamard_callsites(self) -> None:
        module = load_module()

        args = module.parse_args(
            [
                "--probe",
                "mfx-get-kfock",
                "--mfx-get-kfock-onsite-hadamard-callsite",
                "cluster1:onsite_fx=0x1000cb908",
                "--mfx-get-kfock-onsite-hadamard-callsite",
                "cluster2:onsite_ri=0x1000cbb4c",
                "--mfx-get-kfock-onsite-hadamard-callsite",
                "cluster3:onsite_fx=0x1000cbd20,after=0x1000cbd24",
            ]
        )

        self.assertEqual(
            args.mfx_get_kfock_onsite_hadamard_callsites,
            [
                {"cluster": "cluster1", "helper": "onsite_fx", "address": 0x1000CB908},
                {"cluster": "cluster2", "helper": "onsite_ri", "address": 0x1000CBB4C},
                {
                    "cluster": "cluster3",
                    "helper": "onsite_fx",
                    "address": 0x1000CBD20,
                    "after_address": 0x1000CBD24,
                },
            ],
        )

        with self.assertRaisesRegex(ValueError, "cluster:helper=address"):
            module.parse_mfx_get_kfock_onsite_hadamard_callsite(
                "cluster1=onsite_fx=0x1000cb908"
            )

        with self.assertRaisesRegex(ValueError, "unsupported get_kfock onsite cluster"):
            module.parse_mfx_get_kfock_onsite_hadamard_callsite(
                "cluster4:onsite_fx=0x1000cb908"
            )

        with self.assertRaisesRegex(ValueError, "unsupported get_kfock onsite helper"):
            module.parse_mfx_get_kfock_onsite_hadamard_callsite(
                "cluster1:shell=0x1000cb8b0"
            )

        with self.assertRaisesRegex(ValueError, "onsite Hadamard after-callsite address"):
            module.parse_mfx_get_kfock_onsite_hadamard_callsite(
                "cluster1:onsite_fx=0x1000cb908,after=not-an-address"
            )

    def test_mfx_get_kfock_capture_builds_curated_density_overlap_cache_fixture(
        self,
    ) -> None:
        module = load_module()
        capture = {
            "schema_version": 1,
            "nao": 2,
            "source": {
                "binary": "/ref/bin/xtb",
                "probe": "mfx-get-kfock",
                "symbol": "___tblite_exchange_fock_MOD_get_kfock",
            },
            "descriptors": [
                {
                    "call_index": 1,
                    "register_descriptors_entry": {},
                    "cache_scan_descriptors_return": {},
                },
                {
                    "call_index": 2,
                    "register_descriptors_entry": {
                        "x3": {"first_doubles": [1.0, 2.0, 3.0, 4.0, 99.0]},
                        "x4": {"first_doubles": [5.0, 6.0, 7.0, 8.0]},
                    },
                    "cache_scan_descriptors_return": {
                        "cache_plus_0x318": {
                            "base_address_hex": "0xaaa0",
                            "offset_hex": "0x318",
                            "first_doubles": [9.0, 10.0, 11.0, 12.0],
                        },
                        "cache_plus_0x328": {
                            "base_address_hex": "0xaaa0",
                            "offset_hex": "0x328",
                            "first_doubles": [9.0, 10.0, 11.0, 12.0],
                        },
                        "cache_plus_0x130": {
                            "base_address_hex": "0xccc0",
                            "base_word_index": 10,
                            "offset_hex": "0x130",
                            "first_doubles": [0.0, 0.125, -0.25, 0.5],
                        },
                        "cache_plus_0x140": {
                            "base_address_hex": "0xccc0",
                            "base_word_index": 8,
                            "offset_hex": "0x140",
                            "first_doubles": [0.0, 0.125, -0.25, 0.5],
                        },
                        "cache_plus_0x158": {
                            "base_address_hex": "0xccc0",
                            "base_word_index": 5,
                            "offset_hex": "0x158",
                            "first_doubles": [0.0, 0.125, -0.25, 0.5],
                        },
                        "cache_plus_0x180": {
                            "base_address_hex": "0xccc0",
                            "base_word_index": 0,
                            "header_words": [52416, 8, 2, 2],
                            "extent_candidates": [8, 2, 2],
                            "offset_hex": "0x180",
                            "first_doubles": [0.0, 0.125, -0.25, 0.5],
                        },
                        "cache_plus_0x1a0": {
                            "base_address_hex": "0xddd0",
                            "base_word_index": 5,
                            "offset_hex": "0x1a0",
                            "first_doubles": [0.75, 0.0, 0.0, -0.125],
                        },
                        "cache_plus_0x1b0": {
                            "base_address_hex": "0xddd0",
                            "base_word_index": 0,
                            "header_words": [56784, 8, 2, 2],
                            "extent_candidates": [8, 2, 2],
                            "offset_hex": "0x1b0",
                            "first_doubles": [0.75, 0.0, 0.0, -0.125],
                        },
                        "cache_plus_0x860": {
                            "base_address_hex": "0x100000001",
                            "offset_hex": "0x860",
                            "first_doubles": [1.0e250, 0.0, 0.0, 0.0],
                        },
                        "cache_plus_0x368": {
                            "base_address_hex": "0xaaa0",
                            "offset_hex": "0x368",
                            "first_doubles": [9.0, 10.0, 11.0, 12.0],
                        },
                        "cache_plus_0x388": {
                            "base_address_hex": "0xbbb0",
                            "offset_hex": "0x388",
                            "first_doubles": [0.25, 0.5, 0.0, 0.0],
                        },
                        "cache_plus_0x398": {
                            "base_address_hex": "0xbbb0",
                            "offset_hex": "0x398",
                            "first_doubles": [0.25, 0.5, 0.0, 0.0],
                        },
                    },
                    "cache_scan_descriptors_entry": {
                        "cache_plus_0x130": {
                            "base_address_hex": "0xccc0",
                            "base_word_index": 10,
                            "offset_hex": "0x130",
                            "first_doubles": [0.0, 0.125, -0.25, 0.5],
                        },
                        "cache_plus_0x140": {
                            "base_address_hex": "0xccc0",
                            "base_word_index": 8,
                            "offset_hex": "0x140",
                            "first_doubles": [0.0, 0.125, -0.25, 0.5],
                        },
                        "cache_plus_0x158": {
                            "base_address_hex": "0xccc0",
                            "base_word_index": 5,
                            "offset_hex": "0x158",
                            "first_doubles": [0.0, 0.125, -0.25, 0.5],
                        },
                        "cache_plus_0x180": {
                            "base_address_hex": "0xccc0",
                            "base_word_index": 0,
                            "offset_hex": "0x180",
                            "first_doubles": [0.0, 0.125, -0.25, 0.5],
                        },
                        "cache_plus_0x1a0": {
                            "base_address_hex": "0xddd0",
                            "base_word_index": 5,
                            "offset_hex": "0x1a0",
                            "first_doubles": [0.75, 0.0, 0.0, -0.125],
                        },
                        "cache_plus_0x1b0": {
                            "base_address_hex": "0xddd0",
                            "base_word_index": 0,
                            "offset_hex": "0x1b0",
                            "first_doubles": [0.75, 0.0, 0.0, -0.125],
                        },
                        "cache_plus_0x860": {
                            "base_address_hex": "0x100000001",
                            "offset_hex": "0x860",
                            "first_doubles": [1.0e250, 0.0, 0.0, 0.0],
                        },
                        "cache_plus_0x368": {
                            "base_address_hex": "0xaaa0",
                            "offset_hex": "0x368",
                            "first_doubles": [0.0, 0.0, 0.0, 0.0],
                        },
                    },
                    "cache_descriptors_return": {
                        "cache_ao_fock_0x3b0": {
                            "first_doubles": [0.25, 0.5, 0.0, 0.0],
                        },
                    },
                    "stack_descriptors_return": {
                        "sp_plus_0x68": {
                            "base_address_hex": "0xbb90",
                            "header_words": [48016, 8, 2, 2],
                            "extent_candidates": [8, 2, 2],
                            "first_doubles": [-1.0, -2.0, -3.0, -4.0, 0.25, 0.5, 0.0, 0.0],
                        },
                    },
                    "stack_descriptor_deltas": {
                        "sp_plus_0x68": [0.0, 0.0, 0.0, 0.0, 0.25, 0.5, 0.0, 0.0],
                    },
                    "internal_snapshots": [
                        {
                            "snapshot_address_hex": "0x1000cc108",
                            "cache_scan_descriptor_deltas_from_entry": {
                                "cache_plus_0x368": [-18.0, 1.0, -4.0, 8.0],
                            },
                        },
                        {
                            "snapshot_address_hex": "0x1000cc134",
                            "cache_scan_descriptor_deltas_from_entry": {
                                "cache_plus_0x368": [9.0, 10.0, 11.0, 12.0],
                            },
                        },
                    ],
                    "shell_scale_callsite_snapshots": [
                        {
                            "cluster": "cluster1",
                            "object_slot": "ShellPairScaleDescriptor",
                            "snapshot_address_hex": "0x1000cb8b0",
                            "shell_scale_arg4_descriptor": {
                                "name": "arg4_shell_scale_x3",
                                "base_address_hex": "0xddd0",
                                "first_doubles": [0.75, 0.0, 0.0, -0.125],
                            },
                            "source_arg5_descriptor": {
                                "name": "arg5_source_x4",
                                "base_address_hex": "0xeee0",
                                "first_doubles": [1.0, 2.0, 3.0, 4.0],
                            },
                        },
                    ],
                    "atom_hadamard_callsite_snapshots": [
                        {
                            "cluster": "cluster1",
                            "phase": "before",
                            "callsite_address_hex": "0x1000cb8d8",
                            "snapshot_address_hex": "0x1000cb8d8",
                            "register_addresses_hex": {"x6": "0xbeef"},
                            "source_register": "x7",
                            "source_descriptor": {
                                "name": "source_x7",
                                "base_address_hex": "0xaaa0",
                                "first_doubles": [1.0, 0.0, 0.0, 2.0],
                            },
                            "scale_register": "x6",
                            "scale_descriptor": {
                                "name": "scale_x6",
                                "base_address_hex": "0xaab0",
                                "header_words": [
                                    43696,
                                    18446744073709551615,
                                    8,
                                    3307124817920,
                                    8,
                                    1,
                                    1,
                                    2,
                                    2,
                                    1,
                                    2,
                                    43680,
                                ],
                                "first_doubles": [0.25, 0.0, 0.0, 0.5],
                            },
                            "target_stack_descriptor": {
                                "name": "sp_plus_0x0",
                                "base_address_hex": "0xaac0",
                                "first_doubles": [0.0, 0.0, 0.0, 0.0],
                            },
                        }
                    ],
                    "bo_scale_producer_snapshots": [
                        {
                            "cluster": "cluster1",
                            "label": "atom_x6",
                            "object_slot": "AtomBondOrderCorrectionScaleDescriptor",
                            "snapshot_address_hex": "0x1000cb2dc",
                            "register_addresses_hex": {
                                "x0": "0xbeef",
                                "x28": "0xbbdf",
                            },
                            "register_descriptors": {
                                "x0": {
                                    "name": "x0",
                                    "base_address_hex": "0xaab0",
                                    "header_words": [
                                        43696,
                                        18446744073709551615,
                                        8,
                                        3307124817920,
                                        8,
                                        1,
                                        1,
                                        2,
                                        2,
                                        1,
                                        2,
                                        43680,
                                    ],
                                    "first_doubles": [0.25, 0.0, 0.0, 0.5],
                                }
                            },
                        }
                    ],
                    "onsite_hadamard_callsite_snapshots": [
                        {
                            "cluster": "cluster2",
                            "helper": "onsite_ri",
                            "snapshot_address_hex": "0x1000cbb4c",
                            "source_register": "x7",
                            "source_descriptor": {
                                "name": "source_x7",
                                "base_address_hex": "0xabc0",
                                "first_doubles": [0.5, 0.0, 0.0, 0.25],
                            },
                            "scale_register": "x6",
                            "scale_descriptor": {
                                "name": "scale_x6",
                                "base_address_hex": "0xdef0",
                                "first_doubles": [0.0, 0.125, 0.0, 0.0],
                            },
                            "secondary_register": "x6",
                            "secondary_descriptor": {
                                "name": "secondary_x6",
                                "base_address_hex": "0xdef0",
                                "first_doubles": [0.0, 0.125, 0.0, 0.0],
                            },
                        },
                    ],
                    "cache_scan_descriptor_deltas": {
                        "cache_plus_0x130": [0.0, 0.0, 0.0, 0.0],
                        "cache_plus_0x140": [0.0, 0.0, 0.0, 0.0],
                        "cache_plus_0x158": [0.0, 0.0, 0.0, 0.0],
                        "cache_plus_0x180": [0.0, 0.0, 0.0, 0.0],
                        "cache_plus_0x1a0": [0.0, 0.0, 0.0, 0.0],
                        "cache_plus_0x1b0": [0.0, 0.0, 0.0, 0.0],
                        "cache_plus_0x860": [0.0, 0.0, 0.0, 0.0],
                        "cache_plus_0x318": [9.0, 10.0, 11.0, 12.0],
                        "cache_plus_0x328": [9.0, 10.0, 11.0, 12.0],
                        "cache_plus_0x368": [9.0, 10.0, 11.0, 12.0],
                        "cache_plus_0x388": [0.25, 0.5, 0.0, 0.0],
                        "cache_plus_0x398": [0.25, 0.5, 0.0, 0.0],
                    },
                },
            ],
        }

        fixture = module.mfx_get_kfock_fixture_from_lldb_capture(
            capture,
            call_index=2,
            fixture_name="water mfx get_kfock call 2 cache_plus_0x368",
        )

        self.assertEqual(fixture["schema_version"], 1)
        self.assertEqual(fixture["name"], "water mfx get_kfock call 2 cache_plus_0x368")
        self.assertEqual(fixture["method"], "g-xTB")
        self.assertEqual(fixture["nao"], 2)
        self.assertEqual(fixture["density"], [[1.0, 2.0], [3.0, 4.0]])
        self.assertEqual(fixture["overlap"], [[5.0, 6.0], [7.0, 8.0]])
        self.assertEqual(fixture["ao_fock_cache"], [[9.0, 10.0], [11.0, 12.0]])
        self.assertEqual(fixture["ao_fock_cache_entry"], [[0.0, 0.0], [0.0, 0.0]])
        self.assertEqual(fixture["ao_fock_cache_delta"], [[9.0, 10.0], [11.0, 12.0]])
        self.assertEqual(
            fixture["ao_fock_cache_before_final_symmetrization"],
            [[-18.0, 1.0], [-4.0, 8.0]],
        )
        self.assertEqual(
            fixture["ao_fock_cache_after_final_symmetrization"],
            [[9.0, 10.0], [11.0, 12.0]],
        )
        self.assertEqual(
            fixture["current_source_candidate_base_prefix"],
            [[0.0, 0.125], [-0.25, 0.5]],
        )
        self.assertEqual(fixture["working_ao_fock_delta"], [[0.25, 0.5], [0.0, 0.0]])
        self.assertEqual(
            fixture["working_ao_fock_delta_stack_window_delta"],
            [[0.25, 0.5], [0.0, 0.0]],
        )
        self.assertEqual(
            fixture["cache_scan"]["ao_fock_cache_aliases"],
            ["cache_plus_0x318", "cache_plus_0x328", "cache_plus_0x368"],
        )
        self.assertEqual(
            fixture["cache_scan"]["ao_fock_cache_base_addresses"],
            ["0xaaa0"],
        )
        self.assertEqual(
            fixture["cache_scan"]["final_symmetrization_pre_snapshot"],
            {
                "snapshot_index": 0,
                "snapshot_address_hex": "0x1000cc108",
                "cache_descriptor_name": "cache_plus_0x368",
                "section": "cache_scan_descriptor_deltas_from_entry",
            },
        )
        self.assertEqual(
            fixture["cache_scan"]["final_symmetrization_post_snapshot"],
            {
                "snapshot_index": 1,
                "snapshot_address_hex": "0x1000cc134",
                "cache_descriptor_name": "cache_plus_0x368",
                "section": "cache_scan_descriptor_deltas_from_entry",
            },
        )
        self.assertEqual(
            fixture["cache_scan"]["post_cluster3_loop_snapshots"],
            [
                {
                    "snapshot_index": 0,
                    "snapshot_address_hex": "0x1000cc108",
                    "cache_descriptor_name": "cache_plus_0x368",
                    "section": "cache_scan_descriptor_deltas_from_entry",
                    "ao_fock_cache_delta": [[-18.0, 1.0], [-4.0, 8.0]],
                }
            ],
        )
        self.assertEqual(
            fixture["cache_scan"]["ao_fock_cache_exact_return_matches"],
            [
                {
                    "section": "cache_scan_descriptors_return",
                    "name": "cache_plus_0x318",
                    "value_offset": 0,
                },
                {
                    "section": "cache_scan_descriptors_return",
                    "name": "cache_plus_0x328",
                    "value_offset": 0,
                },
                {
                    "section": "cache_scan_descriptors_return",
                    "name": "cache_plus_0x368",
                    "value_offset": 0,
                },
            ],
        )
        self.assertEqual(
            fixture["cache_scan"]["ao_fock_cache_exact_delta_matches"],
            [
                {
                    "section": "cache_scan_descriptor_deltas",
                    "name": "cache_plus_0x318",
                    "value_offset": 0,
                },
                {
                    "section": "cache_scan_descriptor_deltas",
                    "name": "cache_plus_0x328",
                    "value_offset": 0,
                },
                {
                    "section": "cache_scan_descriptor_deltas",
                    "name": "cache_plus_0x368",
                    "value_offset": 0,
                },
            ],
        )
        self.assertEqual(
            fixture["cache_scan"]["working_ao_fock_delta_aliases"],
            ["cache_plus_0x388", "cache_plus_0x398"],
        )
        self.assertEqual(
            fixture["cache_scan"]["working_ao_fock_delta_exact_return_matches"],
            [
                {
                    "section": "cache_descriptors_return",
                    "name": "cache_ao_fock_0x3b0",
                    "value_offset": 0,
                },
                {
                    "section": "cache_scan_descriptors_return",
                    "name": "cache_plus_0x388",
                    "value_offset": 0,
                },
                {
                    "section": "cache_scan_descriptors_return",
                    "name": "cache_plus_0x398",
                    "value_offset": 0,
                },
                {
                    "section": "stack_descriptors_return",
                    "name": "sp_plus_0x68",
                    "value_offset": 4,
                },
            ],
        )
        self.assertEqual(
            fixture["cache_scan"]["working_ao_fock_delta_exact_delta_matches"],
            [
                {
                    "section": "cache_scan_descriptor_deltas",
                    "name": "cache_plus_0x388",
                    "value_offset": 0,
                },
                {
                    "section": "cache_scan_descriptor_deltas",
                    "name": "cache_plus_0x398",
                    "value_offset": 0,
                },
                {
                    "section": "stack_descriptor_deltas",
                    "name": "sp_plus_0x68",
                    "value_offset": 4,
                },
            ],
        )
        self.assertEqual(
            fixture["cache_scan"]["working_ao_fock_delta_base_addresses"],
            ["0xbbb0"],
        )
        self.assertEqual(
            fixture["cache_scan"]["current_source_candidate_descriptor"],
            "cache_plus_0x140",
        )
        self.assertEqual(
            fixture["cache_scan"]["current_source_candidate_aliases"],
            [
                "cache_plus_0x130",
                "cache_plus_0x140",
                "cache_plus_0x158",
                "cache_plus_0x180",
            ],
        )
        self.assertEqual(
            fixture["cache_scan"]["current_source_candidate_base_addresses"],
            ["0xccc0"],
        )
        self.assertEqual(
            fixture["cache_scan"]["unchanged_nonzero_base_groups"],
            [
                {
                    "aliases": [
                        "cache_plus_0x130",
                        "cache_plus_0x140",
                        "cache_plus_0x158",
                        "cache_plus_0x180",
                    ],
                    "base_address": "0xccc0",
                    "base_prefix": [[0.0, 0.125], [-0.25, 0.5]],
                    "descriptor_start_alias": "cache_plus_0x180",
                    "descriptor_start_header_words": [52416, 8, 2, 2],
                    "descriptor_start_extent_candidates": [8, 2, 2],
                    "descriptor_start_layout": {
                        "base_address_hex": "0xccc0",
                        "signed_offset": 8,
                        "element_length": 2,
                        "dtype_word": 2,
                        "rank": 0,
                        "type_code": 0,
                        "dimension_triplets": [],
                        "trailing_words": [],
                    },
                    "max_abs": 0.5,
                },
                {
                    "aliases": ["cache_plus_0x1a0", "cache_plus_0x1b0"],
                    "base_address": "0xddd0",
                    "base_prefix": [[0.75, 0.0], [0.0, -0.125]],
                    "descriptor_start_alias": "cache_plus_0x1b0",
                    "descriptor_start_header_words": [56784, 8, 2, 2],
                    "descriptor_start_extent_candidates": [8, 2, 2],
                    "descriptor_start_layout": {
                        "base_address_hex": "0xddd0",
                        "signed_offset": 8,
                        "element_length": 2,
                        "dtype_word": 2,
                        "rank": 0,
                        "type_code": 0,
                        "dimension_triplets": [],
                        "trailing_words": [],
                    },
                    "max_abs": 0.75,
                },
            ],
        )
        self.assertEqual(
            fixture["cache_scan"]["unchanged_square_prefix_base_groups"],
            [],
        )
        self.assertEqual(
            fixture["cache_scan"]["shell_scale_callsite_snapshots"],
            [
                {
                    "cluster": "cluster1",
                    "object_slot": "ShellPairScaleDescriptor",
                    "snapshot_address_hex": "0x1000cb8b0",
                    "shell_scale_arg4_descriptor": {
                        "name": "arg4_shell_scale_x3",
                        "base_address_hex": "0xddd0",
                        "first_doubles": [0.75, 0.0, 0.0, -0.125],
                    },
                    "source_arg5_descriptor": {
                        "name": "arg5_source_x4",
                        "base_address_hex": "0xeee0",
                        "first_doubles": [1.0, 2.0, 3.0, 4.0],
                    },
                }
            ],
        )
        self.assertEqual(
            fixture["cache_scan"]["onsite_hadamard_callsite_snapshots"],
            [
                {
                    "cluster": "cluster2",
                    "helper": "onsite_ri",
                    "snapshot_address_hex": "0x1000cbb4c",
                    "source_register": "x7",
                    "source_descriptor": {
                        "name": "source_x7",
                        "base_address_hex": "0xabc0",
                        "first_doubles": [0.5, 0.0, 0.0, 0.25],
                    },
                    "scale_register": "x6",
                    "scale_descriptor": {
                        "name": "scale_x6",
                        "base_address_hex": "0xdef0",
                        "first_doubles": [0.0, 0.125, 0.0, 0.0],
                    },
                    "secondary_register": "x6",
                    "secondary_descriptor": {
                        "name": "secondary_x6",
                        "base_address_hex": "0xdef0",
                        "first_doubles": [0.0, 0.125, 0.0, 0.0],
                    },
                }
            ],
        )
        self.assertEqual(
            fixture["cache_scan"]["atom_hadamard_callsite_snapshots"],
            [
                {
                    "cluster": "cluster1",
                    "phase": "before",
                    "callsite_address_hex": "0x1000cb8d8",
                    "snapshot_address_hex": "0x1000cb8d8",
                    "register_addresses_hex": {"x6": "0xbeef"},
                    "source_register": "x7",
                    "source_descriptor": {
                        "name": "source_x7",
                        "base_address_hex": "0xaaa0",
                        "first_doubles": [1.0, 0.0, 0.0, 2.0],
                    },
                    "scale_register": "x6",
                    "scale_descriptor": {
                        "name": "scale_x6",
                        "base_address_hex": "0xaab0",
                        "header_words": [
                            43696,
                            18446744073709551615,
                            8,
                            3307124817920,
                            8,
                            1,
                            1,
                            2,
                            2,
                            1,
                            2,
                            43680,
                        ],
                        "layout": {
                            "base_address_hex": "0xaab0",
                            "signed_offset": -1,
                            "element_length": 8,
                            "dtype_word": 3307124817920,
                            "rank": 2,
                            "type_code": 3,
                            "dimension_triplets": [[8, 1, 1], [2, 2, 1]],
                            "trailing_words": [2, 43680],
                        },
                        "first_doubles": [0.25, 0.0, 0.0, 0.5],
                    },
                    "scale_trailing_cache_base_address_hex": "0xaaa0",
                    "scale_trailing_cache_entry_aliases": ["cache_plus_0x368"],
                    "scale_trailing_cache_return_aliases": [
                        "cache_plus_0x318",
                        "cache_plus_0x328",
                        "cache_plus_0x368",
                    ],
                    "scale_trailing_cache_descriptor_name": "cache_plus_0x368",
                    "scale_trailing_cache_entry_prefix": [[0.0, 0.0], [0.0, 0.0]],
                    "scale_trailing_cache_return_prefix": [[9.0, 10.0], [11.0, 12.0]],
                    "target_stack_descriptor": {
                        "name": "sp_plus_0x0",
                        "base_address_hex": "0xaac0",
                        "first_doubles": [0.0, 0.0, 0.0, 0.0],
                    },
                }
            ],
        )
        self.assertEqual(
            fixture["cache_scan"]["bo_scale_producer_snapshots"],
            [
                {
                    "cluster": "cluster1",
                    "label": "atom_x6",
                    "object_slot": "AtomBondOrderCorrectionScaleDescriptor",
                    "snapshot_address_hex": "0x1000cb2dc",
                    "register_addresses_hex": {
                        "x0": "0xbeef",
                        "x28": "0xbbdf",
                    },
                    "register_descriptors": {
                        "x0": {
                            "name": "x0",
                            "base_address_hex": "0xaab0",
                            "header_words": [
                                43696,
                                18446744073709551615,
                                8,
                                3307124817920,
                                8,
                                1,
                                1,
                                2,
                                2,
                                1,
                                2,
                                43680,
                            ],
                            "layout": {
                                "base_address_hex": "0xaab0",
                                "signed_offset": -1,
                                "element_length": 8,
                                "dtype_word": 3307124817920,
                                "rank": 2,
                                "type_code": 3,
                                "dimension_triplets": [[8, 1, 1], [2, 2, 1]],
                                "trailing_words": [2, 43680],
                            },
                            "first_doubles": [0.25, 0.0, 0.0, 0.5],
                        }
                    },
                    "callsite_snapshot_address_hex": "0x1000cb8d8",
                    "callsite_address_hex": "0x1000cb8d8",
                    "callsite_scale_register": "x6",
                    "callsite_scale_address_hex": "0xbeef",
                    "callsite_scale_descriptor": {
                        "name": "scale_x6",
                        "base_address_hex": "0xaab0",
                        "header_words": [
                            43696,
                            18446744073709551615,
                            8,
                            3307124817920,
                            8,
                            1,
                            1,
                            2,
                            2,
                            1,
                            2,
                            43680,
                        ],
                        "layout": {
                            "base_address_hex": "0xaab0",
                            "signed_offset": -1,
                            "element_length": 8,
                            "dtype_word": 3307124817920,
                            "rank": 2,
                            "type_code": 3,
                            "dimension_triplets": [[8, 1, 1], [2, 2, 1]],
                            "trailing_words": [2, 43680],
                        },
                        "first_doubles": [0.25, 0.0, 0.0, 0.5],
                    },
                }
            ],
        )
        self.assertEqual(
            fixture["cache_scan"]["working_ao_fock_delta_source_descriptor"],
            "cache_ao_fock_0x3b0",
        )
        self.assertEqual(
            fixture["cache_scan"]["working_ao_fock_delta_stack_descriptor"],
            {
                "name": "sp_plus_0x68",
                "base_address_hex": "0xbb90",
                "header_words": [48016, 8, 2, 2],
                "extent_candidates": [8, 2, 2],
                "layout": {
                    "base_address_hex": "0xbb90",
                    "signed_offset": 8,
                    "element_length": 2,
                    "dtype_word": 2,
                    "rank": 0,
                    "type_code": 0,
                    "dimension_triplets": [],
                    "trailing_words": [],
                },
                "value_offset": 4,
            },
        )
        self.assertEqual(
            fixture["cache_scan"]["nonzero_delta_descriptors"],
            [
                "cache_plus_0x318",
                "cache_plus_0x328",
                "cache_plus_0x368",
                "cache_plus_0x388",
                "cache_plus_0x398",
            ],
        )
        self.assertEqual(fixture["source"]["probe"], "mfx-get-kfock")
        self.assertEqual(fixture["source"]["call_index"], 2)
        self.assertEqual(fixture["source"]["cache_descriptor_offset"], "0x368")
        self.assertEqual(
            fixture["source"]["note"],
            "Captured at get_kfock return from ARM64 g-xTB. x3 is density, "
            "x4 is overlap, cache+0x368 is the AO Fock cache view that "
            "get_potential_w_overlap later copies into potential.",
        )

    def test_mfx_get_kfock_fixture_can_be_augmented_with_internal_snapshots(
        self,
    ) -> None:
        module = load_module()
        fixture = {
            "nao": 2,
            "source": {
                "call_index": 2,
                "cache_descriptor_name": "cache_plus_0x368",
            },
            "ao_fock_cache_delta": [[9.0, 10.0], [11.0, 12.0]],
            "cache_scan": {
                "working_ao_fock_delta_stack_descriptor": {
                    "name": "sp_plus_0x68",
                    "value_offset": 4,
                },
            },
        }
        capture = {
            "schema_version": 1,
            "nao": 2,
            "descriptors": [
                {
                    "call_index": 2,
                    "internal_snapshots": [
                        {
                            "snapshot_address_hex": "0x1000cbfa8",
                            "cache_scan_descriptor_deltas_from_entry": {
                                "cache_plus_0x368": [1.0, 2.0, 3.0, 4.0],
                            },
                        },
                        {
                            "snapshot_address_hex": "0x1000cc108",
                            "cache_scan_descriptor_deltas_from_entry": {
                                "cache_plus_0x368": [-18.0, 1.0, -4.0, 8.0],
                            },
                        },
                        {
                            "snapshot_address_hex": "0x1000cc134",
                            "cache_scan_descriptor_deltas_from_entry": {
                                "cache_plus_0x368": [9.0, 10.0, 11.0, 12.0],
                            },
                        },
                    ],
                },
            ],
        }

        result = module.augment_mfx_get_kfock_fixture_with_internal_snapshots(
            fixture,
            capture,
        )

        self.assertIs(result, fixture)
        self.assertEqual(
            result["ao_fock_cache_before_final_symmetrization"],
            [[-18.0, 1.0], [-4.0, 8.0]],
        )
        self.assertEqual(
            result["ao_fock_cache_after_final_symmetrization"],
            [[9.0, 10.0], [11.0, 12.0]],
        )
        self.assertEqual(
            result["cache_scan"]["final_symmetrization_pre_snapshot"],
            {
                "snapshot_index": 1,
                "snapshot_address_hex": "0x1000cc108",
                "cache_descriptor_name": "cache_plus_0x368",
                "section": "cache_scan_descriptor_deltas_from_entry",
            },
        )
        self.assertEqual(
            result["cache_scan"]["final_symmetrization_post_snapshot"],
            {
                "snapshot_index": 2,
                "snapshot_address_hex": "0x1000cc134",
                "cache_descriptor_name": "cache_plus_0x368",
                "section": "cache_scan_descriptor_deltas_from_entry",
            },
        )
        self.assertEqual(
            result["cache_scan"]["post_cluster3_loop_snapshots"],
            [
                {
                    "snapshot_index": 0,
                    "snapshot_address_hex": "0x1000cbfa8",
                    "cache_descriptor_name": "cache_plus_0x368",
                    "section": "cache_scan_descriptor_deltas_from_entry",
                    "ao_fock_cache_delta": [[1.0, 2.0], [3.0, 4.0]],
                },
                {
                    "snapshot_index": 1,
                    "snapshot_address_hex": "0x1000cc108",
                    "cache_descriptor_name": "cache_plus_0x368",
                    "section": "cache_scan_descriptor_deltas_from_entry",
                    "ao_fock_cache_delta": [[-18.0, 1.0], [-4.0, 8.0]],
                },
            ],
        )
        self.assertEqual(
            result["cache_scan"]["working_ao_fock_delta_stack_descriptor"],
            {
                "name": "sp_plus_0x68",
                "value_offset": 4,
            },
        )

    def test_mfx_get_kfock_fixture_can_be_augmented_with_post_cluster3_loop_snapshots(
        self,
    ) -> None:
        module = load_module()
        fixture = {
            "nao": 2,
            "source": {
                "call_index": 2,
                "cache_descriptor_name": "cache_plus_0x368",
            },
            "cache_scan": {},
        }
        capture = {
            "schema_version": 1,
            "nao": 2,
            "descriptors": [
                {
                    "call_index": 2,
                    "internal_snapshots": [
                        {
                            "snapshot_address_hex": "0x1000cbfa8",
                            "cache_scan_descriptor_deltas_from_entry": {
                                "cache_plus_0x368": [1.0, 2.0, 3.0, 4.0],
                            },
                        },
                        {
                            "snapshot_address_hex": "0x1000cc0b0",
                            "cache_scan_descriptor_deltas_from_entry": {
                                "cache_plus_0x368": [5.0, 6.0, 7.0, 8.0],
                            },
                        },
                        {
                            "snapshot_address_hex": "0x1000cc134",
                            "cache_scan_descriptor_deltas_from_entry": {
                                "cache_plus_0x368": [9.0, 10.0, 11.0, 12.0],
                            },
                        },
                    ],
                },
            ],
        }

        result = module.augment_mfx_get_kfock_fixture_with_post_cluster3_loop_snapshots(
            fixture,
            capture,
        )

        self.assertIs(result, fixture)
        self.assertEqual(
            result["cache_scan"]["post_cluster3_loop_snapshots"],
            [
                {
                    "snapshot_index": 0,
                    "snapshot_address_hex": "0x1000cbfa8",
                    "cache_descriptor_name": "cache_plus_0x368",
                    "section": "cache_scan_descriptor_deltas_from_entry",
                    "ao_fock_cache_delta": [[1.0, 2.0], [3.0, 4.0]],
                },
                {
                    "snapshot_index": 1,
                    "snapshot_address_hex": "0x1000cc0b0",
                    "cache_descriptor_name": "cache_plus_0x368",
                    "section": "cache_scan_descriptor_deltas_from_entry",
                    "ao_fock_cache_delta": [[5.0, 6.0], [7.0, 8.0]],
                },
            ],
        )

    def test_mfx_get_kfock_fixture_can_be_augmented_with_post_cluster3_loop_operands(
        self,
    ) -> None:
        module = load_module()
        scale_bits = struct.unpack("<Q", struct.pack("<d", 0.5))[0]
        scatter_bits = [
            struct.unpack("<Q", struct.pack("<d", value))[0]
            for value in [0.0, 8.0, -4.0]
        ]
        fixture = {
            "nao": 2,
            "source": {
                "call_index": 2,
                "cache_descriptor_name": "cache_plus_0x368",
            },
            "cache_scan": {},
        }
        capture = {
            "schema_version": 1,
            "nao": 2,
            "descriptors": [
                {
                    "call_index": 2,
                    "internal_snapshots": [
                        {
                            "snapshot_address_hex": "0x1000cc0ac",
                            "register_descriptors": {
                                "x0": {
                                    "base_address_hex": "0x2000",
                                    "first_doubles": [2.0, -4.0],
                                },
                                "x1": {
                                    "base_address_hex": "0x3000",
                                    "first_doubles": [10.0, 20.0],
                                },
                                "x2": {
                                    "header_words": [scale_bits],
                                },
                            },
                            "cache_scan_descriptors": {
                                "cache_plus_0x368": {
                                    "base_address_hex": "0x3000",
                                    "first_doubles": [10.0, 20.0, 30.0, 40.0],
                                },
                            },
                        },
                        {
                            "snapshot_address_hex": "0x1000cc0b0",
                            "cache_scan_descriptors": {
                                "cache_plus_0x368": {
                                    "base_address_hex": "0x3000",
                                    "first_doubles": [11.0, 18.0, 30.0, 40.0],
                                },
                            },
                        },
                        {
                            "snapshot_address_hex": "0x1000cc0e8",
                            "register_addresses_hex": {"x0": "0x4000"},
                            "register_values": {
                                "x2": {"value": 3, "value_hex": "0x3"},
                            },
                            "register_descriptors": {
                                "x0": {"header_words": scatter_bits},
                            },
                            "cache_scan_descriptors": {
                                "cache_plus_0x368": {
                                    "base_address_hex": "0x3000",
                                    "first_doubles": [11.0, 18.0, 30.0, 40.0],
                                },
                            },
                        },
                        {
                            "snapshot_address_hex": "0x1000cc108",
                            "cache_scan_descriptors": {
                                "cache_plus_0x368": {
                                    "base_address_hex": "0x3000",
                                    "first_doubles": [11.0, 18.0, 30.0, 39.0],
                                },
                            },
                        },
                    ],
                },
            ],
        }

        result = module.augment_mfx_get_kfock_fixture_with_post_cluster3_loop_operands(
            fixture,
            capture,
        )

        self.assertIs(result, fixture)
        self.assertEqual(
            result["cache_scan"]["post_cluster3_daxpy_callsite_snapshots"],
            [
                {
                    "before_snapshot_index": 0,
                    "after_snapshot_index": 1,
                    "callsite_address_hex": "0x1000cc0ac",
                    "after_snapshot_address_hex": "0x1000cc0b0",
                    "source_register": "x0",
                    "target_register": "x1",
                    "scale_descriptor_register": "x2",
                    "source_base_address_hex": "0x2000",
                    "target_base_address_hex": "0x3000",
                    "target_value_offset": 0,
                    "scale": 0.5,
                    "source_vector": [2.0, -4.0],
                    "target_before_vector": [10.0, 20.0],
                    "target_after_vector": [11.0, 18.0],
                    "target_delta_vector": [1.0, -2.0],
                },
            ],
        )
        self.assertEqual(
            result["cache_scan"]["post_cluster3_scatter_snapshots"],
            [
                {
                    "before_snapshot_index": 2,
                    "after_snapshot_index": 3,
                    "callsite_address_hex": "0x1000cc0e8",
                    "after_snapshot_address_hex": "0x1000cc108",
                    "source_register": "x0",
                    "target_index_register": "x2",
                    "source_base_address_hex": "0x4000",
                    "source_value_offset": 2,
                    "target_value_offset": 3,
                    "source_value": -4.0,
                    "target_before": 40.0,
                    "target_after": 39.0,
                    "target_delta": -1.0,
                },
            ],
        )

    def test_mfx_get_kfock_fixture_can_be_augmented_with_source_setup_callsite_snapshots(
        self,
    ) -> None:
        module = load_module()
        line1582_values = [0.125, 0.25]
        line2505_values = [0.5, -0.75]
        line1582_source_matrix = [1.0, 8.0, 9.0, 2.0]
        line2505_source_matrix = [1.0, 1.5, 2.0, 2.5]
        line1582_words = [
            struct.unpack("<Q", struct.pack("<d", value))[0]
            for value in line1582_values
        ]
        line2505_words = [
            struct.unpack("<Q", struct.pack("<d", value))[0]
            for value in line2505_values
        ]
        line1582_source_matrix_words = [
            struct.unpack("<Q", struct.pack("<d", value))[0]
            for value in line1582_source_matrix
        ]
        line2505_source_matrix_words = [
            struct.unpack("<Q", struct.pack("<d", value))[0]
            for value in line2505_source_matrix
        ]
        fixture = {
            "nao": 2,
            "source": {
                "call_index": 2,
                "cache_descriptor_name": "cache_plus_0x368",
            },
            "cache_scan": {},
        }
        capture = {
            "schema_version": 1,
            "nao": 2,
            "descriptors": [
                {
                    "call_index": 2,
                    "internal_snapshots": [
                        {
                            "snapshot_address_hex": "0x1000cb4dc",
                            "register_values": {
                                "fp": {"value": 0x1000},
                                "sp": {"value": 0x0FF0},
                            },
                            "register_descriptors": {
                                "x7": {
                                    "base_address_hex": "0x7000",
                                    "first_doubles": [1.0, 2.0],
                                },
                            },
                            "stack_values": {
                                "sp_plus_0x0": {
                                    "value": 0x8000,
                                    "value_hex": "0x8000",
                                },
                                "sp_plus_0x8": {"value": 2, "value_hex": "0x2"},
                                "sp_plus_0x2f0": {
                                    "value": 0x7000,
                                    "value_hex": "0x7000",
                                },
                                "sp_plus_0x2f8": {
                                    "value": 0xFFFF_FFFF_FFFF_FFFF,
                                    "value_hex": "0xffffffffffffffff",
                                },
                                "sp_plus_0x370": {
                                    "value": 0x7100,
                                    "value_hex": "0x7100",
                                },
                                "sp_plus_0x378": {
                                    "value": 0xFFFF_FFFF_FFFF_FFFD,
                                    "value_hex": "0xfffffffffffffffd",
                                },
                                "sp_plus_0x3b0": {"value": 2, "value_hex": "0x2"},
                            },
                            "stack_descriptors": {
                                "sp_plus_0x0": {"header_words": [0, 0]},
                                "sp_plus_0x370": {
                                    "header_words": line1582_source_matrix_words,
                                },
                            },
                        },
                        {
                            "snapshot_address_hex": "0x1000cb4e0",
                            "stack_values": {
                                "sp_plus_0x0": {
                                    "value": 0x8000,
                                    "value_hex": "0x8000",
                                },
                                "sp_plus_0x8": {"value": 2, "value_hex": "0x2"},
                            },
                            "stack_descriptors": {
                                "sp_plus_0x0": {"header_words": line1582_words},
                            },
                        },
                        {
                            "snapshot_address_hex": "0x1000cb728",
                            "register_values": {
                                "fp": {"value": 0x1000},
                                "sp": {"value": 0x0FF0},
                            },
                            "register_descriptors": {
                                "x7": {
                                    "base_address_hex": "0x9000",
                                    "first_doubles": [3.0, 4.0],
                                },
                            },
                            "stack_values": {
                                "sp_plus_0x0": {
                                    "value": 0xA000,
                                    "value_hex": "0xa000",
                                },
                                "sp_plus_0x8": {"value": 2, "value_hex": "0x2"},
                                "sp_plus_0xd0": {
                                    "value": 0x9100,
                                    "value_hex": "0x9100",
                                },
                                "sp_plus_0x330": {
                                    "value": 0x9000,
                                    "value_hex": "0x9000",
                                },
                            },
                            "stack_descriptors": {
                                "sp_plus_0x0": {"header_words": [0, 0]},
                                "sp_plus_0xd0": {
                                    "header_words": line2505_source_matrix_words,
                                },
                            },
                        },
                        {
                            "snapshot_address_hex": "0x1000cb72c",
                            "stack_values": {
                                "sp_plus_0x0": {
                                    "value": 0xA000,
                                    "value_hex": "0xa000",
                                },
                                "sp_plus_0x8": {"value": 2, "value_hex": "0x2"},
                            },
                            "stack_descriptors": {
                                "sp_plus_0x0": {"header_words": line2505_words},
                            },
                        },
                    ],
                },
            ],
        }

        result = module.augment_mfx_get_kfock_fixture_with_source_setup_callsite_snapshots(
            fixture,
            capture,
        )

        self.assertIs(result, fixture)
        self.assertEqual(
            result["cache_scan"]["source_setup_callsite_snapshots"],
            [
                {
                    "before_snapshot_index": 0,
                    "after_snapshot_index": 1,
                    "source_line": 1582,
                    "kind": "onsite_fx_symv",
                    "callsite_address_hex": "0x1000cb4dc",
                    "after_snapshot_address_hex": "0x1000cb4e0",
                    "source_stack_name": "iStack_860",
                    "target_stack_name": "iStack_580",
                    "source_register": "x7",
                    "source_base_address_hex": "0x7000",
                    "source_vector": [1.0, 2.0],
                    "producer_kind": "raw_matrix_diagonal_copy",
                    "producer_source_frame_slot": "fp_plus_0x360",
                    "producer_source_stack_slot": "sp_plus_0x370",
                    "producer_source_base_address_hex": "0x7100",
                    "producer_source_offset": -3,
                    "producer_source_stride": 2,
                    "producer_target_frame_slot": "fp_plus_0x2e0",
                    "producer_target_stack_slot": "sp_plus_0x2f0",
                    "producer_target_base_address_hex": "0x7000",
                    "producer_target_offset": -1,
                    "producer_selected_offsets": [0, 3],
                    "producer_matrix": [[1.0, 8.0], [9.0, 2.0]],
                    "source_vector_from_producer": [1.0, 2.0],
                    "target_stack_slot": "sp_plus_0x0",
                    "target_base_address_hex": "0x8000",
                    "target_value_count": 2,
                    "target_before_vector": [0.0, 0.0],
                    "target_after_vector": line1582_values,
                    "target_delta_vector": line1582_values,
                },
                {
                    "before_snapshot_index": 2,
                    "after_snapshot_index": 3,
                    "source_line": 2505,
                    "kind": "onsite_fx_symv",
                    "callsite_address_hex": "0x1000cb728",
                    "after_snapshot_address_hex": "0x1000cb72c",
                    "source_stack_name": "iStack_8c0",
                    "target_stack_name": "iStack_5e0",
                    "source_register": "x7",
                    "source_base_address_hex": "0x9000",
                    "source_vector": [3.0, 4.0],
                    "producer_kind": "raw_matrix_column_sum",
                    "producer_source_frame_slot": "fp_plus_0xc0",
                    "producer_source_stack_slot": "sp_plus_0xd0",
                    "producer_source_base_address_hex": "0x9100",
                    "producer_target_frame_slot": "fp_plus_0x320",
                    "producer_target_stack_slot": "sp_plus_0x330",
                    "producer_target_base_address_hex": "0x9000",
                    "producer_matrix": [[1.0, 1.5], [2.0, 2.5]],
                    "source_vector_from_producer": [3.0, 4.0],
                    "target_stack_slot": "sp_plus_0x0",
                    "target_base_address_hex": "0xa000",
                    "target_value_count": 2,
                    "target_before_vector": [0.0, 0.0],
                    "target_after_vector": line2505_values,
                    "target_delta_vector": line2505_values,
                },
            ],
        )

    def test_mfx_get_kfock_unchanged_square_prefix_groups_preserve_non_ao_layout_sources(
        self,
    ) -> None:
        module = load_module()
        selected = {
            "cache_scan_descriptor_deltas": {
                "cache_plus_0x20": [0.0, 0.0, 0.0, 0.0, None],
                "cache_plus_0x30": [0.0, 0.0, 0.0, 0.0, None],
                "cache_plus_0x40": [0.0, 0.0, 0.0, 0.0],
                "cache_plus_0x48": [0.0, 0.0, 0.0, 0.0],
                "cache_plus_0x50": [0.0, 0.0, 0.0, 0.0],
            },
        }
        stable_prefix = [1.0, 0.25, 0.25, 2.0, float("nan"), 99.0, 99.0, 99.0, 99.0]
        noisy_prefix = [1.0e250, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        bogus_prefix = [1.0e-200, 2.0e-200, 3.0e-200, 4.0e-200, 0.0, 0.0, 0.0, 0.0, 0.0]
        cache_descriptors = {
            "cache_plus_0x20": {
                "base_address_hex": "0x1230",
                "base_word_index": 5,
                "offset_hex": "0x20",
                "first_doubles": stable_prefix,
            },
            "cache_plus_0x30": {
                "base_address_hex": "0x1230",
                "base_word_index": 0,
                "header_words": [
                    4656,
                    18446744073709551615,
                    8,
                    3307124817920,
                    8,
                    1,
                    1,
                    2,
                    2,
                    1,
                ],
                "extent_candidates": [8, 2, 2],
                "offset_hex": "0x30",
                "first_doubles": stable_prefix,
            },
            "cache_plus_0x40": {
                "base_address_hex": "0x4560",
                "base_word_index": 0,
                "header_words": [
                    17760,
                    18446744073709551615,
                    8,
                    3307124817920,
                    8,
                    1,
                    1,
                    2,
                    2,
                    1,
                ],
                "extent_candidates": [8, 2, 2],
                "offset_hex": "0x40",
                "first_doubles": noisy_prefix,
            },
            "cache_plus_0x48": {
                "base_address_hex": "0x100000001",
                "base_word_index": 5,
                "offset_hex": "0x48",
                "first_doubles": bogus_prefix,
            },
            "cache_plus_0x50": {
                "base_address_hex": "0x100000001",
                "base_word_index": 0,
                "header_words": [
                    4294967297,
                    1,
                    4327562720,
                    18446744073709551613,
                    40,
                    5506148073472,
                    40,
                    1,
                    1,
                    2,
                    2,
                    1,
                ],
                "extent_candidates": [1, 40, 40, 1, 1, 2, 2, 1],
                "offset_hex": "0x50",
                "first_doubles": bogus_prefix,
            },
        }

        groups = module._mfx_get_kfock_unchanged_nonzero_square_prefix_base_groups(
            selected,
            cache_descriptors,
            cache_descriptors,
            3,
            excluded_base_addresses={"0x9990"},
        )

        self.assertEqual(
            groups,
            [
                {
                    "aliases": ["cache_plus_0x20", "cache_plus_0x30"],
                    "base_address": "0x1230",
                    "descriptor_start_alias": "cache_plus_0x30",
                    "descriptor_start_extent_candidates": [8, 2, 2],
                    "descriptor_start_header_words": [
                        4656,
                        18446744073709551615,
                        8,
                        3307124817920,
                        8,
                        1,
                        1,
                        2,
                        2,
                        1,
                    ],
                    "descriptor_start_layout": {
                        "base_address_hex": "0x1230",
                        "signed_offset": -1,
                        "element_length": 8,
                        "dtype_word": 3307124817920,
                        "rank": 2,
                        "type_code": 3,
                        "dimension_triplets": [[8, 1, 1], [2, 2, 1]],
                        "trailing_words": [],
                    },
                    "max_abs": 2.0,
                    "square_dimension": 2,
                    "square_prefix": [[1.0, 0.25], [0.25, 2.0]],
                },
            ],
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

    def test_build_lldb_mfx_get_kfock_commands_can_hook_shell_scale_callsites(self) -> None:
        module = load_module()

        commands = module.build_lldb_mfx_get_kfock_commands(
            symbol_address=0x1000CAAC0,
            xtb_share=Path("/share/xtb"),
            xyz=Path("/fixtures/water.xyz"),
            double_count=64,
            descriptor_words=12,
            capture_limit=2,
            stack_slots=16,
            cache_scan_bytes=0x600,
            shell_scale_callsites=[
                {"cluster": "cluster1", "address": 0x1000CB8B0},
                {"cluster": "cluster2", "address": 0x1000CBBCC},
                {"cluster": "cluster3", "address": 0x1000CBCC0},
            ],
        )

        text = "\n".join(commands)
        self.assertIn("mfx_get_kfock_shell_scale_callsites =", text)
        self.assertIn("cluster1", text)
        self.assertIn("cluster2", text)
        self.assertIn("cluster3", text)
        self.assertIn("0x1000cb8b0", text)
        self.assertIn("0x1000cbbcc", text)
        self.assertIn("0x1000cbcc0", text)
        self.assertIn("gxtb_mfx_get_kfock_shell_scale_callsite", text)
        self.assertIn('"shell_scale_callsite_snapshots"', text)
        self.assertIn('"shell_scale_arg4_descriptor"', text)
        self.assertIn('"source_arg5_descriptor"', text)

        entry_command_index = commands.index("script gxtb_mfx_get_kfock_entry()")
        entry_done_index = commands.index("DONE", entry_command_index)
        first_callsite_index = commands.index("breakpoint set --address 0x1000cb8b0")
        self.assertGreater(first_callsite_index, entry_done_index)
        self.assertEqual(commands[first_callsite_index + 1], "breakpoint command add 3")
        self.assertEqual(
            commands[first_callsite_index + 2],
            "script gxtb_mfx_get_kfock_shell_scale_callsite('cluster1', 0x1000cb8b0)",
        )
        self.assertEqual(commands[first_callsite_index + 3], "continue")
        self.assertEqual(commands[first_callsite_index + 4], "DONE")

    def test_build_lldb_mfx_get_kfock_commands_can_hook_atom_hadamard_callsites(self) -> None:
        module = load_module()

        commands = module.build_lldb_mfx_get_kfock_commands(
            symbol_address=0x1000CAAC0,
            xtb_share=Path("/share/xtb"),
            xyz=Path("/fixtures/water.xyz"),
            double_count=64,
            descriptor_words=12,
            capture_limit=2,
            stack_slots=16,
            cache_scan_bytes=0x600,
            atom_hadamard_callsites=[
                {
                    "cluster": "cluster1",
                    "address": 0x1000CB8D8,
                    "after_address": 0x1000CB8DC,
                },
            ],
        )

        text = "\n".join(commands)
        self.assertIn("mfx_get_kfock_atom_hadamard_callsites =", text)
        self.assertIn("cluster1", text)
        self.assertIn("0x1000cb8d8", text)
        self.assertIn("0x1000cb8dc", text)
        self.assertIn("gxtb_mfx_get_kfock_atom_hadamard_callsite", text)
        self.assertIn("gxtb_mfx_get_kfock_atom_hadamard_after_callsite", text)
        self.assertIn('"atom_hadamard_callsite_snapshots"', text)
        self.assertIn('"source_register"', text)
        self.assertIn('"source_descriptor"', text)
        self.assertIn('"scale_descriptor"', text)
        self.assertIn('"target_stack_descriptor"', text)
        self.assertIn("def gxtb_descriptor_layout", text)
        self.assertIn('record["layout"] = gxtb_descriptor_layout(words)', text)

        entry_command_index = commands.index("script gxtb_mfx_get_kfock_entry()")
        entry_done_index = commands.index("DONE", entry_command_index)
        before_callsite_index = commands.index("breakpoint set --address 0x1000cb8d8")
        self.assertGreater(before_callsite_index, entry_done_index)
        self.assertEqual(commands[before_callsite_index + 1], "breakpoint command add 3")
        self.assertEqual(
            commands[before_callsite_index + 2],
            "script gxtb_mfx_get_kfock_atom_hadamard_callsite('cluster1', 0x1000cb8d8)",
        )
        self.assertEqual(commands[before_callsite_index + 3], "continue")
        self.assertEqual(commands[before_callsite_index + 4], "DONE")

        after_callsite_index = commands.index("breakpoint set --address 0x1000cb8dc")
        self.assertGreater(after_callsite_index, before_callsite_index)
        self.assertEqual(commands[after_callsite_index + 1], "breakpoint command add 4")
        self.assertEqual(
            commands[after_callsite_index + 2],
            "script gxtb_mfx_get_kfock_atom_hadamard_after_callsite('cluster1', 0x1000cb8d8, 0x1000cb8dc)",
        )
        self.assertEqual(commands[after_callsite_index + 3], "continue")
        self.assertEqual(commands[after_callsite_index + 4], "DONE")

    def test_build_lldb_mfx_get_kfock_commands_can_hook_bo_scale_producer_snapshots(self) -> None:
        module = load_module()

        commands = module.build_lldb_mfx_get_kfock_commands(
            symbol_address=0x1000CAAC0,
            xtb_share=Path("/share/xtb"),
            xyz=Path("/fixtures/water.xyz"),
            double_count=64,
            descriptor_words=12,
            capture_limit=2,
            stack_slots=16,
            cache_scan_bytes=0x600,
            bo_scale_producer_snapshots=[
                {
                    "cluster": "cluster1",
                    "label": "atom_x6",
                    "address": 0x1000CB850,
                },
            ],
        )

        text = "\n".join(commands)
        self.assertIn("mfx_get_kfock_bo_scale_producer_snapshots =", text)
        self.assertIn('"bo_scale_producer_snapshots"', text)
        self.assertIn("gxtb_mfx_get_kfock_bo_scale_producer_snapshot", text)
        self.assertIn('"register_descriptors"', text)
        self.assertIn('"stack_descriptors"', text)
        self.assertIn('"cache_scan_descriptors"', text)
        self.assertIn('"object_slot"', text)
        self.assertIn(
            'register_names = ["x0", "x1", "x2", "x3", "x4", "x5", "x6", "x7", "x28"]',
            text,
        )
        self.assertIn("atom_x6", text)
        self.assertIn("0x1000cb850", text)

        entry_command_index = commands.index("script gxtb_mfx_get_kfock_entry()")
        entry_done_index = commands.index("DONE", entry_command_index)
        snapshot_index = commands.index("breakpoint set --address 0x1000cb850")
        self.assertGreater(snapshot_index, entry_done_index)
        self.assertEqual(commands[snapshot_index + 1], "breakpoint command add 3")
        self.assertEqual(
            commands[snapshot_index + 2],
            "script gxtb_mfx_get_kfock_bo_scale_producer_snapshot('cluster1', 'atom_x6', 'AtomBondOrderCorrectionScaleDescriptor', 0x1000cb850)",
        )
        self.assertEqual(commands[snapshot_index + 3], "continue")
        self.assertEqual(commands[snapshot_index + 4], "DONE")

    def test_build_lldb_mfx_get_bocorr_kmatrix_commands_capture_finite_inputs(self) -> None:
        module = load_module()

        commands = module.build_lldb_mfx_get_bocorr_kmatrix_commands(
            symbol_address=0x1000CD520,
            xtb_share=Path("/share/xtb"),
            xyz=Path("/fixtures/water.xyz"),
            double_count=64,
            descriptor_words=12,
            capture_limit=2,
            result_descriptor_offset=0x310,
            reference_descriptor_offset=0x2D8,
            strength_descriptor_offset=0x388,
            steepness_scalar_offset=0x3E0,
            width_descriptor_offset=0x3E8,
            charge_exchange_scale_descriptor_offset=0x330,
        )

        text = "\n".join(commands)
        self.assertIn("GXTB_MFX_GET_BOCORR_KMATRIX", text)
        self.assertIn("gxtb_mfx_get_bocorr_kmatrix_entry", text)
        self.assertIn("gxtb_mfx_get_bocorr_kmatrix_return", text)
        self.assertIn('"positions_arg2"', text)
        self.assertIn('"reference_distance_object_plus_0x2d8"', text)
        self.assertIn('"strength_object_plus_0x388"', text)
        self.assertIn('"steepness_object_plus_0x3e0"', text)
        self.assertIn('"width_object_plus_0x3e8"', text)
        self.assertIn('"charge_exchange_scale_object_plus_0x330"', text)
        self.assertIn('"result_arg3_plus_0x310"', text)
        self.assertIn('"object_descriptor_scan"', text)
        self.assertIn('"object_scalar_doubles"', text)
        self.assertIn("gxtb_object_descriptor_scan", text)
        self.assertIn("gxtb_descriptor_layout", text)
        self.assertIn("object_scan_start = 0x280", text)
        self.assertIn('"branch"', text)
        self.assertIn('"result_descriptor_delta"', text)

        entry_command_index = commands.index(
            "script gxtb_mfx_get_bocorr_kmatrix_entry()"
        )
        self.assertEqual(commands[entry_command_index + 1], "continue")

    def test_build_lldb_mfx_get_kfock_commands_can_hook_onsite_hadamard_callsites(self) -> None:
        module = load_module()

        commands = module.build_lldb_mfx_get_kfock_commands(
            symbol_address=0x1000CAAC0,
            xtb_share=Path("/share/xtb"),
            xyz=Path("/fixtures/water.xyz"),
            double_count=64,
            descriptor_words=12,
            capture_limit=2,
            stack_slots=16,
            cache_scan_bytes=0x600,
            onsite_hadamard_callsites=[
                {"cluster": "cluster1", "helper": "onsite_fx", "address": 0x1000CB908},
                {
                    "cluster": "cluster2",
                    "helper": "onsite_ri",
                    "address": 0x1000CBB4C,
                    "after_address": 0x1000CBB50,
                },
            ],
        )

        text = "\n".join(commands)
        self.assertIn("mfx_get_kfock_onsite_hadamard_callsites =", text)
        self.assertIn("cluster1", text)
        self.assertIn("cluster2", text)
        self.assertIn("onsite_fx", text)
        self.assertIn("onsite_ri", text)
        self.assertIn("0x1000cb908", text)
        self.assertIn("0x1000cbb4c", text)
        self.assertIn("0x1000cbb50", text)
        self.assertIn("gxtb_mfx_get_kfock_onsite_hadamard_callsite", text)
        self.assertIn("gxtb_mfx_get_kfock_onsite_hadamard_after_callsite", text)
        self.assertIn('"onsite_hadamard_callsite_snapshots"', text)
        self.assertIn('"source_register"', text)
        self.assertIn('"source_descriptor"', text)
        self.assertIn('"scale_descriptor"', text)
        self.assertIn('"secondary_register"', text)
        self.assertIn('"secondary_descriptor"', text)

        entry_command_index = commands.index("script gxtb_mfx_get_kfock_entry()")
        entry_done_index = commands.index("DONE", entry_command_index)
        first_callsite_index = commands.index("breakpoint set --address 0x1000cb908")
        self.assertGreater(first_callsite_index, entry_done_index)
        self.assertEqual(commands[first_callsite_index + 1], "breakpoint command add 3")
        self.assertEqual(
            commands[first_callsite_index + 2],
            "script gxtb_mfx_get_kfock_onsite_hadamard_callsite('cluster1', 'onsite_fx', 0x1000cb908)",
        )
        self.assertEqual(commands[first_callsite_index + 3], "continue")
        self.assertEqual(commands[first_callsite_index + 4], "DONE")

        after_callsite_index = commands.index("breakpoint set --address 0x1000cbb50")
        self.assertGreater(after_callsite_index, first_callsite_index)
        self.assertEqual(commands[after_callsite_index + 1], "breakpoint command add 5")
        self.assertEqual(
            commands[after_callsite_index + 2],
            "script gxtb_mfx_get_kfock_onsite_hadamard_after_callsite('cluster2', 'onsite_ri', 0x1000cbb4c, 0x1000cbb50)",
        )
        self.assertEqual(commands[after_callsite_index + 3], "continue")
        self.assertEqual(commands[after_callsite_index + 4], "DONE")

    def test_build_lldb_mfx_get_kfock_commands_can_hook_internal_snapshots(self) -> None:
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
            internal_snapshot_addresses=[0x100353470, 0x1003537F0],
        )

        text = "\n".join(commands)
        self.assertIn("mfx_get_kfock_internal_snapshot_addresses = [0x100353470, 0x1003537f0]", text)
        self.assertIn("breakpoint set --address 0x100353470", text)
        self.assertIn("breakpoint set --address 0x1003537f0", text)
        self.assertIn("script gxtb_mfx_get_kfock_internal_snapshot(0x100353470)", text)
        self.assertIn("script gxtb_mfx_get_kfock_internal_snapshot(0x1003537f0)", text)
        self.assertIn('"internal_snapshots"', text)
        self.assertIn('"cache_scan_descriptor_deltas_from_entry"', text)
        self.assertIn('"register_values"', text)
        entry_command_index = commands.index("script gxtb_mfx_get_kfock_entry()")
        entry_done_index = commands.index("DONE", entry_command_index)
        first_internal_index = commands.index("breakpoint set --address 0x100353470")
        self.assertGreater(first_internal_index, entry_done_index)
        self.assertEqual(commands[first_internal_index + 1], "breakpoint command add 3")
        self.assertEqual(
            commands[first_internal_index + 2],
            "script gxtb_mfx_get_kfock_internal_snapshot(0x100353470)",
        )
        self.assertEqual(commands[first_internal_index + 3], "continue")
        self.assertEqual(commands[first_internal_index + 4], "DONE")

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

    def test_parse_lldb_mfx_get_bocorr_kmatrix_dump_reads_json_lines(self) -> None:
        module = load_module()
        transcript = "\n".join(
            [
                "noise",
                'GXTB_MFX_GET_BOCORR_KMATRIX {"call_index": 1, "branch": "finite", "result_descriptor_delta": [0.0, -0.01], "return_address_hex": "0x2000"}',
            ]
        )

        records = module.parse_lldb_mfx_get_bocorr_kmatrix_dump(transcript)

        self.assertEqual(records[0]["call_index"], 1)
        self.assertEqual(records[0]["branch"], "finite")
        self.assertEqual(records[0]["result_descriptor_delta"], [0.0, -0.01])
        self.assertEqual(records[0]["return_address_hex"], "0x2000")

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
