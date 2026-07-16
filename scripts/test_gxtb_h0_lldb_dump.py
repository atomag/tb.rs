#!/usr/bin/env python3
"""Tests for the g-xTB H0 LLDB dump helper."""

from __future__ import annotations

import importlib.util
import hashlib
import json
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
    def test_xyz_atomic_numbers_preserve_geometry_order(self) -> None:
        module = load_module()
        with tempfile.TemporaryDirectory() as tmp:
            xyz = Path(tmp) / "so2.xyz"
            xyz.write_text(
                "3\nSO2\nS 0 0 0\nO 1 0 0\nO -1 0 0\n",
                encoding="utf-8",
            )

            self.assertEqual(module._xyz_atomic_numbers(xyz), [16, 8, 8])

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

    def test_scf_get_density_probe_maps_to_native_macrocycle_symbol(self) -> None:
        module = load_module()

        self.assertEqual(
            module.probe_symbol_name("scf-get-density"),
            "___tblite_scf_diag_MOD_get_density",
        )

    def test_parse_lldb_scf_get_density_dump_reads_tagged_records(self) -> None:
        module = load_module()
        transcript = "\n".join(
            [
                "noise",
                'GXTB_SCF_GET_DENSITY {"call_index": 1, "solve_fock": [1.0, 2.0]}',
            ]
        )

        self.assertEqual(
            module.parse_lldb_scf_get_density_dump(transcript),
            [{"call_index": 1, "solve_fock": [1.0, 2.0]}],
        )

    def test_build_lldb_scf_get_density_commands_captures_fock_and_overlap(self) -> None:
        module = load_module()

        commands = module.build_lldb_scf_get_density_commands(
            symbol_address=0x10014BFC0,
            xtb_share=Path("/tmp/share"),
            xyz=Path("/tmp/water.xyz"),
            double_count=36,
            descriptor_words=12,
            capture_limit=1,
            charge=1,
            unpaired=1,
        )
        joined = "\n".join(commands)

        self.assertIn("GXTB_SCF_GET_DENSITY", joined)
        self.assertIn('"x1", gxtb_register_u64(frame, "x1")', joined)
        self.assertIn('"x2", gxtb_register_u64(frame, "x2")', joined)
        self.assertIn('"x5", gxtb_register_u64(frame, "x5")', joined)
        self.assertIn("0x10014bfc0", joined)
        self.assertIn("descriptor_words = 14", joined)
        self.assertIn("shape = gxtb_descriptor_shape(words)", joined)
        self.assertIn('"value_count": value_count', joined)
        self.assertIn("--chrg 1 --uhf 1", joined)

    def test_build_lldb_scf_get_density_commands_omits_unspecified_state_flags(self) -> None:
        module = load_module()
        commands = module.build_lldb_scf_get_density_commands(
            symbol_address=0x10014BFC0,
            xtb_share=Path("/tmp/share"),
            xyz=Path("/tmp/water.xyz"),
            double_count=36,
            descriptor_words=14,
            capture_limit=1,
            charge=None,
            unpaired=None,
        )

        run_command = next(command for command in commands if command.startswith("run "))
        self.assertNotIn("--chrg", run_command)
        self.assertNotIn("--uhf", run_command)

    def test_build_lldb_scf_get_density_commands_preserves_explicit_zero_state_flags(self) -> None:
        module = load_module()
        commands = module.build_lldb_scf_get_density_commands(
            symbol_address=0x10014BFC0,
            xtb_share=Path("/tmp/share"),
            xyz=Path("/tmp/so2.xyz"),
            double_count=578,
            descriptor_words=14,
            capture_limit=1,
            charge=0,
            unpaired=0,
        )

        run_command = next(command for command in commands if command.startswith("run "))
        self.assertIn("--chrg 0 --uhf 0", run_command)

    def test_parse_args_accepts_scf_get_density_restart_capture(self) -> None:
        module = load_module()

        args = module.parse_args(
            [
                "--probe",
                "scf-get-density",
                "--restart",
                "/tmp/xtbrestart",
                "--scf-get-density-limit",
                "1",
                "--scf-get-density-curate-call-index",
                "2",
                "--charge",
                "1",
                "--unpaired",
                "1",
            ]
        )

        self.assertEqual(args.probe, "scf-get-density")
        self.assertEqual(args.restart, Path("/tmp/xtbrestart"))
        self.assertEqual(args.scf_get_density_limit, 1)
        self.assertEqual(args.scf_get_density_curate_call_index, 2)
        self.assertEqual(args.charge, 1)
        self.assertEqual(args.unpaired, 1)

    def test_curate_restricted_scf_solve_fock_fixture(self) -> None:
        module = load_module()
        rank2_dtype = (3 << 40) | (2 << 32)
        rank3_dtype = (3 << 40) | (3 << 32)
        capture = {
            "schema_version": 1,
            "nao": 2,
            "source": {
                "probe": "scf-get-density",
                "binary": "/tmp/xtb",
                "xyz": "/tmp/water.xyz",
                "restart": "/tmp/xtbrestart",
            },
            "descriptors": [
                {
                    "call_index": 2,
                    "solve_fock_descriptor": {
                        "header_words": [
                            0x1000,
                            (1 << 64) - 7,
                            8,
                            rank3_dtype,
                            8,
                            1,
                            1,
                            2,
                            2,
                            1,
                            2,
                            4,
                            1,
                            1,
                        ],
                        "first_doubles": [1.0, 0.25, 0.25, 2.0],
                    },
                    "overlap_descriptor": {
                        "header_words": [
                            0x2000,
                            (1 << 64) - 3,
                            8,
                            rank2_dtype,
                            8,
                            1,
                            1,
                            2,
                            2,
                            1,
                            2,
                        ],
                        "first_doubles": [1.0, 0.1, 0.1, 1.0],
                    },
                    "density_descriptor": {
                        "header_words": [
                            0x3000,
                            (1 << 64) - 7,
                            8,
                            rank3_dtype,
                            8,
                            1,
                            1,
                            2,
                            2,
                            1,
                            2,
                            4,
                            1,
                            1,
                        ],
                        "first_doubles": [0.8, 0.2, 0.2, 0.7],
                    },
                }
            ],
        }

        fixture = module.scf_solve_fock_fixture_from_lldb_capture(
            capture,
            call_index=2,
            fixture_name="water accepted-density solve Fock",
        )

        self.assertEqual(fixture["nao"], 2)
        self.assertEqual(fixture["nspin"], 1)
        self.assertEqual(fixture["descriptors"][0]["solve_fock_shape"], [2, 2, 1])
        self.assertEqual(
            fixture["descriptors"][0]["solve_fock"],
            [1.0, 0.25, 0.25, 2.0],
        )
        self.assertEqual(fixture["descriptors"][0]["overlap_shape"], [2, 2])
        self.assertEqual(fixture["descriptors"][0]["density_shape"], [2, 2, 1])
        self.assertEqual(fixture["descriptors"][0]["density"], [0.8, 0.2, 0.2, 0.7])

    def test_curate_unrestricted_scf_solve_fock_fixture_keeps_two_spin_blocks(self) -> None:
        module = load_module()
        rank2_dtype = (3 << 40) | (2 << 32)
        rank3_dtype = (3 << 40) | (3 << 32)
        capture = {
            "schema_version": 1,
            "nao": 2,
            "source": {
                "probe": "scf-get-density",
                "binary": "/tmp/xtb",
                "xyz": "/tmp/oh.xyz",
                "restart": "/tmp/xtbrestart",
            },
            "descriptors": [
                {
                    "call_index": 3,
                    "solve_fock_descriptor": {
                        "header_words": [
                            0x1000,
                            (1 << 64) - 7,
                            8,
                            rank3_dtype,
                            8,
                            1,
                            1,
                            2,
                            2,
                            1,
                            2,
                            4,
                            1,
                            2,
                        ],
                        "first_doubles": [
                            1.0,
                            0.25,
                            0.25,
                            2.0,
                            1.5,
                            0.5,
                            0.5,
                            2.5,
                        ],
                    },
                    "overlap_descriptor": {
                        "header_words": [
                            0x2000,
                            (1 << 64) - 3,
                            8,
                            rank2_dtype,
                            8,
                            1,
                            1,
                            2,
                            2,
                            1,
                            2,
                        ],
                        "first_doubles": [1.0, 0.1, 0.1, 1.0],
                    },
                    "density_descriptor": {
                        "header_words": [
                            0x3000,
                            (1 << 64) - 7,
                            8,
                            rank3_dtype,
                            8,
                            1,
                            1,
                            2,
                            2,
                            1,
                            2,
                            4,
                            1,
                            2,
                        ],
                        "first_doubles": [
                            0.8, 0.2, 0.2, 0.7,
                            0.6, 0.1, 0.1, 0.5,
                        ],
                    },
                }
            ],
        }

        fixture = module.scf_solve_fock_fixture_from_lldb_capture(
            capture,
            call_index=3,
            fixture_name="hydroxyl accepted-density solve Fock",
        )

        self.assertEqual(fixture["nspin"], 2)
        self.assertEqual(fixture["descriptors"][0]["solve_fock_shape"], [2, 2, 2])
        self.assertEqual(len(fixture["descriptors"][0]["solve_fock"]), 8)
        self.assertEqual(fixture["descriptors"][0]["density_shape"], [2, 2, 2])

    def test_curate_scf_solve_fock_fixture_rejects_asymmetric_spin_block(self) -> None:
        module = load_module()
        rank2_dtype = (3 << 40) | (2 << 32)
        rank3_dtype = (3 << 40) | (3 << 32)
        capture = {
            "schema_version": 1,
            "nao": 2,
            "source": {
                "probe": "scf-get-density",
                "binary": "/tmp/xtb",
                "xyz": "/tmp/water.xyz",
                "restart": "/tmp/xtbrestart",
            },
            "descriptors": [
                {
                    "call_index": 1,
                    "solve_fock_descriptor": {
                        "header_words": [
                            0x1000, 0, 8, rank3_dtype, 8,
                            1, 1, 2, 2, 1, 2, 4, 1, 1,
                        ],
                        "first_doubles": [1.0, 0.25, 0.5, 2.0],
                    },
                    "overlap_descriptor": {
                        "header_words": [
                            0x2000, 0, 8, rank2_dtype, 8,
                            1, 1, 2, 2, 1, 2,
                        ],
                        "first_doubles": [1.0, 0.1, 0.1, 1.0],
                    },
                    "density_descriptor": {
                        "header_words": [
                            0x3000, 0, 8, rank3_dtype, 8,
                            1, 1, 2, 2, 1, 2, 4, 1, 1,
                        ],
                        "first_doubles": [0.8, 0.2, 0.2, 0.7],
                    },
                }
            ],
        }

        with self.assertRaisesRegex(ValueError, "solve Fock spin 0 is not symmetric"):
            module.scf_solve_fock_fixture_from_lldb_capture(capture, call_index=1)

    def test_curate_scf_solve_fock_fixture_hashes_existing_provenance_files(self) -> None:
        module = load_module()
        rank2_dtype = (3 << 40) | (2 << 32)
        rank3_dtype = (3 << 40) | (3 << 32)
        existing = str(Path(module.__file__).resolve())
        capture = {
            "schema_version": 1,
            "nao": 1,
            "source": {
                "probe": "scf-get-density",
                "binary": existing,
                "xyz": existing,
                "restart": existing,
            },
            "descriptors": [
                {
                    "call_index": 1,
                    "solve_fock_descriptor": {
                        "header_words": [
                            0x1000, 0, 8, rank3_dtype, 8,
                            1, 1, 1, 1, 1, 1, 1, 1, 1,
                        ],
                        "first_doubles": [1.0],
                    },
                    "overlap_descriptor": {
                        "header_words": [
                            0x2000, 0, 8, rank2_dtype, 8,
                            1, 1, 1, 1, 1, 1,
                        ],
                        "first_doubles": [1.0],
                    },
                    "density_descriptor": {
                        "header_words": [
                            0x3000, 0, 8, rank3_dtype, 8,
                            1, 1, 1, 1, 1, 1, 1, 1, 1,
                        ],
                        "first_doubles": [1.0],
                    },
                }
            ],
        }

        fixture = module.scf_solve_fock_fixture_from_lldb_capture(capture, call_index=1)

        hashes = fixture["source_hashes_sha256"]
        self.assertEqual(set(hashes), {"binary", "xyz", "restart"})
        self.assertTrue(all(len(value) == 64 for value in hashes.values()))
        self.assertEqual(len(set(hashes.values())), 1)

    def test_match_curated_kfock_fixture_to_accepted_density(self) -> None:
        module = load_module()
        solve_fixture = {
            "schema_version": 1,
            "nao": 2,
            "nspin": 1,
            "source": {
                "charge": 0,
                "unpaired": 0,
                "charge_flag_explicit": False,
                "unpaired_flag_explicit": False,
            },
            "source_hashes_sha256": {
                "binary": "1" * 64,
                "xyz": "2" * 64,
                "restart": "3" * 64,
            },
            "descriptors": [
                {
                    "call_index": 1,
                    "density_shape": [2, 2, 1],
                    "density": [0.8, 0.2, 0.2, 0.7],
                    "solve_fock_shape": [2, 2, 1],
                    "solve_fock": [1.0, 0.1, 0.1, 2.0],
                }
            ],
        }
        kfock_fixture = {
            "schema_version": 1,
            "nao": 2,
            "source": {"probe": "mfx-get-kfock", "call_index": 7},
            "density": [[0.8, 0.2], [0.2, 0.7]],
            "overlap": [[1.0, 0.1], [0.1, 1.0]],
            "ao_fock_cache_delta": [[-0.4, 0.05], [0.05, -0.3]],
        }

        matched = module.match_curated_kfock_fixture_to_solve_fock(
            kfock_fixture,
            solve_fixture,
            owner_fixture="water",
            spin_index=0,
        )

        self.assertEqual(matched["schema_version"], 2)
        self.assertEqual(matched["owner_fixture"], "water")
        self.assertEqual(matched["nspin"], 1)
        self.assertEqual(matched["spin_index"], 0)
        self.assertEqual(matched["accepted_scf_call_index"], 1)
        self.assertEqual(matched["matched_kfock_call_index"], 7)
        self.assertEqual(matched["density_match_max_abs"], 0.0)
        self.assertEqual(matched["kfock_delta"], [[-0.4, 0.05], [0.05, -0.3]])
        self.assertEqual(matched["final_solve_fock"], [[1.0, 0.1], [0.1, 2.0]])
        self.assertEqual(matched["pre_exchange_fock"], [[1.4, 0.05], [0.05, 2.3]])
        self.assertLessEqual(matched["subtraction_reconstruction_max_abs"], 1.0e-15)
        self.assertEqual(len(matched["accepted_density_sha256"]), 64)
        self.assertEqual(len(matched["invocation_state_sha256"]), 64)
        self.assertEqual(
            matched["source_hashes_sha256"], solve_fixture["source_hashes_sha256"]
        )

    def test_curate_minimal_kfock_call_does_not_require_historical_stack_windows(self) -> None:
        module = load_module()
        capture = {
            "schema_version": 1,
            "nao": 2,
            "source": {
                "probe": "mfx-get-kfock",
                "symbol": "___tblite_exchange_fock_MOD_get_kfock",
                "binary": "/ref/bin/xtb",
            },
            "descriptors": [
                {
                    "call_index": 1,
                    "register_descriptors_entry": {
                        "x3": {
                            "shape": [2, 2, 2],
                            "first_doubles": [
                                0.8, 0.2, 0.2, 0.7,
                                0.6, 0.1, 0.1, 0.5,
                            ],
                        },
                        "x4": {
                            "shape": [2, 2],
                            "first_doubles": [1.0, 0.1, 0.1, 1.0],
                        },
                    },
                    "cache_scan_descriptors_entry": {
                        "cache_plus_0x368": {
                            "offset_hex": "0x368",
                            "shape": [2, 2, 2],
                            "first_doubles": [0.0] * 8,
                        }
                    },
                    "cache_scan_descriptors_return": {
                        "cache_plus_0x368": {
                            "offset_hex": "0x368",
                            "shape": [2, 2, 2],
                            "first_doubles": [
                                -0.4, 0.05, 0.05, -0.3,
                                -0.2, 0.03, 0.03, -0.1,
                            ],
                        }
                    },
                    "cache_scan_descriptor_deltas": {
                        "cache_plus_0x368": [
                            -0.4, 0.05, 0.05, -0.3,
                            -0.2, 0.03, 0.03, -0.1,
                        ]
                    },
                }
            ],
        }

        fixture = module.minimal_kfock_fixture_from_lldb_capture(
            capture,
            call_index=1,
            spin_index=1,
        )

        self.assertEqual(fixture["source"]["call_index"], 1)
        self.assertEqual(fixture["source"]["spin_index"], 1)
        self.assertEqual(fixture["capture_nspin"], 2)
        self.assertEqual(fixture["density"], [[0.6, 0.1], [0.1, 0.5]])
        self.assertEqual(fixture["overlap"], [[1.0, 0.1], [0.1, 1.0]])
        self.assertEqual(fixture["ao_fock_cache_delta"], [[-0.2, 0.03], [0.03, -0.1]])

    def test_match_curated_kfock_fixture_rejects_wrong_density(self) -> None:
        module = load_module()
        solve_fixture = {
            "schema_version": 1,
            "nao": 1,
            "nspin": 1,
            "source": {},
            "source_hashes_sha256": {},
            "descriptors": [
                {
                    "call_index": 1,
                    "density_shape": [1, 1, 1],
                    "density": [1.0],
                    "solve_fock_shape": [1, 1, 1],
                    "solve_fock": [-0.5],
                }
            ],
        }
        kfock_fixture = {
            "schema_version": 1,
            "nao": 1,
            "source": {"probe": "mfx-get-kfock", "call_index": 1},
            "density": [[0.5]],
            "overlap": [[1.0]],
            "ao_fock_cache_delta": [[-0.2]],
        }

        with self.assertRaisesRegex(ValueError, "density does not match accepted solve density"):
            module.match_curated_kfock_fixture_to_solve_fock(
                kfock_fixture,
                solve_fixture,
                owner_fixture="water",
                spin_index=0,
            )

    def test_match_one_electron_fixture_to_owner_provenance(self) -> None:
        module = load_module()
        solve_fixture = {
            "schema_version": 1,
            "nao": 2,
            "nspin": 1,
            "atomic_numbers": [8, 1, 1],
            "source": {
                "charge": 0,
                "unpaired": 0,
                "charge_flag_explicit": False,
                "unpaired_flag_explicit": False,
            },
            "source_hashes_sha256": {
                "binary": "1" * 64,
                "xyz": "2" * 64,
                "restart": "3" * 64,
            },
            "descriptors": [
                {
                    "call_index": 1,
                    "density": [0.8, 0.2, 0.2, 0.7],
                    "density_shape": [2, 2, 1],
                }
            ],
        }
        h0_fixture = {
            "schema_version": 1,
            "nao": 2,
            "h0_return": [[-1.0, 0.1], [0.1, -0.5]],
            "binary_lattr": [[0.0, 0.0, 0.1], [0.0, 0.0, -0.1], [0.0, 0.0, 0.0]],
            "source": {"symbol": "___tblite_xtb_h0_MOD_get_hamiltonian"},
        }
        acp_fixture = {
            "schema_version": 1,
            "nao": 2,
            "h_acp": [[-0.2, 0.03], [0.03, -0.1]],
            "source": {"probe": "acp-get-acp"},
        }

        matched = module.match_one_electron_fixtures_to_solve_fock(
            h0_fixture,
            acp_fixture,
            solve_fixture,
            owner_fixture="water",
        )

        self.assertEqual(matched["schema_version"], 2)
        self.assertEqual(matched["owner_fixture"], "water")
        self.assertEqual(matched["nao"], 2)
        self.assertEqual(matched["nspin"], 1)
        self.assertEqual(matched["atomic_numbers"], [8, 1, 1])
        self.assertEqual(matched["h0_return"], [[-1.0, 0.1], [0.1, -0.5]])
        self.assertEqual(matched["binary_lattr"], h0_fixture["binary_lattr"])
        self.assertEqual(matched["h_acp"], [[-0.2, 0.03], [0.03, -0.1]])
        self.assertEqual(
            matched["h0_return_plus_acp"], [[-1.2, 0.13], [0.13, -0.6]]
        )
        self.assertEqual(len(matched["accepted_density_sha256"]), 64)
        self.assertEqual(len(matched["invocation_state_sha256"]), 64)

    def test_parse_args_accepts_one_electron_fixture_composition(self) -> None:
        module = load_module()

        args = module.parse_args(
            [
                "--compose-one-electron",
                "--h0-fixture",
                "h0_eht.json",
                "--acp-fixture",
                "acp_isolated.json",
                "--solve-fock-fixture",
                "solve_fock.json",
                "--owner-fixture",
                "water",
                "--out",
                "one_electron.json",
            ]
        )

        self.assertTrue(args.compose_one_electron)
        self.assertEqual(args.h0_fixture, Path("h0_eht.json"))
        self.assertEqual(args.acp_fixture, Path("acp_isolated.json"))
        self.assertEqual(args.solve_fock_fixture, Path("solve_fock.json"))
        self.assertEqual(args.owner_fixture, "water")

    def test_parse_args_accepts_add_pot_to_h1_rank_probe(self) -> None:
        module = load_module()
        args = module.parse_args(
            [
                "--probe",
                "add-pot-to-h1-ranks",
                "--add-pot-to-h1-limit",
                "2",
                "--add-pot-to-h1-match-owner",
                "one_electron.json",
                "--charge",
                "1",
                "--unpaired",
                "1",
            ]
        )

        self.assertEqual(args.probe, "add-pot-to-h1-ranks")
        self.assertEqual(args.add_pot_to_h1_limit, 2)
        self.assertEqual(args.add_pot_to_h1_match_owner, Path("one_electron.json"))
        self.assertEqual(args.charge, 1)
        self.assertEqual(args.unpaired, 1)

    def test_build_add_pot_to_h1_rank_commands_targets_dipole_then_quadrupole(self) -> None:
        module = load_module()
        commands = module.build_lldb_add_pot_to_h1_rank_commands(
            symbol_address=0x100150E48,
            xtb_share=Path("/share/xtb"),
            xyz=Path("/fixtures/water.xyz"),
            descriptor_words=14,
            capture_limit=1,
            charge=None,
            unpaired=None,
        )
        text = "\n".join(commands)

        self.assertIn("breakpoint set --address 0x100151258", text)
        self.assertIn("breakpoint set --address 0x10015125c", text)
        self.assertIn("breakpoint set --address 0x100151280", text)
        self.assertIn("breakpoint set --address 0x100151284", text)
        self.assertIn("GXTB_ADD_POT_TO_H1_RANK", text)
        self.assertIn("gxtb_add_pot_to_h1_rank_entry('dipole')", text)
        self.assertIn("gxtb_add_pot_to_h1_rank_entry('quadrupole')", text)
        self.assertIn('h1_base_address = gxtb_register_u64(frame, "x3")', text)
        self.assertIn('spin_stride = gxtb_register_u64(frame, "x6")', text)
        self.assertIn('nspin = gxtb_register_u64(frame, "x7")', text)

    def test_parse_add_pot_to_h1_rank_dump(self) -> None:
        module = load_module()
        record = {
            "call_index": 1,
            "rank": "dipole",
            "components": 3,
            "h1_delta": [0.0, 0.1, 0.1, 0.0],
        }
        transcript = (
            "noise\nGXTB_ADD_POT_TO_H1_RANK "
            + json.dumps(record)
            + "\n"
        )

        self.assertEqual(module.parse_lldb_add_pot_to_h1_rank_dump(transcript), [record])

    def test_curate_add_pot_to_h1_rank_capture_binds_o0_and_requires_both_dynamic_ranks(self) -> None:
        module = load_module()
        invocation = {
            "charge": 0,
            "unpaired": 0,
            "charge_flag_explicit": False,
            "unpaired_flag_explicit": False,
        }
        invocation_hash = hashlib.sha256(
            json.dumps(invocation, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        source_hashes = {key: str(index) * 64 for index, key in enumerate(("binary", "xyz", "restart"), 1)}

        def rank_record(rank: str, call_index: int) -> dict[str, object]:
            components = 3 if rank == "dipole" else 6
            offset = 0x410 if rank == "dipole" else 0x438
            scale = float(call_index * (1 if rank == "dipole" else 2))
            return {
                "rank": rank,
                "call_index": call_index,
                "components": components,
                "symbol_offset": offset,
                "call_address": 0x100150E48 + offset,
                "call_address_hex": hex(0x100150E48 + offset),
                "integral_entry_descriptor": {
                    "shape": [components, 2, 2],
                    "values": [0.1] * (components * 4),
                },
                "potential_entry_descriptor": {
                    "shape": [components, 1, 1],
                    "values": [scale] * components,
                },
                "h1_entry_buffer": {
                    "shape": [2, 2, 1],
                    "strides": [1, 2, 4],
                    "layout_valid": True,
                },
                "h1_entry": [0.0] * 4,
                "h1_return": [scale, 0.5 * scale, 0.5 * scale, scale],
                "h1_delta": [scale, 0.5 * scale, 0.5 * scale, scale],
            }

        capture = {
            "schema_version": 1,
            "source": {"probe": "add-pot-to-h1-ranks", **invocation},
            "source_hashes_sha256": source_hashes,
            "descriptors": [
                rank_record("dipole", 1),
                rank_record("quadrupole", 1),
                rank_record("dipole", 2),
                rank_record("quadrupole", 2),
            ],
        }
        owner = {
            "schema_version": 2,
            "owner_fixture": "tiny",
            "nao": 2,
            "nspin": 1,
            "atomic_numbers": [1],
            "accepted_density_sha256": "a" * 64,
            "invocation_state_sha256": invocation_hash,
            "source_hashes_sha256": source_hashes,
        }

        curated = module.curate_add_pot_to_h1_rank_capture(
            capture, owner, owner_fixture="tiny"
        )

        self.assertEqual(curated["schema_version"], 2)
        self.assertEqual(curated["accepted_density_sha256"], "a" * 64)
        self.assertEqual([item["rank"] for item in curated["ranks"]], ["dipole", "quadrupole"])
        self.assertGreater(curated["ranks"][0]["potential_change_max_abs"], 0.0)
        self.assertGreater(curated["ranks"][1]["ao_delta_change_max_abs"], 0.0)

    def test_build_scalar_writer_chain_commands_hooks_all_tb_writers_and_fock_boundary(self) -> None:
        module = load_module()
        addresses = {
            "tb1_firstorder": 0x1010,
            "tb2_charge_type": 0x2020,
            "aes_multipole": 0x3030,
            "tb3_twobody": 0x4040,
            "tb3_onsite": 0x5050,
            "tb4_fourthorder": 0x6060,
            "d4s_rev": 0x7070,
            "interaction_list": 0x8080,
            "spin_polarization": 0x9090,
            "add_pot_to_h1": 0xA0A0,
        }
        commands = module.build_lldb_scalar_writer_chain_commands(
            symbol_addresses=addresses,
            xtb_share=Path("/share/xtb"),
            xyz=Path("/fixtures/water.xyz"),
            descriptor_words=14,
            capture_limit=2,
            charge=None,
            unpaired=None,
        )
        text = "\n".join(commands)
        for address in addresses.values():
            self.assertIn(f"breakpoint set --address {hex(address)}", text)
        for metadata in module.SCALAR_POST_D4_VIRTUAL_CALLS:
            self.assertIn(
                f"breakpoint set --address {hex(metadata['call_address'])}", text
            )
            self.assertIn(
                f"breakpoint set --address {hex(metadata['return_address'])}", text
            )
        self.assertIn("GXTB_SCALAR_WRITER_CHAIN", text)
        self.assertIn("gxtb_scalar_writer_entry('tb1_firstorder'", text)
        self.assertIn("gxtb_scalar_writer_entry('tb4_fourthorder'", text)
        self.assertIn("gxtb_scalar_fock_boundary()", text)
        self.assertIn('"vdp": 0x110', text)
        self.assertIn('"vqp": 0x180', text)
        self.assertIn('"dpat": 0x320', text)
        self.assertIn('"qpat": 0x390', text)

    def test_parse_scalar_writer_chain_dump(self) -> None:
        module = load_module()
        record = {"sequence_index": 1, "writer": "tb1_firstorder"}
        transcript = "GXTB_SCALAR_WRITER_CHAIN " + json.dumps(record) + "\n"
        self.assertEqual(module.parse_lldb_scalar_writer_chain_dump(transcript), [record])

    def test_build_aes_dip_scale_use_commands_watches_materialized_rank1_values(self) -> None:
        module = load_module()
        commands = module.build_lldb_aes_dip_scale_use_commands(
            symbol_address=0x1234,
            xtb_share=Path("/share/xtb"),
            xyz=Path("/fixtures/water.xyz"),
            descriptor_words=8,
            capture_limit=12,
            charge=None,
            unpaired=None,
        )
        text = "\n".join(commands)
        self.assertIn("object_dip_scale_descriptor_offset = 0x100", text)
        self.assertIn("WatchAddress(address, 8, True, False", text)
        self.assertIn("GXTB_AES_DIP_SCALE_USE", text)
        self.assertIn("gxtb_aes_constructor_entry()", text)

    def test_curate_scalar_writer_chain_requires_exact_order_adjacency_and_recomposition(self) -> None:
        module = load_module()
        invocation = {
            "charge": 0,
            "unpaired": 0,
            "charge_flag_explicit": False,
            "unpaired_flag_explicit": False,
        }
        invocation_hash = hashlib.sha256(
            json.dumps(invocation, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        source_hashes = {"binary": "1" * 64, "xyz": "2" * 64, "restart": "3" * 64}
        records = []
        sequence = 0
        for cycle in (1, 2):
            vat = [0.0]
            vsh = [0.0, 0.0]
            vdp = [0.0, 0.0, 0.0]
            vqp = [0.0] * 6
            for writer_index, writer in enumerate(
                (
                    "tb1_firstorder",
                    "tb2_charge_type",
                    "aes_multipole",
                    "tb3_twobody",
                    "tb4_fourthorder",
                    "d4s_rev",
                    "post_d4_with_overlap",
                    "post_d4_plain",
                    "spin_polarization",
                ),
                1,
            ):
                sequence += 1
                vat_after = [vat[0] + (0.1 * cycle if writer_index == 1 else 0.0)]
                vsh_after = [value + 0.01 * writer_index * cycle for value in vsh]
                vdp_after = [
                    value + (0.02 * cycle if writer == "aes_multipole" else 0.0)
                    for value in vdp
                ]
                vqp_after = [
                    value + (0.03 * cycle if writer == "aes_multipole" else 0.0)
                    for value in vqp
                ]
                records.append(
                    {
                        "sequence_index": sequence,
                        "kind": "writer",
                        "writer": writer,
                        "writer_call_index": cycle,
                        "break_address": writer_index,
                        **(
                            {
                                "virtual_target": {
                                    "symbol": (
                                        "__tblite_exchange_type_MOD_get_potential_w_overlap"
                                        if writer == "post_d4_with_overlap"
                                        else "__tblite_repulsion_gxtb_MOD_get_potential"
                                    )
                                }
                            }
                            if writer in {"post_d4_with_overlap", "post_d4_plain"}
                            else {}
                        ),
                        "wfn_entry": {
                            "qat": {"shape": [1, 1], "values": [0.2 * cycle]},
                            "qsh": {
                                "shape": [2, 1],
                                "values": [0.1 * cycle, 0.1 * cycle],
                            },
                            "dpat": {"shape": [3, 1, 1], "values": [0.01] * 3},
                            "qpat": {"shape": [6, 1, 1], "values": [0.02] * 6},
                        },
                        "potential_entry_views": {
                            "direct": {
                                "descriptors": {
                                    "vat": {"shape": [1, 1], "values": vat},
                                    "vsh": {"shape": [2, 1], "values": vsh},
                                    "vdp": {"shape": [3, 1, 1], "values": vdp},
                                    "vqp": {"shape": [6, 1, 1], "values": vqp},
                                }
                            }
                        },
                        "potential_return_views": {
                            "direct": {
                                "descriptors": {
                                    "vat": {"shape": [1, 1], "values": vat_after},
                                    "vsh": {"shape": [2, 1], "values": vsh_after},
                                    "vdp": {"shape": [3, 1, 1], "values": vdp_after},
                                    "vqp": {"shape": [6, 1, 1], "values": vqp_after},
                                }
                            }
                        },
                        "potential_deltas": {
                            "direct": {
                                "vat": [right - left for left, right in zip(vat, vat_after)],
                                "vsh": [right - left for left, right in zip(vsh, vsh_after)],
                                "vdp": [right - left for left, right in zip(vdp, vdp_after)],
                                "vqp": [right - left for left, right in zip(vqp, vqp_after)],
                            }
                        },
                    }
                )
                vat, vsh, vdp, vqp = vat_after, vsh_after, vdp_after, vqp_after
            sequence += 1
            records.append(
                {
                    "sequence_index": sequence,
                    "kind": "fock_boundary",
                    "boundary": "add_pot_to_h1",
                    "boundary_call_index": cycle,
                    "potential_views": {
                        "direct": {
                            "descriptors": {
                                "vat": {"shape": [1, 1], "values": vat},
                                "vsh": {"shape": [2, 1], "values": vsh},
                                "vdp": {"shape": [3, 1, 1], "values": vdp},
                                "vqp": {"shape": [6, 1, 1], "values": vqp},
                            }
                        }
                    },
                }
            )
        capture = {
            "source": {"probe": "scalar-writer-chain", **invocation},
            "source_hashes_sha256": source_hashes,
            "descriptors": records,
        }
        owner = {
            "schema_version": 2,
            "owner_fixture": "tiny",
            "nao": 1,
            "nspin": 1,
            "atomic_numbers": [1],
            "accepted_density_sha256": "a" * 64,
            "invocation_state_sha256": invocation_hash,
            "source_hashes_sha256": source_hashes,
        }

        curated = module.curate_scalar_writer_chain_capture(
            capture, owner, owner_fixture="tiny"
        )

        self.assertEqual(
            curated["writer_order"],
            [
                "tb1_firstorder",
                "tb2_charge_type",
                "aes_multipole",
                "tb3_twobody",
                "tb4_fourthorder",
                "d4s_rev",
                "post_d4_with_overlap",
                "post_d4_plain",
                "spin_polarization",
            ],
        )
        self.assertEqual(curated["nsh"], 2)
        self.assertLessEqual(curated["cycles"][0]["adjacency_max_abs"], 1.0e-12)
        self.assertLessEqual(curated["cycles"][0]["recomposition_max_abs"], 1.0e-12)

        dynamic = {
            "schema_version": 2,
            "owner_fixture": "tiny",
            "accepted_density_sha256": "a" * 64,
            "invocation_state_sha256": invocation_hash,
            "source_hashes_sha256": source_hashes,
            "ranks": [
                {"rank": "dipole", "components": 3, "calls": [{"call_index": 1}, {"call_index": 2}]},
                {"rank": "quadrupole", "components": 6, "calls": [{"call_index": 1}, {"call_index": 2}]},
            ],
        }
        aes = module.curate_aes_source_capture(
            capture, dynamic, owner, owner_fixture="tiny"
        )
        self.assertEqual(aes["schema_version"], 2)
        self.assertEqual(aes["cycles"][0]["dpat_shape"], [3, 1, 1])
        self.assertEqual(aes["cycles"][0]["vdp_delta"], [0.02, 0.02, 0.02])
        self.assertEqual([rank["rank"] for rank in aes["ranks"]], ["dipole", "quadrupole"])

    def test_compose_one_electron_fixture_files_writes_matched_schema(self) -> None:
        module = load_module()
        solve_fixture = {
            "schema_version": 1,
            "nao": 1,
            "nspin": 1,
            "atomic_numbers": [1],
            "source": {
                "charge": 0,
                "unpaired": 0,
                "charge_flag_explicit": False,
                "unpaired_flag_explicit": False,
            },
            "source_hashes_sha256": {
                "binary": "1" * 64,
                "xyz": "2" * 64,
                "restart": "3" * 64,
            },
            "descriptors": [
                {
                    "call_index": 1,
                    "density": [1.0],
                    "density_shape": [1, 1, 1],
                }
            ],
        }
        h0_fixture = {
            "schema_version": 1,
            "nao": 1,
            "h0_return": [[-0.5]],
            "binary_lattr": [[0.0, 0.0, 0.0]],
            "source": {"symbol": module.H0_SYMBOL},
        }
        acp_fixture = {
            "schema_version": 1,
            "nao": 1,
            "h_acp": [[-0.1]],
            "source": {"probe": "acp-get-acp"},
        }

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            h0_path = root / "h0.json"
            acp_path = root / "acp.json"
            solve_path = root / "solve.json"
            out_path = root / "one_electron.json"
            h0_path.write_text(json.dumps(h0_fixture), encoding="utf-8")
            acp_path.write_text(json.dumps(acp_fixture), encoding="utf-8")
            solve_path.write_text(json.dumps(solve_fixture), encoding="utf-8")

            matched = module.compose_one_electron_fixture_files(
                h0_path=h0_path,
                acp_path=acp_path,
                solve_fock_path=solve_path,
                owner_fixture="hydrogen",
                out_path=out_path,
            )

            self.assertEqual(matched["schema_version"], 2)
            self.assertEqual(matched["h0_return_plus_acp"], [[-0.6]])
            self.assertEqual(json.loads(out_path.read_text()), matched)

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

    def test_parse_args_accepts_matched_kfock_curation(self) -> None:
        module = load_module()
        args = module.parse_args(
            [
                "--probe",
                "mfx-get-kfock",
                "--mfx-get-kfock-curate-call-index",
                "1",
                "--mfx-get-kfock-match-solve-fock",
                "/tmp/solve_fock.json",
                "--owner-fixture",
                "water",
                "--spin-index",
                "0",
            ]
        )

        self.assertEqual(args.mfx_get_kfock_curate_call_index, 1)
        self.assertEqual(args.mfx_get_kfock_match_solve_fock, Path("/tmp/solve_fock.json"))
        self.assertEqual(args.owner_fixture, "water")
        self.assertEqual(args.spin_index, 0)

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

    def test_build_lldb_h0_entry_return_commands_capture_exact_output_descriptor(self) -> None:
        module = load_module()
        commands = module.build_lldb_h0_entry_return_commands(
            symbol_address=0x1001A5A20,
            xtb_share=Path("/share/xtb"),
            xyz=Path("/fixtures/so2.xyz"),
            nao=17,
            descriptor_words=12,
            capture_limit=1,
            output_stack_slot=3,
            charge=0,
            unpaired=0,
        )
        text = "\n".join(commands)

        self.assertIn("GXTB_H0_ENTRY_RETURN", text)
        self.assertIn("descriptor_words = 14", text)
        self.assertIn("output_stack_slot = 3", text)
        self.assertIn("shape = gxtb_descriptor_shape(words)", text)
        self.assertIn('"argument_descriptors_entry"', text)
        self.assertIn("for slot in range(output_stack_slot + 1)", text)
        self.assertIn('"output_descriptor_entry"', text)
        self.assertIn('"output_descriptor_return"', text)
        self.assertIn("--chrg 0 --uhf 0", text)

    def test_build_lldb_h0_entry_return_commands_watch_selected_output_writers(self) -> None:
        module = load_module()
        commands = module.build_lldb_h0_entry_return_commands(
            symbol_address=0x1001A5A20,
            xtb_share=Path("/share/xtb"),
            xyz=Path("/fixtures/water.xyz"),
            nao=6,
            descriptor_words=14,
            capture_limit=1,
            output_stack_slot=3,
            watch_linear_indices=[2, 4],
        )
        text = "\n".join(commands)

        self.assertIn("watch_linear_indices = [2, 4]", text)
        self.assertIn("target.WatchAddress", text)
        self.assertIn("lldb.debugger.HandleCommand", text)
        self.assertIn('"d15", "d29", "d30", "d31", "x7"', text)
        self.assertIn("GXTB_H0_OUTPUT_WRITE", text)
        self.assertIn("watchpoint.SetEnabled(False)", text)

    def test_parse_lldb_h0_entry_return_dump_reads_tagged_records(self) -> None:
        module = load_module()
        transcript = (
            'noise\nGXTB_H0_ENTRY_RETURN {"call_index": 1, '
            '"output_descriptor_return": {"shape": [2, 2]}}\n'
        )

        self.assertEqual(
            module.parse_lldb_h0_entry_return_dump(transcript),
            [{"call_index": 1, "output_descriptor_return": {"shape": [2, 2]}}],
        )

    def test_parse_args_accepts_h0_entry_return_curation(self) -> None:
        module = load_module()
        args = module.parse_args(
            [
                "--probe",
                "h0-entry-return",
                "--h0-entry-return-limit",
                "1",
                "--h0-entry-return-curate-call-index",
                "1",
                "--hamiltonian-stack-slot",
                "3",
                "--charge",
                "0",
                "--unpaired",
                "0",
            ]
        )

        self.assertEqual(args.probe, "h0-entry-return")
        self.assertEqual(args.h0_entry_return_limit, 1)
        self.assertEqual(args.h0_entry_return_curate_call_index, 1)
        self.assertEqual(args.hamiltonian_stack_slot, 3)

    def test_curate_h0_entry_return_uses_returned_owner_matrix_not_entry_delta(self) -> None:
        module = load_module()
        capture = {
            "schema_version": 1,
            "nao": 2,
            "source": {
                "probe": "h0-entry-return",
                "symbol": "___tblite_xtb_h0_MOD_get_hamiltonian",
                "binary": "/ref/bin/xtb",
            },
            "descriptors": [
                {
                    "call_index": 1,
                    "output_stack_slot": 3,
                    "argument_descriptors_entry": {
                        "x7": {
                            "shape": [3, 2],
                            "first_doubles": [0.1, 0.2, 0.3, -0.1, -0.2, -0.3],
                        }
                    },
                    "output_descriptor_entry": {
                        "shape": [2, 2],
                        "first_doubles": [9.0, 0.0, 0.0, 9.0],
                    },
                    "output_descriptor_return": {
                        "shape": [2, 2],
                        "first_doubles": [-1.0, 0.1, 0.1, -0.5],
                    },
                }
            ],
        }

        fixture = module.h0_return_fixture_from_entry_return_capture(
            capture,
            call_index=1,
        )

        self.assertEqual(fixture["name"], "H0 return owner call 1")
        self.assertEqual(fixture["h0_return"], [[-1.0, 0.1], [0.1, -0.5]])
        self.assertEqual(
            fixture["binary_lattr"], [[0.1, 0.2, 0.3], [-0.1, -0.2, -0.3]]
        )
        self.assertEqual(fixture["entry_matrix"], [[9.0, 0.0], [0.0, 9.0]])
        self.assertEqual(fixture["source"]["output_stack_slot"], 3)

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

    def test_thirdorder_twobody_probe_uses_arm64_potential_descriptor_stride(self) -> None:
        module = load_module()

        commands = module.build_lldb_repulsion_potential_commands(
            symbol_address=0x1000B0CC0,
            xtb_share=Path("/share/xtb"),
            xyz=Path("/fixtures/water.xyz"),
            potential_register="x4",
            double_count=64,
            descriptor_words=12,
            capture_limit=1,
        )

        text = "\n".join(commands)
        self.assertIn('"vat": 0x08', text)
        self.assertIn('"vsh": 0x60', text)
        self.assertIn('"vao": 0xb8', text)
        self.assertIn('"thirdorder_workspace": 0x2a0', text)
        self.assertIn('"thirdorder_tau": 0x5d8', text)
        self.assertIn('"kernel_strength": 0x1a0', text)
        self.assertIn('"screening_exponent": 0x1a8', text)
        self.assertIn('"constructor_range": 0x1b0', text)
        self.assertIn('"interaction_scalars_entry"', text)

    def test_curate_thirdorder_twobody_potential_fixture(self) -> None:
        module = load_module()
        capture = {
            "source": {"probe": "thirdorder-twobody-get-potential"},
            "descriptors": [
                {
                    "call_index": 1,
                    "wfn_descriptors_entry": {
                        "qat": {"first_doubles": [-0.65, 0.325, 0.325]},
                        "qsh": {"first_doubles": [-0.1, -0.55, 0.325, 0.325]},
                    },
                    "potential_descriptor_deltas": {
                        "vat": [0.0, 0.0, 0.0],
                        "vsh": [0.006, -0.004, 0.007, 0.007],
                    },
                }
            ],
        }

        fixture = module.thirdorder_twobody_potential_fixture_from_lldb_capture(
            capture,
            call_index=1,
            natoms=3,
            nshells=4,
            fixture_name="water accepted-density TB3 potential",
        )

        self.assertEqual(fixture["schema_version"], 1)
        self.assertEqual(fixture["atomic_charges"], [-0.65, 0.325, 0.325])
        self.assertEqual(fixture["shell_charges"], [-0.1, -0.55, 0.325, 0.325])
        self.assertEqual(fixture["atom_potential_delta"], [0.0, 0.0, 0.0])
        self.assertEqual(
            fixture["shell_potential_delta"], [0.006, -0.004, 0.007, 0.007]
        )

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
        self.assertIn("descriptor_words = 14", text)
        self.assertIn("shape = gxtb_descriptor_shape(words)", text)

    def test_build_lldb_acp_get_acp_commands_preserves_explicit_state_flags(self) -> None:
        module = load_module()
        commands = module.build_lldb_acp_get_acp_commands(
            symbol_address=0x10007C240,
            xtb_share=Path("/share/xtb"),
            xyz=Path("/fixtures/hydroxyl.xyz"),
            double_count=25,
            descriptor_words=12,
            capture_limit=1,
            output_offset=0xB0,
            charge=0,
            unpaired=1,
        )

        run_command = next(command for command in commands if command.startswith("run "))
        self.assertIn("--chrg 0 --uhf 1", run_command)

    def test_curate_acp_entry_return_uses_isolated_hamiltonian_delta(self) -> None:
        module = load_module()
        capture = {
            "schema_version": 1,
            "nao": 2,
            "source": {
                "probe": "acp-get-acp",
                "symbol": "___tblite_acp_type_MOD_get_acp",
                "binary": "/ref/bin/xtb",
            },
            "descriptors": [
                {
                    "call_index": 1,
                    "output_offset": 0xB0,
                    "register_descriptors_entry": {
                        "x7": {
                            "shape": [2, 2],
                            "first_doubles": [1.0, 0.0, 0.0, 1.0],
                        }
                    },
                    "saved_register_descriptors_return": {
                        "x7": {
                            "shape": [2, 2],
                            "first_doubles": [0.8, 0.03, 0.03, 0.9],
                        }
                    },
                    "saved_register_descriptor_deltas": {
                        "x7": [-0.2, 0.03, 0.03, -0.1]
                    },
                    "output_descriptor_pre": {
                        "shape": [4, 2],
                        "first_doubles": [0.0] * 8,
                    },
                    "output_descriptor_post": {
                        "shape": [4, 2],
                        "first_doubles": [0.0] * 8,
                    },
                }
            ],
        }

        fixture = module.acp_fixture_from_entry_return_capture(capture, call_index=1)

        self.assertEqual(fixture["h_acp"], [[-0.2, 0.03], [0.03, -0.1]])
        self.assertEqual(fixture["source"]["output_offset"], "0xb0")

    def test_parse_args_accepts_acp_entry_return_curation(self) -> None:
        module = load_module()
        args = module.parse_args(
            [
                "--probe",
                "acp-get-acp",
                "--acp-get-acp-curate-call-index",
                "1",
            ]
        )

        self.assertEqual(args.acp_get_acp_curate_call_index, 1)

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
        self.assertIn("descriptor_words = 14", text)
        self.assertIn("shape = gxtb_descriptor_shape(words)", text)
        self.assertIn('"value_count": value_count', text)
        self.assertIn("0x3b0", text)
        self.assertIn("0x428", text)
        self.assertIn('"base_word_index"', text)
        self.assertIn("gxtb_descriptor_base", text)
        self.assertIn('"stack_descriptors_entry"', text)
        self.assertIn('"stack_descriptor_deltas"', text)
        self.assertIn("stack_slots = 16", text)
        self.assertIn("register_values_entry", text)

    def test_build_lldb_mfx_get_kfock_commands_preserves_explicit_state_flags(self) -> None:
        module = load_module()
        commands = module.build_lldb_mfx_get_kfock_commands(
            symbol_address=0x10034ED20,
            xtb_share=Path("/share/xtb"),
            xyz=Path("/fixtures/hydroxyl.xyz"),
            double_count=50,
            descriptor_words=14,
            capture_limit=4,
            stack_slots=16,
            cache_scan_bytes=0x600,
            charge=0,
            unpaired=1,
        )

        run_command = next(command for command in commands if command.startswith("run "))
        self.assertIn("--chrg 0 --uhf 1", run_command)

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
