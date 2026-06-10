#!/usr/bin/env python3
"""Tests for the g-xTB H0 LLDB dump helper."""

from __future__ import annotations

import importlib.util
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
