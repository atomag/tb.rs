#!/usr/bin/env python3
"""Tests for the g-xTB get_kfock call-slice extractor."""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "extract_gxtb_get_kfock_slices.py"


def load_module():
    spec = importlib.util.spec_from_file_location("extract_gxtb_get_kfock_slices", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


GET_KFOCK_FIXTURE = """
sym.tblite_exchange_fock_mp_onsite_fx_symv(a, b, c, d, e, f);

*(int64_t **)((int64_t)piVar31 + -0x10) = &iStack_920;
sym.tblite_exchange_fock_mp_shell_hadamard_add
          (iVar47 + 0x4c, iVar47 + 0xa0, iVar47 + 0x130, iStack_d0 + 0x140, (int64_t)&var_760h, 0x805c788);
*(int64_t *)((int64_t)piVar31 + -0x30) = iStack_d0 + 0x350;
*(int64_t **)((int64_t)piVar31 + -0x28) = &var_760h;
*(code **)((int64_t)piVar31 + -0x20) = obj.__NLITPACK_2.0.3.a;
*(int64_t **)((int64_t)piVar31 + -0x18) = &iStack_920;
sym.tblite_exchange_fock_mp_atom_hadamard_add(iVar53, iVar36, iVar47 + 0x58, iVar47 + 0xa0, iVar47 + 0xe8, iVar47 + 0x130);
*(int64_t *)((int64_t)piVar31 + -0x30) = iStack_d0 + 0x1a0;
*(code **)((int64_t)piVar31 + -0x20) = obj.__NLITPACK_0.0.3.a;
*(code **)((int64_t)piVar31 + -0x10) = obj.__NLITPACK_3.0.3.a;
sym.tblite_exchange_fock_mp_onsite_fx_hadamard_add(iVar53, iVar36, iVar47 + 0x58, iVar47 + 0xa0, iVar47 + 0xe8, iVar47 + 0x130);
*(int64_t *)((int64_t)piVar31 + -0x20) = iStack_d0 + 0x290;
*(code **)((int64_t)piVar31 + -0x10) = obj.__NLITPACK_4.0.3.a;
sym.tblite_exchange_fock_mp_onsite_ri_hadamard_add(iVar53, iVar36, iVar47 + 0x58, iVar47 + 0xa0, iVar47 + 0xe8, iVar47 + 0x130);









































*(int64_t *)((int64_t)piVar31 + -0x30) = iStack_d0 + 0x1a0;
*(int64_t **)((int64_t)piVar31 + -0x28) = &iStack_bc0;
sym.tblite_exchange_fock_mp_onsite_fx_hadamard_add
          (iVar47, iVar36, iVar23 + 0x58, iVar23 + 0xa0, iVar23 + 0xe8, iVar23 + 0x130);
*(int64_t *)((int64_t)piVar31 + -0x20) = iVar55 + 0x290;
*(int64_t **)((int64_t)piVar31 + -0x18) = &iStack_b60;
sym.tblite_exchange_fock_mp_onsite_ri_hadamard_add(iVar28, iVar43, iVar46, iVar49, iVar42, iVar27);
sym.tblite_exchange_fock_mp_shell_hadamard_add
          (iVar23 + 0x4c, iVar23 + 0xa0, iVar23 + 0x130, iVar55 + 0x140, (int64_t)&iStack_b00, 0x805c788);









































sym.tblite_exchange_fock_mp_shell_hadamard_add
          (iVar53 + 0x4c, iVar53 + 0xa0, iVar53 + 0x130, iStack_d0 + 0x140, (int64_t)&iStack_aa0, 0x805c788);
*(int64_t *)((int64_t)piVar31 + -0x30) = iStack_d0 + 0x1a0;
sym.tblite_exchange_fock_mp_onsite_fx_hadamard_add
          (iVar23, iVar36, iVar53 + 0x58, iVar53 + 0xa0, iVar53 + 0xe8, iVar53 + 0x130);
*(int64_t *)((int64_t)piVar31 + -0x20) = iStack_d0 + 0x290;
sym.tblite_exchange_fock_mp_onsite_ri_hadamard_add(iVar47, iVar36, iVar49, iVar42, iVar23, iVar43);
"""


GET_GONS_FIXTURE = """
sym.tblite_exchange_fock_mp_get_gons_.a(..., int64_t arg_10h, int64_t arg_18h, int64_t arg_20h, int64_t arg_28h)
{
    *(undefined8 *)(arg_10h + uVar12 * 8) = 0;
    *(undefined8 *)(arg_18h + uVar12 * 8) = 0;
    *(undefined8 *)(arg_20h + uVar12 * 8) = 0;
    *(undefined8 *)(arg_28h + uVar12 * 8) = 0;
    fcn.0804d862(&uStack_3d0, &arg_10h, &arg_18h, &arg_20h, &arg_28h,
                 &var_3e8h, &var_400h, &var_3e0h, &var_3d8h);
}
"""

GET_GONS_WORKER_FIXTURE = """
void fcn.0804d862(int64_t arg1, int64_t arg3, int64_t arg4, int64_t arg5, int64_t arg6,
                  int64_t arg_10h, int64_t arg_18h, int64_t arg_20h, int64_t arg_28h)
{
    piVar52 = *(int64_t **)arg_28h;
    piVar4 = *(int32_t **)arg_10h;
    puVar51 = *(uint64_t **)arg_18h;
    piVar11 = *(int64_t **)arg_20h;
    auVar43 = vmulsd_avx(auVar40, ZEXT816(0x3fe0000000000000));
    auVar20 = vmulsd_avx(auVar40, ZEXT816(0xbfe0000000000000));
}
"""

GET_GONS_INDIRECT_ZERO_FIXTURE = """
uVar4 = *(uint64_t *)(arg_10h + 0x60);
uVar5 = *(uint64_t *)(arg_10h + 0x30);
if (0 < (int64_t)uVar4) {
    iVar24 = *(int64_t *)arg_10h;
    *(undefined8 *)(iVar24 + uVar12 * 8) = 0;
}
uVar4 = *(uint64_t *)(arg_18h + 0x48);
uVar5 = *(uint64_t *)(arg_18h + 0x30);
if (0 < (int64_t)uVar4) {
    uVar20 = *(uint64_t *)arg_18h;
    *(undefined8 *)(uVar20 + uVar21 * 8) = 0;
}
uVar4 = *(uint64_t *)(arg_20h + 0x60);
"""


class ExtractGxtbGetKfockSlicesTests(unittest.TestCase):
    def test_extracts_hadamard_clusters_and_gons_worker(self) -> None:
        module = load_module()

        report = module.build_report(GET_KFOCK_FIXTURE, GET_GONS_FIXTURE, GET_GONS_WORKER_FIXTURE)

        self.assertEqual(len(report.hadamard_clusters), 3)
        self.assertEqual(
            report.hadamard_clusters[0].helpers,
            (
                "shell_hadamard_add",
                "atom_hadamard_add",
                "onsite_fx_hadamard_add",
                "onsite_ri_hadamard_add",
            ),
        )
        self.assertIn("0x350", report.hadamard_clusters[0].object_slots)
        self.assertIn("0x1a0", report.hadamard_clusters[0].object_slots)
        self.assertIn("0x290", report.hadamard_clusters[0].object_slots)
        self.assertIn("iStack_920", report.hadamard_clusters[0].stack_descriptors)
        self.assertIn("var_760h", report.hadamard_clusters[0].stack_descriptors)
        self.assertEqual(
            report.hadamard_clusters[0].calls[0].explicit_descriptors,
            ("var_760h",),
        )
        self.assertEqual(
            report.hadamard_clusters[0].calls[0].hidden_stack_args,
            (("-0x10", "&iStack_920"),),
        )
        self.assertIn(
            ("-0x30", "iStack_d0 + 0x350"),
            report.hadamard_clusters[0].calls[1].hidden_stack_args,
        )
        self.assertIn(
            ("-0x28", "&var_760h"),
            report.hadamard_clusters[0].calls[1].hidden_stack_args,
        )
        self.assertIn(
            ("-0x20", "obj.__NLITPACK_2.0.3.a"),
            report.hadamard_clusters[0].calls[1].hidden_stack_args,
        )
        self.assertIn(
            ("-0x18", "&iStack_920"),
            report.hadamard_clusters[0].calls[1].hidden_stack_args,
        )
        self.assertIn(
            ("-0x10", "obj.__NLITPACK_3.0.3.a"),
            report.hadamard_clusters[0].calls[2].hidden_stack_args,
        )
        self.assertIn(
            ("-0x20", "iStack_d0 + 0x290"),
            report.hadamard_clusters[0].calls[3].hidden_stack_args,
        )
        self.assertEqual(report.onsite_fx_symv_lines, (2,))
        self.assertEqual(report.get_gons.worker, "fcn.0804d862")
        self.assertEqual(
            report.get_gons.output_descriptors,
            ("arg_10h", "arg_18h", "arg_20h", "arg_28h"),
        )
        self.assertEqual(
            report.get_gons.zeroed_descriptors,
            ("arg_10h", "arg_18h", "arg_20h", "arg_28h"),
        )
        self.assertEqual(
            report.get_gons.worker_pointer_bindings,
            (
                ("arg_10h", "piVar4", "int32_t **"),
                ("arg_18h", "puVar51", "uint64_t **"),
                ("arg_20h", "piVar11", "int64_t **"),
                ("arg_28h", "piVar52", "int64_t **"),
            ),
        )
        self.assertEqual(
            report.get_gons.worker_constants,
            (
                ("0x3fe0000000000000", 0.5, "positive half"),
                ("0xbfe0000000000000", -0.5, "negative half"),
            ),
        )

    def test_tracks_indirect_descriptor_zeroing_from_real_wrapper_shape(self) -> None:
        module = load_module()

        self.assertEqual(
            module.extract_zeroed_descriptors(GET_GONS_INDIRECT_ZERO_FIXTURE),
            ("arg_10h", "arg_18h"),
        )

    def test_writes_reviewable_json_and_markdown(self) -> None:
        module = load_module()
        report = module.build_report(GET_KFOCK_FIXTURE, GET_GONS_FIXTURE, GET_GONS_WORKER_FIXTURE)

        with tempfile.TemporaryDirectory() as tmp:
            json_path, markdown_path = module.write_report(report, Path(tmp))
            payload = json.loads(json_path.read_text(encoding="utf-8"))
            markdown = markdown_path.read_text(encoding="utf-8")

        self.assertEqual(payload["name"], "gxtb_get_kfock")
        self.assertIn("hadamard_clusters", payload)
        self.assertEqual(
            payload["hadamard_clusters"][0]["calls"][0]["hidden_stack_args"][0]["offset"],
            "-0x10",
        )
        self.assertIn("hidden stack args", markdown)
        self.assertEqual(payload["get_gons"]["worker_constants"][0]["value"], 0.5)
        self.assertIn("Cluster 1", markdown)
        self.assertIn("positive half", markdown)
        self.assertIn("onsite_ri_hadamard_add", markdown)


if __name__ == "__main__":
    unittest.main()
