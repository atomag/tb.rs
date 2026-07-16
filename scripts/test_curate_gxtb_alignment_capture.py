import copy
import hashlib
import json
import math
import struct
import unittest

from scripts.curate_gxtb_alignment_capture import (
    CAPTURE_EVENT,
    EXCHANGE_EVENT,
    EXPECTED_BINARY_SHA256,
    curate_exchange_call_topology,
    curate_diat_trafo_grad_capture,
    expected_gemm_sequence,
    parse_capture_records,
)


def f64_sha256(values):
    return hashlib.sha256(struct.pack(f"<{len(values)}d", *values)).hexdigest()


def descriptor(shape, seed):
    count = math.prod(shape)
    values = [seed + 0.001 * index for index in range(count)]
    stride = 8
    strides = []
    for extent in shape:
        strides.append(stride)
        stride *= extent
    return {
        "shape": shape,
        "strides": strides,
        "sha256": f64_sha256(values),
        "values": values,
    }


def synthetic_capture():
    dimj = 16
    dimi = 4
    capacity = 16
    calls = []
    for index, expected in enumerate(expected_gemm_sequence(dimj, dimi), start=1):
        calls.append(
            {
                **expected,
                "index": index,
                "caller_pc": f"0x{0x1182000 + index:x}",
                "a_sha256": f"{index:064x}",
                "b_sha256": f"{index + 100:064x}",
                "c_entry_sha256": f"{index + 200:064x}",
                "c_return_sha256": f"{index + 300:064x}",
            }
        )
    return {
        "event": CAPTURE_EVENT,
        "schema": "gxtb-o13-diat-trafo-grad-topology-raw-v1",
        "provenance": {
            "binary_sha256": EXPECTED_BINARY_SHA256,
            "input_sha256": "1" * 64,
            "capture_script_sha256": "2" * 64,
            "architecture": "x86_64",
            "omp_num_threads": 1,
            "arguments": "--gxtb --grad --norestart uo2cl2.xyz",
        },
        "function": "tblite_integral_diat_trafo_mp_diat_trafo_grad_",
        "function_variant": "tblite_integral_diat_trafo_mp_diat_trafo_grad_.V",
        "caller": "tblite_xtb_h0_mp_get_hamiltonian_gradient_.V",
        "maxlj": 3,
        "maxli": 1,
        "vec": [1.2, -0.7, 2.1],
        "ksig": 1.3,
        "kpi": 0.9,
        "kdel": 4.0,
        "entry": {
            "overlap": descriptor([capacity, capacity], 0.1),
            "doverlap": descriptor([3, capacity, capacity], -0.2),
        },
        "gemm_calls": calls,
        "return": {
            "overlap": descriptor([capacity, capacity], 0.3),
            "doverlap": descriptor([3, capacity, capacity], -0.4),
        },
    }


def synthetic_exchange_capture():
    def case(label, input_hash):
        events = [
            ("tblite_scf_iterator_mp_next_scf_.V", "driver"),
            (
                "tblite_exchange_type_mp_get_potential_w_overlap_",
                "tblite_scf_iterator_mp_next_scf_[V]",
            ),
            (
                "tblite_exchange_fock_mp_get_kfock_.V",
                "tblite_exchange_type_mp_get_potential_w_overlap_",
            ),
            (
                "tblite_exchange_type_mp_get_energy_w_overlap_.V",
                "tblite_scf_iterator_mp_next_scf_[V]",
            ),
            (
                "tblite_exchange_fock_mp_get_kfock_.V",
                "tblite_exchange_type_mp_get_energy_w_overlap_[V]",
            ),
        ]
        return {
            "case": label,
            "input_sha256": input_hash,
            "arguments": f"--gxtb --sp --norestart {label}",
            "events": [
                {
                    "index": index,
                    "function": function,
                    "caller": caller,
                    "call_stack": [caller],
                    "caller_pc": f"0x{0x1200000 + index:x}",
                    "descriptor_shapes": [[6, 6], [6, 6, 2]],
                }
                for index, (function, caller) in enumerate(events, start=1)
            ],
            "counts": {
                "next_scf": 1,
                "get_potential_w_overlap": 1,
                "get_energy_w_overlap": 1,
                "get_kfock": 2,
            },
        }

    return {
        "event": EXCHANGE_EVENT,
        "schema": "gxtb-o13-exchange-call-topology-raw-v1",
        "provenance": {
            "binary_sha256": EXPECTED_BINARY_SHA256,
            "capture_script_sha256": "2" * 64,
            "architecture": "x86_64",
            "omp_num_threads": 1,
        },
        "cases": [case("water", "3" * 64), case("tio2", "4" * 64)],
    }


class GxtbAlignmentCaptureTest(unittest.TestCase):
    def test_valid_rectangular_active_uo2cl2_spdf_capture_is_curated(self):
        raw = synthetic_capture()
        curated = curate_diat_trafo_grad_capture(
            raw,
            expected_input_sha256="1" * 64,
            expected_script_sha256="2" * 64,
        )
        self.assertEqual(curated["dimensions"], {"dimj": 16, "dimi": 4})
        self.assertEqual(len(curated["gemm_calls"]), 52)
        self.assertEqual(curated["entry"]["overlap"]["shape"], [16, 16])

    def test_capture_log_requires_exactly_one_record(self):
        raw = synthetic_capture()
        line = "GXTB_O13_DIAT_TOPOLOGY " + json.dumps(raw)
        self.assertEqual(parse_capture_records(line), [raw])
        with self.assertRaisesRegex(ValueError, "exactly one"):
            parse_capture_records(line + "\n" + line)

    def test_wrong_binary_hash_is_rejected(self):
        raw = synthetic_capture()
        raw["provenance"]["binary_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "binary SHA-256"):
            curate_diat_trafo_grad_capture(
                raw,
                expected_input_sha256="1" * 64,
                expected_script_sha256="2" * 64,
            )

    def test_wrong_caller_is_rejected(self):
        raw = synthetic_capture()
        raw["caller"] = "unrelated_worker"
        with self.assertRaisesRegex(ValueError, "H0 caller"):
            curate_diat_trafo_grad_capture(
                raw,
                expected_input_sha256="1" * 64,
                expected_script_sha256="2" * 64,
            )

    def test_non_spdf_descriptor_shape_is_rejected(self):
        raw = synthetic_capture()
        raw["entry"]["overlap"] = descriptor([9, 9], 0.1)
        with self.assertRaisesRegex(ValueError, "overlap shape"):
            curate_diat_trafo_grad_capture(
                raw,
                expected_input_sha256="1" * 64,
                expected_script_sha256="2" * 64,
            )

    def test_nonfinite_descriptor_value_is_rejected(self):
        raw = synthetic_capture()
        raw["entry"]["overlap"]["values"][0] = float("nan")
        with self.assertRaisesRegex(ValueError, "non-finite"):
            curate_diat_trafo_grad_capture(
                raw,
                expected_input_sha256="1" * 64,
                expected_script_sha256="2" * 64,
            )

    def test_missing_gemm_call_is_rejected(self):
        raw = synthetic_capture()
        raw["gemm_calls"].pop()
        with self.assertRaisesRegex(ValueError, "GEMM call count"):
            curate_diat_trafo_grad_capture(
                raw,
                expected_input_sha256="1" * 64,
                expected_script_sha256="2" * 64,
            )

    def test_gemm_accumulation_beta_mismatch_is_rejected(self):
        raw = synthetic_capture()
        accumulation = next(call for call in raw["gemm_calls"] if call["beta"] == 1.0)
        accumulation["beta"] = 0.0
        with self.assertRaisesRegex(ValueError, "GEMM call .* beta"):
            curate_diat_trafo_grad_capture(
                raw,
                expected_input_sha256="1" * 64,
                expected_script_sha256="2" * 64,
            )

    def test_missing_gemm_hash_is_rejected(self):
        raw = synthetic_capture()
        del raw["gemm_calls"][0]["c_return_sha256"]
        with self.assertRaisesRegex(ValueError, "c_return_sha256"):
            curate_diat_trafo_grad_capture(
                raw,
                expected_input_sha256="1" * 64,
                expected_script_sha256="2" * 64,
            )

    def test_valid_exchange_call_topology_is_curated(self):
        curated = curate_exchange_call_topology(
            synthetic_exchange_capture(),
            expected_input_sha256={"water": "3" * 64, "tio2": "4" * 64},
            expected_script_sha256="2" * 64,
        )
        self.assertEqual(curated["cases"][0]["counts"]["get_kfock"], 2)
        self.assertEqual(len(curated["cases"]), 2)

    def test_exchange_capture_requires_get_kfock(self):
        raw = synthetic_exchange_capture()
        raw["cases"][0]["events"] = [
            event
            for event in raw["cases"][0]["events"]
            if "get_kfock" not in event["function"]
        ]
        for index, event in enumerate(raw["cases"][0]["events"], start=1):
            event["index"] = index
        raw["cases"][0]["counts"]["get_kfock"] = 0
        with self.assertRaisesRegex(ValueError, "get_kfock"):
            curate_exchange_call_topology(
                raw,
                expected_input_sha256={"water": "3" * 64, "tio2": "4" * 64},
                expected_script_sha256="2" * 64,
            )

    def test_exchange_capture_rejects_unowned_get_kfock_caller(self):
        raw = synthetic_exchange_capture()
        raw["cases"][0]["events"][2]["caller"] = "unrelated_worker"
        raw["cases"][0]["events"][2]["call_stack"] = ["unrelated_worker"]
        with self.assertRaisesRegex(ValueError, "get_kfock caller"):
            curate_exchange_call_topology(
                raw,
                expected_input_sha256={"water": "3" * 64, "tio2": "4" * 64},
                expected_script_sha256="2" * 64,
            )

    def test_exchange_capture_rejects_wrong_case_input(self):
        raw = synthetic_exchange_capture()
        raw["cases"][1]["input_sha256"] = "5" * 64
        with self.assertRaisesRegex(ValueError, "tio2 input"):
            curate_exchange_call_topology(
                raw,
                expected_input_sha256={"water": "3" * 64, "tio2": "4" * 64},
                expected_script_sha256="2" * 64,
            )


if __name__ == "__main__":
    unittest.main()
