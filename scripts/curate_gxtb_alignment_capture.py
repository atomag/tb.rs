#!/usr/bin/env python3
"""Validate and curate targeted released-binary g-xTB alignment captures."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import struct
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_BINARY_SHA256 = (
    "1b4e30b68ed4e88b4075f60d97f4756ee440fe92d3294cc20826d53f8121cd26"
)
CAPTURE_EVENT = "o13_diat_trafo_grad_topology"
EXCHANGE_EVENT = "o13_exchange_call_topology"
SDIM = [1, 4, 9, 16, 25, 36, 49]


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def f64_sha256(values: list[float]) -> str:
    return hashlib.sha256(struct.pack(f"<{len(values)}d", *values)).hexdigest()


def is_sha256(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def expected_gemm_sequence(dimj: int, dimi: int) -> list[dict[str, Any]]:
    """Return the dynamic GEMM sequence in ref/tblite diat_trafo_grad."""

    result_shape = [dimj, dimi]
    left_shape = [dimj, dimj]
    right_shape = [dimi, dimi]
    sequence: list[dict[str, Any]] = []

    def product(
        label: str,
        a_shape: list[int],
        b_shape: list[int],
        transa: str,
        transb: str,
        beta: float,
    ) -> None:
        sequence.append(
            {
                "stage": label,
                "a_shape": a_shape,
                "b_shape": b_shape,
                "c_shape": result_shape,
                "transa": transa,
                "transb": transb,
                "alpha": 1.0,
                "beta": beta,
            }
        )

    def transform_to_diatomic(label: str) -> None:
        product(f"{label}.left", left_shape, result_shape, "T", "N", 0.0)
        product(f"{label}.right", result_shape, right_shape, "N", "N", 0.0)

    transform_to_diatomic("forward.oso")
    for direction in range(3):
        transform_to_diatomic(f"forward.doso[{direction}]")
        transform_to_diatomic(f"forward.osdo[{direction}]")
        transform_to_diatomic(f"forward.odso[{direction}]")

    product("back.overlap.left", left_shape, result_shape, "N", "N", 0.0)
    product("back.overlap.right", result_shape, right_shape, "N", "T", 0.0)

    for direction in range(3):
        for term, beta in [
            ("doso_left", 0.0),
            ("osdo_right", 1.0),
            ("doso_inner", 1.0),
            ("odso_inner", 1.0),
            ("osdo_inner", 1.0),
        ]:
            product(
                f"back.doverlap[{direction}].{term}.left",
                left_shape,
                result_shape,
                "N",
                "N",
                0.0,
            )
            product(
                f"back.doverlap[{direction}].{term}.right",
                result_shape,
                right_shape,
                "N",
                "T",
                beta,
            )

    require(len(sequence) == 52, "internal GEMM sequence length")
    return sequence


def validate_descriptor(
    descriptor: dict[str, Any], expected_shape: list[int], label: str
) -> dict[str, Any]:
    shape = [int(value) for value in descriptor.get("shape", [])]
    require(shape == expected_shape, f"{label} shape {shape}, expected {expected_shape}")
    strides = [int(value) for value in descriptor.get("strides", [])]
    require(len(strides) == len(shape), f"{label} stride rank")
    values = [float(value) for value in descriptor.get("values", [])]
    require(len(values) == math.prod(shape), f"{label} value extent")
    require(all(math.isfinite(value) for value in values), f"{label} non-finite value")
    require(is_sha256(descriptor.get("sha256")), f"{label} SHA-256 format")
    require(f64_sha256(values) == descriptor["sha256"], f"{label} SHA-256 mismatch")
    return {
        "shape": shape,
        "strides": strides,
        "sha256": descriptor["sha256"],
        "values": values,
    }


def parse_capture_records(text: str) -> list[dict[str, Any]]:
    return parse_event_records(text, CAPTURE_EVENT)


def parse_event_records(text: str, event: str) -> list[dict[str, Any]]:
    records = []
    for line in text.splitlines():
        start = line.find("{")
        if start < 0:
            continue
        try:
            record = json.loads(line[start:])
        except json.JSONDecodeError:
            continue
        if record.get("event") == event:
            records.append(record)
    require(len(records) == 1, f"expected exactly one {event} record")
    return records


def curate_exchange_call_topology(
    raw: dict[str, Any],
    *,
    expected_input_sha256: dict[str, str],
    expected_script_sha256: str,
) -> dict[str, Any]:
    require(raw.get("event") == EXCHANGE_EVENT, "exchange capture event")
    require(
        raw.get("schema") == "gxtb-o13-exchange-call-topology-raw-v1",
        "raw exchange capture schema",
    )
    provenance = raw.get("provenance", {})
    require(
        provenance.get("binary_sha256") == EXPECTED_BINARY_SHA256,
        "released binary SHA-256 mismatch",
    )
    require(
        provenance.get("capture_script_sha256") == expected_script_sha256,
        "exchange capture script SHA-256 mismatch",
    )
    require(provenance.get("architecture") == "x86_64", "exchange architecture")
    require(provenance.get("omp_num_threads") == 1, "exchange OMP thread count")
    require(set(expected_input_sha256) == {"water", "tio2"}, "expected exchange cases")

    raw_cases = raw.get("cases", [])
    require(isinstance(raw_cases, list), "exchange cases")
    require(
        {case.get("case") for case in raw_cases} == {"water", "tio2"},
        "exchange capture requires water and tio2",
    )
    allowed_functions = {
        "tblite_scf_iterator_mp_next_scf_.V": "next_scf",
        "tblite_exchange_type_mp_get_potential_w_overlap_": "get_potential_w_overlap",
        "tblite_exchange_type_mp_get_energy_w_overlap_.V": "get_energy_w_overlap",
        "tblite_exchange_fock_mp_get_kfock_.V": "get_kfock",
    }
    curated_cases = []
    for case in raw_cases:
        label = str(case.get("case"))
        expected_input = expected_input_sha256[label]
        require(is_sha256(expected_input), f"expected {label} input SHA-256 format")
        require(case.get("input_sha256") == expected_input, f"{label} input SHA-256 mismatch")
        events = case.get("events", [])
        require(isinstance(events, list) and events, f"{label} exchange events")
        actual_counts = {name: 0 for name in allowed_functions.values()}
        curated_events = []
        active_cycle = 0
        for index, event in enumerate(events, start=1):
            require(int(event.get("index", -1)) == index, f"{label} event {index} index")
            function = str(event.get("function", ""))
            require(function in allowed_functions, f"{label} event {index} function")
            owner = allowed_functions[function]
            actual_counts[owner] += 1
            caller = str(event.get("caller", ""))
            call_stack = [str(name) for name in event.get("call_stack", [])]
            require(call_stack and call_stack[0] == caller, f"{label} {owner} call stack")
            if owner == "next_scf":
                active_cycle += 1
            else:
                require(active_cycle > 0, f"{label} {owner} before next_scf")
            if owner in {"get_potential_w_overlap", "get_energy_w_overlap"}:
                require(
                    any(
                        name.startswith("tblite_scf_iterator_mp_next_scf_")
                        for name in call_stack
                    ),
                    f"{label} {owner} caller",
                )
            if owner == "get_kfock":
                require(
                    any(
                        name.startswith("tblite_exchange_type_mp_get_potential_w_overlap_")
                        or name.startswith("tblite_exchange_type_mp_get_energy_w_overlap_")
                        for name in call_stack
                    ),
                    f"{label} get_kfock caller",
                )
            caller_pc = str(event.get("caller_pc", ""))
            require(caller_pc.startswith("0x"), f"{label} event {index} caller PC")
            shapes = event.get("descriptor_shapes", [])
            require(isinstance(shapes, list), f"{label} event {index} descriptor shapes")
            if owner != "next_scf":
                require(shapes, f"{label} event {index} descriptor shapes")
            curated_shapes = []
            for shape in shapes:
                parsed_shape = [int(extent) for extent in shape]
                require(1 <= len(parsed_shape) <= 3, f"{label} event {index} descriptor rank")
                require(
                    all(0 < extent <= 100000 for extent in parsed_shape),
                    f"{label} event {index} descriptor extent",
                )
                curated_shapes.append(parsed_shape)
            curated_events.append(
                {
                    "index": index,
                    "scf_cycle": active_cycle,
                    "function": function,
                    "caller": caller,
                    "call_stack": call_stack,
                    "caller_pc": caller_pc,
                    "descriptor_shapes": curated_shapes,
                }
            )

        recorded_counts = {key: int(value) for key, value in case.get("counts", {}).items()}
        require(recorded_counts == actual_counts, f"{label} exchange call counts")
        for owner, count in actual_counts.items():
            require(count > 0, f"{label} missing {owner}")
        require(
            actual_counts["get_potential_w_overlap"] == actual_counts["next_scf"]
            and actual_counts["get_energy_w_overlap"] == actual_counts["next_scf"],
            f"{label} exchange owner count per SCF cycle",
        )
        curated_cases.append(
            {
                "case": label,
                "input_sha256": expected_input,
                "arguments": str(case.get("arguments", "")),
                "counts": actual_counts,
                "events": curated_events,
            }
        )

    curated_cases.sort(key=lambda case: case["case"])
    return {
        "schema": "gxtb-o13-exchange-call-topology-v1",
        "purpose": "Released default-SCF exchange owner call topology",
        "provenance": copy.deepcopy(provenance),
        "cases": curated_cases,
    }


def curate_diat_trafo_grad_capture(
    raw: dict[str, Any], *, expected_input_sha256: str, expected_script_sha256: str
) -> dict[str, Any]:
    require(raw.get("event") == CAPTURE_EVENT, "capture event")
    require(
        raw.get("schema") == "gxtb-o13-diat-trafo-grad-topology-raw-v1",
        "raw capture schema",
    )
    provenance = raw.get("provenance", {})
    require(
        provenance.get("binary_sha256") == EXPECTED_BINARY_SHA256,
        "released binary SHA-256 mismatch",
    )
    require(is_sha256(expected_input_sha256), "expected input SHA-256 format")
    require(is_sha256(expected_script_sha256), "expected script SHA-256 format")
    require(
        provenance.get("input_sha256") == expected_input_sha256,
        "input SHA-256 mismatch",
    )
    require(
        provenance.get("capture_script_sha256") == expected_script_sha256,
        "capture script SHA-256 mismatch",
    )
    require(provenance.get("architecture") == "x86_64", "capture architecture")
    require(provenance.get("omp_num_threads") == 1, "capture OMP thread count")
    require(
        raw.get("function") == "tblite_integral_diat_trafo_mp_diat_trafo_grad_",
        "diat_trafo_grad function",
    )
    require(
        str(raw.get("function_variant", "")).startswith(
            "tblite_integral_diat_trafo_mp_diat_trafo_grad_."
        ),
        "diat_trafo_grad function variant",
    )
    require(
        str(raw.get("caller", "")).startswith(
            "tblite_xtb_h0_mp_get_hamiltonian_gradient_"
        ),
        "released H0 caller mismatch",
    )

    maxlj = int(raw.get("maxlj", -1))
    maxli = int(raw.get("maxli", -1))
    require(0 <= maxlj < len(SDIM) and 0 <= maxli < len(SDIM), "angular extent")
    dimj = SDIM[maxlj]
    dimi = SDIM[maxli]
    require(max(maxlj, maxli) == 3, "UO2Cl2 capture must exercise spdf maxl=3")
    require(16 in (dimj, dimi), "UO2Cl2 capture must have one spdf dimension")

    vector = [float(value) for value in raw.get("vec", [])]
    require(len(vector) == 3 and all(math.isfinite(value) for value in vector), "vector")
    require(sum(value * value for value in vector) > 0.0, "nonzero vector")
    for field in ["ksig", "kpi", "kdel"]:
        require(math.isfinite(float(raw.get(field, math.nan))), f"finite {field}")

    # The released H0 caller owns a square sdim(maxl) work block and passes
    # maxlj/maxli separately.  The 52 GEMMs operate only on the rectangular
    # active window (dimj, dimi), but the boundary capture deliberately pins
    # the complete caller-owned entry/return descriptors.
    capacity = SDIM[max(maxlj, maxli)]
    overlap_shape = [capacity, capacity]
    doverlap_shape = [3, capacity, capacity]
    entry = raw.get("entry", {})
    returned = raw.get("return", {})
    curated_entry = {
        "overlap": validate_descriptor(entry.get("overlap", {}), overlap_shape, "entry overlap"),
        "doverlap": validate_descriptor(
            entry.get("doverlap", {}), doverlap_shape, "entry doverlap"
        ),
    }
    curated_return = {
        "overlap": validate_descriptor(
            returned.get("overlap", {}), overlap_shape, "return overlap"
        ),
        "doverlap": validate_descriptor(
            returned.get("doverlap", {}), doverlap_shape, "return doverlap"
        ),
    }

    expected_calls = expected_gemm_sequence(dimj, dimi)
    calls = raw.get("gemm_calls", [])
    require(
        len(calls) == len(expected_calls),
        f"GEMM call count {len(calls)}, expected {len(expected_calls)}",
    )
    curated_calls = []
    for index, (call, expected) in enumerate(zip(calls, expected_calls), start=1):
        require(int(call.get("index", -1)) == index, f"GEMM call {index} index")
        for field in [
            "stage",
            "a_shape",
            "b_shape",
            "c_shape",
            "transa",
            "transb",
            "alpha",
            "beta",
        ]:
            require(
                call.get(field) == expected[field],
                f"GEMM call {index} {field}: {call.get(field)!r}, expected {expected[field]!r}",
            )
        require(str(call.get("caller_pc", "")).startswith("0x"), f"GEMM call {index} caller_pc")
        for field in [
            "a_sha256",
            "b_sha256",
            "c_entry_sha256",
            "c_return_sha256",
        ]:
            require(is_sha256(call.get(field)), f"GEMM call {index} {field}")
        curated_calls.append(copy.deepcopy(call))

    require(
        curated_entry["overlap"]["sha256"] != curated_return["overlap"]["sha256"]
        or curated_entry["doverlap"]["sha256"]
        != curated_return["doverlap"]["sha256"],
        "vacuous diat_trafo_grad return",
    )

    return {
        "schema": "gxtb-o13-diat-trafo-grad-topology-v1",
        "purpose": "Released UO2Cl2 spdf diatomic overlap-gradient GEMM topology",
        "provenance": copy.deepcopy(provenance),
        "function": raw["function"],
        "function_variant": raw["function_variant"],
        "caller": raw["caller"],
        "maxlj": maxlj,
        "maxli": maxli,
        "dimensions": {"dimj": dimj, "dimi": dimi},
        "vec": vector,
        "ksig": float(raw["ksig"]),
        "kpi": float(raw["kpi"]),
        "kdel": float(raw["kdel"]),
        "entry": curated_entry,
        "gemm_calls": curated_calls,
        "return": curated_return,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--kind", choices=["diat", "exchange"], default="diat")
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--tio2-input", type=Path)
    parser.add_argument("--script", type=Path, required=True)
    args = parser.parse_args()

    require(sha256_file(args.binary) == EXPECTED_BINARY_SHA256, "binary file SHA-256")
    script_sha256 = sha256_file(args.script)
    if args.kind == "diat":
        raw = parse_capture_records(args.log.read_text())[0]
        curated = curate_diat_trafo_grad_capture(
            raw,
            expected_input_sha256=sha256_file(args.input),
            expected_script_sha256=script_sha256,
        )
        input_provenance: dict[str, Any] = {
            "input": str(args.input.resolve().relative_to(ROOT))
        }
    else:
        require(args.tio2_input is not None, "exchange capture requires --tio2-input")
        raw = parse_event_records(args.log.read_text(), EXCHANGE_EVENT)[0]
        curated = curate_exchange_call_topology(
            raw,
            expected_input_sha256={
                "water": sha256_file(args.input),
                "tio2": sha256_file(args.tio2_input),
            },
            expected_script_sha256=script_sha256,
        )
        input_provenance = {
            "inputs": {
                "water": str(args.input.resolve().relative_to(ROOT)),
                "tio2": str(args.tio2_input.resolve().relative_to(ROOT)),
            }
        }
    curated["provenance"].update(
        {
            "binary": str(args.binary.resolve().relative_to(ROOT)),
            **input_provenance,
            "capture_script": str(args.script.resolve().relative_to(ROOT)),
            "capture_log": str(args.log.resolve().relative_to(ROOT)),
            "capture_log_sha256": sha256_file(args.log),
        }
    )
    args.output.write_text(json.dumps(curated, indent=2) + "\n")
    print(args.output)
    if args.kind == "diat":
        print(f"gemm_calls={len(curated['gemm_calls'])}")
        print(f"dimensions={curated['dimensions']}")
    else:
        for case in curated["cases"]:
            print(f"{case['case']}={case['counts']}")


if __name__ == "__main__":
    main()
