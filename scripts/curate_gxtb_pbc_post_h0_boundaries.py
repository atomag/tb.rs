#!/usr/bin/env python3
"""Curate the released x86 post-H0 derivative contractions into a sharp fixture."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
BINARY = ROOT / "ref/xtb-gxtb/gxtb_x64/bin/xtb"
DEFAULT_LOG = ROOT / "var/gxtb_recovery/o12_periodic/nacoo2_post_h0_boundaries_v.gdb.log"
CAPTURE_SCRIPT = ROOT / "var/gxtb_recovery/o12_periodic/capture_nacl_post_h0_boundaries_native.gdb"
OWNER_PROBE = ROOT / "var/gxtb_recovery/o12_periodic/probe_post_h0_virtual_owner.gdb"
OWNER_PROBE_LOG = (
    ROOT / "var/gxtb_recovery/o12_periodic/nacoo2_post_h0_virtual_owner_v.gdb.log"
)
DEFAULT_OUTPUT = (
    ROOT
    / "crates/tb/tests/fixtures/gxtb/pbc_o12/nacoo2_layered"
    / "post_h0_boundaries.json"
)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_descriptor(value: dict[str, Any], shape: list[int], label: str) -> list[float]:
    require(value["rank"] == len(shape), f"{label}: rank")
    require(value["extents"] == shape, f"{label}: extents")
    values = [float(item) for item in value["values"]]
    require(len(values) == math.prod(shape), f"{label}: value count")
    require(all(math.isfinite(item) for item in values), f"{label}: non-finite")
    return values


def max_abs_difference(left: list[float], right: list[float]) -> float:
    require(len(left) == len(right), "boundary arrays have different extents")
    return max((abs(a - b) for a, b in zip(left, right)), default=0.0)


def max_abs_difference_witness(left: list[float], right: list[float]) -> dict[str, float | int]:
    require(len(left) == len(right), "boundary arrays have different extents")
    index = max(range(len(left)), key=lambda item: abs(left[item] - right[item]))
    return {
        "fortran_linear_index_zero_based": index,
        "before": left[index],
        "after": right[index],
        "delta": right[index] - left[index],
        "abs_delta": abs(right[index] - left[index]),
    }


def parse_records(path: Path) -> list[dict[str, Any]]:
    records = [
        json.loads(line)
        for line in path.read_text().splitlines()
        if line.startswith("{")
    ]
    expected = ["h0_return"]
    for _ in range(4):
        expected.extend(["post_h0_dgemv_entry", "post_h0_dgemv_return"])
    expected.append("singlepoint_return")
    actual = [record.get("boundary") for record in records]
    require(actual == expected, f"post-H0 boundary sequence changed: {actual}")
    for call in range(1, 5):
        entry = records[2 * call - 1]
        returned = records[2 * call]
        require(entry.get("call") == call, f"dgemv {call}: entry call number")
        require(returned.get("call") == call, f"dgemv {call}: return call number")
        require(
            "tblite_xtb_singlepoint" in entry.get("caller", ""),
            f"dgemv {call}: caller",
        )
    return records


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", type=Path, default=DEFAULT_LOG)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    log_path = args.log.resolve()
    output_path = args.output.resolve()
    records = parse_records(log_path)
    nat = 8
    gradient_shape = [3, nat]
    sigma_shape = [3, 3]

    h0_gradient = validate_descriptor(records[0]["gradient"], gradient_shape, "h0 gradient")
    h0_sigma = validate_descriptor(records[0]["sigma"], sigma_shape, "h0 sigma")
    entries: dict[int, list[float]] = {}
    returns: dict[int, list[float]] = {}
    sources: dict[int, list[float]] = {}
    for call in range(1, 5):
        entry = records[2 * call - 1]
        returned = records[2 * call]
        shape = gradient_shape if call in (1, 3) else sigma_shape
        entries[call] = validate_descriptor(entry["target"], shape, f"dgemv {call} entry")
        returns[call] = validate_descriptor(returned["target"], shape, f"dgemv {call} return")
        sources[call] = validate_descriptor(entry["source"], [nat], f"dgemv {call} source")

    final_gradient = validate_descriptor(
        records[-1]["gradient"], gradient_shape, "singlepoint gradient"
    )
    final_sigma = validate_descriptor(records[-1]["sigma"], sigma_shape, "singlepoint sigma")
    summary = {
        "h0_to_dgemv1_gradient_adjacency": max_abs_difference(h0_gradient, entries[1]),
        "h0_to_dgemv2_sigma_adjacency": max_abs_difference(h0_sigma, entries[2]),
        "dgemv1_to_dgemv3_gradient_adjacency": max_abs_difference(returns[1], entries[3]),
        "dgemv2_to_dgemv4_sigma_adjacency": max_abs_difference(returns[2], entries[4]),
        "dgemv3_to_singlepoint_gradient_residual": max_abs_difference(
            returns[3], final_gradient
        ),
        "dgemv4_to_singlepoint_sigma_residual": max_abs_difference(returns[4], final_sigma),
        "dgemv_mutation_max_abs": {
            str(call): max_abs_difference(entries[call], returns[call])
            for call in range(1, 5)
        },
        "source_pair_max_abs": {
            "calls_1_2": max_abs_difference(sources[1], sources[2]),
            "calls_3_4": max_abs_difference(sources[3], sources[4]),
            "first_pair_to_second_pair": max_abs_difference(sources[1], sources[3]),
        },
        "remaining_cartesian_residual_witness": max_abs_difference_witness(
            returns[3], final_gradient
        ),
    }

    payload = {
        "schema": "gxtb-o12-pbc-post-h0-boundaries-v1",
        "case": "nacoo2_layered",
        "method": "gxtb",
        "purpose": (
            "make the first post-H0 derivative divergence visible at the released H0 "
            "CN contractions, q-vSZP basis-gradient writer, q-vSZP CN contractions, "
            "and the following singlepoint boundary"
        ),
        "binary": {
            "path": str(BINARY.relative_to(ROOT)),
            "architecture": "x86_64",
            "version": "6.7.1 (26dd68d)",
            "sha256": sha256_file(BINARY),
        },
        "capture": {
            "writer_log_path": str(log_path.relative_to(ROOT)),
            "writer_log_sha256": sha256_file(log_path),
            "script": str(CAPTURE_SCRIPT.relative_to(ROOT)),
            "script_sha256": sha256_file(CAPTURE_SCRIPT),
            "omp_num_threads": 1,
            "ptrace": True,
            "security_confinement": "disabled",
        },
        "ownership_evidence": {
            "h0_cn_contract_source": "ref/tblite/src/tblite/xtb/singlepoint.f90:319",
            "h0_cn_contract_order": ["dcndr_dEdcn", "dcndL_dEdcn"],
            "qvszp_virtual_call_pc": "0x13e3b78",
            "qvszp_virtual_target_pc": "0x1a9d5e0",
            "qvszp_virtual_target_symbol": "tblite_basis_qvszp_mp_get_basis_gradient_",
            "owner_probe_script": str(OWNER_PROBE.relative_to(ROOT)),
            "owner_probe_script_sha256": sha256_file(OWNER_PROBE),
            "owner_probe_log": str(OWNER_PROBE_LOG.relative_to(ROOT)),
            "owner_probe_log_sha256": sha256_file(OWNER_PROBE_LOG),
        },
        "writer_order": [
            "h0_integral_return",
            "h0_cn_cartesian_contraction",
            "h0_cn_lattice_contraction",
            "qvszp_basis_gradient",
            "qvszp_cn_cartesian_contraction",
            "qvszp_cn_lattice_contraction",
            "singlepoint_return",
        ],
        "records": records,
        "summary": summary,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2) + "\n")
    print(output_path.relative_to(ROOT))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
