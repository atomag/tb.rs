#!/usr/bin/env python3
"""Curate a frozen-state periodic derivative writer ledger from x86 GDB evidence."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
BINARY = ROOT / "ref/xtb-gxtb/gxtb_x64/bin/xtb"
DEFAULT_STATE = ROOT / "var/gxtb_recovery/o12_periodic/nacoo2_final_state_grad_v.json"
DEFAULT_LOG = ROOT / "var/gxtb_recovery/o12_periodic/nacoo2_derivative_writers_v.gdb.log"
CAPTURE_SCRIPT = ROOT / "var/gxtb_recovery/o12_periodic/capture_nacl_h0_derivative_native.gdb"
DEFAULT_OUTPUT = (
    ROOT
    / "crates/tb/tests/fixtures/gxtb/pbc_o12/nacoo2_layered"
    / "derivative_boundaries.json"
)

EXPECTED_EVENTS = [
    ("o12_derivative_call", None),
    ("o12_nacl_coulomb_writer_stage", "post_tb1"),
    ("o12_nacl_coulomb_writer_stage", "post_tb2"),
    ("o12_nacl_coulomb_writer_stage", "post_aes"),
    ("o12_nacl_coulomb_writer_stage", "post_tb3"),
    ("o12_nacl_coulomb_writer_stage", "post_tb4"),
    ("o12_nacl_derivative_writer", "coulomb_tb_aes"),
    ("o12_nacl_derivative_stage", "post_dispersion_pre_exchange"),
    ("o12_nacl_derivative_writer", "exchange_with_overlap"),
    ("o12_nacl_derivative_writer", "gxtb_repulsion"),
    ("o12_nacl_h0_derivative_entry", None),
    ("o12_nacl_h0_derivative_return", None),
]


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


def validate_descriptor(descriptor: dict[str, Any], label: str) -> None:
    shape = [int(value) for value in descriptor["shape"]]
    values = [float(value) for value in descriptor["values"]]
    require(math.prod(shape) == len(values), f"{label}: extent")
    require(all(math.isfinite(value) for value in values), f"{label}: non-finite")
    require(f64_sha256(values) == descriptor["sha256"], f"{label}: SHA-256")


def vector(record: dict[str, Any], name: str, extent: int) -> list[float]:
    values = [float(value) for value in record[name]]
    require(len(values) == extent, f"{record['event']}.{name}: extent")
    require(all(math.isfinite(value) for value in values), f"{record['event']}.{name}: non-finite")
    return values


def max_abs_difference(left: list[float], right: list[float]) -> float:
    require(len(left) == len(right), "adjacent derivative vectors have different extents")
    return max((abs(a - b) for a, b in zip(left, right)), default=0.0)


def parse_records(path: Path) -> list[dict[str, Any]]:
    records = []
    for line in path.read_text().splitlines():
        if not line.startswith("{"):
            continue
        records.append(json.loads(line))
    actual = [(record["event"], record.get("label")) for record in records]
    require(actual == EXPECTED_EVENTS, f"derivative writer sequence changed: {actual}")
    require(
        records[0].get("symbol") == "tblite_basis_qvszp_mp_get_coeff_derivs_",
        "q-vSZP coefficient callback was not reached",
    )
    return records


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--state", type=Path, default=DEFAULT_STATE)
    parser.add_argument("--log", type=Path, default=DEFAULT_LOG)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    state_path = args.state.resolve()
    log_path = args.log.resolve()
    output_path = args.output.resolve()
    state = json.loads(state_path.read_text())
    require(state["tag"] == "O12_FINAL_ACCEPTED_STATE", "accepted-state tag")
    require(state["case"] == "nacoo2_layered", "accepted-state case")
    require(state["cycle"] == 90, "accepted-state cycle")
    require(state["pc"] == "0x12235ee", "accepted-state PC")
    for field in ("density", "qat", "qsh", "dpat", "qpat"):
        validate_descriptor(state[field], f"accepted_state.{field}")

    records = parse_records(log_path)
    nat = int(state["qat"]["shape"][0])
    gradient_extent = 3 * nat
    sigma_extent = 9

    # Normalize the cumulative writer stages into one explicit adjacency
    # ledger. The x86 exchange callback assigns sigma rather than accumulating
    # it; retaining before/after is therefore essential.
    coulomb = records[6]
    dispersion = records[7]
    exchange = records[8]
    repulsion = records[9]
    h0_return = records[11]
    adjacency = {
        "coulomb_return_to_dispersion_return_gradient": max_abs_difference(
            vector(coulomb, "gradient_after", gradient_extent),
            vector(dispersion, "gradient", gradient_extent),
        ),
        "dispersion_return_to_exchange_entry_gradient": max_abs_difference(
            vector(dispersion, "gradient", gradient_extent),
            vector(exchange, "gradient_before", gradient_extent),
        ),
        "exchange_return_to_repulsion_entry_gradient": max_abs_difference(
            vector(exchange, "gradient_after", gradient_extent),
            vector(repulsion, "gradient_before", gradient_extent),
        ),
        "repulsion_return_to_h0_entry_gradient": max_abs_difference(
            vector(repulsion, "gradient_after", gradient_extent),
            [float(value) for value in records[10]["gradient"]["values"]],
        ),
        "h0_return_gradient_max_abs": max(
            abs(value) for value in h0_return["gradient_after"]["values"]
        ),
        "h0_return_sigma_max_abs": max(
            abs(value) for value in h0_return["sigma_after"]["values"]
        ),
    }
    # Sigma adjacency is deliberately not required: the recovered 3D exchange
    # owner assigns its target from the first three gradient vectors.

    payload = {
        "schema": "gxtb-o12-pbc-derivative-boundaries-v1",
        "case": "nacoo2_layered",
        "method": "gxtb",
        "purpose": "localize derivative owners at one exact accepted x86 state before the post-H0 q-vSZP tail",
        "binary": {
            "path": str(BINARY.relative_to(ROOT)),
            "architecture": "x86_64",
            "version": "6.7.1 (26dd68d)",
            "sha256": sha256_file(BINARY),
        },
        "capture": {
            "selected_scf_worker": "tblite_scf_iterator_mp_next_scf_.V",
            "accepted_state_path": str(state_path.relative_to(ROOT)),
            "accepted_state_sha256": sha256_file(state_path),
            "writer_log_path": str(log_path.relative_to(ROOT)),
            "writer_log_sha256": sha256_file(log_path),
            "script": str(CAPTURE_SCRIPT.relative_to(ROOT)),
            "script_sha256": sha256_file(CAPTURE_SCRIPT),
            "omp_num_threads": 1,
        },
        "accepted_state": state,
        "writer_order": [
            "tb1",
            "tb2",
            "aes",
            "tb3",
            "tb4",
            "dispersion",
            "exchange_with_overlap",
            "gxtb_repulsion",
            "h0_integral_return",
            "post_h0_qvszp_tail_not_yet_captured",
        ],
        "records": records,
        "gradient_adjacency": adjacency,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2) + "\n")
    print(output_path.relative_to(ROOT))


if __name__ == "__main__":
    main()
