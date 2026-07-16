#!/usr/bin/env python3
"""Curate sharp g-xTB PBC SCF boundaries from an x86 JSONL capture.

The durable GDB capture is intentionally exhaustive.  Release/debug tests use
this smaller fixture instead: the first four macrocycles (including the first
released Fock-DIIS boundary) and the terminal accepted state.  Every selected
cycle retains the complete eight-label ownership chain, while summary deltas
make the first changed boundary visible without inspecting large matrices.
"""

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
CAPTURE_SCRIPT = ROOT / "var/gxtb_recovery/o9_cycles/capture_cycles.gdb"
DEFAULT_CAPTURE = (
    ROOT / "var/gxtb_recovery/o12_periodic/nacoo2_scf_cycles_x86_v.jsonl"
)
DEFAULT_OUTPUT = (
    ROOT
    / "crates/tb/tests/fixtures/gxtb/pbc_o12/nacoo2_layered"
    / "macrocycle_boundaries.json"
)

LABELS = {
    "source_state",
    "post_mixer_source_state",
    "exchange_sources",
    "raw_pre_fock_mixer",
    "solve_input",
    "output_state",
    "convergence_mixer_error",
    "convergence",
}
EXPECTED_PCS = {
    "source_state": "0x1222a60",
    "post_mixer_source_state": "0x1223180",
    "exchange_sources": "0x1c0d06f",
    "raw_pre_fock_mixer": "0x122344f",
    "solve_input": "0x1212da0",
    "output_state": "0x12235ee",
    "convergence_mixer_error": "0x1227d73",
    "convergence": "0x1227de1",
}
STATE_FIELDS = ("density", "qat", "qsh", "dpat", "qpat")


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


def descriptor_values(descriptor: dict[str, Any], label: str) -> list[float]:
    values = [float(value) for value in descriptor["values"]]
    shape = [int(extent) for extent in descriptor["shape"]]
    require(math.prod(shape) == len(values), f"{label}: descriptor extent")
    require(f64_sha256(values) == descriptor["sha256"], f"{label}: descriptor hash")
    require(all(math.isfinite(value) for value in values), f"{label}: non-finite value")
    return values


def difference_stats(
    lhs: dict[str, Any], rhs: dict[str, Any], label: str
) -> dict[str, float]:
    require(lhs["shape"] == rhs["shape"], f"{label}: shape mismatch")
    lhs_values = descriptor_values(lhs, f"{label}.lhs")
    rhs_values = descriptor_values(rhs, f"{label}.rhs")
    differences = [left - right for left, right in zip(lhs_values, rhs_values)]
    return {
        "max_abs": max((abs(value) for value in differences), default=0.0),
        "frobenius": math.sqrt(sum(value * value for value in differences)),
    }


def state_difference(
    lhs: dict[str, Any], rhs: dict[str, Any], label: str
) -> dict[str, dict[str, float]]:
    return {
        field: difference_stats(lhs[field], rhs[field], f"{label}.{field}")
        for field in STATE_FIELDS
    }


def load_capture(path: Path) -> dict[tuple[int, str], dict[str, Any]]:
    records: dict[tuple[int, str], dict[str, Any]] = {}
    for line_number, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        record = json.loads(line)
        require(record.get("tag") == "O9_CYCLE_CAPTURE", f"line {line_number}: tag")
        cycle = int(record["cycle"])
        label = str(record["label"])
        key = (cycle, label)
        require(key not in records, f"line {line_number}: duplicate {key}")
        require(label in LABELS, f"line {line_number}: unexpected label {label}")
        require(record["pc"] == EXPECTED_PCS[label], f"line {line_number}: {label} PC")
        for name, descriptor in record["payload"].items():
            if isinstance(descriptor, dict) and "values" in descriptor:
                descriptor_values(descriptor, f"cycle {cycle} {label}.{name}")
        records[key] = record

    cycles = sorted({cycle for cycle, _ in records})
    require(cycles == list(range(1, cycles[-1] + 1)), "capture cycles are not contiguous")
    for cycle in cycles:
        labels = {label for record_cycle, label in records if record_cycle == cycle}
        require(labels == LABELS, f"cycle {cycle}: labels {sorted(labels)}")
    return records


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--capture", type=Path, default=DEFAULT_CAPTURE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    capture = args.capture.resolve()
    output = args.output.resolve()
    records = load_capture(capture)
    terminal_cycle = max(cycle for cycle, _ in records)
    selected_cycles = sorted({1, 2, 3, 4, terminal_cycle})

    checkpoints = []
    for cycle in selected_cycles:
        by_label = {label: records[(cycle, label)] for label in sorted(LABELS)}
        raw = by_label["raw_pre_fock_mixer"]["payload"]["fock"]
        solve = by_label["solve_input"]["payload"]["fock"]
        source = by_label["source_state"]["payload"]
        post_mixer = by_label["post_mixer_source_state"]["payload"]
        summary: dict[str, Any] = {
            "raw_to_solve_fock": difference_stats(raw, solve, f"cycle {cycle} raw_to_solve"),
            "source_state_mixer_delta": state_difference(
                source, post_mixer, f"cycle {cycle} source_to_post_mixer"
            ),
        }
        if cycle < terminal_cycle:
            next_source = records[(cycle + 1, "source_state")]["payload"]
            summary["output_to_next_cycle_entry"] = state_difference(
                by_label["output_state"]["payload"],
                next_source,
                f"cycle {cycle} output_to_next_entry",
            )
        checkpoints.append(
            {
                "cycle": cycle,
                "role": (
                    "initial_raw_owner"
                    if cycle == 1
                    else "first_fock_diis_boundary"
                    if cycle == 4
                    else "terminal_accepted_state"
                    if cycle == terminal_cycle
                    else "full_fock_damping_boundary"
                ),
                "summary": summary,
                "records": by_label,
            }
        )

    relative_capture = capture.relative_to(ROOT)
    payload = {
        "schema": "gxtb-o12-pbc-macrocycle-boundaries-v1",
        "case": "nacoo2_layered",
        "method": "gxtb",
        "purpose": "localize the first live divergence after exact fixed-state raw-Fock ownership",
        "binary": {
            "path": str(BINARY.relative_to(ROOT)),
            "architecture": "x86_64",
            "version": "6.7.1 (26dd68d)",
            "sha256": sha256_file(BINARY),
        },
        "capture": {
            "path": str(relative_capture),
            "sha256": sha256_file(capture),
            "script": str(CAPTURE_SCRIPT.relative_to(ROOT)),
            "script_sha256": sha256_file(CAPTURE_SCRIPT),
            "selected_worker": "tblite_scf_iterator_mp_next_scf_.V",
            "omp_num_threads": 1,
            "terminal_cycle": terminal_cycle,
            "all_cycle_count": terminal_cycle,
            "labels_per_cycle": len(LABELS),
            "expected_pcs": EXPECTED_PCS,
        },
        "selected_cycles": selected_cycles,
        "checkpoints": checkpoints,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2) + "\n")
    print(output.relative_to(ROOT))


if __name__ == "__main__":
    main()
