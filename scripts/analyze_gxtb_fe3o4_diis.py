#!/usr/bin/env python3
"""Compare focused released Fe3O4 SCF boundaries with native Rust traces."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any


BOUNDARIES = (
    "source_density",
    "raw_fock",
    "solve_fock",
    "output_density",
    "atomic_charges",
    "shell_charges",
    "orbital_energies",
    "occupations",
)


def _json_lines(path: Path) -> list[dict[str, Any]]:
    records = []
    for line_number, line in enumerate(path.read_text().splitlines(), 1):
        if not line.startswith("{"):
            continue
        record = json.loads(line)
        if not isinstance(record, dict):
            raise ValueError(f"{path}:{line_number}: JSON record is not an object")
        records.append(record)
    if not records:
        raise ValueError(f"{path}: no JSON records")
    return records


def _released_records(path: Path) -> dict[tuple[int, str], dict[str, Any]]:
    records: dict[tuple[int, str], dict[str, Any]] = {}
    for record in _json_lines(path):
        key = (int(record["cycle"]), str(record["label"]))
        if key in records:
            raise ValueError(f"{path}: duplicate released record {key}")
        records[key] = record["payload"]
    return records


def _rust_records(path: Path) -> dict[int, dict[str, Any]]:
    records: dict[int, dict[str, Any]] = {}
    for record in _json_lines(path):
        if record.get("event") != "rust_macrocycle_trace":
            continue
        cycle = int(record["iteration"])
        if cycle in records:
            raise ValueError(f"{path}: duplicate Rust cycle {cycle}")
        records[cycle] = record
    if not records:
        raise ValueError(f"{path}: no rust_macrocycle_trace records")
    return records


def _descriptor_values(descriptor: dict[str, Any]) -> list[float]:
    values = [float(value) for value in descriptor["values"]]
    shape = [int(extent) for extent in descriptor["shape"]]
    if math.prod(shape) != len(values):
        raise ValueError(f"released descriptor shape {shape} has {len(values)} values")
    return values


def _rust_channel_values(channels: list[dict[str, Any]]) -> list[float]:
    values: list[float] = []
    for expected_channel, channel in enumerate(channels):
        actual_channel = int(channel.get("channel", expected_channel))
        if actual_channel != expected_channel:
            raise ValueError(
                f"Rust channel order {actual_channel}, expected {expected_channel}"
            )
        channel_values = channel.get("values_colmajor", channel.get("values"))
        if channel_values is None:
            raise ValueError("Rust trace channel has no values")
        values.extend(float(value) for value in channel_values)
    return values


def _stats(released: list[float], rust: list[float]) -> dict[str, float]:
    if len(released) != len(rust):
        raise ValueError(f"value extent mismatch: released={len(released)} rust={len(rust)}")
    differences = [actual - expected for expected, actual in zip(released, rust)]
    max_abs = max((abs(value) for value in differences), default=0.0)
    difference_norm = math.sqrt(sum(value * value for value in differences))
    released_norm = math.sqrt(sum(value * value for value in released))
    relative_l2 = difference_norm / max(released_norm, 1.0e-300)
    return {"max_abs": max_abs, "relative_l2": relative_l2}


def analyze(released_path: Path, rust_path: Path, threshold: float) -> dict[str, Any]:
    if threshold < 0.0 or not math.isfinite(threshold):
        raise ValueError("threshold must be finite and nonnegative")
    released = _released_records(Path(released_path))
    rust = _rust_records(Path(rust_path))
    cycles = sorted(set(rust) & {cycle for cycle, _ in released})
    if not cycles:
        raise ValueError("released and Rust captures have no common cycles")

    comparisons: dict[str, dict[str, dict[str, float]]] = {}
    first_crossing: dict[str, Any] | None = None
    for cycle in cycles:
        required_labels = (
            "post_mixer_source_state",
            "raw_pre_fock_mixer",
            "solve_input",
            "output_state",
        )
        missing = [label for label in required_labels if (cycle, label) not in released]
        if missing:
            raise ValueError(f"released cycle {cycle} missing labels {missing}")
        source = released[(cycle, "post_mixer_source_state")]
        raw = released[(cycle, "raw_pre_fock_mixer")]
        solve = released[(cycle, "solve_input")]
        output = released[(cycle, "output_state")]
        native = rust[cycle]
        pairs = {
            "source_density": (
                _descriptor_values(source["density"]),
                _rust_channel_values(native["source_density"]),
            ),
            "raw_fock": (
                _descriptor_values(raw["fock"]),
                _rust_channel_values(native["raw_fock"]),
            ),
            "solve_fock": (
                _descriptor_values(solve["fock"]),
                _rust_channel_values(native["diis_fock"]),
            ),
            "output_density": (
                _descriptor_values(output["density"]),
                _rust_channel_values(native["density"]),
            ),
            "atomic_charges": (
                _descriptor_values(output["qat"]),
                _rust_channel_values(native["atomic_charges"]),
            ),
            "shell_charges": (
                _descriptor_values(output["qsh"]),
                _rust_channel_values(native["shell_charges"]),
            ),
            "orbital_energies": (
                _descriptor_values(output["orbital_energies"]),
                _rust_channel_values(native["orbital_energies"]),
            ),
            "occupations": (
                _descriptor_values(output["occupations"]),
                _rust_channel_values(native["occupations"]),
            ),
        }
        cycle_stats = {
            boundary: _stats(*pairs[boundary]) for boundary in BOUNDARIES
        }
        comparisons[str(cycle)] = cycle_stats
        if first_crossing is None:
            for boundary in BOUNDARIES:
                max_abs = cycle_stats[boundary]["max_abs"]
                if max_abs > threshold:
                    first_crossing = {
                        "cycle": cycle,
                        "boundary": boundary,
                        "max_abs": max_abs,
                    }
                    break

    return {
        "schema": "gxtb-o12-fe3o4-diis-comparison-v1",
        "threshold": threshold,
        "cycles": cycles,
        "comparisons": comparisons,
        "first_crossing": first_crossing,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("released", type=Path)
    parser.add_argument("rust", type=Path)
    parser.add_argument("--threshold", type=float, default=1.0e-10)
    args = parser.parse_args()
    print(json.dumps(analyze(args.released, args.rust, args.threshold), indent=2))


if __name__ == "__main__":
    main()
