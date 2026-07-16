#!/usr/bin/env python3
"""Curate the released UO2Cl2 H0 entry/return derivative boundary."""

from __future__ import annotations

import hashlib
import json
import math
import struct
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
BINARY = ROOT / "ref/xtb-gxtb/gxtb_x64/bin/xtb"
INPUT = (
    ROOT
    / "crates/tb/tests/fixtures/gxtb/uo2cl2_shell_class_panel/uo2cl2.xyz"
)
CAPTURE_SCRIPT = (
    ROOT / "var/gxtb_recovery/o12_periodic/capture_derivative_capsule.gdb"
)
LOG = ROOT / "var/gxtb_recovery/o12_periodic/uo2cl2_derivative_capsule.gdb.log"
OUTPUT = (
    ROOT
    / "crates/tb/tests/fixtures/gxtb/uo2cl2_shell_class_panel/h0_derivative_capsule.json"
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


def f64_sha256(values: list[float]) -> str:
    return hashlib.sha256(struct.pack(f"<{len(values)}d", *values)).hexdigest()


def validate_descriptor(
    descriptor: dict[str, Any], expected_shape: list[int], label: str
) -> list[float]:
    shape = [int(value) for value in descriptor.get("shape", [])]
    require(shape == expected_shape, f"{label}: shape {shape}, expected {expected_shape}")
    values = [float(value) for value in descriptor.get("values", [])]
    require(len(values) == math.prod(shape), f"{label}: value extent")
    require(all(math.isfinite(value) for value in values), f"{label}: non-finite")
    require(f64_sha256(values) == descriptor.get("sha256"), f"{label}: SHA-256")
    return values


def descriptor(shape: list[int], values: list[float]) -> dict[str, Any]:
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


def records() -> list[dict[str, Any]]:
    result = []
    for line in LOG.read_text().splitlines():
        start = line.find("{")
        if start < 0:
            continue
        try:
            record = json.loads(line[start:])
        except json.JSONDecodeError:
            continue
        if (
            record.get("event") == "o12_derivative_capsule"
            and record.get("case") == "uo2cl2_actinide"
        ):
            result.append(record)
    return result


def main() -> None:
    parsed = records()
    entries = [
        record
        for record in parsed
        if record.get("boundary") == "h0_entry_complete_inputs"
    ]
    returns = [record for record in parsed if record.get("boundary") == "h0_return"]
    require(len(entries) == 1, f"expected one H0 entry, got {len(entries)}")
    require(len(returns) == 1, f"expected one H0 return, got {len(returns)}")
    entry = entries[0]
    returned = returns[0]

    accepted = entry["accepted_state"]
    density_shape = [int(value) for value in entry["h0_density"]["shape"]]
    require(len(density_shape) == 3, "H0 density rank")
    nao, nao_second, nspin = density_shape
    require(nao == nao_second and nspin == 1, "restricted square H0 density")
    nat = int(accepted["qat"]["shape"][0])
    nsh = int(accepted["qsh"]["shape"][0])
    require(nat == 5 and nao == 42 and nsh == 14, "UO2Cl2 H0 dimensions")

    validate_descriptor(entry["h0_density"], [nao, nao, nspin], "H0 density")
    validate_descriptor(entry["h0_wdensity"], [nao, nao, nspin], "H0 wdensity")
    potential_shapes = {
        "vat": [nat, nspin],
        "vsh": [nsh, nspin],
        "vao": [nao, nspin],
        "vdp": [3, nat, nspin],
        "vqp": [6, nat, nspin],
    }
    for name, shape in potential_shapes.items():
        validate_descriptor(entry["final_potential"][name], shape, f"potential {name}")
    entry_gradient = validate_descriptor(entry["gradient"], [3, nat], "entry gradient")
    entry_sigma = validate_descriptor(entry["sigma"], [3, 3], "entry sigma")
    return_gradient = validate_descriptor(returned["gradient"], [3, nat], "return gradient")
    return_sigma = validate_descriptor(returned["sigma"], [3, 3], "return sigma")
    gradient_delta = [right - left for left, right in zip(entry_gradient, return_gradient)]
    sigma_delta = [right - left for left, right in zip(entry_sigma, return_sigma)]
    require(max(map(abs, gradient_delta)) > 1.0e-4, "vacuous H0 gradient delta")
    require(max(map(abs, sigma_delta)) > 1.0e-4, "vacuous H0 sigma delta")

    payload = {
        "schema": "gxtb-o12-uo2cl2-h0-derivative-capsule-v1",
        "purpose": "Independent actinide fixed-state H0 derivative entry-to-return boundary",
        "provenance": {
            "binary": str(BINARY.relative_to(ROOT)),
            "binary_sha256": sha256_file(BINARY),
            "architecture": "x86_64",
            "input": str(INPUT.relative_to(ROOT)),
            "input_sha256": sha256_file(INPUT),
            "capture_script": str(CAPTURE_SCRIPT.relative_to(ROOT)),
            "capture_script_sha256": sha256_file(CAPTURE_SCRIPT),
            "capture_log": str(LOG.relative_to(ROOT)),
            "capture_log_sha256": sha256_file(LOG),
            "container": "gxtb-o12-x86-native",
            "arguments": "--gxtb --grad --norestart /work/crates/tb/tests/fixtures/gxtb/uo2cl2_shell_class_panel/uo2cl2.xyz",
            "omp_num_threads": 1,
        },
        "system": {
            "atomic_numbers": [92, 8, 8, 17, 17],
            "charge": 0,
            "unpaired_electrons": 0,
            "accepted_cycle": int(accepted["cycle"]),
            "nat": nat,
            "nao": nao,
            "nsh": nsh,
            "nspin": nspin,
        },
        "h0_entry": {
            "density_representation": "restricted_identity",
            "density": entry["h0_density"],
            "wdensity": entry["h0_wdensity"],
            "final_potential": entry["final_potential"],
            "gradient": entry["gradient"],
            "sigma": entry["sigma"],
        },
        "h0_return": {
            "gradient": returned["gradient"],
            "sigma": returned["sigma"],
        },
        "h0_delta": {
            "gradient": descriptor([3, nat], gradient_delta),
            "sigma": descriptor([3, 3], sigma_delta),
        },
    }
    OUTPUT.write_text(json.dumps(payload, indent=2) + "\n")
    print(OUTPUT.relative_to(ROOT))
    print(f"gradient_delta_max={max(map(abs, gradient_delta)):.16e}")
    print(f"sigma_delta_max={max(map(abs, sigma_delta)):.16e}")


if __name__ == "__main__":
    main()
