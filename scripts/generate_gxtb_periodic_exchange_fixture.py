#!/usr/bin/env python3
"""Freeze the bounded x86 NaCl exchange-owner capture as an O12 fixture."""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
INPUT_CAPTURE = (
    ROOT
    / "var/gxtb_recovery/o12_periodic/dynamic_nacl_exchange_inputs_path/gdb.stdout"
)
OUTPUT_CAPTURE = (
    ROOT
    / "var/gxtb_recovery/o12_periodic/dynamic_nacl_exchange_energy_cache_v2/gdb.stdout"
)
DESTINATION = (
    ROOT
    / "crates/tb/tests/fixtures/gxtb/pbc_o12/nacl_rocksalt/exchange_cycle1.json"
)


def tagged_record(path: Path, tag: str) -> dict:
    matches = []
    for line in path.read_text().splitlines():
        if line.startswith("{"):
            record = json.loads(line)
            if record.get("tag") == tag:
                matches.append(record)
    if len(matches) != 1:
        raise RuntimeError(f"expected one {tag} record in {path}, found {len(matches)}")
    return matches[0]


def main() -> None:
    inputs = tagged_record(INPUT_CAPTURE, "O12_KFOCK_INPUT")
    outputs = tagged_record(OUTPUT_CAPTURE, "O12_EXCHANGE_ENERGY_CACHE")
    if inputs["density"]["shape"] != outputs["density"]["shape"]:
        raise RuntimeError("exchange input/output density shapes differ")
    mismatch = max(
        abs(left - right)
        for left, right in zip(
            inputs["density"]["values"], outputs["density"]["values"], strict=True
        )
    )
    if mismatch != 0.0:
        raise RuntimeError(f"exchange captures are not the same density: {mismatch:.16e}")

    fixture = {
        "schema": "gxtb-o12-periodic-exchange-owner-v1",
        "case": "nacl_rocksalt",
        "stage": "first released exchange energy evaluation",
        "ownership": {
            "constructor": "tblite_exchange_fock_mp_get_kfock_.A",
            "scalar": "0.5 * dot(density, kao_exchange)",
            "periodic_dispatch": "shared get_kfock constructor; periodicity enters through accepted state and overlap",
        },
        "overlap": inputs["overlap"],
        "density": outputs["density"],
        "charge_shell_charges": outputs["qsh"],
        "kao_exchange": outputs["kao"],
        "vsh_exchange": outputs["vsh"],
        "exchange_energy_hartree": outputs["half_density_kao_contraction"],
        "provenance": {
            "input_capture": str(INPUT_CAPTURE.relative_to(ROOT)),
            "output_capture": str(OUTPUT_CAPTURE.relative_to(ROOT)),
            "binary": "ref/xtb-gxtb/gxtb_x64/bin/xtb",
            "version": "6.7.1 (26dd68d)",
            "architecture": "x86_64 under qemu-x86_64",
            "omp_num_threads": 1,
        },
    }
    DESTINATION.parent.mkdir(parents=True, exist_ok=True)
    DESTINATION.write_text(json.dumps(fixture, indent=2) + "\n")


if __name__ == "__main__":
    main()
