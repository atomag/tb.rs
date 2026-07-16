#!/usr/bin/env python3
"""Curate O7 unrestricted-spin writer boundaries from x86 GDB captures."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
FIXTURE_ROOT = ROOT / "crates" / "tblite" / "tests" / "fixtures" / "gxtb"
CAPTURE_ROOT = ROOT / "var" / "gxtb_recovery" / "o7_spin"

OWNER_CONFIG: dict[str, dict[str, Any]] = {
    "water_cation": {
        "nat": 3,
        "nsh": 4,
        "nao": 6,
        "charge": 1,
        "unpaired": 1,
        "atomic_numbers": [8, 1, 1],
        "shell_angular": [[0, 1], [0], [0]],
        "ao_to_shell": [0, 1, 1, 1, 2, 3],
    },
    "hydroxyl_radical": {
        "nat": 2,
        "nsh": 3,
        "nao": 5,
        "charge": 0,
        "unpaired": 1,
        "atomic_numbers": [8, 1],
        "shell_angular": [[0, 1], [0]],
        "ao_to_shell": [0, 1, 1, 1, 2],
    },
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def marker_values(path: Path, marker: str, count: int) -> list[float]:
    text = path.read_text(encoding="utf-8")
    try:
        body = text.split(marker + "\n", 1)[1]
    except IndexError as exc:
        raise ValueError(f"{path}: missing marker {marker}") from exc
    values: list[float] = []
    started = False
    for line in body.splitlines():
        if not line.startswith("0x"):
            if started:
                break
            continue
        _, payload = line.split(":", 1)
        tokens = payload.split()
        if not started and tokens and all(token.startswith("0x") for token in tokens):
            continue
        started = True
        for token in tokens:
            try:
                value = float(token)
            except ValueError as exc:
                raise ValueError(f"{path}: invalid {marker} value {token!r}") from exc
            if not math.isfinite(value):
                raise ValueError(f"{path}: non-finite {marker} value")
            values.append(value)
            if len(values) == count:
                return values
    raise ValueError(f"{path}: {marker} has {len(values)} values, expected {count}")


def w0_records(config: dict[str, Any]) -> list[dict[str, Any]]:
    tables_path = CAPTURE_ROOT / "o7_spin_tables.gdb.txt"
    lidx = [int(value) - 1 for value in marker_values(tables_path, "O7_LIDX", 16)]
    constants = {
        1: marker_values(tables_path, "O7_W0_H", 10),
        8: marker_values(tables_path, "O7_W0_O", 10),
    }
    scales = {
        1: marker_values(tables_path, "O7_WLL_SCALE_H", 1)[0],
        8: marker_values(tables_path, "O7_WLL_SCALE_O", 1)[0],
    }
    records = []
    for atom, (atomic_number, angular) in enumerate(
        zip(config["atomic_numbers"], config["shell_angular"], strict=True)
    ):
        channels = [lidx[lhs + 4 * rhs] for lhs in angular for rhs in angular]
        values = [
            scales[atomic_number] * constants[atomic_number][channel]
            for channel in channels
        ]
        records.append(
            {
                "atom": atom,
                "atomic_number": atomic_number,
                "shell_angular": angular,
                "shape": [len(angular), len(angular)],
                "table_channels": channels,
                "scaled_values": values,
            }
        )
    return records


def curate(owner: str) -> dict[str, Any]:
    config = OWNER_CONFIG[owner]
    nat = config["nat"]
    nsh = config["nsh"]
    nao = config["nao"]
    root = FIXTURE_ROOT / owner
    writer_path = CAPTURE_ROOT / f"{owner}_spin_writer.gdb.txt"
    baseline_path = CAPTURE_ROOT / f"{owner}_spin_baseline.gdb.txt"
    mutation_path = CAPTURE_ROOT / f"{owner}_spin_mutation.gdb.txt"
    conversion_path = CAPTURE_ROOT / f"{owner}_spin_conversion.gdb.txt"
    energy_path = CAPTURE_ROOT / f"{owner}_spin_energy.gdb.txt"
    tables_path = CAPTURE_ROOT / "o7_spin_tables.gdb.txt"
    solve = json.loads((root / "solve_fock.json").read_text(encoding="utf-8"))
    kfock = [
        json.loads((root / f"kfock_spin{spin}.json").read_text(encoding="utf-8"))
        for spin in range(2)
    ]

    qat_entry = marker_values(writer_path, "O7_QAT_ENTRY", nat * 2)
    qsh_entry = marker_values(writer_path, "O7_QSH_ENTRY", nsh * 2)
    vsh_entry = marker_values(writer_path, "O7_VSH_ENTRY", nsh * 2)
    vsh_return = marker_values(writer_path, "O7_VSH_RETURN", nsh * 2)
    vsh_delta = [right - left for left, right in zip(vsh_entry, vsh_return, strict=True)]
    baseline_fock = marker_values(
        baseline_path, "O7_SPIN_MUTATION_SOLVE_FOCK", nao * nao * 2
    )
    mutated_fock = marker_values(
        mutation_path, "O7_SPIN_MUTATION_SOLVE_FOCK", nao * nao * 2
    )
    conversion_entry = marker_values(
        conversion_path, "O7_SPIN_CONVERSION_ENTRY", nao * nao * 2
    )
    conversion_return = marker_values(
        conversion_path, "O7_SPIN_CONVERSION_RETURN", nao * nao * 2
    )
    energy_qsh = marker_values(energy_path, "O7_SPIN_ENERGY_QSH_REBOUND", nsh * 2)
    energy_entry = marker_values(energy_path, "O7_SPIN_ENERGY_ARRAY_ENTRY", nat)
    energy_return = marker_values(energy_path, "O7_SPIN_ENERGY_ARRAY_RETURN", nat)
    if max(abs(left - right) for left, right in zip(qsh_entry, energy_qsh, strict=True)) > 1.0e-15:
        raise ValueError(f"{owner}: rebound energy qsh is not the accepted potential qsh")
    spin_energy_by_atom = [
        right - left for left, right in zip(energy_entry, energy_return, strict=True)
    ]

    descriptor = solve["descriptors"][0]
    if descriptor["call_index"] != 1 or descriptor["solve_fock_shape"] != [nao, nao, 2]:
        raise ValueError(f"{owner}: solve-Fock fixture is not the O0 call-1 boundary")
    final_fock = descriptor["solve_fock"]
    overlap = descriptor["overlap"]
    if len(final_fock) != nao * nao * 2 or len(overlap) != nao * nao:
        raise ValueError(f"{owner}: solve-Fock/overlap extent mismatch")
    architecture_error = max(
        abs(left - right) for left, right in zip(final_fock, baseline_fock, strict=True)
    )
    if architecture_error > 1.0e-12:
        raise ValueError(
            f"{owner}: x86 call-1 solve Fock is not the O0 accepted boundary: "
            f"{architecture_error:.16e}"
        )
    alpha_delta = [
        baseline_fock[index] - mutated_fock[index] for index in range(nao * nao)
    ]
    beta_delta = [
        baseline_fock[nao * nao + index] - mutated_fock[nao * nao + index]
        for index in range(nao * nao)
    ]

    spin_charge_ao = [0.0] * (nao * nao)
    spin_magnet_ao = [0.0] * (nao * nao)
    ao_to_shell = config["ao_to_shell"]
    magnet_shell = vsh_delta[nsh:]
    for col in range(nao):
        for row in range(nao):
            index = row + nao * col
            shell_scale = 0.5 * (
                magnet_shell[ao_to_shell[col]] + magnet_shell[ao_to_shell[row]]
            )
            spin_magnet_ao[index] = -overlap[index] * shell_scale

    alpha_error = max(
        abs(alpha_delta[index] - spin_magnet_ao[index]) for index in range(nao * nao)
    )
    beta_error = max(
        abs(beta_delta[index] + spin_magnet_ao[index]) for index in range(nao * nao)
    )
    if alpha_error > 1.0e-12 or beta_error > 1.0e-12:
        raise ValueError(
            f"{owner}: causal spin mutation does not match channel conversion: "
            f"alpha={alpha_error:.16e}, beta={beta_error:.16e}"
        )
    charge_ao = conversion_entry[: nao * nao]
    magnet_ao = conversion_entry[nao * nao :]
    alpha_ao = conversion_return[: nao * nao]
    beta_ao = conversion_return[nao * nao :]
    full_alpha_error = max(
        abs(alpha_ao[index] - charge_ao[index] - magnet_ao[index])
        for index in range(nao * nao)
    )
    full_beta_error = max(
        abs(beta_ao[index] - charge_ao[index] + magnet_ao[index])
        for index in range(nao * nao)
    )
    solve_boundary_error = max(
        abs(left - right) for left, right in zip(conversion_return, baseline_fock, strict=True)
    )
    if max(full_alpha_error, full_beta_error) > 1.0e-12:
        raise ValueError(
            f"{owner}: direct updown_to_magnet potential conversion mismatch: "
            f"alpha={full_alpha_error:.16e}, beta={full_beta_error:.16e}"
        )

    return {
        "schema_version": 2,
        "owner_fixture": owner,
        "charge": config["charge"],
        "unpaired": config["unpaired"],
        "nat": nat,
        "nsh": nsh,
        "nao": nao,
        "nspin": 2,
        "atomic_numbers": config["atomic_numbers"],
        "source": {
            "binary": "ref/xtb-gxtb/gxtb_x64/bin/xtb",
            "capture_binary_sha256": sha256(ROOT / "ref" / "xtb-gxtb" / "gxtb_x64" / "bin" / "xtb"),
            "symbol": "tblite_spin_mp_get_potential_.A",
            "address": "0x1414db0",
            "call_index": 1,
            "return_address": "0x122458b",
            "get_density_address": "0x1218230",
            "transcript": str(writer_path.relative_to(ROOT)),
            "transcript_sha256": sha256(writer_path),
            "mutation_transcript": str(mutation_path.relative_to(ROOT)),
            "mutation_transcript_sha256": sha256(mutation_path),
            "baseline_transcript": str(baseline_path.relative_to(ROOT)),
            "baseline_transcript_sha256": sha256(baseline_path),
            "conversion_transcript": str(conversion_path.relative_to(ROOT)),
            "conversion_transcript_sha256": sha256(conversion_path),
            "tables_transcript": str(tables_path.relative_to(ROOT)),
            "tables_transcript_sha256": sha256(tables_path),
            "energy_transcript": str(energy_path.relative_to(ROOT)),
            "energy_transcript_sha256": sha256(energy_path),
            "notes": [
                "OMP_NUM_THREADS=1; exact reference xtbrestart; qemu-x86_64 remote GDB",
                "mutation restores only call-1 spin-writer vsh changes before get_density call 1",
            ],
        },
        "source_hashes_sha256": solve["source_hashes_sha256"],
        "accepted_density_sha256": [entry["accepted_density_sha256"] for entry in kfock],
        "invocation_state_sha256": kfock[0]["invocation_state_sha256"],
        "w0_by_atom": w0_records(config),
        "qat_entry": qat_entry,
        "qsh_entry": qsh_entry,
        "vsh_entry": vsh_entry,
        "vsh_return": vsh_return,
        "vsh_delta": vsh_delta,
        "charge_ao_before_conversion": charge_ao,
        "magnet_ao_before_conversion": magnet_ao,
        "alpha_ao_after_conversion": alpha_ao,
        "beta_ao_after_conversion": beta_ao,
        "spin_charge_ao_before_conversion": spin_charge_ao,
        "spin_magnet_ao_before_conversion": spin_magnet_ao,
        "alpha_ao_delta": alpha_delta,
        "beta_ao_delta": beta_delta,
        "spin_energy_by_atom": spin_energy_by_atom,
        "spin_energy_total": sum(spin_energy_by_atom),
        "mutation_validation": {
            "alpha_max_abs": alpha_error,
            "beta_max_abs": beta_error,
            "full_alpha_conversion_max_abs": full_alpha_error,
            "full_beta_conversion_max_abs": full_beta_error,
            "x86_vs_arm_solve_fock_max_abs": architecture_error,
            "post_conversion_to_final_solve_fock_max_abs": solve_boundary_error,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--owner", choices=sorted(OWNER_CONFIG), action="append")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    owners = args.owner or sorted(OWNER_CONFIG)
    for owner in owners:
        payload = curate(owner)
        output = FIXTURE_ROOT / owner / "spin_boundary.json"
        rendered = json.dumps(payload, indent=2, sort_keys=True) + "\n"
        if args.check:
            if not output.exists() or output.read_text(encoding="utf-8") != rendered:
                raise SystemExit(f"stale spin boundary fixture: {output}")
        else:
            output.write_text(rendered, encoding="utf-8")
            print(output.relative_to(ROOT))


if __name__ == "__main__":
    main()
