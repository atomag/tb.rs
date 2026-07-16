#!/usr/bin/env python3
"""Generate O9.1 released-cycle fixtures with explicit classical residuals.

The released x86 JSONL captures are the solve-state oracle.  For each selected
cycle this script invokes the Rust O8 fixed-density replay tool on the exact
pre-solve source state and forms

    F_classical,frozen = F_released,solve - F_O8,electronic.

The two operands remain in the fixture so the residual is auditable and cannot
be replaced by an aggregate Fock or an empty placeholder.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
import subprocess
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
FIXTURE_ROOT = ROOT / "crates" / "tblite" / "tests" / "fixtures" / "gxtb"
RAW_ROOT = ROOT / "var" / "gxtb_recovery" / "o9_cycles"
CAPTURE_SCRIPT = RAW_ROOT / "capture_cycles.gdb"
REPLAY_SOURCE = ROOT / "app" / "examples" / "recovery" / "gxtb_o9_cycle_replay.rs"
BINARY = ROOT / "ref" / "xtb-gxtb" / "gxtb_x64" / "bin" / "xtb"

DOCKER_FLAGS = [
    "--privileged",
    "--cap-add=SYS_PTRACE",
    "--security-opt=seccomp=unconfined",
    "--security-opt=apparmor=unconfined",
]

CASES = {
    "water_normal": "water_normal.xyz",
    "co2_linear": "co2_linear.xyz",
    "nacl_236": "nacl_236.xyz",
    "h2s_bent": "h2s_bent.xyz",
    "so2_bent": "so2_bent.xyz",
    "sf6_octa": "sf6_octa.xyz",
}


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def f64_sha256(values: list[float]) -> str:
    return sha256_bytes(b"".join(struct.pack("<d", value) for value in values))


def f64_le_hex(values: list[float]) -> str:
    return b"".join(struct.pack("<d", value) for value in values).hex()


def canonical_sha256(value: Any) -> str:
    return sha256_bytes(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    )


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def load_capture(path: Path) -> dict[tuple[int, str], dict[str, Any]]:
    records: dict[tuple[int, str], dict[str, Any]] = {}
    for line_number, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        record = json.loads(line)
        require(record.get("tag") == "O9_CYCLE_CAPTURE", f"{path}:{line_number}: tag")
        key = (int(record["cycle"]), str(record["label"]))
        require(key not in records, f"{path}: duplicate record {key}")
        records[key] = record
        for descriptor in record["payload"].values():
            if not isinstance(descriptor, dict) or "values" not in descriptor:
                continue
            values = [float(value) for value in descriptor["values"]]
            require(
                f64_sha256(values) == descriptor["sha256"],
                f"{path}:{line_number}: descriptor hash mismatch for {key}",
            )
    cycles = sorted({cycle for cycle, _ in records})
    require(cycles == list(range(1, cycles[-1] + 1)), f"{path}: noncontiguous cycles")
    for cycle in cycles:
        labels = {label for record_cycle, label in records if record_cycle == cycle}
        require(
            labels
            == {
                "source_state",
                "post_mixer_source_state",
                "exchange_sources",
                "raw_pre_fock_mixer",
                "solve_input",
                "output_state",
                "convergence_mixer_error",
                "convergence",
            },
            f"{path}: cycle {cycle} labels {sorted(labels)}",
        )
    return records


def payload(
    records: dict[tuple[int, str], dict[str, Any]], cycle: int, label: str
) -> dict[str, Any]:
    return records[(cycle, label)]["payload"]


def split_matrix_descriptor(
    descriptor: dict[str, Any], extent: int, nspin: int
) -> list[dict[str, Any]]:
    shape = descriptor["shape"]
    require(
        shape == [extent, extent, nspin]
        or (nspin == 1 and shape == [extent, extent]),
        f"matrix shape {shape}, expected [{extent},{extent},{nspin}]",
    )
    values = [float(value) for value in descriptor["values"]]
    require(len(values) == extent * extent * nspin, "matrix value extent")
    channels = []
    for spin in range(nspin):
        start = spin * extent * extent
        channel = values[start : start + extent * extent]
        channels.append(
            {
                "nrows": extent,
                "ncols": extent,
                "layout": "column_major",
                "sha256": f64_sha256(channel),
                "values_le_hex": f64_le_hex(channel),
                "values_colmajor": channel,
            }
        )
    return channels


def vector_channels(
    descriptor: dict[str, Any], extent: int, nspin: int
) -> list[list[float]]:
    require(descriptor["shape"] == [extent, nspin], "vector descriptor shape")
    values = [float(value) for value in descriptor["values"]]
    require(len(values) == extent * nspin, "vector value extent")
    return [values[spin * extent : (spin + 1) * extent] for spin in range(nspin)]


def restricted_occupations(
    descriptor: dict[str, Any], nao: int, nspin: int
) -> list[list[float]]:
    values = [float(value) for value in descriptor["values"]]
    if nspin == 1:
        require(descriptor["shape"] == [nao, 2], "restricted occupation shape")
        require(len(values) == 2 * nao, "restricted occupation extent")
        return [[values[index] + values[nao + index] for index in range(nao)]]
    require(descriptor["shape"] == [nao, nspin], "unrestricted occupation shape")
    return [values[spin * nao : (spin + 1) * nao] for spin in range(nspin)]


def moment_channels(
    descriptor: dict[str, Any], components: int, nat: int, nspin: int
) -> list[list[float]]:
    require(
        descriptor["shape"] == [components, nat, nspin],
        f"moment shape for {components}x{nat}x{nspin}",
    )
    values = [float(value) for value in descriptor["values"]]
    extent = components * nat
    require(len(values) == extent * nspin, "moment value extent")
    return [values[spin * extent : (spin + 1) * extent] for spin in range(nspin)]


def mixed_vector(
    state: dict[str, Any], nao: int, nsh: int, nat: int, nspin: int
) -> list[float]:
    qsh = vector_channels(state["qsh"], nsh, nspin)
    dpat = moment_channels(state["dpat"], 3, nat, nspin)
    qpat = moment_channels(state["qpat"], 6, nat, nspin)
    density = split_matrix_descriptor(state["density"], nao, nspin)
    # This is the released/Rust shell-resolved mixed-state layout: all spin
    # charge blocks, all dipole blocks, all quadrupole blocks, then all
    # column-major density blocks.  The x86 iterator configuration captured at
    # next_mixer is [charge=2,dipole=1,quadrupole=1,density=3].
    vector = [
        value
        for channels in (qsh, dpat, qpat)
        for channel in channels
        for value in channel
    ]
    vector.extend(
        value
        for channel in density
        for value in channel["values_colmajor"]
    )
    return vector


def max_abs(values: list[float]) -> float:
    return max((abs(value) for value in values), default=0.0)


def solve_released_diis_coefficients(errors: list[list[float]]) -> list[float]:
    """Solve the released constrained Pulay system with partial-pivoted LU."""
    count = len(errors)
    require(count >= 2, "released DIIS requires at least two error vectors")
    extent = len(errors[0])
    require(
        all(len(error) == extent for error in errors),
        "released DIIS error-vector extent mismatch",
    )
    order = count + 1
    matrix = [[0.0 for _ in range(order)] for _ in range(order)]
    rhs = [0.0 for _ in range(order)]
    for row in range(count):
        for col in range(count):
            matrix[row][col] = sum(
                lhs * rhs_value
                for lhs, rhs_value in zip(errors[row], errors[col])
            )
        matrix[row][count] = 1.0
        matrix[count][row] = 1.0
    rhs[count] = 1.0

    for pivot_col in range(order):
        pivot_row = max(
            range(pivot_col, order),
            key=lambda row: abs(matrix[row][pivot_col]),
        )
        require(
            matrix[pivot_row][pivot_col] != 0.0,
            "released DIIS coefficient matrix is singular",
        )
        if pivot_row != pivot_col:
            matrix[pivot_col], matrix[pivot_row] = matrix[pivot_row], matrix[pivot_col]
            rhs[pivot_col], rhs[pivot_row] = rhs[pivot_row], rhs[pivot_col]
        for row in range(pivot_col + 1, order):
            factor = matrix[row][pivot_col] / matrix[pivot_col][pivot_col]
            matrix[row][pivot_col] = factor
            for col in range(pivot_col + 1, order):
                matrix[row][col] -= factor * matrix[pivot_col][col]
            rhs[row] -= factor * rhs[pivot_col]

    solution = [0.0 for _ in range(order)]
    for row in range(order - 1, -1, -1):
        solution[row] = (
            rhs[row]
            - sum(
                matrix[row][col] * solution[col]
                for col in range(row + 1, order)
            )
        ) / matrix[row][row]
    return solution[:count]


def released_fock_mixer_trajectory(
    records: dict[tuple[int, str], dict[str, Any]],
    replay_by_cycle: dict[int, dict[str, Any]],
    last_cycle: int,
    nao: int,
    nspin: int,
) -> dict[str, Any]:
    history_focks: list[list[float]] = []
    history_errors: list[list[float]] = []
    previous_mixed: list[float] | None = None
    cycles: list[dict[str, Any]] = []

    for cycle in range(1, last_cycle + 1):
        raw_descriptor = payload(records, cycle, "raw_pre_fock_mixer")["fock"]
        mixed_descriptor = payload(records, cycle, "solve_input")["fock"]
        convergence_error = payload(records, cycle, "convergence_mixer_error")
        convergence = payload(records, cycle, "convergence")
        output = payload(records, cycle, "output_state")
        replay_cycle = replay_by_cycle[cycle]
        raw = [float(value) for value in raw_descriptor["values"]]
        mixed = [float(value) for value in mixed_descriptor["values"]]
        error = [float(value) for value in convergence_error["error_vector"]["values"]]
        require(len(raw) == nao * nao * nspin, "released mixer raw Fock extent")
        require(len(mixed) == len(raw) and len(error) == len(raw), "released mixer extent")
        electronic_fock = replay_cycle["electronic_fock"]
        electronic = [
            float(value)
            for channel in electronic_fock
            for value in channel["values_colmajor"]
        ]
        require(len(electronic) == len(raw), "trajectory electronic Fock extent")
        frozen_classical = [
            released_raw - rust_electronic
            for released_raw, rust_electronic in zip(raw, electronic)
        ]

        expected_error = (
            [0.0] * len(raw)
            if previous_mixed is None
            else [current - previous for current, previous in zip(raw, previous_mixed)]
        )
        require(error == expected_error, f"cycle {cycle}: released Fock residual formula")

        coefficients: list[float] | None = None
        if cycle == 1:
            stage = "identity"
            predicted = raw
        elif cycle <= 3:
            stage = "simple_damping_0.2"
            require(previous_mixed is not None, "simple damping previous mixed Fock")
            predicted = [
                previous + 0.2 * residual
                for previous, residual in zip(previous_mixed, error)
            ]
        else:
            stage = "diis"
            errors = (history_errors + [error])[-7:]
            focks = (history_focks + [raw])[-7:]
            coefficients = solve_released_diis_coefficients(errors)
            predicted = [
                sum(coefficient * fock[index] for coefficient, fock in zip(coefficients, focks))
                for index in range(len(raw))
            ]

        require(
            max_abs([actual - expected for actual, expected in zip(predicted, mixed)])
            <= 5.0e-13,
            f"cycle {cycle}: released staged Fock mixer replay",
        )

        if cycle >= 3:
            history_focks.append(raw)
            history_errors.append(error)
            if len(history_focks) > 7:
                history_focks.pop(0)
                history_errors.pop(0)

        cycles.append(
            {
                "iteration": cycle,
                "stage": stage,
                "raw_pre_mixer_fock": split_matrix_descriptor(
                    raw_descriptor, nao, nspin
                ),
                "mixed_solve_fock": split_matrix_descriptor(
                    mixed_descriptor, nao, nspin
                ),
                "o8_electronic_fock": electronic_fock,
                "frozen_classical_raw_pre_mixer_input": {
                    "role": "frozen_oracle",
                    "source": "released_raw_pre_mixer_fock_minus_o8_electronic_fock",
                    "sha256": f64_sha256(frozen_classical),
                    "values_le_hex": f64_le_hex(frozen_classical),
                },
                "orbital_energies": vector_channels(
                    output["orbital_energies"], nao, nspin
                ),
                "occupations": restricted_occupations(
                    output["occupations"], nao, nspin
                ),
                "output_density": split_matrix_descriptor(
                    output["density"], nao, nspin
                ),
                "qsh": vector_channels(output["qsh"], output["qsh"]["shape"][0], nspin),
                "qat": vector_channels(output["qat"], output["qat"]["shape"][0], nspin),
                "error_vector_sha256": f64_sha256(error),
                "error_vector_values_le_hex": f64_le_hex(error),
                "diis_coefficients_sha256": (
                    None if coefficients is None else f64_sha256(coefficients)
                ),
                "diis_coefficients_values_le_hex": (
                    None if coefficients is None else f64_le_hex(coefficients)
                ),
                "terminal": cycle == last_cycle,
                "terminal_converged": convergence["combined_converged_fortran"] == -1,
            }
        )
        previous_mixed = mixed

    require(cycles[-1]["terminal_converged"], "released terminal mixer cycle not converged")
    return {
        "algorithm": "cycle_1_identity_cycles_2_3_simple_0.2_cycle_4_plus_constrained_pulay_diis",
        "residual": "raw_pre_mixer_fock_minus_previous_mixed_solve_fock",
        "diis_vector": "raw_pre_mixer_fock",
        "simple_damping": 0.2,
        "diis_history": 7,
        "first_history_cycle": 3,
        "first_diis_cycle": 4,
        "cycles": cycles,
    }


def verify_raw_state_handoff(
    records: dict[tuple[int, str], dict[str, Any]], cycle: int, last_cycle: int
) -> dict[str, Any]:
    if cycle == last_cycle:
        conv = payload(records, cycle, "convergence")
        require(conv["combined_converged_fortran"] == -1, "terminal cycle not converged")
        return {"kind": "terminal_convergence", "exact": True}

    current = payload(records, cycle, "output_state")
    following = payload(records, cycle + 1, "source_state")
    fields = ["density", "qat", "qsh", "dpat", "qpat"]
    for field in fields:
        require(
            current[field]["sha256"] == following[field]["sha256"],
            f"cycle {cycle}: {field} does not equal next accepted source state",
        )
        require(
            current[field]["values"] == following[field]["values"],
            f"cycle {cycle}: {field} hash collision/value mismatch",
        )
    return {
        "kind": "raw_output_equals_next_cycle_pre_mixer_state",
        "next_cycle": cycle + 1,
        "exact": True,
    }


def replay_electronic_focks(
    case: str, geometry: Path, raw_capture: Path
) -> dict[str, Any]:
    command = [
        "cargo",
        "run",
        "-q",
        "-p",
        "tb-cli",
        "--features",
        "recovery-tools",
        "--example",
        "gxtb_o9_cycle_replay",
        "--",
        case,
        str(geometry),
        str(raw_capture),
    ]
    completed = subprocess.run(
        command,
        cwd=ROOT,
        check=True,
        text=True,
        stdout=subprocess.PIPE,
    )
    replay = json.loads(completed.stdout)
    replay["_invocation"] = command
    replay["_stdout_sha256"] = sha256_bytes(completed.stdout.encode("utf-8"))
    return replay


def convergence_record(raw: dict[str, Any]) -> dict[str, Any]:
    energy = raw["energy_converged_fortran"] == -1
    density = raw["density_converged_fortran"] == -1
    combined = raw["combined_converged_fortran"] == -1
    for field in [
        "energy_converged_fortran",
        "density_converged_fortran",
        "combined_converged_fortran",
    ]:
        require(raw[field] in (0, -1), f"invalid Fortran logical {field}")
    if combined:
        reason = "energy_and_density"
    elif energy:
        reason = "density_pending"
    elif density:
        reason = "energy_pending"
    else:
        reason = "continue"
    return {"energy": energy, "density": density, "combined": combined, "reason": reason}


def generate_case(case: str, xyz_name: str) -> dict[str, Any]:
    geometry = FIXTURE_ROOT / case / xyz_name
    raw_capture = RAW_ROOT / f"{case}.jsonl"
    records = load_capture(raw_capture)
    replay = replay_electronic_focks(case, geometry, raw_capture)
    dimensions = replay["dimensions"]
    nao = int(dimensions["nao"])
    nat = int(dimensions["nat"])
    nsh = int(dimensions["nsh"])
    nspin = int(dimensions["nspin"])
    require(nspin == 1, f"{case}: O9.1 final panel is expected to be restricted")
    last_cycle = max(cycle for cycle, _ in records)
    selected = [1, 2, 3, last_cycle]
    replay_by_cycle = {int(item["iteration"]): item for item in replay["cycles"]}
    require(
        sorted(replay_by_cycle) == list(range(1, last_cycle + 1)),
        f"{case}: replay cycle coverage mismatch",
    )
    for replay_cycle in replay_by_cycle.values():
        electronic_fock = replay_cycle["electronic_fock"]
        require(len(electronic_fock) == nspin, f"{case}: replay spin count")
        for channel in electronic_fock:
            channel_values = [float(value) for value in channel["values_colmajor"]]
            channel["layout"] = "column_major"
            channel["sha256"] = f64_sha256(channel_values)
            channel["values_le_hex"] = f64_le_hex(channel_values)

    cycles: list[dict[str, Any]] = []
    for cycle in selected:
        pre_mixer_source = payload(records, cycle, "source_state")
        source = payload(records, cycle, "post_mixer_source_state")
        solve = payload(records, cycle, "solve_input")
        output = payload(records, cycle, "output_state")
        raw_pre_fock_mixer = payload(records, cycle, "raw_pre_fock_mixer")
        convergence_mixer_error = payload(records, cycle, "convergence_mixer_error")
        raw_convergence = payload(records, cycle, "convergence")
        released_exchange = payload(records, cycle, "exchange_sources")
        replay_cycle = replay_by_cycle[cycle]

        input_fock = split_matrix_descriptor(solve["fock"], nao, nspin)
        raw_pre_mixer_fock = split_matrix_descriptor(
            raw_pre_fock_mixer["fock"], nao, nspin
        )
        previous_mixed_solve_fock = (
            None
            if cycle == 1
            else split_matrix_descriptor(
                payload(records, cycle - 1, "solve_input")["fock"], nao, nspin
            )
        )
        overlap = split_matrix_descriptor(solve["overlap"], nao, 1)
        output_density = split_matrix_descriptor(output["density"], nao, nspin)
        occupations = restricted_occupations(output["occupations"], nao, nspin)
        orbital_energies = vector_channels(output["orbital_energies"], nao, nspin)
        qat = vector_channels(output["qat"], nat, nspin)
        qsh = vector_channels(output["qsh"], nsh, nspin)
        electronic_fock = replay_cycle["electronic_fock"]

        for field in [
            "dense_exchange_max_abs",
            "scalar_exchange_max_abs",
            "joint_exchange_max_abs",
        ]:
            require(
                float(replay_cycle[field]) <= 1.0e-12,
                f"{case} cycle {cycle}: {field}={replay_cycle[field]} exceeds 1e-12",
            )

        released_values = [
            value
            for channel in raw_pre_mixer_fock
            for value in channel["values_colmajor"]
        ]
        electronic_values = [
            float(value)
            for channel in electronic_fock
            for value in channel["values_colmajor"]
        ]
        require(len(released_values) == len(electronic_values), "Fock operand extent")
        frozen_classical = [
            released - electronic
            for released, electronic in zip(released_values, electronic_values)
        ]
        require(all(math.isfinite(value) for value in frozen_classical), "non-finite residual")
        require(
            max_abs(
                [
                    released - electronic - classical
                    for released, electronic, classical in zip(
                        released_values, electronic_values, frozen_classical
                    )
                ]
            )
            == 0.0,
            "classical residual does not exactly recompose in generation arithmetic",
        )

        raw_pre_fock_values = [
            value
            for channel in raw_pre_mixer_fock
            for value in channel["values_colmajor"]
        ]
        mixed_solve_fock_values = [
            value
            for channel in input_fock
            for value in channel["values_colmajor"]
        ]
        previous_mixed_fock_values = (
            []
            if previous_mixed_solve_fock is None
            else [
                value
                for channel in previous_mixed_solve_fock
                for value in channel["values_colmajor"]
            ]
        )
        captured_fock_error = [
            float(value)
            for value in convergence_mixer_error["error_vector"]["values"]
        ]
        require(
            len(captured_fock_error) == nao * nao * nspin,
            f"{case} cycle {cycle}: convergence error-vector extent",
        )
        require(
            int(convergence_mixer_error["denominator"]) == len(captured_fock_error),
            f"{case} cycle {cycle}: convergence RMS denominator",
        )
        expected_fock_error = (
            [0.0] * len(captured_fock_error)
            if cycle == 1
            else [
                raw - previous
                for raw, previous in zip(
                    raw_pre_fock_values, previous_mixed_fock_values
                )
            ]
        )
        require(
            captured_fock_error == expected_fock_error,
            f"{case} cycle {cycle}: released convergence error is not raw Fock minus previous mixed Fock",
        )
        require(
            f64_sha256(captured_fock_error)
            == convergence_mixer_error["error_vector"]["sha256"],
            f"{case} cycle {cycle}: convergence error-vector hash",
        )
        fock_error_rmsd = math.sqrt(
            sum(value * value for value in captured_fock_error)
            / len(captured_fock_error)
        )
        require(
            abs(fock_error_rmsd - float(raw_convergence["density_rmsd"]))
            <= 5.0e-16,
            f"{case} cycle {cycle}: convergence Fock RMS mismatch",
        )
        require(
            abs(
                float(convergence_mixer_error["computed_rmsd"])
                - float(raw_convergence["density_rmsd"])
            )
            <= 5.0e-16,
            f"{case} cycle {cycle}: captured convergence RMS mismatch",
        )
        require(
            int(convergence_mixer_error["iteration"]) == cycle,
            f"{case} cycle {cycle}: convergence iteration mismatch",
        )
        expected_slots = (1, -1, 1) if cycle == 1 else ((1, 2, 1) if cycle <= 3 else (2, -1, 2))
        actual_slots = (
            int(raw_pre_fock_mixer["primary_mixer_slot"]),
            int(raw_pre_fock_mixer["secondary_mixer_slot"]),
            int(convergence_mixer_error["convergence_primary_slot"]),
        )
        require(
            actual_slots == expected_slots,
            f"{case} cycle {cycle}: mixer-slot schedule {actual_slots} != {expected_slots}",
        )
        energy_threshold = float(convergence_mixer_error["energy_threshold"])
        density_threshold = float(convergence_mixer_error["density_threshold"])
        require(
            energy_threshold == 1.0e-6 and density_threshold == 2.0e-5,
            f"{case} cycle {cycle}: released convergence thresholds",
        )
        expected_energy_converged = abs(float(raw_convergence["delta_energy"])) < energy_threshold
        expected_density_converged = cycle > 1 and fock_error_rmsd < density_threshold
        require(
            (raw_convergence["energy_converged_fortran"] == -1)
            == expected_energy_converged,
            f"{case} cycle {cycle}: energy predicate mismatch",
        )
        require(
            (raw_convergence["density_converged_fortran"] == -1)
            == expected_density_converged,
            f"{case} cycle {cycle}: density predicate mismatch",
        )
        require(
            (raw_convergence["combined_converged_fortran"] == -1)
            == (expected_energy_converged and expected_density_converged),
            f"{case} cycle {cycle}: combined predicate mismatch",
        )
        fock_mixer_applied_delta = [
            mixed - raw
            for raw, mixed in zip(raw_pre_fock_values, mixed_solve_fock_values)
        ]

        mixer_input = mixed_vector(pre_mixer_source, nao, nsh, nat, nspin)
        mixer_output = mixed_vector(source, nao, nsh, nat, nspin)
        mixer_candidate = mixed_vector(output, nao, nsh, nat, nspin)
        mixer_residual = [
            candidate - accepted
            for accepted, candidate in zip(mixer_output, mixer_candidate)
        ]
        mixer_applied_delta = [
            accepted - raw for raw, accepted in zip(mixer_input, mixer_output)
        ]
        residual_norm = math.sqrt(sum(value * value for value in mixer_residual))
        mixer_rmsd = residual_norm / math.sqrt(len(mixer_residual))
        selection = f"cycle_{cycle}" if cycle <= 3 else "final"

        value_hashes = {
            "occupations": [f64_sha256(channel) for channel in occupations],
            "orbital_energies": [f64_sha256(channel) for channel in orbital_energies],
            "qat": [f64_sha256(channel) for channel in qat],
            "qsh": [f64_sha256(channel) for channel in qsh],
            "mixer_input": f64_sha256(mixer_input),
            "mixer_output": f64_sha256(mixer_output),
            "mixer_raw_candidate": f64_sha256(mixer_candidate),
            "mixer_residual": f64_sha256(mixer_residual),
            "mixer_applied_delta": f64_sha256(mixer_applied_delta),
            "fock_mixer_error": f64_sha256(captured_fock_error),
            "fock_mixer_applied_delta": f64_sha256(fock_mixer_applied_delta),
        }
        value_le_hex = {
            "occupations": [f64_le_hex(channel) for channel in occupations],
            "orbital_energies": [f64_le_hex(channel) for channel in orbital_energies],
            "qat": [f64_le_hex(channel) for channel in qat],
            "qsh": [f64_le_hex(channel) for channel in qsh],
            "mixer_input": f64_le_hex(mixer_input),
            "mixer_output": f64_le_hex(mixer_output),
            "mixer_raw_candidate": f64_le_hex(mixer_candidate),
            "mixer_residual": f64_le_hex(mixer_residual),
            "mixer_applied_delta": f64_le_hex(mixer_applied_delta),
            "fock_mixer_error": f64_le_hex(captured_fock_error),
            "fock_mixer_applied_delta": f64_le_hex(fock_mixer_applied_delta),
        }
        cycle_record: dict[str, Any] = {
            "selection": selection,
            "iteration": cycle,
            "source_state_hashes": {
                field: source[field]["sha256"]
                for field in ["density", "qat", "qsh", "dpat", "qpat"]
            },
            "input_fock": input_fock,
            "overlap": overlap,
            "occupations": occupations,
            "orbital_energies": orbital_energies,
            "output_density": output_density,
            "qat": qat,
            "qsh": qsh,
            "mixer": {
                "layout": "qsh_then_dpat_then_qpat_then_density_spin_blocks_each_in_fortran_order",
                "x86_configuration": {
                    "charge": 2,
                    "dipole": 1,
                    "quadrupole": 1,
                    "density": 3,
                },
                "invoked_before_fock": cycle > 1,
                "input_pre_mixer": mixer_input,
                "output_post_mixer": mixer_output,
                "raw_candidate_after_solve": mixer_candidate,
                "collected_residual": mixer_residual,
                "applied_delta": mixer_applied_delta,
                "residual_norm": residual_norm,
                "raw_state_handoff_evidence": verify_raw_state_handoff(
                    records, cycle, last_cycle
                ),
            },
            "fock_mixer": {
                "layout": "spin_blocks_of_column_major_ao_matrices",
                "raw_pre_mixer_fock": raw_pre_mixer_fock,
                "mixed_solve_fock_ref": "input_fock",
                "previous_mixed_solve_fock": previous_mixed_solve_fock,
                "error_definition": "cycle_1_zero_else_raw_pre_mixer_fock_minus_previous_mixed_solve_fock",
                "error_vector": captured_fock_error,
                "error_denominator": int(convergence_mixer_error["denominator"]),
                "reported_rmsd": float(raw_convergence["density_rmsd"]),
                "formula_rmsd": fock_error_rmsd,
                "applied_delta": fock_mixer_applied_delta,
                "invoked_before_solve": cycle > 1,
                "slot_schedule": {
                    "primary": actual_slots[0],
                    "secondary": actual_slots[1],
                    "convergence_primary": actual_slots[2],
                },
                "predicate": {
                    "iteration_gt_one_required_for_density": True,
                    "energy_threshold": energy_threshold,
                    "density_threshold": density_threshold,
                    "comparison": "strict_less_than",
                },
            },
            "residual_norms": {
                "energy_delta": float(raw_convergence["delta_energy"]),
                "density_rmsd": float(raw_convergence["density_rmsd"]),
                "state_candidate_rmsd": mixer_rmsd,
                "convergence_fock_rmsd": fock_error_rmsd,
            },
            "convergence": convergence_record(raw_convergence),
            "o8_electronic_fock": electronic_fock,
            "exchange_handoff_evidence": {
                "released_boundary": "get_potential_w_overlap_common_return_0x1c0d06f",
                "released_dense_sha256": released_exchange["dense_kao"]["sha256"],
                "released_scalar_sha256": released_exchange["scalar_vsh"]["sha256"],
                "rust_dense_max_abs": float(replay_cycle["dense_exchange_max_abs"]),
                "rust_scalar_max_abs": float(replay_cycle["scalar_exchange_max_abs"]),
                "rust_joint_lowered_max_abs": float(replay_cycle["joint_exchange_max_abs"]),
            },
            "frozen_classical_input": {
                "role": "frozen_oracle",
                "source": "released_raw_pre_mixer_fock_minus_o8_electronic_fock",
                "layout": "spin_blocks_of_column_major_ao_matrices",
                "sha256": f64_sha256(frozen_classical),
                "values_le_hex": f64_le_hex(frozen_classical),
                "values": frozen_classical,
            },
            "value_hashes": value_hashes,
            "value_le_hex": value_le_hex,
        }
        record_for_hash = dict(cycle_record)
        cycle_record["record_sha256"] = canonical_sha256(record_for_hash)
        cycles.append(cycle_record)

    invocation = {
        "cwd": str(ROOT),
        "released_binary": str(BINARY),
        "geometry": str(geometry),
        "capture_script": str(CAPTURE_SCRIPT),
        "transcript": str(raw_capture),
        "omp_num_threads": "1",
        "docker_flags": DOCKER_FLAGS,
        "replay_invocation": replay["_invocation"],
    }
    return {
        "schema_version": 3,
        "case": case,
        "dimensions": dimensions,
        "capture": {
            "binary_sha256": sha256_file(BINARY),
            "geometry_sha256": sha256_file(geometry),
            "capture_script_sha256": sha256_file(CAPTURE_SCRIPT),
            "transcript_sha256": sha256_file(raw_capture),
            "invocation_sha256": canonical_sha256(invocation),
            "replay_tool_sha256": sha256_file(REPLAY_SOURCE),
            "replay_stdout_sha256": replay["_stdout_sha256"],
            "omp_num_threads": "1",
            "docker_flags": DOCKER_FLAGS,
            "released_boundary": {
                "next_scf": "0x1223c30",
                "post_mixer_pre_fock": "0x1224368",
                "raw_pre_fock_mixer": "0x1224635",
                "exchange_common_return": "0x1c0d06f",
                "get_density": "0x1218230",
                "post_density_projection": "0x12247b9",
                "convergence_mixer_error": "0x1227d73",
                "post_convergence_check": "0x1227de1",
            },
        },
        "cycles": cycles,
        "released_fock_mixer_trajectory": released_fock_mixer_trajectory(
            records, replay_by_cycle, last_cycle, nao, nspin
        ),
    }


def render_fixture(fixture: dict[str, Any]) -> str:
    return json.dumps(fixture, indent=2, sort_keys=True) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="fail if fixtures are stale")
    parser.add_argument("--case", choices=sorted(CASES), action="append")
    args = parser.parse_args()
    cases = args.case or list(CASES)
    stale: list[str] = []
    for case in cases:
        fixture = generate_case(case, CASES[case])
        rendered = render_fixture(fixture)
        destination = FIXTURE_ROOT / case / "scf_cycles.json"
        if args.check:
            if not destination.exists() or destination.read_text() != rendered:
                stale.append(str(destination.relative_to(ROOT)))
        else:
            destination.write_text(rendered)
            print(f"wrote {destination.relative_to(ROOT)}")
    if stale:
        print("stale O9.1 fixtures:", file=sys.stderr)
        for path in stale:
            print(f"  {path}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
