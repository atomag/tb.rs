#!/usr/bin/env python3
"""Curate one complete, provenance-bound periodic g-xTB derivative capsule."""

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
CAPTURE_SCRIPT = ROOT / "var/gxtb_recovery/o12_periodic/capture_derivative_capsule.gdb"
DEFAULT_INPUT = (
    ROOT
    / "crates/tb/tests/fixtures/gxtb/pbc_o12/nacl_triclinic_probe"
    / "NaCl.poscar"
)
DEFAULT_LOG = (
    ROOT
    / "var/gxtb_recovery/o12_periodic/nacl_triclinic_probe"
    / "derivative_capsule.gdb.log"
)
DEFAULT_OUTPUT = (
    ROOT
    / "crates/tb/tests/fixtures/gxtb/pbc_o12/nacl_triclinic_probe"
    / "derivative_capsule.json"
)

EXPECTED_EVENTS = [
    "d4_nonsc_entry",
    "d4_nonsc_pre_cn",
    "d4_nonsc_post_cartesian_cn",
    "d4_nonsc_post_lattice_cn",
    "d4_nonsc_return",
    "coulomb_tb_aes_entry",
    "post_tb1",
    "post_tb2",
    "post_aes",
    "post_tb3",
    "post_tb4",
    "coulomb_tb_aes_return",
    "post_dispersion_pre_exchange",
    "exchange_with_overlap_entry",
    "exchange_with_overlap_return",
    "gxtb_repulsion_entry",
    "gxtb_repulsion_return",
    "wdensity_entry",
    "wdensity_return",
    "h0_entry_complete_inputs",
    "h0_return",
    "post_h0_dgemv_entry:1",
    "post_h0_dgemv_return:1",
    "post_h0_dgemv_entry:2",
    "post_h0_dgemv_return:2",
    "post_h0_dgemv_entry:3",
    "post_h0_dgemv_return:3",
    "post_h0_dgemv_entry:4",
    "post_h0_dgemv_return:4",
    "singlepoint_return",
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


def validate_descriptor(
    descriptor: dict[str, Any], expected_shape: list[int], label: str
) -> list[float]:
    shape = [int(value) for value in descriptor.get("shape", [])]
    require(shape == expected_shape, f"{label}: shape {shape}, expected {expected_shape}")
    strides = [int(value) for value in descriptor.get("strides", [])]
    require(len(strides) == len(shape), f"{label}: stride rank")
    values = [float(value) for value in descriptor.get("values", [])]
    require(len(values) == math.prod(shape), f"{label}: value extent")
    require(all(math.isfinite(value) for value in values), f"{label}: non-finite")
    require(f64_sha256(values) == descriptor.get("sha256"), f"{label}: SHA-256")
    return values


def descriptor_with_values(
    template: dict[str, Any], values: list[float]
) -> dict[str, Any]:
    result = {
        "shape": [int(value) for value in template["shape"]],
        "strides": [int(value) for value in template["strides"]],
        "values": values,
    }
    result["sha256"] = f64_sha256(values)
    return result


def updown_to_magnet_values(values: list[float], matrix_extent: int) -> list[float]:
    """Replay tblite's in-place unrestricted up/down -> charge/magnet map."""
    require(
        len(values) == 2 * matrix_extent,
        "unrestricted density must contain exactly two matrix channels",
    )
    alpha = values[:matrix_extent]
    beta = values[matrix_extent:]
    # Keep the exact in-place arithmetic order from
    # ref/tblite/src/tblite/wavefunction/spin.f90:
    # x1 = x1 + x2; x2 = x1 - 2*x2.
    charge = [left + right for left, right in zip(alpha, beta)]
    return charge + [total - 2.0 * right for total, right in zip(charge, beta)]


def fortran_descriptor(shape: list[int], values: list[float]) -> dict[str, Any]:
    require(len(values) == math.prod(shape), "Fortran descriptor extent")
    stride = 8
    strides = []
    for extent in shape:
        strides.append(stride)
        stride *= extent
    result = {"shape": shape, "strides": strides, "values": values}
    result["sha256"] = f64_sha256(values)
    return result


def event_name(record: dict[str, Any]) -> str:
    boundary = str(record.get("boundary"))
    if boundary.startswith("post_h0_dgemv_"):
        return f"{boundary}:{int(record['call'])}"
    return boundary


def parse_records(path: Path, expected_case: str) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for line in path.read_text().splitlines():
        # GDB prints pending-breakpoint messages without a final newline before
        # the first JSON record. Find the object instead of silently dropping
        # the first writer boundary.
        start = line.find("{")
        if start < 0:
            continue
        try:
            record = json.loads(line[start:])
        except json.JSONDecodeError:
            continue
        if record.get("event") == "o12_derivative_capsule":
            records.append(record)
    actual = [event_name(record) for record in records]
    require(actual == EXPECTED_EVENTS, f"derivative event sequence changed: {actual}")
    require(
        all(record.get("case") == expected_case for record in records),
        "mixed derivative cases in capture",
    )
    return records


def parse_h0_component_record(path: Path, expected_mode: str) -> dict[str, Any]:
    matches = []
    for line in path.read_text().splitlines():
        start = line.find("{")
        if start < 0:
            continue
        try:
            record = json.loads(line[start:])
        except json.JSONDecodeError:
            continue
        if record.get("event") == "o12_h0_potential_component":
            matches.append(record)
    require(len(matches) == 1, f"{expected_mode}: expected one H0 component record")
    record = matches[0]
    require(record.get("mode") == expected_mode, f"{expected_mode}: mode mismatch")
    return record


def values(record: dict[str, Any], field: str) -> list[float]:
    return [float(value) for value in record[field]["values"]]


def max_abs_difference(left: list[float], right: list[float]) -> float:
    require(len(left) == len(right), "boundary vector extent mismatch")
    return max((abs(a - b) for a, b in zip(left, right)), default=0.0)


def boundary_delta(
    before: dict[str, Any], after: dict[str, Any], fields: tuple[str, ...]
) -> float:
    return max(max_abs_difference(values(before, field), values(after, field)) for field in fields)


def derive_shell_ao_counts(shell_values: list[float], ao_values: list[float]) -> list[int]:
    """Recover the captured shell-to-AO expansion without a model-side guess."""
    counts: list[int] = []
    offset = 0
    for shell_index, shell_value in enumerate(shell_values):
        remaining_shells = len(shell_values) - shell_index - 1
        count = 0
        while (
            offset + count < len(ao_values) - remaining_shells
            and ao_values[offset + count] == shell_value
        ):
            count += 1
        require(count > 0, f"shell {shell_index} has no exact AO expansion")
        counts.append(count)
        offset += count
    require(offset == len(ao_values), "shell expansion does not cover every AO")
    return counts


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--log", type=Path, default=DEFAULT_LOG)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--case", default="nacl_triclinic_probe")
    parser.add_argument("--h0-potential-total-log", type=Path)
    parser.add_argument("--h0-zero-static-field-log", type=Path)
    args = parser.parse_args()

    input_path = args.input.resolve()
    log_path = args.log.resolve()
    output_path = args.output.resolve()
    records = parse_records(log_path, args.case)
    by_event = {event_name(record): record for record in records}

    h0 = by_event["h0_entry_complete_inputs"]
    accepted = h0["accepted_state"]
    density_shape = [int(value) for value in accepted["density"]["shape"]]
    require(
        len(density_shape) == 3 and density_shape[0] == density_shape[1],
        "accepted density must be square rank three",
    )
    nao, _, nspin = density_shape
    qat_shape = [int(value) for value in accepted["qat"]["shape"]]
    require(len(qat_shape) == 2 and qat_shape[1] == nspin, "accepted qat shape")
    nat = qat_shape[0]
    qsh_shape = [int(value) for value in accepted["qsh"]["shape"]]
    require(len(qsh_shape) == 2 and qsh_shape[1] == nspin, "accepted qsh shape")
    nsh = qsh_shape[0]
    terminal_cycle = int(accepted["cycle"])
    require(terminal_cycle > 0, "terminal accepted cycle")

    gradient_shape = [3, nat]
    sigma_shape = [3, 3]
    for name in EXPECTED_EVENTS:
        record = by_event[name]
        if name.startswith("post_h0_dgemv_"):
            shape = gradient_shape if int(record["call"]) in (1, 3) else sigma_shape
            validate_descriptor(record["target"], shape, f"{name}.target")
            if name.startswith("post_h0_dgemv_entry"):
                validate_descriptor(record["source"], [nat], f"{name}.source")
        elif name not in ("wdensity_entry", "wdensity_return"):
            validate_descriptor(record["gradient"], gradient_shape, f"{name}.gradient")
            validate_descriptor(record["sigma"], sigma_shape, f"{name}.sigma")

    wdensity = by_event["wdensity_return"]
    require(wdensity["accepted_cycle"] == terminal_cycle, "wdensity accepted cycle")
    validate_descriptor(wdensity["coeff"], [nao, nao, nspin], "wdensity.coeff")
    validate_descriptor(wdensity["overlap"], [nao, nao], "wdensity.overlap")
    validate_descriptor(wdensity["emo"], [nao, nspin], "wdensity.emo")
    validate_descriptor(wdensity["focc"], [nao, 2], "wdensity.focc")
    validate_descriptor(
        wdensity["output_before"], [nao, nao, nspin], "wdensity.output_before"
    )
    validate_descriptor(
        wdensity["output_after"], [nao, nao, nspin], "wdensity.output_after"
    )

    require(accepted["pc"] == "0x12235ee", "terminal accepted-state PC")
    validate_descriptor(accepted["density"], [nao, nao, nspin], "accepted.density")
    validate_descriptor(accepted["qat"], [nat, nspin], "accepted.qat")
    validate_descriptor(accepted["qsh"], [nsh, nspin], "accepted.qsh")
    validate_descriptor(accepted["dpat"], [3, nat, nspin], "accepted.dpat")
    validate_descriptor(accepted["qpat"], [6, nat, nspin], "accepted.qpat")
    validate_descriptor(h0["h0_density"], [nao, nao, nspin], "h0.density")
    validate_descriptor(h0["h0_wdensity"], [nao, nao, nspin], "h0.wdensity")
    potential_shapes = {
        "vat": [nat, nspin],
        "vsh": [nsh, nspin],
        "vao": [nao, nspin],
        "vdp": [3, nat, nspin],
        "vqp": [6, nat, nspin],
    }
    for field, shape in potential_shapes.items():
        validate_descriptor(h0["final_potential"][field], shape, f"potential.{field}")

    accepted_density = [float(value) for value in accepted["density"]["values"]]
    h0_density = [float(value) for value in h0["h0_density"]["values"]]
    wdensity_output = [float(value) for value in wdensity["output_after"]["values"]]
    h0_wdensity = [float(value) for value in h0["h0_wdensity"]["values"]]
    if nspin == 1:
        expected_h0_density = accepted_density
        expected_h0_wdensity = wdensity_output
        h0_density_representation = "restricted_identity"
    else:
        matrix_extent = nao * nao
        expected_h0_density = updown_to_magnet_values(
            accepted_density, matrix_extent
        )
        expected_h0_wdensity = updown_to_magnet_values(
            wdensity_output, matrix_extent
        )
        h0_density_representation = "unrestricted_updown_to_charge_magnet"
    require(
        max_abs_difference(expected_h0_density, h0_density) == 0.0,
        "H0 density is not the terminal accepted density in the released representation",
    )
    require(
        max_abs_difference(expected_h0_wdensity, h0_wdensity) == 0.0,
        "H0 wdensity is not the get_wdensity output in the released representation",
    )
    require(
        wdensity["output_before"]["sha256"]
        != wdensity["output_after"]["sha256"],
        "get_wdensity mutation is vacuous",
    )

    exchange_return = by_event["exchange_with_overlap_return"]
    exchange_overlap_before = validate_descriptor(
        h0["exchange_argument_5_before"], [nao, nao], "exchange.overlap_before"
    )
    exchange_overlap_after = validate_descriptor(
        exchange_return["argument_5_after"], [nao, nao], "exchange.overlap_after"
    )
    exchange_wdensity_before = validate_descriptor(
        h0["exchange_argument_6_before"], [nao, nao], "exchange.wdensity_before"
    )
    exchange_wdensity_after = validate_descriptor(
        exchange_return["argument_6_after"], [nao, nao], "exchange.wdensity_after"
    )
    require(
        max_abs_difference(exchange_overlap_before, exchange_overlap_after) == 0.0,
        "exchange mutated its overlap input",
    )
    require(
        h0["exchange_argument_5_before"]["sha256"]
        == wdensity["overlap"]["sha256"],
        "exchange and get_wdensity overlap mismatch",
    )
    wdensity_seed = [float(value) for value in wdensity["output_before"]["values"]]
    if nspin == 1:
        require(
            exchange_wdensity_after == wdensity_seed,
            "exchange output is not the get_wdensity seed",
        )
    else:
        matrix_extent = nao * nao
        require(
            exchange_wdensity_after == wdensity_seed[:matrix_extent],
            "exchange output is not the unrestricted alpha get_wdensity seed",
        )
        require(
            all(value == 0.0 for value in wdensity_seed[matrix_extent:]),
            "released unrestricted beta get_wdensity seed is not zero",
        )
    require(
        max_abs_difference(exchange_wdensity_before, exchange_wdensity_after)
        > 1.0e-12,
        "exchange wdensity seed mutation is vacuous",
    )

    require(
        h0["scf_potential_cycle"] == terminal_cycle,
        "terminal SCF potential cycle",
    )
    scf_potential_before = h0["scf_potential_before_exchange"]
    scf_potential_after = h0["scf_potential_after_exchange"]
    for field, shape in potential_shapes.items():
        validate_descriptor(
            scf_potential_before[field], shape, f"scf_potential_before.{field}"
        )
        validate_descriptor(
            scf_potential_after[field], shape, f"scf_potential_after.{field}"
        )
    for field in ("vat", "vao", "vdp", "vqp"):
        require(
            scf_potential_before[field]["sha256"]
            == scf_potential_after[field]["sha256"],
            f"terminal exchange unexpectedly mutated {field}",
        )
    shell_before = [float(value) for value in scf_potential_before["vsh"]["values"]]
    shell_after = [float(value) for value in scf_potential_after["vsh"]["values"]]
    shell_handoff_all = [
        after - before for before, after in zip(shell_before, shell_after)
    ]
    shell_handoff = shell_handoff_all[:nsh]
    require(
        all(value == 0.0 for value in shell_handoff_all[nsh:]),
        "terminal exchange unexpectedly mutated the magnet shell potential",
    )
    require(
        max(abs(value) for value in shell_handoff) > 1.0e-12,
        "terminal exchange shell handoff is vacuous",
    )

    # The final H0 potential contains the terminal exchange shell mutation.
    # The shared Rust executor expects the pre-exchange SCC potential and adds
    # this same recovered handoff. Remove only the directly captured mutation;
    # all other final channels remain byte-for-byte x86 values.
    final_potential = h0["final_potential"]
    final_vsh = [float(value) for value in final_potential["vsh"]["values"]]
    final_vao = [float(value) for value in final_potential["vao"]["values"]]
    shell_ao_counts = derive_shell_ao_counts(final_vsh[:nsh], final_vao[:nao])
    require(sum(shell_ao_counts) == nao, "captured shell/AO partition")
    for spin in range(nspin):
        shell_offset = spin * nsh
        ao_offset = spin * nao
        expanded_final_vsh = [
            value
            for value, count in zip(
                final_vsh[shell_offset : shell_offset + nsh], shell_ao_counts
            )
            for _ in range(count)
        ]
        require(
            max_abs_difference(
                expanded_final_vsh, final_vao[ao_offset : ao_offset + nao]
            )
            == 0.0,
            f"H0 AO potential spin channel {spin} is not the exact shell expansion",
        )
    expanded_handoff = [
        value
        for value, count in zip(shell_handoff, shell_ao_counts)
        for _ in range(count)
    ]
    replay_vsh = final_vsh.copy()
    replay_vao = final_vao.copy()
    for index, delta in enumerate(shell_handoff):
        replay_vsh[index] -= delta
    for index, delta in enumerate(expanded_handoff):
        replay_vao[index] -= delta
    replay_potential = {
        "vat": final_potential["vat"],
        "vsh": descriptor_with_values(final_potential["vsh"], replay_vsh),
        "vao": descriptor_with_values(final_potential["vao"], replay_vao),
        "vdp": final_potential["vdp"],
        "vqp": final_potential["vqp"],
    }
    shell_handoff_descriptor = fortran_descriptor([nsh], shell_handoff)

    # Prove the cumulative owner handoffs that are safe to name. The released
    # exchange writer assigns sigma, so its gradient and sigma are retained as
    # one explicit boundary rather than interpreted as an additive formula.
    require(
        boundary_delta(by_event["post_tb4"], by_event["coulomb_tb_aes_return"], ("gradient", "sigma"))
        == 0.0,
        "post-TB4 to Coulomb-return adjacency",
    )
    require(
        boundary_delta(by_event["post_dispersion_pre_exchange"], by_event["exchange_with_overlap_entry"], ("gradient", "sigma"))
        == 0.0,
        "dispersion to exchange adjacency",
    )
    require(
        boundary_delta(by_event["exchange_with_overlap_return"], by_event["gxtb_repulsion_entry"], ("gradient", "sigma"))
        == 0.0,
        "exchange to repulsion adjacency",
    )
    require(
        boundary_delta(by_event["gxtb_repulsion_return"], h0, ("gradient", "sigma"))
        == 0.0,
        "repulsion to H0 adjacency",
    )

    # Split the pre-SCF D4/ATM owner at the two exact CN contractions.  These
    # are cumulative x86 writer states, not reconstructed candidate terms.
    d4_entry = by_event["d4_nonsc_entry"]
    d4_pre_cn = by_event["d4_nonsc_pre_cn"]
    d4_post_cartesian_cn = by_event["d4_nonsc_post_cartesian_cn"]
    d4_post_lattice_cn = by_event["d4_nonsc_post_lattice_cn"]
    d4_return = by_event["d4_nonsc_return"]
    require(
        max((abs(value) for value in values(d4_entry, "gradient")), default=0.0) == 0.0
        and max((abs(value) for value in values(d4_entry, "sigma")), default=0.0) == 0.0,
        "D4 non-SCF entry is not a clean writer boundary",
    )
    require(
        max_abs_difference(
            values(d4_pre_cn, "sigma"), values(d4_post_cartesian_cn, "sigma")
        )
        == 0.0,
        "Cartesian CN contraction unexpectedly mutated raw sigma",
    )
    require(
        max_abs_difference(
            values(d4_post_cartesian_cn, "gradient"),
            values(d4_post_lattice_cn, "gradient"),
        )
        == 0.0,
        "lattice CN contraction unexpectedly mutated the atomic gradient",
    )
    require(
        boundary_delta(d4_post_lattice_cn, d4_return, ("gradient", "sigma")) == 0.0,
        "D4 lattice-CN to return adjacency",
    )
    require(
        boundary_delta(d4_return, by_event["coulomb_tb_aes_entry"], ("gradient", "sigma"))
        == 0.0,
        "D4 return to Coulomb entry adjacency",
    )

    entries = {call: by_event[f"post_h0_dgemv_entry:{call}"] for call in range(1, 5)}
    returns = {call: by_event[f"post_h0_dgemv_return:{call}"] for call in range(1, 5)}
    sources = {call: values(entries[call], "source") for call in range(1, 5)}
    source_pair = {
        "calls_1_2": max_abs_difference(sources[1], sources[2]),
        "calls_3_4": max_abs_difference(sources[3], sources[4]),
        "first_pair_to_second_pair": max_abs_difference(sources[1], sources[3]),
    }
    require(source_pair["calls_1_2"] == 0.0, "H0 CN source pair")
    require(source_pair["calls_3_4"] == 0.0, "q-vSZP CN source pair")
    require(source_pair["first_pair_to_second_pair"] > 1.0e-3, "distinct CN sources")

    active = {
        "d4_atm_explicit": boundary_delta(
            d4_entry, d4_pre_cn, ("gradient", "sigma")
        ),
        "d4_atm_cartesian_cn": max_abs_difference(
            values(d4_pre_cn, "gradient"), values(d4_post_cartesian_cn, "gradient")
        ),
        "d4_atm_lattice_cn": max_abs_difference(
            values(d4_post_cartesian_cn, "sigma"), values(d4_post_lattice_cn, "sigma")
        ),
        "tb1": boundary_delta(by_event["coulomb_tb_aes_entry"], by_event["post_tb1"], ("gradient", "sigma")),
        "tb2": boundary_delta(by_event["post_tb1"], by_event["post_tb2"], ("gradient", "sigma")),
        "aes": boundary_delta(by_event["post_tb2"], by_event["post_aes"], ("gradient", "sigma")),
        "dispersion": boundary_delta(by_event["coulomb_tb_aes_return"], by_event["post_dispersion_pre_exchange"], ("gradient", "sigma")),
        "exchange_sigma_assignment": boundary_delta(by_event["exchange_with_overlap_entry"], by_event["exchange_with_overlap_return"], ("gradient", "sigma")),
        "repulsion": boundary_delta(by_event["gxtb_repulsion_entry"], by_event["gxtb_repulsion_return"], ("gradient", "sigma")),
        "fused_h0": boundary_delta(h0, by_event["h0_return"], ("gradient", "sigma")),
        "h0_cn_cartesian": max_abs_difference(values(entries[1], "target"), values(returns[1], "target")),
        "h0_cn_lattice": max_abs_difference(values(entries[2], "target"), values(returns[2], "target")),
        "qvszp_basis_cartesian": max_abs_difference(values(returns[1], "target"), values(entries[3], "target")),
        "qvszp_basis_lattice": max_abs_difference(values(returns[2], "target"), values(entries[4], "target")),
        "qvszp_cn_cartesian": max_abs_difference(values(entries[3], "target"), values(returns[3], "target")),
        "qvszp_cn_lattice": max_abs_difference(values(entries[4], "target"), values(returns[4], "target")),
    }
    # Symmetric production cells may make the D4 CN contractions numerically
    # vacuous even though the surrounding D4 writer is active.  The original
    # triclinic sentinel proves those callbacks separately; do not reject a
    # heavy-cell capsule merely for preserving its symmetry.
    required_active = {
        name: delta
        for name, delta in active.items()
        if name not in ("d4_atm_cartesian_cn", "d4_atm_lattice_cn")
    }
    require(
        all(delta > 1.0e-12 for delta in required_active.values()),
        f"vacuous required writer: {required_active}",
    )
    inactive = {
        "tb3": boundary_delta(by_event["post_aes"], by_event["post_tb3"], ("gradient", "sigma")),
        "tb4": boundary_delta(by_event["post_tb3"], by_event["post_tb4"], ("gradient", "sigma")),
    }
    require(inactive == {"tb3": 0.0, "tb4": 0.0}, f"inactive writer classification changed: {inactive}")

    singlepoint = by_event["singlepoint_return"]
    final_gradient_closure = max_abs_difference(
        values(returns[3], "target"), values(singlepoint, "gradient")
    )
    final_sigma_closure = max_abs_difference(
        values(returns[4], "target"), values(singlepoint, "sigma")
    )
    require(
        math.isfinite(final_gradient_closure),
        "final Cartesian tail must be finite",
    )
    require(final_sigma_closure == 0.0, "final raw-sigma closure")
    require(
        all(abs(value) > 1.0e-12 for value in values(singlepoint, "gradient")),
        "sentinel has a symmetry-vacuous Cartesian component",
    )
    require(
        all(abs(value) > 1.0e-12 for value in values(singlepoint, "sigma")),
        "sentinel has a symmetry-vacuous raw-sigma component",
    )

    writer_names = [
        "coulomb_tb_aes_entry",
        "post_tb1",
        "post_tb2",
        "post_aes",
        "post_tb3",
        "post_tb4",
        "coulomb_tb_aes_return",
        "post_dispersion_pre_exchange",
        "exchange_with_overlap_entry",
        "exchange_with_overlap_return",
        "gxtb_repulsion_entry",
        "gxtb_repulsion_return",
        "h0_return",
    ]
    h0_static_field_component = None
    if args.h0_potential_total_log or args.h0_zero_static_field_log:
        require(
            args.h0_potential_total_log is not None
            and args.h0_zero_static_field_log is not None,
            "both H0 static-field component logs are required",
        )
        total_log = args.h0_potential_total_log.resolve()
        zero_log = args.h0_zero_static_field_log.resolve()
        total_record = parse_h0_component_record(total_log, "potential_total")
        zero_record = parse_h0_component_record(zero_log, "zero_anisotropy")
        total_gradient = [float(value) for value in total_record["gradient_delta"]]
        zero_gradient = [float(value) for value in zero_record["gradient_delta"]]
        total_sigma = [float(value) for value in total_record["sigma_delta"]]
        zero_sigma = [float(value) for value in zero_record["sigma_delta"]]
        require(len(total_gradient) == 3 * nat, "H0 static-field gradient extent")
        require(len(zero_gradient) == 3 * nat, "H0 zero-field gradient extent")
        require(len(total_sigma) == 9 and len(zero_sigma) == 9, "H0 static-field sigma extent")
        h0_static_field_component = {
            "operation": "potential_total_minus_zero_anisotropy",
            "gradient": fortran_descriptor(
                [3, nat],
                [left - right for left, right in zip(total_gradient, zero_gradient)],
            ),
            "sigma": fortran_descriptor(
                [3, 3],
                [left - right for left, right in zip(total_sigma, zero_sigma)],
            ),
            "capture": {
                "script_path": str(
                    Path("var/gxtb_recovery/o12_periodic/capture_nacl_h0_potential_components.gdb")
                ),
                "script_sha256": sha256_file(
                    ROOT
                    / "var/gxtb_recovery/o12_periodic/capture_nacl_h0_potential_components.gdb"
                ),
                "potential_total_log_path": str(total_log.relative_to(ROOT)),
                "potential_total_log_sha256": sha256_file(total_log),
                "zero_static_field_log_path": str(zero_log.relative_to(ROOT)),
                "zero_static_field_log_sha256": sha256_file(zero_log),
            },
        }

    payload = {
        "schema": "gxtb-o12-periodic-derivative-capsule-v1",
        "case": args.case,
        "method": "gxtb",
        "purpose": "complete fixed-state replay and first-writer localization for periodic force/raw-sigma recovery",
        "binary": {
            "path": str(BINARY.relative_to(ROOT)),
            "architecture": "x86_64",
            "version": "6.7.1 (26dd68d)",
            "sha256": sha256_file(BINARY),
        },
        "capture": {
            "input_path": str(input_path.relative_to(ROOT)),
            "input_sha256": sha256_file(input_path),
            "log_path": str(log_path.relative_to(ROOT)),
            "log_sha256": sha256_file(log_path),
            "script_path": str(CAPTURE_SCRIPT.relative_to(ROOT)),
            "script_sha256": sha256_file(CAPTURE_SCRIPT),
            "container": "gxtb-o12-x86-native",
            "colima_profile": "gxtb-x86",
            "emulation": "qemu-x86_64",
            "omp_num_threads": 1,
            "privileged": True,
            "ptrace": True,
            "cap_add": ["CAP_SYS_PTRACE"],
            "pid_mode": "host",
            "security_options": [
                "seccomp=unconfined",
                "apparmor=unconfined",
                "label=disable",
            ],
            "security_confinement": "disabled",
        },
        "event_order": EXPECTED_EVENTS,
        "wdensity_constructor": {
            key: wdensity[key]
            for key in ("pc", "accepted_cycle", "coeff", "overlap", "emo", "focc", "output_before", "output_after")
        },
        "writer_boundaries": [by_event[name] for name in writer_names],
        "d4_nonsc_boundaries": [
            by_event[name]
            for name in (
                "d4_nonsc_entry",
                "d4_nonsc_pre_cn",
                "d4_nonsc_post_cartesian_cn",
                "d4_nonsc_post_lattice_cn",
                "d4_nonsc_return",
            )
        ],
        "h0_entry": {
            "pc": h0["pc"],
            "accepted_state": accepted,
            "density": h0["h0_density"],
            "wdensity": h0["h0_wdensity"],
            "density_representation": h0_density_representation,
            "exchange_gradient_overlap": h0["exchange_argument_5_before"],
            "exchange_gradient_wdensity_before": h0["exchange_argument_6_before"],
            "exchange_gradient_wdensity_after": exchange_return["argument_6_after"],
            "terminal_scf_potential_cycle": h0["scf_potential_cycle"],
            "terminal_scf_potential_before_exchange": scf_potential_before,
            "terminal_scf_potential_after_exchange": scf_potential_after,
            "exchange_shell_potential_handoff": shell_handoff_descriptor,
            "replay_potential_before_exchange": replay_potential,
            "final_potential": final_potential,
            "replay_potential_derivation": {
                "operation": "subtract_exact_terminal_get_potential_w_overlap_vsh_mutation",
                "shell_ao_counts": shell_ao_counts,
                "x86_entry_pc": "0x1c0c900",
                "x86_return_pc": "0x1c0d07d",
            },
            "gradient": h0["gradient"],
            "sigma": h0["sigma"],
        },
        "post_h0": [
            by_event[name]
            for name in EXPECTED_EVENTS
            if name.startswith("post_h0_dgemv_")
        ],
        "singlepoint_return": singlepoint,
        "h0_static_field_component": h0_static_field_component,
        "diagnostics": {
            "active_writer_max_abs_delta": active,
            "inactive_writer_max_abs_delta": inactive,
            "source_pair_max_abs": source_pair,
            "wdensity_mutation_max_abs": max_abs_difference(
                values(wdensity, "output_before"), values(wdensity, "output_after")
            ),
            "exchange_wdensity_seed_mutation_max_abs": max_abs_difference(
                exchange_wdensity_before, exchange_wdensity_after
            ),
            "exchange_shell_potential_handoff_max_abs": max(
                abs(value) for value in shell_handoff
            ),
            "final_gradient_closure_max_abs": final_gradient_closure,
            "final_sigma_closure_max_abs": final_sigma_closure,
        },
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2) + "\n")
    print(output_path.relative_to(ROOT))
    print(json.dumps(payload["diagnostics"], indent=2))


if __name__ == "__main__":
    main()
