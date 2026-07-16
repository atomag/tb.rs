#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest
from typing import Dict, Iterable, Tuple


ROOT_DIR = Path(__file__).resolve().parents[1]
RUST_BIN = ROOT_DIR / "target" / "debug" / "examples" / "parity_properties"
TBLITE_SOURCE_DIR = ROOT_DIR / "ref" / "tblite"
FORTRAN_BUILD_CANDIDATES = [
    TBLITE_SOURCE_DIR / "build",
    TBLITE_SOURCE_DIR / "build_shared",
    TBLITE_SOURCE_DIR / "build_debug",
    TBLITE_SOURCE_DIR / "build_local",
    TBLITE_SOURCE_DIR / "_build",
]

ENERGY_FIELDS = [
    "total",
    "e_el",
    "e_coul",
    "e_3rd",
    "e_disp",
    "e_aes",
    "e_axc",
    "e_ts",
]
STATE_FIELDS = [
    "qsh_norm",
    "qsh1",
    "qsh2",
    "qsh_mag_norm",
    "qsh_mag1",
    "qsh_mag2",
    "qat_norm",
    "qat1",
    "qat2",
    "qat_mag_norm",
    "qat_mag1",
    "qat_mag2",
    "dpat_norm",
    "dpat_x",
    "dpat_y",
    "dpat_z",
    "qpat_norm",
    "qpat_xx",
    "qpat_xy",
]
PROJECTOR_FIELDS = [
    "fro",
    "trace",
    "p11",
    "p12",
    "p22",
]
FOCK_FIELDS = [
    "fro",
    "trace",
    "h11",
    "h12",
    "h22",
]
POT_FIELDS = [
    "vat_norm",
    "vat1",
    "vat2",
    "vsh_norm",
    "vsh1",
    "vsh2",
    "vao_norm",
    "vao1",
    "vao2",
    "vdp_norm",
    "vdp_x",
    "vdp_y",
    "vdp_z",
    "vqp_norm",
    "vqp_xx",
    "vqp_xy",
]
REDUCED_MATRIX_FIELDS = [
    "fro",
    "trace",
    "h11",
    "h12",
    "h22",
    "hhh",
    "hhl",
    "hll",
]
REDUCED_EVAL_FIELDS = [
    "e1",
    "e2",
    "e3",
    "e4",
    "homo_idx",
    "lumo_idx",
    "ehomo",
    "elumo",
]
REDUCED_Y_FIELDS = [
    "y11",
    "y21",
    "y31",
    "y12",
    "y22",
    "y32",
    "y1h",
    "y2h",
    "y3h",
    "y1l",
    "y2l",
    "y3l",
]
D4_CACHE_FIELDS = [
    "cn_norm",
    "cn1",
    "cn2",
    "dm_norm",
    "dm1111",
    "dm1112",
    "dm1121",
    "dm2222",
]
D4_POT_FIELDS = [
    "q_norm",
    "q1",
    "q2",
    "gw_norm",
    "gw11",
    "gw21",
    "dq_norm",
    "dq11",
    "dq21",
    "vv_norm",
    "vv11",
    "vv21",
    "vat_norm",
    "vat1",
    "vat2",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare Rust and Fortran SCF cycles using machine-readable debug probes."
    )
    parser.add_argument("input", help="Input structure path")
    parser.add_argument("--label", help="Display label for the report")
    parser.add_argument("--method", default="gfn2", help="Method name (default: gfn2)")
    parser.add_argument(
        "--guess",
        default="sad",
        choices=["sad", "eeq", "ceh"],
        help="Initial guess used for both Rust and Fortran runs (default: sad)",
    )
    parser.add_argument(
        "--output",
        help="Optional report output path. Defaults to stdout.",
    )
    parser.add_argument(
        "--fortran-build-dir",
        help="Override the tblite build directory used for the reference binary.",
    )
    parser.add_argument(
        "--rebuild-fortran",
        action="store_true",
        help="Rebuild the selected tblite build directory before running.",
    )
    parser.add_argument(
        "--skip-rust-build",
        action="store_true",
        help="Use the existing Rust binary without rebuilding it.",
    )
    parser.add_argument(
        "--keep-temp",
        action="store_true",
        help="Keep the temporary run directory and print its path.",
    )
    parser.add_argument(
        "--tolerance",
        type=float,
        default=1.0e-9,
        help="Absolute tolerance for reporting the first divergent field.",
    )
    parser.add_argument(
        "--phase",
        default="pre_mix",
        choices=["pre_mix", "post_mix"],
        help="SCF state phase to compare (default: pre_mix)",
    )
    parser.add_argument(
        "--unpaired",
        type=int,
        default=0,
        help="Explicit number of unpaired electrons for both Rust and Fortran runs.",
    )
    parser.add_argument(
        "--spin-polarized",
        action="store_true",
        help="Enable the spin-polarized xTB Hamiltonian for both Rust and Fortran runs.",
    )
    parser.add_argument(
        "--iterations",
        type=int,
        help="Maximum SCF iterations for both Rust and Fortran runs.",
    )
    parser.add_argument(
        "--accuracy",
        type=float,
        help="Numeric tblite accuracy factor for both Rust and Fortran runs.",
    )
    parser.add_argument(
        "--rust-solver",
        choices=["sygvr", "sygvd"],
        default="sygvd",
        help="Rust generalized eigensolver used for the parity_properties run (default: sygvd)",
    )
    parser.add_argument(
        "--fortran-solver",
        choices=["gvd", "gvr"],
        default="gvd",
        help="tblite LAPACK solver used for the Fortran reference run (default: gvd)",
    )
    return parser.parse_args()


def run(cmd: Iterable[str], *, cwd: Path, env: Dict[str, str] | None = None) -> None:
    subprocess.run(list(cmd), cwd=cwd, env=env, check=True)


def cmake_source_matches(build_dir: Path) -> bool:
    cache_path = build_dir / "CMakeCache.txt"
    if not cache_path.is_file():
        return False
    current = f"CMAKE_HOME_DIRECTORY:INTERNAL={TBLITE_SOURCE_DIR}"
    return current in cache_path.read_text()


def meson_source_matches(build_dir: Path) -> bool:
    info_path = build_dir / "meson-info" / "meson-info.json"
    if not info_path.is_file():
        return False
    data = json.loads(info_path.read_text())
    return data.get("directories", {}).get("source") == str(TBLITE_SOURCE_DIR)


def resolve_fortran_build_dir(override: str | None) -> Path:
    candidates = [Path(override)] if override else FORTRAN_BUILD_CANDIDATES
    for build_dir in candidates:
        bin_path = build_dir / "app" / "tblite"
        if not bin_path.is_file():
            continue
        if cmake_source_matches(build_dir) or meson_source_matches(build_dir):
            return build_dir
    tried = ", ".join(str(path) for path in candidates)
    raise RuntimeError(f"no usable tblite build directory found in: {tried}")


def rebuild_fortran(build_dir: Path) -> None:
    if (build_dir / "CMakeCache.txt").is_file():
        run(["cmake", "--build", str(build_dir)], cwd=ROOT_DIR)
        return
    if (build_dir / "meson-info" / "meson-info.json").is_file():
        run(["ninja", "-C", str(build_dir)], cwd=ROOT_DIR)
        return
    raise RuntimeError(f"do not know how to rebuild {build_dir}")


def parse_debug_number(value: str) -> float:
    normalized = value.replace("D", "E").replace("d", "e")
    try:
        return float(normalized)
    except ValueError:
        match = re.match(r"^([+-]?(?:\d+(?:\.\d*)?|\.\d+))([+-]\d+)$", normalized)
        if match:
            return float(f"{match.group(1)}e{match.group(2)}")
        raise


def read_keyed_debug(path: Path, prefix: str) -> Dict[int, Dict[str, float]]:
    result: Dict[int, Dict[str, float]] = {}
    pattern = re.compile(r"([A-Za-z0-9_]+)=\s*([^\s]+)")
    for raw_line in path.read_text().splitlines():
        line = raw_line.strip()
        if not line.startswith(prefix + " "):
            continue
        fields: Dict[str, float] = {}
        spin_idx: int | None = None
        for match in pattern.finditer(line):
            key, value = match.groups()
            try:
                if key == "iter":
                    fields[key] = int(value)
                elif key == "spin":
                    spin_idx = int(value)
                else:
                    field_name = f"spin{spin_idx}_{key}" if spin_idx is not None else key
                    try:
                        fields[field_name] = parse_debug_number(value)
                    except ValueError:
                        continue
            except ValueError as exc:
                raise RuntimeError(f"failed to parse token '{value}' in line: {line}") from exc
        if "iter" not in fields:
            raise RuntimeError(f"missing iter field in line: {line}")
        iter_idx = int(fields.pop("iter"))
        result.setdefault(iter_idx, {}).update(fields)
    return result


def read_state_debug(path: Path, prefix: str, phase: str) -> Dict[int, Dict[str, float]]:
    result: Dict[int, Dict[str, float]] = {}
    pattern = re.compile(r"([A-Za-z0-9_]+)=\s*([^\s]+)")
    for raw_line in path.read_text().splitlines():
        line = raw_line.strip()
        if not line.startswith(prefix + " "):
            continue
        fields: Dict[str, float] = {}
        iter_idx: int | None = None
        phase_value: str | None = None
        for match in pattern.finditer(line):
            key, value = match.groups()
            if key == "iter":
                iter_idx = int(value)
            elif key == "phase":
                phase_value = value
            else:
                fields[key] = parse_debug_number(value)
        if iter_idx is None:
            raise RuntimeError(f"missing iter field in line: {line}")
        if phase_value != phase:
            continue
        result[iter_idx] = fields
    return result


def read_rust_total(path: Path) -> float:
    for line in path.read_text().splitlines():
        if line.startswith("total_energy_ha="):
            return float(line.split("=", 1)[1])
    raise RuntimeError(f"missing total_energy_ha in {path}")


def read_fortran_total(path: Path) -> float:
    data = json.loads(path.read_text())
    return float(data["energy"])


def format_num(value: float | None) -> str:
    if value is None:
        return ""
    return f"{value:.12e}"


def delta(a: float | None, b: float | None) -> float | None:
    if a is None or b is None:
        return None
    return a - b


def first_divergence(
    rust_data: Dict[int, Dict[str, float]],
    fortran_data: Dict[int, Dict[str, float]],
    fields: Iterable[str],
    tolerance: float,
) -> Tuple[int, str, float] | None:
    shared_iters = sorted(set(rust_data).intersection(fortran_data))
    for iter_idx in shared_iters:
        for field in fields:
            rust_value = rust_data[iter_idx].get(field)
            fortran_value = fortran_data[iter_idx].get(field)
            if rust_value is None or fortran_value is None:
                continue
            diff = rust_value - fortran_value
            if abs(diff) > tolerance:
                return iter_idx, field, diff
    return None


def resolve_spin_fields(
    rust_data: Dict[int, Dict[str, float]],
    fortran_data: Dict[int, Dict[str, float]],
    base_fields: Iterable[str],
) -> list[str]:
    base_field_list = list(base_fields)
    spin_prefixes = sorted(
        {
            key.split("_", 1)[0]
            for dataset in (rust_data, fortran_data)
            for fields in dataset.values()
            for key in fields
            if re.match(r"^spin\d+_", key)
        }
    )
    if not spin_prefixes:
        return base_field_list
    return [f"{spin_prefix}_{field}" for spin_prefix in spin_prefixes for field in base_field_list]


def present_spin_prefixes(data: Dict[int, Dict[str, float]]) -> set[str]:
    return {
        key.split("_", 1)[0]
        for fields in data.values()
        for key in fields
        if re.match(r"^spin\d+_", key)
    }


def ensure_spin_resolved_entries(
    label: str,
    rust_data: Dict[int, Dict[str, float]],
    fortran_data: Dict[int, Dict[str, float]],
) -> None:
    expected = {"spin0", "spin1"}
    rust_spins = present_spin_prefixes(rust_data)
    fortran_spins = present_spin_prefixes(fortran_data)
    if rust_spins != expected:
        raise RuntimeError(f"{label}: expected Rust spin-resolved entries {sorted(expected)}, got {sorted(rust_spins)}")
    if fortran_spins != expected:
        raise RuntimeError(f"{label}: expected Fortran spin-resolved entries {sorted(expected)}, got {sorted(fortran_spins)}")


def render_delta_table(
    title: str,
    rust_data: Dict[int, Dict[str, float]],
    fortran_data: Dict[int, Dict[str, float]],
    fields: Iterable[str],
) -> str:
    field_list = list(fields)
    iters = sorted(set(rust_data).intersection(fortran_data))
    lines = [f"## {title}", ""]
    header = "| iter | " + " | ".join(f"d{field}" for field in field_list) + " |"
    sep = "| ---: | " + " | ".join("---:" for _ in field_list) + " |"
    lines.extend([header, sep])
    for iter_idx in iters:
        row = [str(iter_idx)]
        for field in field_list:
            rust_value = rust_data.get(iter_idx, {}).get(field)
            fortran_value = fortran_data.get(iter_idx, {}).get(field)
            row.append(format_num(delta(rust_value, fortran_value)))
        lines.append("| " + " | ".join(row) + " |")
    lines.append("")
    return "\n".join(lines)


def render_cycle_detail(
    title: str,
    iter_idx: int,
    rust_data: Dict[int, Dict[str, float]],
    fortran_data: Dict[int, Dict[str, float]],
    fields: Iterable[str],
) -> str:
    field_list = list(fields)
    lines = [f"## {title} (iter {iter_idx})", ""]
    lines.extend(
        [
            "| field | Rust | Fortran | Delta R-F |",
            "| --- | ---: | ---: | ---: |",
        ]
    )
    rust_iter = rust_data.get(iter_idx, {})
    fortran_iter = fortran_data.get(iter_idx, {})
    for field in field_list:
        rust_value = rust_iter.get(field)
        fortran_value = fortran_iter.get(field)
        lines.append(
            "| {field} | {rust} | {fortran} | {diff} |".format(
                field=field,
                rust=format_num(rust_value),
                fortran=format_num(fortran_value),
                diff=format_num(delta(rust_value, fortran_value)),
            )
        )
    lines.append("")
    return "\n".join(lines)


def build_report(
    *,
    label: str,
    input_path: str,
    rust_total: float,
    fortran_total: float,
    rust_energy: Dict[int, Dict[str, float]],
    fortran_energy: Dict[int, Dict[str, float]],
    rust_state: Dict[int, Dict[str, float]],
    fortran_state: Dict[int, Dict[str, float]],
    rust_fock: Dict[int, Dict[str, float]],
    fortran_fock: Dict[int, Dict[str, float]],
    rust_pot: Dict[int, Dict[str, float]],
    fortran_pot: Dict[int, Dict[str, float]],
    rust_d4_cache: Dict[int, Dict[str, float]],
    fortran_d4_cache: Dict[int, Dict[str, float]],
    rust_d4_pot: Dict[int, Dict[str, float]],
    fortran_d4_pot: Dict[int, Dict[str, float]],
    rust_reduced_projector: Dict[int, Dict[str, float]],
    fortran_reduced_projector: Dict[int, Dict[str, float]],
    rust_reduced_matrix: Dict[int, Dict[str, float]],
    fortran_reduced_matrix: Dict[int, Dict[str, float]],
    rust_ao_projector: Dict[int, Dict[str, float]],
    fortran_ao_projector: Dict[int, Dict[str, float]],
    rust_reduced_eval: Dict[int, Dict[str, float]],
    fortran_reduced_eval: Dict[int, Dict[str, float]],
    rust_reduced_y: Dict[int, Dict[str, float]],
    fortran_reduced_y: Dict[int, Dict[str, float]],
    state_phase: str,
    tolerance: float,
    temp_dir: Path | None,
) -> str:
    reduced_projector_fields = resolve_spin_fields(
        rust_reduced_projector, fortran_reduced_projector, PROJECTOR_FIELDS
    )
    reduced_matrix_fields = resolve_spin_fields(
        rust_reduced_matrix, fortran_reduced_matrix, REDUCED_MATRIX_FIELDS
    )
    ao_projector_fields = resolve_spin_fields(
        rust_ao_projector, fortran_ao_projector, PROJECTOR_FIELDS
    )
    reduced_eval_fields = resolve_spin_fields(
        rust_reduced_eval, fortran_reduced_eval, REDUCED_EVAL_FIELDS
    )
    reduced_y_fields = resolve_spin_fields(
        rust_reduced_y, fortran_reduced_y, REDUCED_Y_FIELDS
    )
    energy_div = first_divergence(rust_energy, fortran_energy, ENERGY_FIELDS, tolerance)
    state_div = first_divergence(rust_state, fortran_state, STATE_FIELDS, tolerance)
    fock_div = first_divergence(rust_fock, fortran_fock, FOCK_FIELDS, tolerance)
    pot_div = first_divergence(rust_pot, fortran_pot, POT_FIELDS, tolerance)
    d4_cache_div = first_divergence(rust_d4_cache, fortran_d4_cache, D4_CACHE_FIELDS, tolerance)
    d4_pot_div = first_divergence(rust_d4_pot, fortran_d4_pot, D4_POT_FIELDS, tolerance)
    reduced_projector_div = first_divergence(
        rust_reduced_projector, fortran_reduced_projector, reduced_projector_fields, tolerance
    )
    reduced_matrix_div = first_divergence(
        rust_reduced_matrix, fortran_reduced_matrix, reduced_matrix_fields, tolerance
    )
    ao_projector_div = first_divergence(
        rust_ao_projector, fortran_ao_projector, ao_projector_fields, tolerance
    )
    reduced_eval_div = first_divergence(
        rust_reduced_eval, fortran_reduced_eval, reduced_eval_fields, tolerance
    )
    reduced_y_div = first_divergence(
        rust_reduced_y, fortran_reduced_y, reduced_y_fields, tolerance
    )
    rust_only_cycles = sorted(set(rust_energy).difference(fortran_energy))
    fortran_only_cycles = sorted(set(fortran_energy).difference(rust_energy))
    lines = [
        f"# SCF Cycle Comparison ({label})",
        "",
        f"- Input: `{input_path}`",
        f"- Final Rust total: `{rust_total:.12f} Ha`",
        f"- Final Fortran total: `{fortran_total:.12f} Ha`",
        f"- Final delta Rust-Fortran: `{(rust_total - fortran_total):+.12f} Ha`",
        f"- State phase: `{state_phase}`",
        f"- Parsed Rust cycles: `{len(rust_energy)}`",
        f"- Parsed Fortran cycles: `{len(fortran_energy)}`",
    ]
    if rust_only_cycles:
        lines.append(
            f"- Rust-only cycles after pairing: `{rust_only_cycles[0]}..{rust_only_cycles[-1]}` "
            f"({len(rust_only_cycles)} cycles)"
        )
    if fortran_only_cycles:
        lines.append(
            f"- Fortran-only cycles after pairing: `{fortran_only_cycles[0]}..{fortran_only_cycles[-1]}` "
            f"({len(fortran_only_cycles)} cycles)"
        )
    if temp_dir is not None:
        lines.append(f"- Temp dir: `{temp_dir}`")
    if energy_div is None:
        lines.append(f"- First energy divergence above `{tolerance:.1e}`: none")
    else:
        lines.append(
            f"- First energy divergence above `{tolerance:.1e}`: iter `{energy_div[0]}`, "
            f"field `{energy_div[1]}`, delta `{energy_div[2]:+.12e}`"
        )
    if state_div is None:
        lines.append(f"- First state divergence above `{tolerance:.1e}`: none")
    else:
        lines.append(
            f"- First state divergence above `{tolerance:.1e}`: iter `{state_div[0]}`, "
            f"field `{state_div[1]}`, delta `{state_div[2]:+.12e}`"
        )
    if fock_div is None:
        lines.append(f"- First Fock divergence above `{tolerance:.1e}`: none")
    else:
        lines.append(
            f"- First Fock divergence above `{tolerance:.1e}`: iter `{fock_div[0]}`, "
            f"field `{fock_div[1]}`, delta `{fock_div[2]:+.12e}`"
        )
    if pot_div is None:
        lines.append(f"- First potential divergence above `{tolerance:.1e}`: none")
    else:
        lines.append(
            f"- First potential divergence above `{tolerance:.1e}`: iter `{pot_div[0]}`, "
            f"field `{pot_div[1]}`, delta `{pot_div[2]:+.12e}`"
        )
    if d4_cache_div is None:
        lines.append(f"- First D4 cache divergence above `{tolerance:.1e}`: none")
    else:
        lines.append(
            f"- First D4 cache divergence above `{tolerance:.1e}`: iter `{d4_cache_div[0]}`, "
            f"field `{d4_cache_div[1]}`, delta `{d4_cache_div[2]:+.12e}`"
        )
    if d4_pot_div is None:
        lines.append(f"- First D4 potential divergence above `{tolerance:.1e}`: none")
    else:
        lines.append(
            f"- First D4 potential divergence above `{tolerance:.1e}`: iter `{d4_pot_div[0]}`, "
            f"field `{d4_pot_div[1]}`, delta `{d4_pot_div[2]:+.12e}`"
        )
    if reduced_projector_div is None:
        lines.append(f"- First reduced-projector divergence above `{tolerance:.1e}`: none")
    else:
        lines.append(
            f"- First reduced-projector divergence above `{tolerance:.1e}`: iter `{reduced_projector_div[0]}`, "
            f"field `{reduced_projector_div[1]}`, delta `{reduced_projector_div[2]:+.12e}`"
        )
    if reduced_matrix_div is None:
        lines.append(f"- First reduced-matrix divergence above `{tolerance:.1e}`: none")
    else:
        lines.append(
            f"- First reduced-matrix divergence above `{tolerance:.1e}`: iter `{reduced_matrix_div[0]}`, "
            f"field `{reduced_matrix_div[1]}`, delta `{reduced_matrix_div[2]:+.12e}`"
        )
    if reduced_eval_div is None:
        lines.append(f"- First reduced-eval divergence above `{tolerance:.1e}`: none")
    else:
        lines.append(
            f"- First reduced-eval divergence above `{tolerance:.1e}`: iter `{reduced_eval_div[0]}`, "
            f"field `{reduced_eval_div[1]}`, delta `{reduced_eval_div[2]:+.12e}`"
        )
    if reduced_y_div is None:
        lines.append(f"- First reduced-Y divergence above `{tolerance:.1e}`: none")
    else:
        lines.append(
            f"- First reduced-Y divergence above `{tolerance:.1e}`: iter `{reduced_y_div[0]}`, "
            f"field `{reduced_y_div[1]}`, delta `{reduced_y_div[2]:+.12e}`"
        )
    if ao_projector_div is None:
        lines.append(f"- First AO-projector divergence above `{tolerance:.1e}`: none")
    else:
        lines.append(
            f"- First AO-projector divergence above `{tolerance:.1e}`: iter `{ao_projector_div[0]}`, "
            f"field `{ao_projector_div[1]}`, delta `{ao_projector_div[2]:+.12e}`"
        )
    lines.append("")
    lines.append(render_delta_table("Energy Deltas", rust_energy, fortran_energy, ENERGY_FIELDS))
    lines.append(render_delta_table("State Deltas", rust_state, fortran_state, STATE_FIELDS))
    lines.append(render_delta_table("Fock Deltas", rust_fock, fortran_fock, FOCK_FIELDS))
    lines.append(render_delta_table("Potential Deltas", rust_pot, fortran_pot, POT_FIELDS))
    lines.append(
        render_delta_table("D4 Cache Deltas", rust_d4_cache, fortran_d4_cache, D4_CACHE_FIELDS)
    )
    lines.append(
        render_delta_table("D4 Potential Deltas", rust_d4_pot, fortran_d4_pot, D4_POT_FIELDS)
    )
    lines.append(
        render_delta_table(
            "Reduced Matrix Deltas",
            rust_reduced_matrix,
            fortran_reduced_matrix,
            reduced_matrix_fields,
        )
    )
    lines.append(
        render_delta_table(
            "Reduced Eigenvalue Deltas",
            rust_reduced_eval,
            fortran_reduced_eval,
            reduced_eval_fields,
        )
    )
    lines.append(
        render_delta_table(
            "Reduced Y Deltas",
            rust_reduced_y,
            fortran_reduced_y,
            reduced_y_fields,
        )
    )
    lines.append(
        render_delta_table(
            "Reduced Projector Deltas",
            rust_reduced_projector,
            fortran_reduced_projector,
            reduced_projector_fields,
        )
    )
    lines.append(
        render_delta_table(
            "AO Projector Deltas",
            rust_ao_projector,
            fortran_ao_projector,
            ao_projector_fields,
        )
    )
    if energy_div is not None:
        lines.append(
            render_cycle_detail(
                "First Divergent Energy Snapshot",
                energy_div[0],
                rust_energy,
                fortran_energy,
                ENERGY_FIELDS,
            )
        )
    if state_div is not None:
        lines.append(
            render_cycle_detail(
                "First Divergent State Snapshot",
                state_div[0],
                rust_state,
                fortran_state,
                STATE_FIELDS,
            )
        )
    if reduced_projector_div is not None:
        lines.append(
            render_cycle_detail(
                "First Divergent Reduced Projector Snapshot",
                reduced_projector_div[0],
                rust_reduced_projector,
                fortran_reduced_projector,
                reduced_projector_fields,
            )
        )
    if reduced_matrix_div is not None:
        lines.append(
            render_cycle_detail(
                "First Divergent Reduced Matrix Snapshot",
                reduced_matrix_div[0],
                rust_reduced_matrix,
                fortran_reduced_matrix,
                reduced_matrix_fields,
            )
        )
    if fock_div is not None:
        lines.append(
            render_cycle_detail(
                "First Divergent Fock Snapshot",
                fock_div[0],
                rust_fock,
                fortran_fock,
                FOCK_FIELDS,
            )
        )
    if pot_div is not None:
        lines.append(
            render_cycle_detail(
                "First Divergent Potential Snapshot",
                pot_div[0],
                rust_pot,
                fortran_pot,
                POT_FIELDS,
            )
        )
    if d4_cache_div is not None:
        lines.append(
            render_cycle_detail(
                "First Divergent D4 Cache Snapshot",
                d4_cache_div[0],
                rust_d4_cache,
                fortran_d4_cache,
                D4_CACHE_FIELDS,
            )
        )
    if d4_pot_div is not None:
        lines.append(
            render_cycle_detail(
                "First Divergent D4 Potential Snapshot",
                d4_pot_div[0],
                rust_d4_pot,
                fortran_d4_pot,
                D4_POT_FIELDS,
            )
        )
    if reduced_eval_div is not None:
        lines.append(
            render_cycle_detail(
                "First Divergent Reduced Eigenvalue Snapshot",
                reduced_eval_div[0],
                rust_reduced_eval,
                fortran_reduced_eval,
                reduced_eval_fields,
            )
        )
    if reduced_y_div is not None:
        lines.append(
            render_cycle_detail(
                "First Divergent Reduced Y Snapshot",
                reduced_y_div[0],
                rust_reduced_y,
                fortran_reduced_y,
                reduced_y_fields,
            )
        )
    if ao_projector_div is not None:
        lines.append(
            render_cycle_detail(
                "First Divergent AO Projector Snapshot",
                ao_projector_div[0],
                rust_ao_projector,
                fortran_ao_projector,
                ao_projector_fields,
            )
        )
    return "\n".join(lines).strip() + "\n"


class CompareScfCyclesParserTests(unittest.TestCase):
    def test_read_keyed_debug_merges_spin_resolved_lines(self) -> None:
        tmpdir = Path(tempfile.mkdtemp(prefix="compare-scf-cycles-test-"))
        try:
            log_path = tmpdir / "spin.log"
            log_path.write_text(
                "\n".join(
                    [
                        "DBG_SCF_REDUCED_EVAL iter=1 spin=0 e1=1.0 ehomo=2.0",
                        "DBG_SCF_REDUCED_EVAL iter=1 spin=1 e1=3.0 ehomo=4.0",
                    ]
                )
                + "\n"
            )
            parsed = read_keyed_debug(log_path, "DBG_SCF_REDUCED_EVAL")
            self.assertEqual(parsed, {1: {"spin0_e1": 1.0, "spin0_ehomo": 2.0, "spin1_e1": 3.0, "spin1_ehomo": 4.0}})
        finally:
            log_path.unlink(missing_ok=True)
            tmpdir.rmdir()

    def test_resolve_spin_fields_preserves_rhf_shape(self) -> None:
        fields = resolve_spin_fields({1: {"fro": 1.0}}, {1: {"fro": 1.0}}, PROJECTOR_FIELDS)
        self.assertEqual(fields, PROJECTOR_FIELDS)

    def test_resolve_spin_fields_expands_spin_resolved_shape(self) -> None:
        fields = resolve_spin_fields(
            {1: {"spin0_fro": 1.0, "spin1_fro": 2.0}},
            {1: {"spin0_fro": 1.0, "spin1_fro": 2.0}},
            PROJECTOR_FIELDS,
        )
        self.assertEqual(
            fields,
            [
                "spin0_fro",
                "spin0_trace",
                "spin0_p11",
                "spin0_p12",
                "spin0_p22",
                "spin1_fro",
                "spin1_trace",
                "spin1_p11",
                "spin1_p12",
                "spin1_p22",
            ],
        )

    def test_read_keyed_debug_skips_nonnumeric_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "debug.log"
            log_path.write_text(
                "DBG_D4_CACHE iter=0 storage=kernel cn_norm=4.0 k11=-7.0e-5\n"
            )
            parsed = read_keyed_debug(log_path, "DBG_D4_CACHE")
            self.assertEqual(parsed, {0: {"cn_norm": 4.0, "k11": -7.0e-5}})


def main() -> int:
    args = parse_args()
    label = args.label or Path(args.input).stem
    input_path = str(Path(args.input))
    fortran_build_dir = resolve_fortran_build_dir(args.fortran_build_dir)
    fortran_bin = fortran_build_dir / "app" / "tblite"
    fortran_lib_dir = fortran_build_dir

    if args.rebuild_fortran:
        rebuild_fortran(fortran_build_dir)

    if not args.skip_rust_build:
        env = os.environ.copy()
        env["RUSTFLAGS"] = "-Awarnings"
        run(
            [
                "cargo",
                "build",
                "-q",
                "-p",
                "tb-cli",
                "--features",
                "parity-tools",
                "--example",
                "parity_properties",
            ],
            cwd=ROOT_DIR,
            env=env,
        )

    if not RUST_BIN.is_file():
        raise RuntimeError(f"Rust binary not found: {RUST_BIN}")

    temp_dir = Path(tempfile.mkdtemp(prefix="scf-cycle-"))

    rust_log = temp_dir / "rust.log"
    fortran_log = temp_dir / "fortran.log"
    fortran_json = temp_dir / "fortran.json"
    fortran_grad = temp_dir / "fortran.grad"

    try:
        rust_env = os.environ.copy()
        rust_env["OMP_NUM_THREADS"] = "1"
        rust_env["TB_DEBUG_ENERGY"] = "1"
        rust_env["TB_DEBUG_MULTIPOLE_ITER"] = "1"
        rust_env["TB_DEBUG_PROJECTOR"] = "1"
        rust_env["TB_DEBUG_FOCK"] = "1"
        rust_env["TB_DEBUG_POT"] = "1"
        rust_env["TB_DEBUG_D4_CACHE"] = "1"
        rust_env["TB_DEBUG_D4_POT"] = "1"
        with rust_log.open("w") as handle:
            rust_cmd = [
                str(RUST_BIN),
                input_path,
                "--method",
                args.method,
                "--solver",
                args.rust_solver,
                "--guess",
                args.guess,
            ]
            if args.unpaired:
                rust_cmd.extend(["--unpaired", str(args.unpaired)])
            if args.spin_polarized:
                rust_cmd.append("--spin-polarized")
            if args.iterations is not None:
                rust_cmd.extend(["--iterations", str(args.iterations)])
            if args.accuracy is not None:
                rust_cmd.extend(["--accuracy", f"{args.accuracy:g}"])
            subprocess.run(
                rust_cmd,
                cwd=ROOT_DIR,
                env=rust_env,
                stdout=handle,
                stderr=subprocess.STDOUT,
                check=True,
            )

        fortran_env = os.environ.copy()
        fortran_env["OMP_NUM_THREADS"] = "1"
        fortran_env["DYLD_LIBRARY_PATH"] = str(fortran_lib_dir)
        fortran_env["TBLITE_DEBUG_SCF_CYCLE"] = "1"
        fortran_env["TBLITE_DEBUG_PROJECTOR"] = "1"
        fortran_env["TBLITE_DEBUG_FOCK"] = "1"
        fortran_env["TBLITE_DEBUG_POT"] = "1"
        fortran_env["TBLITE_DEBUG_D4_CACHE"] = "1"
        fortran_env["TBLITE_DEBUG_D4_POT"] = "1"
        with fortran_log.open("w") as handle:
            fortran_cmd = [
                str(fortran_bin),
                "run",
                input_path,
                "--method",
                args.method,
                "--guess",
                args.guess,
                "--solver",
                args.fortran_solver,
                "--json",
                str(fortran_json),
                "--grad",
                str(fortran_grad),
                "-s",
            ]
            if args.unpaired:
                fortran_cmd.extend(["--spin", str(args.unpaired)])
            if args.spin_polarized:
                fortran_cmd.append("--spin-polarized")
            if args.iterations is not None:
                fortran_cmd.extend(["--iterations", str(args.iterations)])
            if args.accuracy is not None:
                fortran_cmd.extend(["--acc", f"{args.accuracy:g}"])
            fortran_result = subprocess.run(
                fortran_cmd,
                cwd=ROOT_DIR,
                env=fortran_env,
                stdout=handle,
                stderr=subprocess.STDOUT,
            )
            if fortran_result.returncode != 0 and args.iterations is None:
                raise subprocess.CalledProcessError(
                    fortran_result.returncode, fortran_cmd
                )

        rust_energy = read_keyed_debug(rust_log, "DBG_SCF_ENERGY")
        rust_state = read_state_debug(rust_log, "DBG_SCF_STATE", args.phase)
        rust_fock = read_keyed_debug(rust_log, "DBG_SCF_FOCK")
        rust_pot = read_keyed_debug(rust_log, "DBG_SCF_POT")
        rust_d4_cache = read_keyed_debug(rust_log, "DBG_D4_CACHE")
        rust_d4_pot = read_keyed_debug(rust_log, "DBG_D4_POT")
        rust_reduced_eval = read_keyed_debug(rust_log, "DBG_SCF_REDUCED_EVAL")
        rust_reduced_y = read_keyed_debug(rust_log, "DBG_SCF_REDUCED_Y")
        rust_reduced_matrix = read_keyed_debug(rust_log, "DBG_SCF_REDUCED_MATRIX")
        rust_reduced_projector = read_keyed_debug(rust_log, "DBG_SCF_REDUCED_PROJECTOR")
        rust_ao_projector = read_keyed_debug(rust_log, "DBG_SCF_AO_PROJECTOR")
        fortran_energy = read_keyed_debug(fortran_log, "DBG_SCF_ENERGY")
        fortran_state = read_state_debug(fortran_log, "DBG_SCF_STATE", args.phase)
        fortran_fock = read_keyed_debug(fortran_log, "DBG_SCF_FOCK")
        fortran_pot = read_keyed_debug(fortran_log, "DBG_SCF_POT")
        fortran_d4_cache = read_keyed_debug(fortran_log, "DBG_D4_CACHE")
        fortran_d4_pot = read_keyed_debug(fortran_log, "DBG_D4_POT")
        fortran_reduced_eval = read_keyed_debug(fortran_log, "DBG_SCF_REDUCED_EVAL")
        fortran_reduced_y = read_keyed_debug(fortran_log, "DBG_SCF_REDUCED_Y")
        fortran_reduced_matrix = read_keyed_debug(fortran_log, "DBG_SCF_REDUCED_MATRIX")
        fortran_reduced_projector = read_keyed_debug(
            fortran_log, "DBG_SCF_REDUCED_PROJECTOR"
        )
        fortran_ao_projector = read_keyed_debug(fortran_log, "DBG_SCF_AO_PROJECTOR")
        if not rust_energy or not fortran_energy:
            raise RuntimeError(
                "missing DBG_SCF_ENERGY output; rebuild the relevant binary and rerun"
            )
        if not rust_state or not fortran_state:
            raise RuntimeError(
                "missing DBG_SCF_STATE output; rebuild the relevant binary and rerun"
            )
        if not rust_fock or not fortran_fock:
            raise RuntimeError(
                "missing DBG_SCF_FOCK output; rebuild the relevant binary and rerun"
            )
        fortran_total = (
            read_fortran_total(fortran_json)
            if fortran_json.is_file()
            else fortran_energy[max(fortran_energy)]["total"]
        )
        report = build_report(
            label=label,
            input_path=input_path,
            rust_total=read_rust_total(rust_log),
            fortran_total=fortran_total,
            rust_energy=rust_energy,
            fortran_energy=fortran_energy,
            rust_state=rust_state,
            fortran_state=fortran_state,
            rust_fock=rust_fock,
            fortran_fock=fortran_fock,
            rust_pot=rust_pot,
            fortran_pot=fortran_pot,
            rust_d4_cache=rust_d4_cache,
            fortran_d4_cache=fortran_d4_cache,
            rust_d4_pot=rust_d4_pot,
            fortran_d4_pot=fortran_d4_pot,
            rust_reduced_eval=rust_reduced_eval,
            fortran_reduced_eval=fortran_reduced_eval,
            rust_reduced_y=rust_reduced_y,
            fortran_reduced_y=fortran_reduced_y,
            rust_reduced_matrix=rust_reduced_matrix,
            fortran_reduced_matrix=fortran_reduced_matrix,
            rust_reduced_projector=rust_reduced_projector,
            fortran_reduced_projector=fortran_reduced_projector,
            rust_ao_projector=rust_ao_projector,
            fortran_ao_projector=fortran_ao_projector,
            state_phase=args.phase,
            tolerance=args.tolerance,
            temp_dir=temp_dir if args.keep_temp else None,
        )
        if args.output:
            output_path = Path(args.output)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(report)
        else:
            sys.stdout.write(report)
    finally:
        if args.keep_temp:
            print(f"kept temp dir: {temp_dir}", file=sys.stderr)
        else:
            for child in temp_dir.iterdir():
                if child.is_file() or child.is_symlink():
                    child.unlink()
                else:
                    raise RuntimeError(f"unexpected directory in temp dir: {child}")
            temp_dir.rmdir()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
