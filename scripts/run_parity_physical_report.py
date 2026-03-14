#!/usr/bin/env python3

from __future__ import annotations

import argparse
import copy
import datetime as dt
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
import re
import subprocess
import tempfile
from typing import Dict, Iterable


ROOT_DIR = Path(__file__).resolve().parents[1]
FIXTURE_DIR = ROOT_DIR / "tests" / "parity_systems"
RUST_BIN = ROOT_DIR / "target" / "debug" / "parity_properties"
TBLITE_SOURCE_DIR = ROOT_DIR / "tblite"
FORTRAN_BUILD_CANDIDATES = [
    TBLITE_SOURCE_DIR / "build_shared",
    TBLITE_SOURCE_DIR / "build_debug",
    TBLITE_SOURCE_DIR / "build_local",
    TBLITE_SOURCE_DIR / "_build",
]
REPORT_DIR = ROOT_DIR / "reports"
DEFAULT_REPORT_FILE = REPORT_DIR / "parity_physical_report.md"
DEFAULT_ARTIFACT_DIR = REPORT_DIR / "parity_physical_artifacts"

CASE_ARGS = {
    "Fe3O4_magnetite_primitive.poscar": {
        "rust": ["--unpaired", "4", "--spin-polarized"],
        "fortran": ["--spin", "4", "--spin-polarized"],
        "unpaired": 4,
        "spin_polarized": True,
    },
    "H.xyz": {
        "rust": ["--unpaired", "1", "--spin-polarized"],
        "fortran": ["--spin", "1", "--spin-polarized"],
        "unpaired": 1,
        "spin_polarized": True,
    },
    "H2O_plus.xyz": {
        "rust": ["--charge=1", "--unpaired", "1", "--spin-polarized"],
        "fortran": ["--charge", "1", "--spin", "1", "--spin-polarized"],
        "unpaired": 1,
        "spin_polarized": True,
    },
    "NH4_plus.xyz": {
        "rust": ["--charge=1"],
        "fortran": ["--charge", "1"],
        "unpaired": 0,
        "spin_polarized": False,
    },
    "I9_minus.xyz": {
        "rust": ["--charge=-1"],
        "fortran": ["--charge", "-1"],
        "unpaired": 0,
        "spin_polarized": False,
    },
    "NO3_minus.xyz": {
        "rust": ["--charge=-1"],
        "fortran": ["--charge", "-1"],
        "unpaired": 0,
        "spin_polarized": False,
    },
}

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
ANGSTROM_TO_BOHR = 1.8897261254578281


@dataclass
class StructureData:
    fmt: str
    title: str
    symbols: list[str]
    positions: list[list[float]]  # Cartesian Angstrom
    lattice: list[list[float]] | None  # 3x3 Cartesian Angstrom, vectors as rows
    species_order: list[str] | None = None
    species_counts: list[int] | None = None


@dataclass
class BackendResult:
    ok: bool
    rc: int
    log_path: Path
    json_path: Path | None
    grad_path: Path | None
    error_summary: str | None
    energy: float | None
    gradient: list[float]
    stress: list[float]
    converged: bool | None
    iterations: int | None
    cycle_energy: dict[int, dict[str, float]]
    reduced_projector: dict[int, dict[str, float]]
    ao_projector: dict[int, dict[str, float]]
    full_qsh: dict[int, dict[tuple[int, ...], float]]
    full_qat: dict[int, dict[tuple[int, ...], float]]
    full_dpat: dict[int, dict[tuple[int, ...], float]]
    full_qpat: dict[int, dict[tuple[int, ...], float]]
    final_state: dict[str, float]
    final_qat: dict[str, list[float]]
    final_frontier: list[dict[str, float | int]]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run full physical parity report (final/cycle/projector/observable/FD/"
            "invariance/smoothness) against Fortran tblite for all fixtures."
        )
    )
    parser.add_argument(
        "--fixtures",
        nargs="*",
        help="Optional fixture basenames to run. Default: all files in tests/parity_systems.",
    )
    parser.add_argument(
        "--method",
        default="gfn2",
        choices=["gfn2"],
        help="Method for Rust and Fortran runs (default: gfn2).",
    )
    parser.add_argument(
        "--guess",
        default="sad",
        choices=["sad", "eeq"],
        help="Initial guess for Rust and Fortran runs (default: sad).",
    )
    parser.add_argument(
        "--fortran-solver",
        default="gvr",
        choices=["gvd", "gvr"],
        help="Fortran tblite solver (default: gvr).",
    )
    parser.add_argument(
        "--fortran-build-dir",
        help="Override tblite build directory.",
    )
    parser.add_argument(
        "--rebuild-fortran",
        action="store_true",
        help="Rebuild the selected Fortran build directory before running.",
    )
    parser.add_argument(
        "--skip-rust-build",
        action="store_true",
        help="Skip cargo build for parity_properties.",
    )
    parser.add_argument(
        "--output",
        default=str(DEFAULT_REPORT_FILE),
        help=f"Markdown report output path (default: {DEFAULT_REPORT_FILE}).",
    )
    parser.add_argument(
        "--artifact-dir",
        default=str(DEFAULT_ARTIFACT_DIR),
        help=f"Per-case JSON artifact directory (default: {DEFAULT_ARTIFACT_DIR}).",
    )
    parser.add_argument(
        "--keep-temp",
        action="store_true",
        help="Keep temporary run directory and print the path.",
    )
    parser.add_argument(
        "--warn-tol-per-atom",
        type=float,
        default=1.0e-10,
        help="Warning threshold for per-atom parity metrics (default: 1e-10).",
    )
    parser.add_argument(
        "--fail-tol-per-atom",
        type=float,
        default=1.0e-9,
        help="Fail threshold for per-atom parity metrics (default: 1e-9).",
    )
    parser.add_argument(
        "--fd-step-bohr",
        type=float,
        default=1.0e-4,
        help=(
            "Finite-difference step. For force checks it is in bohr; for stress checks it is "
            "dimensionless strain (default: 1e-4)."
        ),
    )
    parser.add_argument(
        "--scan-points",
        type=int,
        default=13,
        help="Number of points for smoothness scans (default: 13).",
    )
    parser.add_argument(
        "--scan-min-scale",
        type=float,
        default=0.94,
        help="Minimum scan scale factor (default: 0.94).",
    )
    parser.add_argument(
        "--scan-max-scale",
        type=float,
        default=1.06,
        help="Maximum scan scale factor (default: 1.06).",
    )
    parser.add_argument(
        "--kink-tol-per-atom",
        type=float,
        default=1.0e-9,
        help="Absolute kink threshold per atom for smoothness checks (default: 1e-9).",
    )
    return parser.parse_args()


def run(cmd: Iterable[str], *, cwd: Path, env: dict[str, str] | None = None) -> None:
    subprocess.run(list(cmd), cwd=cwd, env=env, check=True)


def run_capture(
    cmd: list[str],
    *,
    cwd: Path,
    env: dict[str, str],
    log_path: Path,
) -> int:
    with log_path.open("w") as handle:
        proc = subprocess.run(
            cmd,
            cwd=cwd,
            env=env,
            stdout=handle,
            stderr=subprocess.STDOUT,
            check=False,
        )
    return proc.returncode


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


def summarize_failure(path: Path) -> str:
    if not path.is_file():
        return "missing diagnostic output"
    lines = [line.strip() for line in path.read_text().splitlines() if line.strip()]
    if not lines:
        return "no diagnostic output"
    for line in reversed(lines):
        if (
            "Error:" in line
            or "Fatal" in line
            or "ERROR STOP" in line
            or "not compatible" in line
        ):
            return line
    return lines[-1]


def discover_cases(selected: list[str] | None) -> list[Path]:
    all_cases = sorted(
        [path for path in FIXTURE_DIR.iterdir() if path.is_file()],
        key=lambda path: path.name,
    )
    if not selected:
        return all_cases
    selected_set = set(selected)
    chosen = [path for path in all_cases if path.name in selected_set]
    missing = sorted(selected_set.difference(path.name for path in chosen))
    if missing:
        raise RuntimeError(f"requested fixtures not found: {', '.join(missing)}")
    return chosen


def parse_rust_key_values(lines: list[str]) -> dict[str, str]:
    values: dict[str, str] = {}
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("DBG_"):
            continue
        if not re.match(r"^[A-Za-z0-9_]+=", stripped):
            continue
        key, value = stripped.split("=", 1)
        values[key] = value
    return values


def parse_csv_field(values: dict[str, str], key: str) -> list[float]:
    raw = values.get(key, "")
    if not raw:
        return []
    return [parse_debug_number(token) for token in raw.split(",") if token]


def read_keyed_debug(lines: list[str], prefix: str) -> Dict[int, Dict[str, float]]:
    result: Dict[int, Dict[str, float]] = {}
    pattern = re.compile(r"([A-Za-z0-9_]+)=\s*([^\s]+)")
    for raw_line in lines:
        line = raw_line.strip()
        if not line.startswith(prefix + " "):
            continue
        fields: Dict[str, float] = {}
        spin_idx: int | None = None
        for match in pattern.finditer(line):
            key, value = match.groups()
            if key == "iter":
                fields[key] = int(value)
            elif key == "spin":
                spin_idx = int(value)
            else:
                field_name = f"spin{spin_idx}_{key}" if spin_idx is not None else key
                fields[field_name] = parse_debug_number(value)
        if "iter" not in fields:
            continue
        iter_idx = int(fields.pop("iter"))
        result.setdefault(iter_idx, {}).update(fields)
    return result


def read_full_state_records(
    lines: list[str],
    prefix: str,
    phase: str,
) -> dict[int, dict[tuple[int, ...], float]]:
    result: dict[int, dict[tuple[int, ...], float]] = {}
    pattern = re.compile(r"([A-Za-z0-9_]+)=\s*([^\s]+)")
    for raw_line in lines:
        line = raw_line.strip()
        if not line.startswith(prefix + " "):
            continue
        fields: dict[str, str] = {}
        for match in pattern.finditer(line):
            key, value = match.groups()
            fields[key] = value
        if fields.get("phase") != phase:
            continue
        if "iter" not in fields or "spin" not in fields or "val" not in fields:
            continue
        iter_idx = int(fields["iter"])
        spin = int(fields["spin"])
        value = parse_debug_number(fields["val"])
        if prefix in ("DBG_SCF_QSH", "DBG_SCF_QAT"):
            if "idx" not in fields:
                continue
            key = (spin, int(fields["idx"]))
        else:
            if "comp" not in fields or "atom" not in fields:
                continue
            key = (spin, int(fields["comp"]), int(fields["atom"]))
        result.setdefault(iter_idx, {})[key] = value
    return result


def parse_final_state(lines: list[str]) -> dict[str, float]:
    pattern = re.compile(r"([A-Za-z0-9_]+)=\s*([^\s]+)")
    for raw_line in lines:
        line = raw_line.strip()
        if not line.startswith("DBG_FINAL_STATE "):
            continue
        result: dict[str, float] = {}
        for key, value in pattern.findall(line):
            result[key] = parse_debug_number(value)
        return result
    return {}


def parse_final_qat(lines: list[str]) -> dict[str, list[float]]:
    result: dict[str, list[float]] = {}
    for raw_line in lines:
        line = raw_line.strip()
        if not line.startswith("DBG_FINAL_QAT "):
            continue
        match = re.match(r"^DBG_FINAL_QAT\s+label=([A-Za-z0-9_]+)\s+n=(\d+)\s*(.*)$", line)
        if not match:
            continue
        label = match.group(1)
        n = int(match.group(2))
        rest = match.group(3).strip()
        values = [parse_debug_number(token) for token in rest.split()] if rest else []
        if len(values) != n:
            values = values[:n]
        result[label] = values
    return result


def parse_final_frontier(lines: list[str]) -> list[dict[str, float | int]]:
    pattern = re.compile(r"([A-Za-z0-9_]+)=\s*([^\s]+)")
    rows: list[dict[str, float | int]] = []
    for raw_line in lines:
        line = raw_line.strip()
        if not line.startswith("DBG_FINAL_FRONTIER "):
            continue
        fields: dict[str, float | int] = {}
        for key, value in pattern.findall(line):
            if key in ("spin", "homo", "lumo"):
                fields[key] = int(float(value))
            else:
                fields[key] = parse_debug_number(value)
        rows.append(fields)
    rows.sort(key=lambda row: int(row.get("spin", 0)))
    return rows


def max_abs_delta(lhs: list[float], rhs: list[float]) -> float:
    if len(lhs) != len(rhs):
        raise RuntimeError(f"shape mismatch: {len(lhs)} != {len(rhs)}")
    if not lhs:
        return 0.0
    return max(abs(a - b) for a, b in zip(lhs, rhs))


def rms_delta(lhs: list[float], rhs: list[float]) -> float:
    if len(lhs) != len(rhs):
        raise RuntimeError(f"shape mismatch: {len(lhs)} != {len(rhs)}")
    if not lhs:
        return 0.0
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(lhs, rhs)) / len(lhs))


def vector_norm(values: Iterable[float]) -> float:
    return math.sqrt(sum(v * v for v in values))


def flatten_map_values(data: dict[tuple[int, ...], float]) -> list[float]:
    return [data[key] for key in sorted(data)]


def canonicalize_spin_map(
    lhs: dict[tuple[int, ...], float],
    rhs: dict[tuple[int, ...], float],
) -> tuple[dict[tuple[int, ...], float], str]:
    lhs_spins = {key[0] for key in lhs}
    rhs_spins = {key[0] for key in rhs}
    if lhs_spins != {0, 1} or rhs_spins != {0, 1}:
        return lhs, "direct"

    def remap_spin(source: dict[tuple[int, ...], float], flip: bool) -> dict[tuple[int, ...], float]:
        if not flip:
            return source
        remapped: dict[tuple[int, ...], float] = {}
        for key, value in source.items():
            spin = key[0]
            remapped[(1 - spin, *key[1:])] = value
        return remapped

    direct = remap_spin(lhs, False)
    flipped = remap_spin(lhs, True)
    common_direct = sorted(set(direct).intersection(rhs))
    common_flipped = sorted(set(flipped).intersection(rhs))
    if not common_direct and not common_flipped:
        return lhs, "direct"

    def rms_on_keys(a: dict[tuple[int, ...], float], b: dict[tuple[int, ...], float], keys: list[tuple[int, ...]]) -> float:
        if not keys:
            return float("inf")
        return math.sqrt(sum((a[key] - b[key]) ** 2 for key in keys) / len(keys))

    rms_direct = rms_on_keys(direct, rhs, common_direct)
    rms_flipped = rms_on_keys(flipped, rhs, common_flipped)
    if rms_flipped < rms_direct:
        return flipped, "spin_swap"
    return direct, "direct"


def compare_keyed_map(
    lhs: dict[tuple[int, ...], float],
    rhs: dict[tuple[int, ...], float],
    *,
    canonicalize_spin: bool,
) -> dict[str, float | int | str]:
    lhs_used = lhs
    spin_mode = "direct"
    if canonicalize_spin:
        lhs_used, spin_mode = canonicalize_spin_map(lhs, rhs)

    common = sorted(set(lhs_used).intersection(rhs))
    missing_lhs = sorted(set(rhs).difference(lhs_used))
    missing_rhs = sorted(set(lhs_used).difference(rhs))
    if common:
        diffs = [lhs_used[key] - rhs[key] for key in common]
        max_abs = max(abs(d) for d in diffs)
        rms = math.sqrt(sum(d * d for d in diffs) / len(diffs))
    else:
        max_abs = float("nan")
        rms = float("nan")

    lhs_norm = vector_norm(lhs_used.values())
    rhs_norm = vector_norm(rhs.values())
    return {
        "common_count": len(common),
        "missing_lhs_count": len(missing_lhs),
        "missing_rhs_count": len(missing_rhs),
        "max_abs_delta": max_abs,
        "rms_delta": rms,
        "norm_lhs": lhs_norm,
        "norm_rhs": rhs_norm,
        "norm_delta": lhs_norm - rhs_norm,
        "spin_mode": spin_mode,
    }


def matrix_norm_from_fro_fields(fields: dict[str, float]) -> float:
    spin_fros = [
        value for key, value in fields.items() if re.match(r"^spin\d+_fro$", key)
    ]
    if spin_fros:
        return vector_norm(spin_fros)
    if "fro" in fields:
        return float(fields["fro"])
    return 0.0


def projector_norm_delta(
    rust_data: dict[int, dict[str, float]],
    fortran_data: dict[int, dict[str, float]],
) -> dict[str, float | int | None]:
    shared = sorted(set(rust_data).intersection(fortran_data))
    if not shared:
        return {
            "shared_iters": 0,
            "final_iter": None,
            "final_delta": None,
            "max_abs_delta": None,
        }
    deltas: list[tuple[int, float]] = []
    for it in shared:
        lhs_norm = matrix_norm_from_fro_fields(rust_data[it])
        rhs_norm = matrix_norm_from_fro_fields(fortran_data[it])
        deltas.append((it, lhs_norm - rhs_norm))
    return {
        "shared_iters": len(shared),
        "final_iter": shared[-1],
        "final_delta": deltas[-1][1],
        "max_abs_delta": max(abs(delta) for _, delta in deltas),
    }


def matvec(mat: list[list[float]], vec: list[float]) -> list[float]:
    return [
        mat[0][0] * vec[0] + mat[0][1] * vec[1] + mat[0][2] * vec[2],
        mat[1][0] * vec[0] + mat[1][1] * vec[1] + mat[1][2] * vec[2],
        mat[2][0] * vec[0] + mat[2][1] * vec[1] + mat[2][2] * vec[2],
    ]


def identity3() -> list[list[float]]:
    return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]


def rotation_matrix(axis: list[float], angle_rad: float) -> list[list[float]]:
    norm = math.sqrt(sum(v * v for v in axis))
    ux, uy, uz = [v / norm for v in axis]
    c = math.cos(angle_rad)
    s = math.sin(angle_rad)
    one_c = 1.0 - c
    return [
        [
            c + ux * ux * one_c,
            ux * uy * one_c - uz * s,
            ux * uz * one_c + uy * s,
        ],
        [
            uy * ux * one_c + uz * s,
            c + uy * uy * one_c,
            uy * uz * one_c - ux * s,
        ],
        [
            uz * ux * one_c - uy * s,
            uz * uy * one_c + ux * s,
            c + uz * uz * one_c,
        ],
    ]


def transform_positions(
    positions: list[list[float]],
    mat: list[list[float]],
) -> list[list[float]]:
    return [matvec(mat, pos) for pos in positions]


def clone_structure(structure: StructureData) -> StructureData:
    return copy.deepcopy(structure)


def apply_translation(structure: StructureData, shift: list[float]) -> StructureData:
    new = clone_structure(structure)
    new.positions = [
        [pos[0] + shift[0], pos[1] + shift[1], pos[2] + shift[2]]
        for pos in new.positions
    ]
    return new


def apply_rotation(structure: StructureData, rot: list[list[float]]) -> StructureData:
    new = clone_structure(structure)
    new.positions = transform_positions(new.positions, rot)
    if new.lattice is not None:
        new.lattice = transform_positions(new.lattice, rot)
    return new


def apply_linear_deformation(structure: StructureData, deformation: list[list[float]]) -> StructureData:
    if structure.lattice is None:
        raise RuntimeError("linear deformation requires periodic lattice")
    new = clone_structure(structure)
    new.positions = transform_positions(new.positions, deformation)
    new.lattice = transform_positions(new.lattice, deformation)
    return new


def apply_stress_component_perturbation(
    structure: StructureData, i: int, j: int, delta: float
) -> StructureData:
    deform = identity3()
    deform[i][j] += delta
    return apply_linear_deformation(structure, deform)


def apply_volume_scale(structure: StructureData, volume_factor: float) -> StructureData:
    if structure.lattice is None:
        raise RuntimeError("volume scaling requires periodic lattice")
    scale = volume_factor ** (1.0 / 3.0)
    new = clone_structure(structure)
    new.positions = [[scale * c for c in pos] for pos in new.positions]
    new.lattice = [[scale * c for c in vec] for vec in new.lattice]
    return new


def choose_bond_pair(structure: StructureData) -> tuple[int, int]:
    best = None
    best_dist = float("inf")
    for i in range(len(structure.positions)):
        for j in range(i + 1, len(structure.positions)):
            dx = structure.positions[j][0] - structure.positions[i][0]
            dy = structure.positions[j][1] - structure.positions[i][1]
            dz = structure.positions[j][2] - structure.positions[i][2]
            dist = math.sqrt(dx * dx + dy * dy + dz * dz)
            if dist < 1.0e-8:
                continue
            if dist < best_dist:
                best_dist = dist
                best = (i, j)
    if best is None:
        raise RuntimeError("failed to choose bond pair")
    return best


def apply_bond_scale(structure: StructureData, i: int, j: int, factor: float) -> StructureData:
    new = clone_structure(structure)
    ri = new.positions[i]
    rj = new.positions[j]
    mid = [(ri[0] + rj[0]) * 0.5, (ri[1] + rj[1]) * 0.5, (ri[2] + rj[2]) * 0.5]
    vec = [rj[0] - ri[0], rj[1] - ri[1], rj[2] - ri[2]]
    new_vec = [factor * v for v in vec]
    new.positions[i] = [
        mid[0] - 0.5 * new_vec[0],
        mid[1] - 0.5 * new_vec[1],
        mid[2] - 0.5 * new_vec[2],
    ]
    new.positions[j] = [
        mid[0] + 0.5 * new_vec[0],
        mid[1] + 0.5 * new_vec[1],
        mid[2] + 0.5 * new_vec[2],
    ]
    return new


def frac_to_cart(frac: list[float], lattice: list[list[float]]) -> list[float]:
    return [
        frac[0] * lattice[0][0] + frac[1] * lattice[1][0] + frac[2] * lattice[2][0],
        frac[0] * lattice[0][1] + frac[1] * lattice[1][1] + frac[2] * lattice[2][1],
        frac[0] * lattice[0][2] + frac[1] * lattice[1][2] + frac[2] * lattice[2][2],
    ]


def read_structure(path: Path) -> StructureData:
    suffix = path.suffix.lower()
    if suffix == ".xyz":
        lines = path.read_text().splitlines()
        nat = int(lines[0].strip())
        title = lines[1].strip() if len(lines) > 1 else path.name
        symbols: list[str] = []
        positions: list[list[float]] = []
        for line in lines[2 : 2 + nat]:
            tokens = line.split()
            symbols.append(tokens[0])
            positions.append([float(tokens[1]), float(tokens[2]), float(tokens[3])])
        return StructureData(
            fmt="xyz",
            title=title,
            symbols=symbols,
            positions=positions,
            lattice=None,
        )

    raw_lines = [line.rstrip() for line in path.read_text().splitlines() if line.strip()]
    if len(raw_lines) < 8:
        raise RuntimeError(f"invalid POSCAR: {path}")
    title = raw_lines[0]
    scale = float(raw_lines[1].split()[0])
    lattice = [[float(x) for x in raw_lines[2 + i].split()[:3]] for i in range(3)]
    lattice = [[scale * x for x in vec] for vec in lattice]

    species_line = raw_lines[5].split()
    has_species_symbols = all(re.match(r"^[A-Za-z]+$", token) for token in species_line)
    if has_species_symbols:
        species_order = species_line
        counts_line_idx = 6
    else:
        raise RuntimeError(f"POSCAR without species symbols is not supported: {path}")

    species_counts = [int(token) for token in raw_lines[counts_line_idx].split()]
    coord_line_idx = counts_line_idx + 1
    if raw_lines[coord_line_idx].lower().startswith("selective"):
        coord_line_idx += 1
    coord_mode = raw_lines[coord_line_idx].strip().lower()
    nat = sum(species_counts)
    pos_start = coord_line_idx + 1
    pos_lines = raw_lines[pos_start : pos_start + nat]
    if len(pos_lines) != nat:
        raise RuntimeError(f"invalid POSCAR atom count: {path}")

    symbols: list[str] = []
    for sym, count in zip(species_order, species_counts):
        symbols.extend([sym] * count)

    positions: list[list[float]] = []
    for line in pos_lines:
        tokens = line.split()
        coords = [float(tokens[0]), float(tokens[1]), float(tokens[2])]
        if coord_mode.startswith("d"):
            positions.append(frac_to_cart(coords, lattice))
        else:
            positions.append([scale * coords[0], scale * coords[1], scale * coords[2]])

    return StructureData(
        fmt="poscar",
        title=title,
        symbols=symbols,
        positions=positions,
        lattice=lattice,
        species_order=species_order,
        species_counts=species_counts,
    )


def write_structure(path: Path, structure: StructureData) -> None:
    if structure.fmt == "xyz":
        lines = [str(len(structure.symbols)), structure.title]
        for sym, pos in zip(structure.symbols, structure.positions):
            lines.append(f"{sym} {pos[0]: .16f} {pos[1]: .16f} {pos[2]: .16f}")
        path.write_text("\n".join(lines) + "\n")
        return

    if structure.lattice is None:
        raise RuntimeError("POSCAR writer requires lattice")
    species_order = structure.species_order or []
    species_counts = structure.species_counts or []
    if not species_order or not species_counts:
        species_order = []
        species_counts = []
        index: dict[str, int] = {}
        for sym in structure.symbols:
            if sym not in index:
                index[sym] = len(species_order)
                species_order.append(sym)
                species_counts.append(0)
            species_counts[index[sym]] += 1

    lines = [structure.title, "1.0"]
    for vec in structure.lattice:
        lines.append(f"{vec[0]: .16f} {vec[1]: .16f} {vec[2]: .16f}")
    lines.append(" ".join(species_order))
    lines.append(" ".join(str(x) for x in species_counts))
    lines.append("Cartesian")
    for pos in structure.positions:
        lines.append(f"{pos[0]: .16f} {pos[1]: .16f} {pos[2]: .16f}")
    path.write_text("\n".join(lines) + "\n")


class RunContext:
    def __init__(
        self,
        *,
        method: str,
        guess: str,
        fortran_solver: str,
        fortran_bin: Path,
        fortran_lib_dir: Path,
    ) -> None:
        self.method = method
        self.guess = guess
        self.fortran_solver = fortran_solver
        self.fortran_bin = fortran_bin
        self.fortran_lib_dir = fortran_lib_dir
        self.counter = 0

    def next_prefix(self, label: str) -> str:
        self.counter += 1
        return f"{self.counter:06d}_{label}"

    def run_rust(
        self,
        input_path: Path,
        *,
        tmp_dir: Path,
        case_name: str,
        rust_extra_args: list[str],
        debug_cycle: bool,
        debug_final: bool,
        debug_state_full: bool,
    ) -> BackendResult:
        prefix = self.next_prefix(f"{case_name}_rust")
        log_path = tmp_dir / f"{prefix}.log"
        cmd = [
            str(RUST_BIN),
            str(input_path),
            "--method",
            self.method,
            "--guess",
            self.guess,
            *rust_extra_args,
        ]
        env = os.environ.copy()
        env["OMP_NUM_THREADS"] = "1"
        if debug_cycle:
            env["CTB_DEBUG_ENERGY"] = "1"
            env["CTB_DEBUG_MULTIPOLE_ITER"] = "1"
            env["CTB_DEBUG_PROJECTOR"] = "1"
            env["CTB_DEBUG_FOCK"] = "1"
        if debug_state_full:
            env["CTB_DEBUG_SCF_STATE_FULL"] = "1"
        rc = run_capture(cmd, cwd=ROOT_DIR, env=env, log_path=log_path)
        lines = log_path.read_text().splitlines() if log_path.is_file() else []
        values = parse_rust_key_values(lines)
        energy = parse_debug_number(values["total_energy_ha"]) if "total_energy_ha" in values else None
        converged = values.get("converged", "").lower() == "true" if "converged" in values else None
        iterations = int(values["iterations"]) if "iterations" in values else None
        result = BackendResult(
            ok=rc == 0 and energy is not None,
            rc=rc,
            log_path=log_path,
            json_path=None,
            grad_path=None,
            error_summary=None if rc == 0 else summarize_failure(log_path),
            energy=energy,
            gradient=parse_csv_field(values, "gradient_data"),
            stress=parse_csv_field(values, "stress_data"),
            converged=converged,
            iterations=iterations,
            cycle_energy=read_keyed_debug(lines, "DBG_SCF_ENERGY") if debug_cycle else {},
            reduced_projector=read_keyed_debug(lines, "DBG_SCF_REDUCED_PROJECTOR") if debug_cycle else {},
            ao_projector=read_keyed_debug(lines, "DBG_SCF_AO_PROJECTOR") if debug_cycle else {},
            full_qsh=read_full_state_records(lines, "DBG_SCF_QSH", "pre_mix") if debug_state_full else {},
            full_qat=read_full_state_records(lines, "DBG_SCF_QAT", "pre_mix") if debug_state_full else {},
            full_dpat=read_full_state_records(lines, "DBG_SCF_DPAT", "pre_mix") if debug_state_full else {},
            full_qpat=read_full_state_records(lines, "DBG_SCF_QPAT", "pre_mix") if debug_state_full else {},
            final_state=parse_final_state(lines) if debug_final or True else {},
            final_qat=parse_final_qat(lines) if debug_final or True else {},
            final_frontier=parse_final_frontier(lines) if debug_final or True else [],
        )
        return result

    def run_fortran(
        self,
        input_path: Path,
        *,
        tmp_dir: Path,
        case_name: str,
        fortran_extra_args: list[str],
        debug_cycle: bool,
        debug_final: bool,
        debug_state_full: bool,
    ) -> BackendResult:
        prefix = self.next_prefix(f"{case_name}_fortran")
        log_path = tmp_dir / f"{prefix}.log"
        json_path = tmp_dir / f"{prefix}.json"
        grad_path = tmp_dir / f"{prefix}.grad"
        cmd = [
            str(self.fortran_bin),
            "run",
            str(input_path),
            "--method",
            self.method,
            "--guess",
            self.guess,
            "--solver",
            self.fortran_solver,
            "--json",
            str(json_path),
            "--grad",
            str(grad_path),
            "-s",
            *fortran_extra_args,
        ]
        env = os.environ.copy()
        env["OMP_NUM_THREADS"] = "1"
        env["DYLD_LIBRARY_PATH"] = str(self.fortran_lib_dir)
        if debug_cycle:
            env["TBLITE_DEBUG_SCF_CYCLE"] = "1"
            env["TBLITE_DEBUG_PROJECTOR"] = "1"
            env["TBLITE_DEBUG_FOCK"] = "1"
        if debug_final:
            env["TBLITE_DEBUG_FINAL_STATE"] = "1"
        if debug_state_full:
            env["TBLITE_DEBUG_SCF_STATE_FULL"] = "1"
        rc = run_capture(cmd, cwd=ROOT_DIR, env=env, log_path=log_path)
        lines = log_path.read_text().splitlines() if log_path.is_file() else []
        data: dict[str, object] = {}
        if json_path.is_file():
            data = json.loads(json_path.read_text())
        energy = float(data["energy"]) if "energy" in data else None
        gradient = [float(x) for x in data.get("gradient", [])] if data else []
        stress = [float(x) for x in data.get("virial", [])] if data else []
        return BackendResult(
            ok=rc == 0 and energy is not None,
            rc=rc,
            log_path=log_path,
            json_path=json_path,
            grad_path=grad_path,
            error_summary=None if rc == 0 else summarize_failure(log_path),
            energy=energy,
            gradient=gradient,
            stress=stress,
            converged=True if rc == 0 else None,
            iterations=None,
            cycle_energy=read_keyed_debug(lines, "DBG_SCF_ENERGY") if debug_cycle else {},
            reduced_projector=read_keyed_debug(lines, "DBG_SCF_REDUCED_PROJECTOR") if debug_cycle else {},
            ao_projector=read_keyed_debug(lines, "DBG_SCF_AO_PROJECTOR") if debug_cycle else {},
            full_qsh=read_full_state_records(lines, "DBG_SCF_QSH", "pre_mix") if debug_state_full else {},
            full_qat=read_full_state_records(lines, "DBG_SCF_QAT", "pre_mix") if debug_state_full else {},
            full_dpat=read_full_state_records(lines, "DBG_SCF_DPAT", "pre_mix") if debug_state_full else {},
            full_qpat=read_full_state_records(lines, "DBG_SCF_QPAT", "pre_mix") if debug_state_full else {},
            final_state=parse_final_state(lines) if debug_final else {},
            final_qat=parse_final_qat(lines) if debug_final else {},
            final_frontier=parse_final_frontier(lines) if debug_final else [],
        )


def compare_cycle_energy_terms(
    rust_cycle: dict[int, dict[str, float]],
    fortran_cycle: dict[int, dict[str, float]],
    nat: int,
) -> dict[str, object]:
    shared = sorted(set(rust_cycle).intersection(fortran_cycle))
    term_metrics: dict[str, dict[str, float | int | None]] = {}
    for field in ENERGY_FIELDS:
        deltas: list[tuple[int, float]] = []
        for it in shared:
            if field not in rust_cycle[it] or field not in fortran_cycle[it]:
                continue
            deltas.append((it, rust_cycle[it][field] - fortran_cycle[it][field]))
        if deltas:
            term_metrics[field] = {
                "shared_points": len(deltas),
                "final_iter": deltas[-1][0],
                "final_delta": deltas[-1][1],
                "final_delta_per_atom": deltas[-1][1] / max(nat, 1),
                "max_abs_delta": max(abs(d) for _, d in deltas),
                "max_abs_delta_per_atom": max(abs(d) for _, d in deltas) / max(nat, 1),
            }
        else:
            term_metrics[field] = {
                "shared_points": 0,
                "final_iter": None,
                "final_delta": None,
                "final_delta_per_atom": None,
                "max_abs_delta": None,
                "max_abs_delta_per_atom": None,
            }
    return {"shared_iters": len(shared), "terms": term_metrics}


def frontier_rows_by_spin(rows: list[dict[str, float | int]]) -> dict[int, dict[str, float | int]]:
    by_spin: dict[int, dict[str, float | int]] = {}
    for row in rows:
        spin = int(row.get("spin", 0))
        by_spin[spin] = row
    return by_spin


def compare_frontiers(
    rust_rows: list[dict[str, float | int]],
    fortran_rows: list[dict[str, float | int]],
    *,
    canonicalize_spin: bool,
) -> dict[str, object]:
    rust_by_spin = frontier_rows_by_spin(rust_rows)
    fortran_by_spin = frontier_rows_by_spin(fortran_rows)
    candidate_mappings: list[tuple[str, dict[int, int]]] = []
    shared_direct = set(rust_by_spin).intersection(fortran_by_spin)
    if shared_direct:
        candidate_mappings.append(("direct", {s: s for s in shared_direct}))
    if canonicalize_spin and set(rust_by_spin) == {0, 1} and set(fortran_by_spin) == {0, 1}:
        candidate_mappings.append(("spin_swap", {0: 1, 1: 0}))
    if not candidate_mappings:
        return {
            "matched_spins": 0,
            "spin_mode": "direct",
            "homo_index_mismatch_count": 0,
            "lumo_index_mismatch_count": 0,
            "max_abs_homo_e_delta": None,
            "max_abs_lumo_e_delta": None,
            "max_abs_gap_delta": None,
            "max_abs_occ_delta": None,
            "missing_spin_count": len(set(rust_by_spin).symmetric_difference(fortran_by_spin)),
        }

    def score_mapping(mapping: dict[int, int]) -> tuple[float, dict[str, object]]:
        homo_e_deltas = []
        lumo_e_deltas = []
        gap_deltas = []
        occ_deltas = []
        homo_idx_mismatch = 0
        lumo_idx_mismatch = 0
        matched = 0
        for rust_spin, fortran_spin in mapping.items():
            if rust_spin not in rust_by_spin or fortran_spin not in fortran_by_spin:
                continue
            matched += 1
            rr = rust_by_spin[rust_spin]
            fr = fortran_by_spin[fortran_spin]
            homo_idx_mismatch += int(int(rr.get("homo", -1)) != int(fr.get("homo", -1)))
            lumo_idx_mismatch += int(int(rr.get("lumo", -1)) != int(fr.get("lumo", -1)))
            homo_e_deltas.append(float(rr.get("homo_e", 0.0)) - float(fr.get("homo_e", 0.0)))
            lumo_e_deltas.append(float(rr.get("lumo_e", 0.0)) - float(fr.get("lumo_e", 0.0)))
            gap_deltas.append(float(rr.get("gap", 0.0)) - float(fr.get("gap", 0.0)))
            occ_deltas.append(float(rr.get("homo_occ", 0.0)) - float(fr.get("homo_occ", 0.0)))
            occ_deltas.append(float(rr.get("lumo_occ", 0.0)) - float(fr.get("lumo_occ", 0.0)))
        rms = math.sqrt(sum(v * v for v in gap_deltas) / len(gap_deltas)) if gap_deltas else float("inf")
        metrics = {
            "matched_spins": matched,
            "homo_index_mismatch_count": homo_idx_mismatch,
            "lumo_index_mismatch_count": lumo_idx_mismatch,
            "max_abs_homo_e_delta": max(abs(v) for v in homo_e_deltas) if homo_e_deltas else None,
            "max_abs_lumo_e_delta": max(abs(v) for v in lumo_e_deltas) if lumo_e_deltas else None,
            "max_abs_gap_delta": max(abs(v) for v in gap_deltas) if gap_deltas else None,
            "max_abs_occ_delta": max(abs(v) for v in occ_deltas) if occ_deltas else None,
        }
        return rms, metrics

    best_mode = candidate_mappings[0][0]
    best_metrics = {}
    best_rms = float("inf")
    for mode, mapping in candidate_mappings:
        rms, metrics = score_mapping(mapping)
        if rms < best_rms:
            best_rms = rms
            best_mode = mode
            best_metrics = metrics
    best_metrics["spin_mode"] = best_mode
    best_metrics["missing_spin_count"] = len(set(rust_by_spin).symmetric_difference(fortran_by_spin))
    return best_metrics


def run_single_backend_on_structure(
    runner: RunContext,
    backend: str,
    structure: StructureData,
    *,
    tmp_dir: Path,
    case_name: str,
    file_hint: str,
    rust_extra_args: list[str],
    fortran_extra_args: list[str],
    debug_cycle: bool,
    debug_final: bool,
    debug_state_full: bool,
) -> BackendResult:
    ext = ".xyz" if structure.fmt == "xyz" else ".poscar"
    input_path = tmp_dir / f"{runner.next_prefix(file_hint)}{ext}"
    write_structure(input_path, structure)
    if backend == "rust":
        return runner.run_rust(
            input_path,
            tmp_dir=tmp_dir,
            case_name=case_name,
            rust_extra_args=rust_extra_args,
            debug_cycle=debug_cycle,
            debug_final=debug_final,
            debug_state_full=debug_state_full,
        )
    return runner.run_fortran(
        input_path,
        tmp_dir=tmp_dir,
        case_name=case_name,
        fortran_extra_args=fortran_extra_args,
        debug_cycle=debug_cycle,
        debug_final=debug_final,
        debug_state_full=debug_state_full,
    )


def finite_difference_force_check(
    runner: RunContext,
    backend: str,
    structure: StructureData,
    base: BackendResult,
    *,
    tmp_dir: Path,
    case_name: str,
    rust_extra_args: list[str],
    fortran_extra_args: list[str],
    step: float,
) -> dict[str, object]:
    if not base.ok or not base.gradient:
        return {"ok": False, "error": "missing base gradient"}

    residuals: list[float] = []
    dof = 0
    nat = len(structure.positions)
    step_bohr = step
    step_angstrom = step_bohr / ANGSTROM_TO_BOHR
    for iat in range(nat):
        for comp in range(3):
            dof += 1
            plus = clone_structure(structure)
            minus = clone_structure(structure)
            plus.positions[iat][comp] += step_angstrom
            minus.positions[iat][comp] -= step_angstrom
            plus_result = run_single_backend_on_structure(
                runner,
                backend,
                plus,
                tmp_dir=tmp_dir,
                case_name=case_name,
                file_hint=f"{case_name}_{backend}_fd_force_plus_{iat}_{comp}",
                rust_extra_args=rust_extra_args,
                fortran_extra_args=fortran_extra_args,
                debug_cycle=False,
                debug_final=False,
                debug_state_full=False,
            )
            minus_result = run_single_backend_on_structure(
                runner,
                backend,
                minus,
                tmp_dir=tmp_dir,
                case_name=case_name,
                file_hint=f"{case_name}_{backend}_fd_force_minus_{iat}_{comp}",
                rust_extra_args=rust_extra_args,
                fortran_extra_args=fortran_extra_args,
                debug_cycle=False,
                debug_final=False,
                debug_state_full=False,
            )
            if not plus_result.ok or not minus_result.ok:
                return {"ok": False, "error": "FD force displaced run failed"}
            derivative = (float(plus_result.energy) - float(minus_result.energy)) / (2.0 * step_bohr)
            analytic = base.gradient[iat * 3 + comp]
            residuals.append(derivative - analytic)

    return {
        "ok": True,
        "dof": dof,
        "max_abs_residual": max(abs(v) for v in residuals) if residuals else 0.0,
        "rms_residual": math.sqrt(sum(v * v for v in residuals) / len(residuals)) if residuals else 0.0,
    }


def finite_difference_stress_check(
    runner: RunContext,
    backend: str,
    structure: StructureData,
    base: BackendResult,
    *,
    tmp_dir: Path,
    case_name: str,
    rust_extra_args: list[str],
    fortran_extra_args: list[str],
    step: float,
) -> dict[str, object]:
    if structure.lattice is None:
        return {"ok": False, "skipped": True, "reason": "non_periodic"}
    if not base.ok or len(base.stress) != 9:
        return {"ok": False, "error": "missing base stress"}

    residuals: list[float] = []
    dof = 0
    for i in range(3):
        for j in range(3):
            dof += 1
            plus = apply_stress_component_perturbation(structure, i, j, +step)
            minus = apply_stress_component_perturbation(structure, i, j, -step)
            plus_result = run_single_backend_on_structure(
                runner,
                backend,
                plus,
                tmp_dir=tmp_dir,
                case_name=case_name,
                file_hint=f"{case_name}_{backend}_fd_stress_plus_{i}_{j}",
                rust_extra_args=rust_extra_args,
                fortran_extra_args=fortran_extra_args,
                debug_cycle=False,
                debug_final=False,
                debug_state_full=False,
            )
            minus_result = run_single_backend_on_structure(
                runner,
                backend,
                minus,
                tmp_dir=tmp_dir,
                case_name=case_name,
                file_hint=f"{case_name}_{backend}_fd_stress_minus_{i}_{j}",
                rust_extra_args=rust_extra_args,
                fortran_extra_args=fortran_extra_args,
                debug_cycle=False,
                debug_final=False,
                debug_state_full=False,
            )
            if not plus_result.ok or not minus_result.ok:
                return {"ok": False, "error": "FD stress displaced run failed"}
            derivative = (float(plus_result.energy) - float(minus_result.energy)) / (2.0 * step)
            analytic = base.stress[i * 3 + j]
            residuals.append(derivative - analytic)
    return {
        "ok": True,
        "dof": dof,
        "max_abs_residual": max(abs(v) for v in residuals) if residuals else 0.0,
        "rms_residual": math.sqrt(sum(v * v for v in residuals) / len(residuals)) if residuals else 0.0,
    }


def invariance_checks(
    runner: RunContext,
    backend: str,
    structure: StructureData,
    base: BackendResult,
    *,
    tmp_dir: Path,
    case_name: str,
    rust_extra_args: list[str],
    fortran_extra_args: list[str],
) -> dict[str, object]:
    if not base.ok or base.energy is None:
        return {"ok": False, "error": "missing base run"}

    translation = [0.123, -0.456, 0.789]
    rot = rotation_matrix([0.31, 0.47, 0.83], math.radians(17.0))
    translated = apply_translation(structure, translation)
    rotated = apply_rotation(structure, rot)

    trans_result = run_single_backend_on_structure(
        runner,
        backend,
        translated,
        tmp_dir=tmp_dir,
        case_name=case_name,
        file_hint=f"{case_name}_{backend}_translate",
        rust_extra_args=rust_extra_args,
        fortran_extra_args=fortran_extra_args,
        debug_cycle=False,
        debug_final=False,
        debug_state_full=False,
    )
    rot_result = run_single_backend_on_structure(
        runner,
        backend,
        rotated,
        tmp_dir=tmp_dir,
        case_name=case_name,
        file_hint=f"{case_name}_{backend}_rotate",
        rust_extra_args=rust_extra_args,
        fortran_extra_args=fortran_extra_args,
        debug_cycle=False,
        debug_final=False,
        debug_state_full=False,
    )
    if not trans_result.ok or not rot_result.ok:
        return {"ok": False, "error": "invariance transformed run failed"}

    trans_grad_delta_max = None
    if base.gradient and trans_result.gradient and len(base.gradient) == len(trans_result.gradient):
        trans_grad_delta_max = max_abs_delta(base.gradient, trans_result.gradient)

    rot_grad_cov_max = None
    if base.gradient and rot_result.gradient and len(base.gradient) == len(rot_result.gradient):
        pred_rot: list[float] = []
        for idx in range(0, len(base.gradient), 3):
            g = [base.gradient[idx], base.gradient[idx + 1], base.gradient[idx + 2]]
            rg = matvec(rot, g)
            pred_rot.extend(rg)
        rot_grad_cov_max = max_abs_delta(pred_rot, rot_result.gradient)

    return {
        "ok": True,
        "translation_energy_delta": float(trans_result.energy) - float(base.energy),
        "translation_gradient_delta_max": trans_grad_delta_max,
        "rotation_energy_delta": float(rot_result.energy) - float(base.energy),
        "rotation_gradient_covariance_max": rot_grad_cov_max,
    }


def smoothness_scan(
    runner: RunContext,
    structure: StructureData,
    *,
    tmp_dir: Path,
    case_name: str,
    rust_extra_args: list[str],
    fortran_extra_args: list[str],
    npoints: int,
    scale_min: float,
    scale_max: float,
    canonicalize_spin: bool,
) -> dict[str, object]:
    scales = [scale_min + (scale_max - scale_min) * i / (npoints - 1) for i in range(npoints)]
    periodic = structure.lattice is not None
    if not periodic and len(structure.positions) < 2:
        return {"ok": False, "skipped": True, "reason": "single_atom_nonperiodic"}
    pair = choose_bond_pair(structure) if not periodic else None

    rust_energies: list[float] = []
    fortran_energies: list[float] = []
    rust_frontiers: list[list[dict[str, float | int]]] = []
    fortran_frontiers: list[list[dict[str, float | int]]] = []

    for factor in scales:
        if periodic:
            transformed = apply_volume_scale(structure, factor)
            hint = f"{case_name}_scan_volume_{factor:.6f}"
        else:
            assert pair is not None
            transformed = apply_bond_scale(structure, pair[0], pair[1], factor)
            hint = f"{case_name}_scan_bond_{factor:.6f}"

        rust_result = run_single_backend_on_structure(
            runner,
            "rust",
            transformed,
            tmp_dir=tmp_dir,
            case_name=case_name,
            file_hint=f"{hint}_rust",
            rust_extra_args=rust_extra_args,
            fortran_extra_args=fortran_extra_args,
            debug_cycle=False,
            debug_final=True,
            debug_state_full=False,
        )
        fortran_result = run_single_backend_on_structure(
            runner,
            "fortran",
            transformed,
            tmp_dir=tmp_dir,
            case_name=case_name,
            file_hint=f"{hint}_fortran",
            rust_extra_args=rust_extra_args,
            fortran_extra_args=fortran_extra_args,
            debug_cycle=False,
            debug_final=True,
            debug_state_full=False,
        )
        if not rust_result.ok or not fortran_result.ok:
            return {"ok": False, "error": "scan point run failed"}
        rust_energies.append(float(rust_result.energy))
        fortran_energies.append(float(fortran_result.energy))
        rust_frontiers.append(rust_result.final_frontier)
        fortran_frontiers.append(fortran_result.final_frontier)

    def max_kink(values: list[float], nat: int) -> float:
        if len(values) < 4:
            return 0.0
        second = [
            values[i + 1] - 2.0 * values[i] + values[i - 1]
            for i in range(1, len(values) - 1)
        ]
        return max(
            abs(second[i + 1] - second[i]) / max(nat, 1)
            for i in range(len(second) - 1)
        )

    nat = len(structure.symbols)
    rust_kink = max_kink(rust_energies, nat)
    fortran_kink = max_kink(fortran_energies, nat)
    parity_per_atom = [abs(r - f) / max(nat, 1) for r, f in zip(rust_energies, fortran_energies)]

    def count_frontier_flips(series: list[list[dict[str, float | int]]]) -> int:
        if not series:
            return 0
        first = frontier_rows_by_spin(series[0])
        flips = 0
        for rows in series[1:]:
            cur = frontier_rows_by_spin(rows)
            shared = set(first).intersection(cur)
            for spin in shared:
                if int(first[spin].get("homo", -1)) != int(cur[spin].get("homo", -1)):
                    flips += 1
                if int(first[spin].get("lumo", -1)) != int(cur[spin].get("lumo", -1)):
                    flips += 1
        return flips

    frontier_flip_rust = count_frontier_flips(rust_frontiers)
    frontier_flip_fortran = count_frontier_flips(fortran_frontiers)

    # Compare frontier parity along scan using the canonicalized final-state matcher.
    frontier_gap_parity: list[float] = []
    for rust_rows, fortran_rows in zip(rust_frontiers, fortran_frontiers):
        metrics = compare_frontiers(rust_rows, fortran_rows, canonicalize_spin=canonicalize_spin)
        gap_delta = metrics.get("max_abs_gap_delta")
        if isinstance(gap_delta, float):
            frontier_gap_parity.append(abs(gap_delta))

    return {
        "ok": True,
        "mode": "volume_scan" if periodic else "bond_scan",
        "pair": list(pair) if pair is not None else None,
        "scales": scales,
        "rust_kink_per_atom": rust_kink,
        "fortran_kink_per_atom": fortran_kink,
        "max_energy_parity_per_atom": max(parity_per_atom) if parity_per_atom else 0.0,
        "frontier_flip_rust": frontier_flip_rust,
        "frontier_flip_fortran": frontier_flip_fortran,
        "max_frontier_gap_parity": max(frontier_gap_parity) if frontier_gap_parity else 0.0,
    }


def first_shared_iter(lhs: dict[int, object], rhs: dict[int, object]) -> int | None:
    shared = sorted(set(lhs).intersection(rhs))
    return shared[-1] if shared else None


def collect_case_metrics(
    case_path: Path,
    structure: StructureData,
    rust_base: BackendResult,
    fortran_base: BackendResult,
    *,
    canonicalize_spin: bool,
) -> dict[str, object]:
    nat = len(structure.symbols)
    periodic = structure.lattice is not None
    if not rust_base.ok or not fortran_base.ok:
        return {
            "ok": False,
            "status": "run_failed",
            "nat": nat,
            "periodic": periodic,
            "errors": {
                "rust": rust_base.error_summary,
                "fortran": fortran_base.error_summary,
            },
        }

    energy_delta = float(rust_base.energy) - float(fortran_base.energy)
    force_max = max_abs_delta(rust_base.gradient, fortran_base.gradient)
    force_rms = rms_delta(rust_base.gradient, fortran_base.gradient)
    stress_max = max_abs_delta(rust_base.stress, fortran_base.stress) if periodic else None
    stress_rms = rms_delta(rust_base.stress, fortran_base.stress) if periodic else None

    cycle_terms = compare_cycle_energy_terms(rust_base.cycle_energy, fortran_base.cycle_energy, nat)
    reduced_occ = projector_norm_delta(rust_base.reduced_projector, fortran_base.reduced_projector)
    ao_occ = projector_norm_delta(rust_base.ao_projector, fortran_base.ao_projector)

    q_charge = compare_keyed_map(
        {(0, idx): value for idx, value in enumerate(rust_base.final_qat.get("charge", []))},
        {(0, idx): value for idx, value in enumerate(fortran_base.final_qat.get("charge", []))},
        canonicalize_spin=False,
    )
    q_spin = compare_keyed_map(
        {(0, idx): value for idx, value in enumerate(rust_base.final_qat.get("spin", []))},
        {(0, idx): value for idx, value in enumerate(fortran_base.final_qat.get("spin", []))},
        canonicalize_spin=False,
    )

    last_qsh_iter = first_shared_iter(rust_base.full_qsh, fortran_base.full_qsh)
    last_qat_iter = first_shared_iter(rust_base.full_qat, fortran_base.full_qat)
    last_dpat_iter = first_shared_iter(rust_base.full_dpat, fortran_base.full_dpat)
    last_qpat_iter = first_shared_iter(rust_base.full_qpat, fortran_base.full_qpat)

    qsh_cmp = (
        compare_keyed_map(
            rust_base.full_qsh[last_qsh_iter],
            fortran_base.full_qsh[last_qsh_iter],
            canonicalize_spin=canonicalize_spin,
        )
        if last_qsh_iter is not None
        else {"max_abs_delta": None, "norm_delta": None}
    )
    qat_cmp = (
        compare_keyed_map(
            rust_base.full_qat[last_qat_iter],
            fortran_base.full_qat[last_qat_iter],
            canonicalize_spin=canonicalize_spin,
        )
        if last_qat_iter is not None
        else {"max_abs_delta": None, "norm_delta": None}
    )
    dpat_cmp = (
        compare_keyed_map(
            rust_base.full_dpat[last_dpat_iter],
            fortran_base.full_dpat[last_dpat_iter],
            canonicalize_spin=canonicalize_spin,
        )
        if last_dpat_iter is not None
        else {"max_abs_delta": None, "norm_delta": None}
    )
    qpat_cmp = (
        compare_keyed_map(
            rust_base.full_qpat[last_qpat_iter],
            fortran_base.full_qpat[last_qpat_iter],
            canonicalize_spin=canonicalize_spin,
        )
        if last_qpat_iter is not None
        else {"max_abs_delta": None, "norm_delta": None}
    )

    dipole_cmp = {
        "dipx_delta": float(rust_base.final_state.get("dipx", 0.0)) - float(fortran_base.final_state.get("dipx", 0.0)),
        "dipy_delta": float(rust_base.final_state.get("dipy", 0.0)) - float(fortran_base.final_state.get("dipy", 0.0)),
        "dipz_delta": float(rust_base.final_state.get("dipz", 0.0)) - float(fortran_base.final_state.get("dipz", 0.0)),
        "dipole_norm_delta": float(rust_base.final_state.get("dipole_norm", 0.0))
        - float(fortran_base.final_state.get("dipole_norm", 0.0)),
    }

    rust_spin = rust_base.final_qat.get("spin", [])
    fortran_spin = fortran_base.final_qat.get("spin", [])
    magnetic_moment_delta = sum(rust_spin) - sum(fortran_spin)
    frontier_cmp = compare_frontiers(
        rust_base.final_frontier,
        fortran_base.final_frontier,
        canonicalize_spin=canonicalize_spin,
    )

    return {
        "ok": True,
        "status": "ok",
        "fixture": case_path.name,
        "nat": nat,
        "periodic": periodic,
        "iterations_rust": rust_base.iterations,
        "energy_delta": energy_delta,
        "energy_delta_per_atom": energy_delta / max(nat, 1),
        "force_max_delta": force_max,
        "force_rms_delta": force_rms,
        "force_max_delta_per_atom": force_max / max(nat, 1),
        "stress_max_delta": stress_max,
        "stress_rms_delta": stress_rms,
        "stress_max_delta_per_atom": (stress_max / max(nat, 1)) if stress_max is not None else None,
        "cycle_terms": cycle_terms,
        "occupied_subspace": {
            "reduced_projector": reduced_occ,
            "ao_projector": ao_occ,
        },
        "observables": {
            "final_qat_charge": q_charge,
            "final_qat_spin": q_spin,
            "cycle_qsh": qsh_cmp,
            "cycle_qat": qat_cmp,
            "cycle_dpat": dpat_cmp,
            "cycle_qpat": qpat_cmp,
            "dipole": dipole_cmp,
            "magnetic_moment_delta": magnetic_moment_delta,
            "frontier": frontier_cmp,
            "final_norms": {
                "qat_charge_norm_delta": float(rust_base.final_state.get("qat_charge_norm", 0.0))
                - float(fortran_base.final_state.get("qat_charge_norm", 0.0)),
                "qat_spin_norm_delta": float(rust_base.final_state.get("qat_spin_norm", 0.0))
                - float(fortran_base.final_state.get("qat_spin_norm", 0.0)),
            },
        },
    }


def set_gate_status(
    metrics: dict[str, object],
    *,
    warn_tol_per_atom: float,
    fail_tol_per_atom: float,
    abs_tol: float = 1.0e-9,
) -> dict[str, object]:
    if not metrics.get("ok", False):
        metrics["gate"] = {"status": "fail", "reasons": ["run_failed"], "warnings": []}
        return metrics

    reasons: list[str] = []
    warnings: list[str] = []
    nat = int(metrics["nat"])

    checks = [
        ("|ΔE|/atom", abs(float(metrics["energy_delta_per_atom"])), warn_tol_per_atom, fail_tol_per_atom),
        ("max|ΔF|/atom", abs(float(metrics["force_max_delta_per_atom"])), warn_tol_per_atom, fail_tol_per_atom),
    ]
    stress_per_atom = metrics.get("stress_max_delta_per_atom")
    if isinstance(stress_per_atom, float):
        checks.append(("max|Δstress|/atom", abs(stress_per_atom), warn_tol_per_atom, fail_tol_per_atom))

    cycle_terms = metrics.get("cycle_terms", {}).get("terms", {})
    for term in ENERGY_FIELDS:
        row = cycle_terms.get(term, {})
        val = row.get("max_abs_delta_per_atom")
        if isinstance(val, float):
            checks.append((f"max|Δ{term}|/atom", abs(val), warn_tol_per_atom, fail_tol_per_atom))

    reduced = metrics.get("occupied_subspace", {}).get("reduced_projector", {})
    ao = metrics.get("occupied_subspace", {}).get("ao_projector", {})
    for label, row in (
        ("max|Δ||P_occ,reduced||_F|", reduced),
        ("max|Δ||P_occ,AO||_F|", ao),
    ):
        val = row.get("max_abs_delta")
        if isinstance(val, float):
            checks.append((label, abs(val), abs_tol * 0.1, abs_tol))

    obs = metrics.get("observables", {})
    for label, row in (
        ("max|Δq_charge|", obs.get("final_qat_charge", {})),
        ("max|Δq_spin|", obs.get("final_qat_spin", {})),
        ("max|Δqsh|", obs.get("cycle_qsh", {})),
        ("max|Δqat|", obs.get("cycle_qat", {})),
        ("max|Δdpat|", obs.get("cycle_dpat", {})),
        ("max|Δqpat|", obs.get("cycle_qpat", {})),
    ):
        val = row.get("max_abs_delta")
        if isinstance(val, float):
            checks.append((label, abs(val), abs_tol * 0.1, abs_tol))

    frontier = obs.get("frontier", {})
    for key in ("max_abs_homo_e_delta", "max_abs_lumo_e_delta", "max_abs_gap_delta", "max_abs_occ_delta"):
        val = frontier.get(key)
        if isinstance(val, float):
            checks.append((key, abs(val), abs_tol * 0.1, abs_tol))
    if int(frontier.get("homo_index_mismatch_count", 0)) > 0:
        reasons.append("frontier_homo_index_mismatch")
    if int(frontier.get("lumo_index_mismatch_count", 0)) > 0:
        reasons.append("frontier_lumo_index_mismatch")

    for label, value, warn_thr, fail_thr in checks:
        if value > fail_thr:
            reasons.append(f"{label}={value:.3e} > {fail_thr:.3e}")
        elif value > warn_thr:
            warnings.append(f"{label}={value:.3e} > {warn_thr:.3e}")

    metrics["gate"] = {
        "status": "fail" if reasons else ("warn" if warnings else "pass"),
        "reasons": reasons,
        "warnings": warnings,
        "nat": nat,
    }
    return metrics


def merge_physical_checks_into_gate(
    metrics: dict[str, object],
    *,
    warn_tol_per_atom: float,
    fail_tol_per_atom: float,
    abs_tol: float,
    kink_tol_per_atom: float,
) -> None:
    gate = metrics.setdefault("gate", {"status": "pass", "reasons": [], "warnings": []})
    reasons: list[str] = list(gate.get("reasons", []))
    warnings: list[str] = list(gate.get("warnings", []))

    def apply_check(label: str, value: float | None, warn_thr: float, fail_thr: float) -> None:
        if value is None or math.isnan(value):
            return
        if abs(value) > fail_thr:
            reasons.append(f"{label}={value:.3e} > {fail_thr:.3e}")
        elif abs(value) > warn_thr:
            warnings.append(f"{label}={value:.3e} > {warn_thr:.3e}")

    fd = metrics.get("finite_difference", {})
    for backend in ("rust", "fortran"):
        force = fd.get(backend, {}).get("force", {})
        stress = fd.get(backend, {}).get("stress", {})
        apply_check(
            f"{backend} fd_force_max_residual",
            force.get("max_abs_residual"),
            abs_tol * 0.1,
            abs_tol,
        )
        apply_check(
            f"{backend} fd_stress_max_residual",
            stress.get("max_abs_residual"),
            abs_tol * 0.1,
            abs_tol,
        )

    invariance = metrics.get("invariance", {})
    for backend in ("rust", "fortran"):
        inv = invariance.get(backend, {})
        nat = max(int(metrics.get("nat", 1)), 1)
        te = inv.get("translation_energy_delta")
        re = inv.get("rotation_energy_delta")
        tg = inv.get("translation_gradient_delta_max")
        rg = inv.get("rotation_gradient_covariance_max")
        apply_check(f"{backend} translation_energy_delta/atom", None if te is None else te / nat, warn_tol_per_atom, fail_tol_per_atom)
        apply_check(f"{backend} rotation_energy_delta/atom", None if re is None else re / nat, warn_tol_per_atom, fail_tol_per_atom)
        apply_check(f"{backend} translation_gradient_delta_max/atom", None if tg is None else tg / nat, warn_tol_per_atom, fail_tol_per_atom)
        apply_check(f"{backend} rotation_gradient_covariance_max/atom", None if rg is None else rg / nat, warn_tol_per_atom, fail_tol_per_atom)

    scan = metrics.get("smoothness_scan", {})
    apply_check(
        "scan rust_kink_per_atom",
        scan.get("rust_kink_per_atom"),
        kink_tol_per_atom * 0.1,
        kink_tol_per_atom,
    )
    apply_check(
        "scan fortran_kink_per_atom",
        scan.get("fortran_kink_per_atom"),
        kink_tol_per_atom * 0.1,
        kink_tol_per_atom,
    )
    apply_check(
        "scan max_energy_parity_per_atom",
        scan.get("max_energy_parity_per_atom"),
        warn_tol_per_atom,
        fail_tol_per_atom,
    )
    if int(scan.get("frontier_flip_rust", 0)) > 0:
        reasons.append("scan_frontier_flip_rust")
    if int(scan.get("frontier_flip_fortran", 0)) > 0:
        reasons.append("scan_frontier_flip_fortran")

    gate["reasons"] = reasons
    gate["warnings"] = warnings
    gate["status"] = "fail" if reasons else ("warn" if warnings else "pass")


def render_markdown_report(
    results: list[dict[str, object]],
    *,
    report_file: Path,
    artifact_dir: Path,
    args: argparse.Namespace,
) -> str:
    now = dt.datetime.now().astimezone().isoformat()
    lines = [
        "# Full Physical Parity Report vs Fortran tblite",
        "",
        f"- Generated: `{now}`",
        f"- Rust binary: `{RUST_BIN}`",
        f"- Fortran solver: `{args.fortran_solver}`",
        f"- Threads: `OMP_NUM_THREADS=1`",
        f"- Tolerances: warn `{args.warn_tol_per_atom:.1e}/atom`, fail `{args.fail_tol_per_atom:.1e}/atom`, absolute `{1.0e-9:.1e}`",
        f"- Artifacts: `{artifact_dir}`",
        "",
        "| Fixture | ΔE (Ha) | max|ΔF| | RMS|ΔF| | max|Δstress| | max|Δ||P_occ,reduced||_F| | max|Δ||P_occ,AO||_F| | Status |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]

    status_rank = {"fail": 0, "warn": 1, "pass": 2}

    def fmt(value: object) -> str:
        if isinstance(value, float):
            return f"{value:.3e}"
        return "n/a"

    sorted_results = sorted(
        results,
        key=lambda item: (status_rank.get(str(item.get("gate", {}).get("status", "pass")), 3), str(item.get("fixture", ""))),
    )
    for result in sorted_results:
        gate = result.get("gate", {})
        reduced = result.get("occupied_subspace", {}).get("reduced_projector", {})
        ao = result.get("occupied_subspace", {}).get("ao_projector", {})
        lines.append(
            "| {fixture} | {dE} | {dFmax} | {dFrms} | {dSmax} | {dPred} | {dPao} | {status} |".format(
                fixture=result.get("fixture", "unknown"),
                dE=fmt(result.get("energy_delta")),
                dFmax=fmt(result.get("force_max_delta")),
                dFrms=fmt(result.get("force_rms_delta")),
                dSmax=fmt(result.get("stress_max_delta")),
                dPred=fmt(reduced.get("max_abs_delta")),
                dPao=fmt(ao.get("max_abs_delta")),
                status=gate.get("status", "n/a"),
            )
        )

    lines.extend(["", "## Gate Findings", ""])
    for result in sorted_results:
        gate = result.get("gate", {})
        status = gate.get("status", "n/a")
        reasons = gate.get("reasons", [])
        warnings = gate.get("warnings", [])
        if status == "pass":
            continue
        lines.append(f"### {result.get('fixture', 'unknown')} ({status})")
        lines.append("")
        if reasons:
            for reason in reasons:
                lines.append(f"- fail: `{reason}`")
        if warnings:
            for warning in warnings:
                lines.append(f"- warn: `{warning}`")
        lines.append("")

    lines.extend(["## Artifacts", ""])
    for result in sorted_results:
        fixture = result.get("fixture", "unknown")
        artifact_path = artifact_dir / f"{fixture}.json"
        lines.append(f"- `{fixture}`: `{artifact_path}`")
    lines.append("")

    report_text = "\n".join(lines)
    report_file.parent.mkdir(parents=True, exist_ok=True)
    report_file.write_text(report_text)
    return report_text


def main() -> int:
    args = parse_args()
    report_path = Path(args.output)
    artifact_dir = Path(args.artifact_dir)
    artifact_dir.mkdir(parents=True, exist_ok=True)

    fortran_build_dir = resolve_fortran_build_dir(args.fortran_build_dir)
    fortran_bin = fortran_build_dir / "app" / "tblite"
    if not fortran_bin.is_file():
        raise RuntimeError(f"Fortran binary not found: {fortran_bin}")

    if args.rebuild_fortran:
        rebuild_fortran(fortran_build_dir)

    if not args.skip_rust_build:
        env = os.environ.copy()
        env["RUSTFLAGS"] = "-Awarnings"
        run(
            ["cargo", "build", "-q", "-p", "ctb", "--bin", "parity_properties"],
            cwd=ROOT_DIR,
            env=env,
        )
    if not RUST_BIN.is_file():
        raise RuntimeError(f"Rust parity binary not found: {RUST_BIN}")

    cases = discover_cases(args.fixtures)
    runner = RunContext(
        method=args.method,
        guess=args.guess,
        fortran_solver=args.fortran_solver,
        fortran_bin=fortran_bin,
        fortran_lib_dir=fortran_build_dir,
    )

    tmp_root = Path(tempfile.mkdtemp(prefix="parity-physical-"))
    results: list[dict[str, object]] = []
    try:
        for case_path in cases:
            case_name = case_path.name
            case_cfg = CASE_ARGS.get(
                case_name,
                {"rust": [], "fortran": [], "unpaired": 0, "spin_polarized": False},
            )
            structure = read_structure(case_path)
            canonicalize_spin = bool(case_cfg.get("unpaired", 0) > 0 or case_cfg.get("spin_polarized", False))

            rust_base = runner.run_rust(
                case_path,
                tmp_dir=tmp_root,
                case_name=case_name,
                rust_extra_args=list(case_cfg["rust"]),
                debug_cycle=True,
                debug_final=True,
                debug_state_full=True,
            )
            fortran_base = runner.run_fortran(
                case_path,
                tmp_dir=tmp_root,
                case_name=case_name,
                fortran_extra_args=list(case_cfg["fortran"]),
                debug_cycle=True,
                debug_final=True,
                debug_state_full=True,
            )

            metrics = collect_case_metrics(
                case_path,
                structure,
                rust_base,
                fortran_base,
                canonicalize_spin=canonicalize_spin,
            )
            metrics = set_gate_status(
                metrics,
                warn_tol_per_atom=args.warn_tol_per_atom,
                fail_tol_per_atom=args.fail_tol_per_atom,
            )

            if metrics.get("ok", False):
                fd_rust_force = finite_difference_force_check(
                    runner,
                    "rust",
                    structure,
                    rust_base,
                    tmp_dir=tmp_root,
                    case_name=case_name,
                    rust_extra_args=list(case_cfg["rust"]),
                    fortran_extra_args=list(case_cfg["fortran"]),
                    step=args.fd_step_bohr,
                )
                fd_fortran_force = finite_difference_force_check(
                    runner,
                    "fortran",
                    structure,
                    fortran_base,
                    tmp_dir=tmp_root,
                    case_name=case_name,
                    rust_extra_args=list(case_cfg["rust"]),
                    fortran_extra_args=list(case_cfg["fortran"]),
                    step=args.fd_step_bohr,
                )
                fd_rust_stress = finite_difference_stress_check(
                    runner,
                    "rust",
                    structure,
                    rust_base,
                    tmp_dir=tmp_root,
                    case_name=case_name,
                    rust_extra_args=list(case_cfg["rust"]),
                    fortran_extra_args=list(case_cfg["fortran"]),
                    step=args.fd_step_bohr,
                )
                fd_fortran_stress = finite_difference_stress_check(
                    runner,
                    "fortran",
                    structure,
                    fortran_base,
                    tmp_dir=tmp_root,
                    case_name=case_name,
                    rust_extra_args=list(case_cfg["rust"]),
                    fortran_extra_args=list(case_cfg["fortran"]),
                    step=args.fd_step_bohr,
                )
                metrics["finite_difference"] = {
                    "rust": {"force": fd_rust_force, "stress": fd_rust_stress},
                    "fortran": {"force": fd_fortran_force, "stress": fd_fortran_stress},
                }

                inv_rust = invariance_checks(
                    runner,
                    "rust",
                    structure,
                    rust_base,
                    tmp_dir=tmp_root,
                    case_name=case_name,
                    rust_extra_args=list(case_cfg["rust"]),
                    fortran_extra_args=list(case_cfg["fortran"]),
                )
                inv_fortran = invariance_checks(
                    runner,
                    "fortran",
                    structure,
                    fortran_base,
                    tmp_dir=tmp_root,
                    case_name=case_name,
                    rust_extra_args=list(case_cfg["rust"]),
                    fortran_extra_args=list(case_cfg["fortran"]),
                )
                metrics["invariance"] = {"rust": inv_rust, "fortran": inv_fortran}

                scan = smoothness_scan(
                    runner,
                    structure,
                    tmp_dir=tmp_root,
                    case_name=case_name,
                    rust_extra_args=list(case_cfg["rust"]),
                    fortran_extra_args=list(case_cfg["fortran"]),
                    npoints=args.scan_points,
                    scale_min=args.scan_min_scale,
                    scale_max=args.scan_max_scale,
                    canonicalize_spin=canonicalize_spin,
                )
                metrics["smoothness_scan"] = scan

                merge_physical_checks_into_gate(
                    metrics,
                    warn_tol_per_atom=args.warn_tol_per_atom,
                    fail_tol_per_atom=args.fail_tol_per_atom,
                    abs_tol=1.0e-9,
                    kink_tol_per_atom=args.kink_tol_per_atom,
                )

            artifact_path = artifact_dir / f"{case_name}.json"
            artifact_path.write_text(json.dumps(metrics, indent=2, sort_keys=True))
            results.append(metrics)

        render_markdown_report(
            results,
            report_file=report_path,
            artifact_dir=artifact_dir,
            args=args,
        )
        print(f"Wrote physical parity report: {report_path}")
        print(f"Wrote case artifacts: {artifact_dir}")
        if any(item.get("gate", {}).get("status") == "fail" for item in results):
            return 2
        return 0
    finally:
        if args.keep_temp:
            print(f"kept temp dir: {tmp_root}")
        else:
            for child in tmp_root.iterdir():
                if child.is_file() or child.is_symlink():
                    child.unlink()
                else:
                    for nested in child.rglob("*"):
                        if nested.is_file() or nested.is_symlink():
                            nested.unlink()
                    for nested in sorted([p for p in child.rglob("*") if p.is_dir()], reverse=True):
                        nested.rmdir()
                    child.rmdir()
            tmp_root.rmdir()


if __name__ == "__main__":
    raise SystemExit(main())
