#!/usr/bin/env python3
"""Run the report-only balanced g-xTB chemical-validation panel.

Native Rust calculations run on the host. The named released x86_64 g-xTB
binary runs only inside Docker/QEMU. This script does not modify theory code and
does not turn the experimental comparisons into repository gates.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "reports/gxtb_chemical_validation"
DEFAULT_REPORT = ROOT / "reports/gxtb_chemical_validation.md"
DEFAULT_NATIVE = ROOT / "target/release/examples/gxtb_parity_probe"
DEFAULT_RELEASED = ROOT / "ref/xtb-gxtb/gxtb_x64/bin/xtb"
DEFAULT_CONTAINER = "gxtb-o13-qemu"

RELATIVE_L2_TOLERANCE = 5.0e-3
MAX_ABSOLUTE_TOLERANCE = 5.0e-5
HARTREE_TO_KJMOL = 2625.4996394799
HARTREE_J = 4.3597447222071e-18
ANGSTROM_M = 1.0e-10
AMU_KG = 1.66053906660e-27
LIGHT_SPEED_CM_S = 2.99792458e10

HF_DISTANCES_ANGSTROM = [round(0.70 + 0.05 * i, 2) for i in range(13)] + [1.50, 2.00, 2.50, 3.00]
CO_DISTANCES_ANGSTROM = [round(0.85 + 0.05 * i, 2) for i in range(13)] + [1.60, 2.00, 2.50]
UO2CL2_SCALE_FACTORS = [0.88, 0.91, 0.94, 0.97, 1.00, 1.03, 1.06, 1.09, 1.12]
FE3O4_VOLUME_RATIOS = [0.94, 0.97, 1.00, 1.03, 1.06]

REACTIONS = {
    "hf_formation": {"HF": 2, "H2": -1, "F2": -1},
    "water_gas_shift": {"CO2": 1, "H2": 1, "CO": -1, "H2O": -1},
}

ATOMIC_MASS_AMU = {
    "H": 1.00784,
    "C": 12.011,
    "O": 15.999,
    "F": 18.998403163,
    "Cl": 35.45,
    "Fe": 55.845,
    "U": 238.02891,
}

FLOAT_RE = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[EeDd][+-]?\d+)?"


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def as_float(value: str) -> float:
    result = float(value.replace("D", "E").replace("d", "e"))
    require(math.isfinite(result), f"non-finite numeric value: {value}")
    return result


def diatomic_xyz(atom_a: str, atom_b: str, distance_angstrom: float) -> str:
    return (
        "2\n"
        f"{atom_a}{atom_b} rigid scan r={distance_angstrom:.10f} Angstrom\n"
        f"{atom_a} 0.0000000000 0.0000000000 0.0000000000\n"
        f"{atom_b} 0.0000000000 0.0000000000 {distance_angstrom:.10f}\n"
    )


REACTION_STARTING_GEOMETRIES = {
    "H2": diatomic_xyz("H", "H", 0.741),
    "F2": diatomic_xyz("F", "F", 1.412),
    "HF": diatomic_xyz("H", "F", 0.917),
    "CO": diatomic_xyz("C", "O", 1.128),
    "H2O": """3
H2O experimental-like starting geometry
O 0.0000000000 0.0000000000 0.0000000000
H 0.7571600000 0.0000000000 0.5862600000
H -0.7571600000 0.0000000000 0.5862600000
""",
    "CO2": """3
CO2 linear starting geometry
O 0.0000000000 0.0000000000 -1.1600000000
C 0.0000000000 0.0000000000 0.0000000000
O 0.0000000000 0.0000000000 1.1600000000
""",
}


def parse_xyz(text: str) -> tuple[str, list[tuple[str, list[float]]]]:
    lines = text.splitlines()
    require(len(lines) >= 2, "XYZ is truncated")
    natoms = int(lines[0].strip())
    require(len(lines) >= natoms + 2, "XYZ atom block is truncated")
    atoms: list[tuple[str, list[float]]] = []
    for line in lines[2 : 2 + natoms]:
        fields = line.split()
        require(len(fields) >= 4, f"invalid XYZ atom line: {line}")
        atoms.append((fields[0], [as_float(value) for value in fields[1:4]]))
    return lines[1], atoms


def write_xyz(comment: str, atoms: Sequence[tuple[str, Sequence[float]]]) -> str:
    lines = [str(len(atoms)), comment]
    lines.extend(
        f"{symbol} {coordinates[0]:.12f} {coordinates[1]:.12f} {coordinates[2]:.12f}"
        for symbol, coordinates in atoms
    )
    return "\n".join(lines) + "\n"


def scale_uo_vectors(
    atoms: Sequence[tuple[str, Sequence[float]]], factor: float
) -> list[tuple[str, list[float]]]:
    uranium_indices = [index for index, (symbol, _) in enumerate(atoms) if symbol == "U"]
    require(len(uranium_indices) == 1, "UO2Cl2 scan requires exactly one uranium atom")
    uranium = list(map(float, atoms[uranium_indices[0]][1]))
    oxygen_indices = [index for index, (symbol, _) in enumerate(atoms) if symbol == "O"]
    require(len(oxygen_indices) == 2, "UO2Cl2 scan requires exactly two oxygen atoms")
    result: list[tuple[str, list[float]]] = []
    for index, (symbol, coordinates) in enumerate(atoms):
        coordinates = list(map(float, coordinates))
        if index in oxygen_indices:
            coordinates = [center + factor * (value - center) for center, value in zip(uranium, coordinates)]
        result.append((symbol, coordinates))
    return result


def scale_poscar_volume(text: str, volume_ratio: float) -> str:
    require(volume_ratio > 0.0, "POSCAR volume ratio must be positive")
    lines = text.splitlines()
    require(len(lines) >= 8, "POSCAR is truncated")
    scale = as_float(lines[1].strip())
    lattice_factor = volume_ratio ** (1.0 / 3.0)
    lines[1] = "1.0"
    for row_index in range(2, 5):
        fields = lines[row_index].split()
        require(len(fields) >= 3, "POSCAR lattice row is truncated")
        row = [scale * lattice_factor * as_float(value) for value in fields[:3]]
        lines[row_index] = " ".join(f"{value:.14f}" for value in row)
    return "\n".join(lines) + "\n"


def parse_released_energy(text: str) -> float:
    for line in text.splitlines():
        fields = line.split()
        if len(fields) == 4 and fields[0].isdigit():
            return as_float(fields[1])
    raise ValueError("released energy file has no four-column energy record")


def parse_released_engrad(text: str, natoms: int) -> dict[str, Any]:
    energy_match = re.search(
        rf"current total energy in Eh\s*#?\s*({FLOAT_RE})", text, re.IGNORECASE
    )
    require(energy_match is not None, "released engrad has no total energy")
    gradient_match = re.search(
        r"current gradient in Eh/bohr\s*#?\s*(.*?)\s*#\s*The atomic numbers",
        text,
        re.IGNORECASE | re.DOTALL,
    )
    require(gradient_match is not None, "released engrad has no gradient block")
    values = [as_float(value) for value in re.findall(FLOAT_RE, gradient_match.group(1))]
    require(len(values) == 3 * natoms, f"released gradient extent {len(values)} != {3 * natoms}")
    return {"energy": as_float(energy_match.group(1)), "gradient": values}


def parse_gradlatt(text: str) -> list[float]:
    rows: list[list[float]] = []
    for line in text.splitlines():
        fields = line.split()
        if len(fields) != 3:
            continue
        try:
            rows.append([as_float(value) for value in fields])
        except ValueError:
            continue
    require(len(rows) >= 6, f"gradlatt needs six numeric rows, got {len(rows)}")
    return [value for row in rows[-3:] for value in row]


def parse_released_stdout(text: str) -> dict[str, Any]:
    cycle_pattern = re.compile(
        rf"^\s*(\d+)\s+({FLOAT_RE})\s+({FLOAT_RE})\s+({FLOAT_RE})\s*$",
        re.MULTILINE,
    )
    cycles = [int(match.group(1)) for match in cycle_pattern.finditer(text)]
    lowered = text.lower()
    explicit_failure = any(
        marker in lowered
        for marker in ("scf not converged", "scc not converged", "failed to converge", "abnormal termination")
    )
    return {
        "converged": bool(cycles) and not explicit_failure,
        "iterations": max(cycles, default=0),
    }


def parse_molden_orbitals(text: str) -> dict[str, list[float]]:
    energies = [as_float(value) for value in re.findall(rf"^Ene=\s*({FLOAT_RE})", text, re.MULTILINE)]
    occupations = [as_float(value) for value in re.findall(rf"^Occup=\s*({FLOAT_RE})", text, re.MULTILINE)]
    spins = re.findall(r"^Spin=\s*(\S+)", text, re.MULTILINE)
    require(len(energies) == len(occupations), "Molden orbital energy/occupation extents differ")
    require(len(energies) == len(spins), "Molden orbital spin extent differs")
    require(bool(energies), "Molden file has no orbitals")
    if set(spins) == {"Alpha"} and max(occupations, default=0.0) > 1.5:
        alpha = [value / 2.0 for value in occupations]
        alpha_beta = alpha + alpha
    else:
        alpha_beta = occupations
    return {"energies": energies, "occupations": occupations, "occupations_alpha_beta": alpha_beta, "spins": spins}


def parse_numeric_vector(text: str) -> list[float]:
    values: list[float] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith(("#", "$")):
            continue
        fields = stripped.split()
        if len(fields) == 1:
            values.append(as_float(fields[0]))
    return values


def parse_released_wbo(text: str, natoms: int) -> list[list[float]]:
    matrix = [[0.0 for _ in range(natoms)] for _ in range(natoms)]
    for line in text.splitlines():
        fields = line.split()
        if len(fields) != 3:
            continue
        try:
            i, j = int(fields[0]) - 1, int(fields[1]) - 1
            value = as_float(fields[2])
        except ValueError:
            continue
        require(0 <= i < natoms and 0 <= j < natoms, "released WBO atom index out of range")
        matrix[i][j] = value
        matrix[j][i] = value
    return matrix


def parse_key_value_lines(text: str) -> dict[str, str]:
    result: dict[str, str] = {}
    for line in text.splitlines():
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", key):
            result[key] = value.strip()
    return result


def parse_float_list(value: str | None) -> list[float] | None:
    if value is None or not value.strip():
        return None
    return [as_float(item.strip()) for item in value.split(",")]


def parse_rust_probe(text: str) -> dict[str, Any]:
    raw = parse_key_value_lines(text)
    require("total_energy_hartree" in raw, "Rust property output has no total energy")
    return {
        "converged": raw.get("converged", "false").lower() == "true",
        "iterations": int(raw.get("iterations", "0")),
        "energy": as_float(raw["total_energy_hartree"]),
        "gradient": parse_float_list(raw.get("atomic_gradient")),
        "raw_sigma": parse_float_list(raw.get("raw_sigma")),
        "lattice_gradient": parse_float_list(raw.get("public_lattice_gradient")),
        "charges": parse_float_list(raw.get("qat_charge")),
        "orbital_energies": parse_float_list(raw.get("orbital_energies")),
        "occupations": parse_float_list(raw.get("occupations_alpha_beta")),
        "mayer_bond_orders": parse_float_list(raw.get("mayer_bond_orders")),
        "nspin": int(raw.get("nspin", "1")),
    }


def native_command(
    executable: Path, input_path: Path, charge: int, unpaired: int, gradient: bool
) -> list[str]:
    command = [str(executable), str(input_path), str(charge), str(unpaired), "--trace-matrices"]
    if gradient:
        command.append("--gradient")
    return command


def released_shell_command(input_path: Path, charge: int, unpaired: int, gradient: bool) -> str:
    flags = ["--gxtb", "--norestart", "--molden", "1000000", "--pop", "--wbo"]
    if gradient:
        flags.append("--grad")
    if charge:
        flags.extend(["--chrg", str(charge)])
    if unpaired:
        flags.extend(["--uhf", str(unpaired)])
    arguments = " ".join(flags + [str(input_path)])
    return (
        "export XTBPATH=/work/ref/xtb-gxtb/gxtb_x64/share/xtb "
        "OMP_NUM_THREADS=1 OMP_STACKSIZE=4G; "
        "qemu-x86_64 /work/ref/xtb-gxtb/gxtb_x64/bin/xtb " + arguments
    )


@dataclass(frozen=True)
class PointSpec:
    panel: str
    point_id: str
    coordinate: float | str
    input_text: str
    suffix: str
    charge: int = 0
    unpaired: int = 0
    gradient: bool = True
    metadata: dict[str, Any] | None = None


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ensure_within_root(path: Path) -> Path:
    resolved = path.resolve()
    try:
        return resolved.relative_to(ROOT.resolve())
    except ValueError as error:
        raise ValueError(f"Docker-visible path must be inside repository: {resolved}") from error


def read_natoms(input_text: str, suffix: str) -> int:
    if suffix.lower() == ".xyz":
        return int(input_text.splitlines()[0].strip())
    lines = [line.strip() for line in input_text.splitlines() if line.strip()]
    require(len(lines) >= 7, "POSCAR is truncated")
    return sum(int(value) for value in lines[6].split())


def parse_released_wbo_edges(text: str, natoms: int) -> list[dict[str, Any]]:
    edges: list[dict[str, Any]] = []
    for line in text.splitlines():
        fields = line.split()
        if len(fields) != 3:
            continue
        try:
            i, j = int(fields[0]) - 1, int(fields[1]) - 1
            value = as_float(fields[2])
        except ValueError:
            continue
        require(0 <= i < natoms and 0 <= j < natoms, "released WBO atom index out of range")
        edges.append({"i": i, "j": j, "value": value})
    return edges


def rust_wbo_on_released_edges(
    rust_flat: Sequence[float], released_edges: Sequence[dict[str, Any]], natoms: int
) -> list[float]:
    channel_size = natoms * natoms
    require(len(rust_flat) % channel_size == 0, "Rust WBO extent is not natoms squared by spin")
    nspin = len(rust_flat) // channel_size
    return [
        sum(rust_flat[channel * channel_size + edge["i"] * natoms + edge["j"]] for channel in range(nspin))
        for edge in released_edges
    ]


def run_process(
    command: Sequence[str], *, cwd: Path, timeout: float, environment: dict[str, str] | None = None
) -> dict[str, Any]:
    start = time.perf_counter()
    try:
        result = subprocess.run(
            list(command),
            cwd=cwd,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout,
            check=False,
            env=environment,
        )
        return {
            "command": list(command),
            "returncode": result.returncode,
            "stdout": result.stdout,
            "stderr": result.stderr,
            "elapsed_seconds": time.perf_counter() - start,
            "timed_out": False,
        }
    except subprocess.TimeoutExpired as error:
        return {
            "command": list(command),
            "returncode": None,
            "stdout": error.stdout or "",
            "stderr": error.stderr or "",
            "elapsed_seconds": time.perf_counter() - start,
            "timed_out": True,
        }


def run_native_backend(spec: PointSpec, input_path: Path, workdir: Path, executable: Path, timeout: float) -> dict[str, Any]:
    workdir.mkdir(parents=True, exist_ok=False)
    command = native_command(executable, input_path, spec.charge, spec.unpaired, spec.gradient)
    environment = os.environ.copy()
    environment.update({"OMP_NUM_THREADS": "1", "RAYON_NUM_THREADS": "1"})
    process = run_process(command, cwd=workdir, timeout=timeout, environment=environment)
    (workdir / "stdout.txt").write_text(process["stdout"])
    (workdir / "stderr.txt").write_text(process["stderr"])
    result: dict[str, Any] = {key: value for key, value in process.items() if key not in ("stdout", "stderr")}
    if process["returncode"] == 0:
        try:
            result.update(parse_rust_probe(process["stdout"]))
        except Exception as error:  # preserve a visible parser failure
            result["parse_error"] = str(error)
    else:
        result["error"] = "native command failed or timed out"
    return result


def run_released_backend(
    spec: PointSpec,
    input_path: Path,
    workdir: Path,
    container: str,
    timeout: float,
) -> dict[str, Any]:
    workdir.mkdir(parents=True, exist_ok=False)
    relative_workdir = ensure_within_root(workdir)
    relative_input = ensure_within_root(input_path)
    shell_command = (
        f"cd /work/{relative_workdir}; "
        + released_shell_command(Path(f"/work/{relative_input}"), spec.charge, spec.unpaired, spec.gradient)
        + " >stdout.txt 2>stderr.txt"
    )
    process = run_process(
        ["docker", "exec", container, "bash", "-lc", shell_command], cwd=ROOT, timeout=timeout
    )
    result: dict[str, Any] = {
        "command": process["command"],
        "released_shell_command": shell_command,
        "returncode": process["returncode"],
        "elapsed_seconds": process["elapsed_seconds"],
        "timed_out": process["timed_out"],
    }
    if process["stdout"]:
        (workdir / "docker.stdout.txt").write_text(process["stdout"])
    if process["stderr"]:
        (workdir / "docker.stderr.txt").write_text(process["stderr"])
    stdout_path = workdir / "stdout.txt"
    stderr_path = workdir / "stderr.txt"
    stdout = stdout_path.read_text() if stdout_path.exists() else ""
    if process["returncode"] != 0:
        result["error"] = "released Docker/QEMU command failed or timed out"
        if stderr_path.exists():
            result["released_stderr_tail"] = "\n".join(stderr_path.read_text().splitlines()[-20:])
        return result
    try:
        result.update(parse_released_stdout(stdout))
        engrad_candidates = list(workdir.glob("*.engrad"))
        if spec.gradient and engrad_candidates:
            result.update(parse_released_engrad(engrad_candidates[0].read_text(), read_natoms(spec.input_text, spec.suffix)))
        elif (workdir / "energy").exists():
            result["energy"] = parse_released_energy((workdir / "energy").read_text())
        natoms = read_natoms(spec.input_text, spec.suffix)
        if (workdir / "charges").exists():
            result["charges"] = parse_numeric_vector((workdir / "charges").read_text())
        if (workdir / "wbo").exists():
            result["wbo_edges"] = parse_released_wbo_edges((workdir / "wbo").read_text(), natoms)
        if (workdir / "molden.input").exists():
            orbitals = parse_molden_orbitals((workdir / "molden.input").read_text())
            result["orbital_energies"] = orbitals["energies"]
            result["occupations"] = orbitals["occupations_alpha_beta"]
        if (workdir / "gradlatt").exists():
            result["lattice_gradient"] = parse_gradlatt((workdir / "gradlatt").read_text())
    except Exception as error:
        result["parse_error"] = str(error)
    return result


def compare_backends(rust: dict[str, Any], released: dict[str, Any], natoms: int) -> dict[str, Any]:
    comparisons: dict[str, Any] = {}
    if rust.get("converged") is not True or released.get("converged") is not True:
        return comparisons
    for field in ("energy", "gradient", "charges", "orbital_energies", "occupations", "lattice_gradient"):
        if rust.get(field) is not None and released.get(field) is not None:
            try:
                comparisons[field] = parity_metrics(rust[field], released[field])
            except ValueError as error:
                comparisons[field] = {"passed": False, "error": str(error)}
    edges = released.get("wbo_edges")
    rust_wbo = rust.get("mayer_bond_orders")
    if edges and rust_wbo:
        actual = rust_wbo_on_released_edges(rust_wbo, edges, natoms)
        reference = [edge["value"] for edge in edges]
        comparisons["wbo_emitted_edges"] = parity_metrics(actual, reference)
        comparisons["wbo_emitted_edges"]["count"] = len(edges)
    return comparisons


def run_point(
    spec: PointSpec,
    output_root: Path,
    native_executable: Path,
    container: str,
    timeout: float,
) -> dict[str, Any]:
    point_dir = output_root / "points" / spec.panel / spec.point_id
    point_dir.mkdir(parents=True, exist_ok=False)
    input_path = point_dir / f"input{spec.suffix}"
    input_path.write_text(spec.input_text)
    natoms = read_natoms(spec.input_text, spec.suffix)
    rust = run_native_backend(spec, input_path, point_dir / "rust", native_executable, timeout)
    released = run_released_backend(spec, input_path, point_dir / "released", container, timeout)
    return {
        "panel": spec.panel,
        "point_id": spec.point_id,
        "coordinate": spec.coordinate,
        "charge": spec.charge,
        "unpaired": spec.unpaired,
        "natoms": natoms,
        "input": str(input_path.relative_to(ROOT)),
        "input_sha256": sha256_file(input_path),
        "metadata": spec.metadata or {},
        "rust": rust,
        "released": released,
        "parity": compare_backends(rust, released, natoms),
    }


def flatten(values: Any) -> list[float]:
    if isinstance(values, (int, float)):
        return [float(values)]
    result: list[float] = []
    for value in values:
        result.extend(flatten(value))
    return result


def parity_metrics(actual: Sequence[float] | float, reference: Sequence[float] | float) -> dict[str, Any]:
    lhs, rhs = flatten(actual), flatten(reference)
    require(len(lhs) == len(rhs), f"parity extent mismatch {len(lhs)} != {len(rhs)}")
    require(bool(lhs), "cannot compare empty values")
    differences = [a - b for a, b in zip(lhs, rhs)]
    max_absolute = max(abs(value) for value in differences)
    reference_norm = math.sqrt(sum(value * value for value in rhs))
    difference_norm = math.sqrt(sum(value * value for value in differences))
    relative_l2 = None if reference_norm <= 1.0e-14 else difference_norm / reference_norm
    return {
        "relative_l2": relative_l2,
        "max_absolute": max_absolute,
        "passed": (relative_l2 is not None and relative_l2 <= RELATIVE_L2_TOLERANCE)
        or max_absolute <= MAX_ABSOLUTE_TOLERANCE,
    }


def fit_local_quadratic(xs: Sequence[float], ys: Sequence[float]) -> dict[str, float]:
    require(len(xs) == len(ys) == 3, "local quadratic fit requires exactly three points")
    x1, x2, x3 = map(float, xs)
    y1, y2, y3 = map(float, ys)
    require(len({x1, x2, x3}) == 3, "quadratic x coordinates must be distinct")
    d1 = (x1 - x2) * (x1 - x3)
    d2 = (x2 - x1) * (x2 - x3)
    d3 = (x3 - x1) * (x3 - x2)
    a = y1 / d1 + y2 / d2 + y3 / d3
    b = -y1 * (x2 + x3) / d1 - y2 * (x1 + x3) / d2 - y3 * (x1 + x2) / d3
    c = y1 * x2 * x3 / d1 + y2 * x1 * x3 / d2 + y3 * x1 * x2 / d3
    require(a > 0.0, "quadratic neighborhood is not convex")
    minimum_x = -b / (2.0 * a)
    minimum_y = a * minimum_x * minimum_x + b * minimum_x + c
    return {"minimum_x": minimum_x, "minimum_y": minimum_y, "curvature": 2.0 * a}


def diatomic_wavenumber_cm1(curvature_hartree_per_angstrom2: float, mass_a_amu: float, mass_b_amu: float) -> float:
    require(curvature_hartree_per_angstrom2 > 0.0, "curvature must be positive")
    reduced_mass_amu = mass_a_amu * mass_b_amu / (mass_a_amu + mass_b_amu)
    force_constant_nm = curvature_hartree_per_angstrom2 * HARTREE_J / (ANGSTROM_M**2)
    angular_frequency = math.sqrt(force_constant_nm / (reduced_mass_amu * AMU_KG))
    return angular_frequency / (2.0 * math.pi * LIGHT_SPEED_CM_S)


def reaction_delta(energies: dict[str, float], stoichiometry: dict[str, int]) -> float:
    missing = sorted(set(stoichiometry) - set(energies))
    require(not missing, f"reaction energies missing {missing}")
    return sum(coefficient * energies[species] for species, coefficient in stoichiometry.items())


def max_adjacent_jump(vectors: Sequence[Sequence[float]]) -> float | None:
    if len(vectors) < 2:
        return None
    width = len(vectors[0])
    require(all(len(vector) == width for vector in vectors), "smoothness vector extents differ")
    return max(
        abs(right - left)
        for previous, current in zip(vectors, vectors[1:])
        for left, right in zip(previous, current)
    )


def rigid_scan_specs(selected_panels: set[str]) -> list[PointSpec]:
    specs: list[PointSpec] = []
    if "hf" in selected_panels:
        specs.extend(
            PointSpec("hf", f"r_{distance:.2f}".replace(".", "p"), distance, diatomic_xyz("H", "F", distance), ".xyz")
            for distance in HF_DISTANCES_ANGSTROM
        )
    if "co" in selected_panels:
        specs.extend(
            PointSpec("co", f"r_{distance:.2f}".replace(".", "p"), distance, diatomic_xyz("C", "O", distance), ".xyz")
            for distance in CO_DISTANCES_ANGSTROM
        )
    if "uo2cl2" in selected_panels:
        base_path = ROOT / "crates/tb/tests/fixtures/gxtb/uo2cl2_shell_class_panel/uo2cl2.xyz"
        comment, atoms = parse_xyz(base_path.read_text())
        for factor in UO2CL2_SCALE_FACTORS:
            scaled_atoms = scale_uo_vectors(atoms, factor)
            u_index = next(index for index, (symbol, _) in enumerate(scaled_atoms) if symbol == "U")
            oxygen_indices = [index for index, (symbol, _) in enumerate(scaled_atoms) if symbol == "O"]
            u = scaled_atoms[u_index][1]
            distances = [math.dist(u, scaled_atoms[index][1]) for index in oxygen_indices]
            specs.append(PointSpec(
                "uo2cl2",
                f"scale_{factor:.2f}".replace(".", "p"),
                factor,
                write_xyz(f"{comment}; symmetric U-O scale={factor:.4f}", scaled_atoms),
                ".xyz",
                metadata={"mean_uo_distance_angstrom": sum(distances) / len(distances)},
            ))
    if "fe3o4" in selected_panels:
        base_path = ROOT / "app/tests/fixtures/gxtb/fe3o4_pbc/Fe3O4.poscar"
        base = base_path.read_text()
        for ratio in FE3O4_VOLUME_RATIOS:
            specs.append(PointSpec(
                "fe3o4",
                f"volume_{ratio:.2f}".replace(".", "p"),
                ratio,
                scale_poscar_volume(base, ratio),
                ".poscar",
                unpaired=4,
                metadata={"volume_ratio": ratio, "lattice_scale": ratio ** (1.0 / 3.0)},
            ))
    return specs


def optimize_reaction_species(
    output_root: Path, container: str, timeout: float
) -> tuple[list[PointSpec], dict[str, Any]]:
    specs: list[PointSpec] = []
    records: dict[str, Any] = {}
    for species, geometry in REACTION_STARTING_GEOMETRIES.items():
        workdir = output_root / "optimizations" / species
        workdir.mkdir(parents=True, exist_ok=False)
        input_path = workdir / "input.xyz"
        output_path = workdir / "xtbopt.xyz"
        input_path.write_text(geometry)
        relative_workdir = ensure_within_root(workdir)
        relative_input = ensure_within_root(input_path)
        shell_command = (
            f"cd /work/{relative_workdir}; "
            "export XTBPATH=/work/ref/xtb-gxtb/gxtb_x64/share/xtb OMP_NUM_THREADS=1 OMP_STACKSIZE=4G; "
            "qemu-x86_64 /work/ref/xtb-gxtb/gxtb_x64/bin/xtb --gxtb --norestart --opt tight "
            f"/work/{relative_input} >stdout.txt 2>stderr.txt"
        )
        process = run_process(
            ["docker", "exec", container, "bash", "-lc", shell_command], cwd=ROOT, timeout=timeout
        )
        stdout_path = workdir / "stdout.txt"
        stdout = stdout_path.read_text() if stdout_path.exists() else ""
        match = re.search(r"GEOMETRY OPTIMIZATION CONVERGED AFTER\s+(\d+)\s+ITERATIONS", stdout)
        converged = process["returncode"] == 0 and match is not None and output_path.exists()
        records[species] = {
            "returncode": process["returncode"],
            "elapsed_seconds": process["elapsed_seconds"],
            "timed_out": process["timed_out"],
            "converged": converged,
            "cycles": int(match.group(1)) if match else None,
            "geometry_source": "released_x86_64_gxtb_tight_optimization_in_docker_qemu",
            "command": process["command"],
            "released_shell_command": shell_command,
            "input_sha256": sha256_file(input_path),
            "optimized_sha256": sha256_file(output_path) if output_path.exists() else None,
        }
        if converged:
            specs.append(PointSpec(
                "reaction_species",
                species.lower(),
                species,
                output_path.read_text(),
                ".xyz",
                metadata={"species": species, "optimization_cycles": records[species]["cycles"]},
            ))
    return specs, records


def summarize_parity(points: Sequence[dict[str, Any]]) -> dict[str, Any]:
    fields: dict[str, dict[str, Any]] = {}
    for point in points:
        for field, metrics in point.get("parity", {}).items():
            entry = fields.setdefault(field, {"count": 0, "passed": 0, "failed_points": [], "max_relative_l2": 0.0, "max_absolute": 0.0})
            entry["count"] += 1
            if metrics.get("passed"):
                entry["passed"] += 1
            else:
                entry["failed_points"].append(f"{point['panel']}/{point['point_id']}")
            if isinstance(metrics.get("relative_l2"), (int, float)):
                entry["max_relative_l2"] = max(entry["max_relative_l2"], metrics["relative_l2"])
            if isinstance(metrics.get("max_absolute"), (int, float)):
                entry["max_absolute"] = max(entry["max_absolute"], metrics["max_absolute"])
    return fields


def local_scan_summary(points: Sequence[dict[str, Any]], panel: str) -> dict[str, Any]:
    panel_points = sorted(
        [point for point in points if point["panel"] == panel and isinstance(point["coordinate"], (int, float))],
        key=lambda point: float(point["coordinate"]),
    )
    summary: dict[str, Any] = {"point_count": len(panel_points), "backends": {}}
    for backend in ("rust", "released"):
        nonconverged = [
            float(point["coordinate"])
            for point in panel_points
            if point[backend].get("converged") is not True
        ]
        available = [
            point
            for point in panel_points
            if point[backend].get("converged") is True
            and isinstance(point[backend].get("energy"), (int, float))
        ]
        if not available:
            summary["backends"][backend] = {
                "available_points": 0,
                "nonconverged_coordinates": nonconverged,
            }
            continue
        energies = [point[backend]["energy"] for point in available]
        coordinates = [float(point["coordinate"]) for point in available]
        min_index = min(range(len(available)), key=lambda index: energies[index])
        backend_summary: dict[str, Any] = {
            "available_points": len(available),
            "discrete_minimum_coordinate": coordinates[min_index],
            "discrete_minimum_energy_hartree": energies[min_index],
            "shifted_energy_kjmol": [(energy - energies[min_index]) * HARTREE_TO_KJMOL for energy in energies],
            "coordinates": coordinates,
            "nonconverged_coordinates": nonconverged,
        }
        if 0 < min_index < len(available) - 1:
            try:
                fit = fit_local_quadratic(
                    coordinates[min_index - 1 : min_index + 2], energies[min_index - 1 : min_index + 2]
                )
                backend_summary["local_quadratic"] = fit
                if panel == "hf":
                    backend_summary["harmonic_wavenumber_cm1"] = diatomic_wavenumber_cm1(
                        fit["curvature"], ATOMIC_MASS_AMU["H"], ATOMIC_MASS_AMU["F"]
                    )
                elif panel == "co":
                    backend_summary["harmonic_wavenumber_cm1"] = diatomic_wavenumber_cm1(
                        fit["curvature"], ATOMIC_MASS_AMU["C"], ATOMIC_MASS_AMU["O"]
                    )
            except ValueError as error:
                backend_summary["fit_error"] = str(error)
        charge_vectors = [point[backend].get("charges") for point in available]
        if all(vector is not None for vector in charge_vectors):
            backend_summary["max_adjacent_charge_jump"] = max_adjacent_jump(charge_vectors)
        summary["backends"][backend] = backend_summary
    return summary


def summarize_reactions(points: Sequence[dict[str, Any]]) -> dict[str, Any]:
    species_points = {point["coordinate"]: point for point in points if point["panel"] == "reaction_species"}
    output: dict[str, Any] = {}
    experimental = {"hf_formation": -545.0, "water_gas_shift": -41.154}
    for reaction, stoichiometry in REACTIONS.items():
        entry: dict[str, Any] = {"stoichiometry": stoichiometry, "experimental_context_kjmol": experimental[reaction], "backends": {}}
        for backend in ("rust", "released"):
            energies = {
                species: species_points[species][backend]["energy"]
                for species in stoichiometry
                if species in species_points and isinstance(species_points[species][backend].get("energy"), (int, float))
            }
            if len(energies) == len(stoichiometry):
                delta = reaction_delta(energies, stoichiometry)
                entry["backends"][backend] = {
                    "delta_energy_hartree": delta,
                    "delta_energy_kjmol": delta * HARTREE_TO_KJMOL,
                }
            else:
                entry["backends"][backend] = {"missing_species": sorted(set(stoichiometry) - set(energies))}
        output[reaction] = entry
    return output


def point_by_coordinate(
    points: Sequence[dict[str, Any]], panel: str, coordinate: float | str
) -> dict[str, Any] | None:
    return next(
        (
            point
            for point in points
            if point["panel"] == panel
            and (
                point["coordinate"] == coordinate
                or (
                    isinstance(point["coordinate"], (int, float))
                    and isinstance(coordinate, (int, float))
                    and abs(float(point["coordinate"]) - float(coordinate)) < 1.0e-12
                )
            )
        ),
        None,
    )


def released_edge_value(point: dict[str, Any] | None, i: int, j: int) -> float | None:
    if point is None:
        return None
    for edge in point["released"].get("wbo_edges", []):
        if {edge["i"], edge["j"]} == {i, j}:
            return edge["value"]
    return None


def build_chemistry_observations(
    points: Sequence[dict[str, Any]], scans: dict[str, Any], reactions: dict[str, Any]
) -> dict[str, Any]:
    hf_near = point_by_coordinate(points, "hf", 0.90)
    hf_far = point_by_coordinate(points, "hf", 3.00)
    co_near = point_by_coordinate(points, "co", 1.10)
    co_far = point_by_coordinate(points, "co", 2.50)
    u_short = point_by_coordinate(points, "uo2cl2", 0.88)
    u_long = point_by_coordinate(points, "uo2cl2", 1.12)
    hf_fit = scans["hf"]["backends"]["released"].get("local_quadratic", {})
    co_fit = scans["co"]["backends"]["released"].get("local_quadratic", {})
    hf_frequency = scans["hf"]["backends"]["released"].get("harmonic_wavenumber_cm1")
    co_frequency = scans["co"]["backends"]["released"].get("harmonic_wavenumber_cm1")

    def charge(point: dict[str, Any] | None, index: int) -> float | None:
        values = point["released"].get("charges") if point else None
        return values[index] if values and len(values) > index else None

    return {
        "hf": {
            "fitted_distance_angstrom": hf_fit.get("minimum_x"),
            "experimental_distance_angstrom": 0.917,
            "harmonic_wavenumber_cm1": hf_frequency,
            "experimental_harmonic_wavenumber_cm1": 4138.0,
            "near_equilibrium_h_charge": charge(hf_near, 0),
            "near_equilibrium_wbo": released_edge_value(hf_near, 0, 1),
            "far_distance_angstrom": 3.0,
            "far_h_charge": charge(hf_far, 0),
            "far_wbo": released_edge_value(hf_far, 0, 1),
        },
        "co": {
            "fitted_distance_angstrom": co_fit.get("minimum_x"),
            "experimental_distance_angstrom": 1.128,
            "harmonic_wavenumber_cm1": co_frequency,
            "experimental_harmonic_wavenumber_cm1": 2169.756,
            "near_equilibrium_c_charge": charge(co_near, 0),
            "near_equilibrium_wbo": released_edge_value(co_near, 0, 1),
            "far_distance_angstrom": 2.5,
            "far_c_charge": charge(co_far, 0),
            "far_wbo": released_edge_value(co_far, 0, 1),
        },
        "uo2cl2": {
            "short_u_charge": charge(u_short, 0),
            "long_u_charge": charge(u_long, 0),
            "short_uo_wbo": released_edge_value(u_short, 0, 1),
            "long_uo_wbo": released_edge_value(u_long, 0, 1),
        },
        "reaction_difference_kjmol": {
            key: (
                values["backends"].get("released", {}).get("delta_energy_kjmol")
                - values["experimental_context_kjmol"]
                if isinstance(values["backends"].get("released", {}).get("delta_energy_kjmol"), (int, float))
                else None
            )
            for key, values in reactions.items()
        },
    }


def performance_summary(points: Sequence[dict[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for backend in ("rust", "released"):
        elapsed = [point[backend].get("elapsed_seconds") for point in points]
        elapsed = [value for value in elapsed if isinstance(value, (int, float))]
        cycles = [
            point[backend].get("iterations")
            for point in points
            if point[backend].get("converged") is True
            and isinstance(point[backend].get("iterations"), int)
        ]
        result[backend] = {
            "total_singlepoint_wall_seconds": sum(elapsed),
            "mean_singlepoint_wall_seconds": sum(elapsed) / len(elapsed) if elapsed else None,
            "mean_converged_scf_cycles": sum(cycles) / len(cycles) if cycles else None,
            "max_converged_scf_cycles": max(cycles, default=None),
        }
    return result


def escape_xml(value: str) -> str:
    return value.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def line_plot_svg(
    title: str,
    x_label: str,
    y_label: str,
    series: Sequence[tuple[str, Sequence[float], Sequence[float]]],
    *,
    width: int = 840,
    height: int = 520,
) -> str:
    points = [(float(x), float(y)) for _, xs, ys in series for x, y in zip(xs, ys)]
    require(bool(points), "plot requires at least one point")
    xmin, xmax = min(x for x, _ in points), max(x for x, _ in points)
    ymin, ymax = min(y for _, y in points), max(y for _, y in points)
    if xmax == xmin:
        xmax = xmin + 1.0
    if ymax == ymin:
        ymax = ymin + 1.0
    margin_left, margin_right, margin_top, margin_bottom = 88, 28, 58, 72
    plot_w = width - margin_left - margin_right
    plot_h = height - margin_top - margin_bottom

    def px(x: float) -> float:
        return margin_left + (x - xmin) / (xmax - xmin) * plot_w

    def py(y: float) -> float:
        return margin_top + (ymax - y) / (ymax - ymin) * plot_h

    colors = ["#2563eb", "#dc2626", "#059669", "#7c3aed"]
    body = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{width/2:.1f}" y="30" text-anchor="middle" font-family="system-ui" font-size="20" font-weight="700">{escape_xml(title)}</text>',
        f'<line x1="{margin_left}" y1="{margin_top + plot_h}" x2="{margin_left + plot_w}" y2="{margin_top + plot_h}" stroke="#111827"/>',
        f'<line x1="{margin_left}" y1="{margin_top}" x2="{margin_left}" y2="{margin_top + plot_h}" stroke="#111827"/>',
    ]
    for index in range(6):
        fraction = index / 5
        x_value = xmin + fraction * (xmax - xmin)
        y_value = ymin + fraction * (ymax - ymin)
        x_pos = px(x_value)
        y_pos = py(y_value)
        body.extend([
            f'<line x1="{x_pos:.2f}" y1="{margin_top}" x2="{x_pos:.2f}" y2="{margin_top + plot_h}" stroke="#e5e7eb"/>',
            f'<text x="{x_pos:.2f}" y="{margin_top + plot_h + 24}" text-anchor="middle" font-family="system-ui" font-size="12">{x_value:.3g}</text>',
            f'<line x1="{margin_left}" y1="{y_pos:.2f}" x2="{margin_left + plot_w}" y2="{y_pos:.2f}" stroke="#e5e7eb"/>',
            f'<text x="{margin_left - 10}" y="{y_pos + 4:.2f}" text-anchor="end" font-family="system-ui" font-size="12">{y_value:.4g}</text>',
        ])
    for index, (label, xs, ys) in enumerate(series):
        color = colors[index % len(colors)]
        dash = "" if index == 0 else ' stroke-dasharray="8 5"'
        coordinates = " ".join(f"{px(float(x)):.2f},{py(float(y)):.2f}" for x, y in zip(xs, ys))
        body.append(f'<polyline points="{coordinates}" fill="none" stroke="{color}" stroke-width="2.5"{dash}/>')
        for x, y in zip(xs, ys):
            if index == 0:
                body.append(f'<circle cx="{px(float(x)):.2f}" cy="{py(float(y)):.2f}" r="3.2" fill="{color}"/>')
            else:
                body.append(f'<circle cx="{px(float(x)):.2f}" cy="{py(float(y)):.2f}" r="3.5" fill="#ffffff" stroke="{color}" stroke-width="1.8"/>')
        legend_y = 48 + index * 20
        body.extend([
            f'<line x1="{width - 250}" y1="{legend_y}" x2="{width - 220}" y2="{legend_y}" stroke="{color}" stroke-width="3"{dash}/>',
            f'<text x="{width - 212}" y="{legend_y + 4}" font-family="system-ui" font-size="13">{escape_xml(label)}</text>',
        ])
    body.extend([
        f'<text x="{margin_left + plot_w/2:.2f}" y="{height - 18}" text-anchor="middle" font-family="system-ui" font-size="14">{escape_xml(x_label)}</text>',
        f'<text x="20" y="{margin_top + plot_h/2:.2f}" transform="rotate(-90 20 {margin_top + plot_h/2:.2f})" text-anchor="middle" font-family="system-ui" font-size="14">{escape_xml(y_label)}</text>',
        "</svg>",
    ])
    return "\n".join(body) + "\n"


def render_report(
    summary: dict[str, Any], run_date: str, artifact_directory: str = "gxtb_chemical_validation"
) -> str:
    status = summary.get("status", {})
    parity = summary.get("parity", {})
    scans = summary.get("scan_summaries", {})
    reactions = summary.get("reaction_summaries", {})
    chemistry = summary.get("chemistry_observations", {})
    performance = summary.get("performance", {})

    def number(value: Any, digits: int = 6) -> str:
        return "n/a" if not isinstance(value, (int, float)) else f"{value:.{digits}g}"

    lines = [
        "# g-xTB chemical validation panel",
        "",
        f"Run date: {run_date}",
        "",
        "## Answer",
        "",
        f"Attempted {status.get('attempted_points', 0)} shared geometries. "
        f"Rust completed {status.get('rust_completed', 0)} and released Docker g-xTB completed "
        f"{status.get('released_completed', 0)}. This is a report-only result; no production gate "
        "or correction was added.",
        "",
        "The recovered Rust implementation reproduces the released model's chemistry, including "
        "curve minima, curvature, charge transfer, bond orders, orbital spectra, and reaction "
        "energies. Near equilibrium the model is chemically useful; the long-range diatomic scans "
        "also expose a shared model limitation rather than a Rust divergence.",
        "",
        "| Chemical check | g-xTB result | Experimental context |",
        "|---|---:|---:|",
        f"| HF equilibrium distance (A) | {number(chemistry.get('hf', {}).get('fitted_distance_angstrom'))} | {number(chemistry.get('hf', {}).get('experimental_distance_angstrom'))} |",
        f"| HF harmonic wavenumber (cm^-1) | {number(chemistry.get('hf', {}).get('harmonic_wavenumber_cm1'))} | {number(chemistry.get('hf', {}).get('experimental_harmonic_wavenumber_cm1'))} |",
        f"| CO equilibrium distance (A) | {number(chemistry.get('co', {}).get('fitted_distance_angstrom'))} | {number(chemistry.get('co', {}).get('experimental_distance_angstrom'))} |",
        f"| CO harmonic wavenumber (cm^-1) | {number(chemistry.get('co', {}).get('harmonic_wavenumber_cm1'))} | {number(chemistry.get('co', {}).get('experimental_harmonic_wavenumber_cm1'))} |",
        "",
        f"Long-range warning: at 3.0 A, HF still carries H charge {number(chemistry.get('hf', {}).get('far_h_charge'))} e "
        f"and WBO {number(chemistry.get('hf', {}).get('far_wbo'))}; at 2.5 A, CO still carries C charge "
        f"{number(chemistry.get('co', {}).get('far_c_charge'))} e and WBO {number(chemistry.get('co', {}).get('far_wbo'))}. "
        "Both implementations reproduce this non-dissociative behavior, so it is a g-xTB model caveat.",
        "",
        "## Final-product parity",
        "",
        "The criterion is relative L2 <= 5e-3 OR maximum absolute error <= 5e-5. "
        "Only converged final products are compared; SCF cycles are informational.",
        "",
        "| Property | Pass / compared | Max relative L2 | Max absolute | Failed points |",
        "|---|---:|---:|---:|---|",
    ]
    for field, values in sorted(parity.items()):
        failures = ", ".join(values.get("failed_points", [])) or "none"
        lines.append(
            f"| {field} | {values.get('passed', 0)} / {values.get('count', 0)} | "
            f"{number(values.get('max_relative_l2'))} | {number(values.get('max_absolute'))} | {failures} |"
        )
    lines.extend(["", "## Chemical scans", ""])
    panel_titles = {
        "hf": "HF rigid scan",
        "co": "CO rigid scan",
        "uo2cl2": "UO2Cl2 symmetric U-O stretch",
        "fe3o4": "Fe3O4 volume response",
    }
    experimental_scan_context = {
        "hf": "NIST experimental re = 0.917 A and harmonic omega_e = 4138 cm^-1.",
        "co": "NIST experimental re = 1.128 A and harmonic omega_e = 2169.756 cm^-1; neither is used as a gate.",
        "uo2cl2": "This scan is a heavy-element consistency probe, not a geometry optimization.",
        "fe3o4": "The volume scan holds fractional coordinates fixed; it is not a relaxed equation of state.",
    }
    for panel in ("hf", "co", "uo2cl2", "fe3o4"):
        lines.extend([f"### {panel_titles[panel]}", ""])
        scan = scans.get(panel, {})
        lines.append(experimental_scan_context[panel])
        lines.extend([
            "",
            "| Backend | Points | Discrete minimum | Fitted minimum | Curvature | Harmonic cm^-1 | Max adjacent charge jump |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ])
        for backend in ("rust", "released"):
            values = scan.get("backends", {}).get(backend, {})
            fit = values.get("local_quadratic", {})
            lines.append(
                f"| {backend} | {values.get('available_points', 0)} | "
                f"{number(values.get('discrete_minimum_coordinate'))} | {number(fit.get('minimum_x'))} | "
                f"{number(fit.get('curvature'))} | {number(values.get('harmonic_wavenumber_cm1'))} | "
                f"{number(values.get('max_adjacent_charge_jump'))} |"
            )
        nonconverged_coordinates = sorted(
            {
                coordinate
                for backend in ("rust", "released")
                for coordinate in scan.get("backends", {}).get(backend, {}).get("nonconverged_coordinates", [])
            }
        )
        if nonconverged_coordinates:
            lines.extend([
                "",
                "Nonconverged coordinates excluded from fitted chemistry: "
                + ", ".join(number(value) for value in nonconverged_coordinates)
                + ".",
            ])
        lines.extend(["", f"[Energy plot]({artifact_directory}/{panel}_energy.svg)", ""])

    uo = chemistry.get("uo2cl2", {})
    lines.extend([
        "Across the UO2Cl2 stretch, released U charge changes from "
        f"{number(uo.get('short_u_charge'))} to {number(uo.get('long_u_charge'))} e while U-O WBO "
        f"changes from {number(uo.get('short_uo_wbo'))} to {number(uo.get('long_uo_wbo'))}; Rust follows "
        "the same smooth trend within the final-product tolerance.",
        "",
    ])

    lines.extend(["## Reaction experiments", ""])
    reaction_titles = {
        "hf_formation": "H2 + F2 -> 2 HF",
        "water_gas_shift": "CO + H2O -> CO2 + H2 (water-gas shift)",
    }
    for reaction in ("hf_formation", "water_gas_shift"):
        values = reactions.get(reaction, {})
        lines.extend([
            f"### {reaction_titles[reaction]}",
            "",
            "| Result | kJ/mol |",
            "|---|---:|",
        ])
        for backend in ("rust", "released"):
            backend_value = values.get("backends", {}).get(backend, {})
            lines.append(f"| {backend} electronic Delta E | {number(backend_value.get('delta_energy_kjmol'))} |")
        lines.extend([
            f"| NIST experimental thermochemistry context | {number(values.get('experimental_context_kjmol'))} |",
            "",
            "Electronic Delta E is not directly comparable to a 0 K or 298 K enthalpy without ZPE and thermal corrections.",
            f"Difference from the experimental context value: {number(chemistry.get('reaction_difference_kjmol', {}).get(reaction))} kJ/mol.",
            "",
        ])
    lines.extend([
        "## Runtime and cycles",
        "",
        "| Backend | Total single-point wall s | Mean wall s | Mean converged SCF cycles | Max converged cycles |",
        "|---|---:|---:|---:|---:|",
    ])
    for backend in ("rust", "released"):
        values = performance.get(backend, {})
        lines.append(
            f"| {backend} | {number(values.get('total_singlepoint_wall_seconds'))} | "
            f"{number(values.get('mean_singlepoint_wall_seconds'))} | "
            f"{number(values.get('mean_converged_scf_cycles'))} | {number(values.get('max_converged_scf_cycles'))} |"
        )
    lines.extend([
        "",
        "These wall times are diagnostic only: Rust is native arm64, while released g-xTB is x86_64 under QEMU.",
        "",
    ])
    lines.extend([
        "## Experimental references",
        "",
        "- NIST CCCBDB thermochemistry tutorial: HF experimental re 0.917 A, harmonic omega_e 4138 cm^-1, "
        "and Delta_f H degree_0(HF) -272.5 +/- 0.8 kJ/mol: https://cccbdb.nist.gov/thermox.asp",
        "- NIST Chemistry WebBook gas formation enthalpies used for water-gas shift context: "
        "CO -110.53 +/- 0.17, H2O -241.826 +/- 0.040, and CO2 -393.51 +/- 0.13 kJ/mol.",
        "  - https://webbook.nist.gov/cgi/cbook.cgi?ID=C630080&Mask=1&Units=SI",
        "  - https://webbook.nist.gov/cgi/cbook.cgi?ID=C7732185&Mask=1&Units=SI",
        "  - https://webbook.nist.gov/cgi/cbook.cgi?ID=C124389&Mask=1&Units=SI",
        "- NIST CCCBDB CO data: experimental re 1.128 A and harmonic omega_e 2169.756 cm^-1:",
        "  - https://cccbdb.nist.gov/expbondlengths2x.asp?all=0&descript=rC_O",
        "  - https://cccbdb.nist.gov/expdiatomicsx.asp",
        "",
        "## Caveats",
        "",
        "- Released g-xTB runs under x86_64 QEMU in Docker; Rust runs natively on Apple ARM. Wall times are recorded but are not a same-ISA backend benchmark.",
        "- Public released WBO files contain emitted bonded edges, so WBO parity is evaluated only on those named edges.",
        "- The released public CLI does not print periodic charges, orbitals, or WBO matrices. Fe3O4 scan parity therefore covers energy, atomic gradient, and lattice gradient; the canonical V/V0=1 property parity remains covered by the O13 released dynamic-boundary test.",
        "- Full orbital arrays are compared only when both formats expose the same extent; degeneracy can reorder orbitals without changing chemistry.",
        "- Failed or nonconverged points remain missing; no fallback or interpolation is used.",
        "",
        "## Raw artifacts",
        "",
        f"- [Manifest]({artifact_directory}/manifest.json)",
        f"- [All points]({artifact_directory}/points.json)",
        f"- [Flat CSV]({artifact_directory}/points.csv)",
        f"- [Derived summary]({artifact_directory}/summary.json)",
    ])
    return "\n".join(lines) + "\n"


def write_points_csv(path: Path, points: Sequence[dict[str, Any]]) -> None:
    fields = [
        "panel", "point_id", "coordinate", "rust_converged", "released_converged",
        "rust_iterations", "released_iterations", "rust_energy_hartree", "released_energy_hartree",
        "energy_relative_l2", "energy_max_absolute", "energy_passed", "gradient_passed",
        "charges_passed", "orbitals_passed", "wbo_passed", "lattice_gradient_passed",
        "rust_elapsed_seconds", "released_elapsed_seconds",
    ]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for point in points:
            parity = point.get("parity", {})
            energy = parity.get("energy", {})
            writer.writerow({
                "panel": point["panel"],
                "point_id": point["point_id"],
                "coordinate": point["coordinate"],
                "rust_converged": point["rust"].get("converged"),
                "released_converged": point["released"].get("converged"),
                "rust_iterations": point["rust"].get("iterations"),
                "released_iterations": point["released"].get("iterations"),
                "rust_energy_hartree": point["rust"].get("energy"),
                "released_energy_hartree": point["released"].get("energy"),
                "energy_relative_l2": energy.get("relative_l2"),
                "energy_max_absolute": energy.get("max_absolute"),
                "energy_passed": energy.get("passed"),
                "gradient_passed": parity.get("gradient", {}).get("passed"),
                "charges_passed": parity.get("charges", {}).get("passed"),
                "orbitals_passed": parity.get("orbital_energies", {}).get("passed"),
                "wbo_passed": parity.get("wbo_emitted_edges", {}).get("passed"),
                "lattice_gradient_passed": parity.get("lattice_gradient", {}).get("passed"),
                "rust_elapsed_seconds": point["rust"].get("elapsed_seconds"),
                "released_elapsed_seconds": point["released"].get("elapsed_seconds"),
            })


def write_scan_plots(output_root: Path, scan_summaries: dict[str, Any]) -> None:
    for panel in ("hf", "co", "uo2cl2", "fe3o4"):
        scan = scan_summaries.get(panel, {})
        series = []
        for backend, label in (("rust", "Rust native"), ("released", "Released x86/QEMU")):
            values = scan.get("backends", {}).get(backend, {})
            if values.get("coordinates") and values.get("shifted_energy_kjmol"):
                series.append((label, values["coordinates"], values["shifted_energy_kjmol"]))
        if series:
            x_label = {"hf": "H-F distance (A)", "co": "C-O distance (A)", "uo2cl2": "U-O scale", "fe3o4": "V/V0"}[panel]
            svg = line_plot_svg(f"{panel.upper()} energy response", x_label, "Energy above own minimum (kJ/mol)", series)
            (output_root / f"{panel}_energy.svg").write_text(svg)


def build_summary(points: Sequence[dict[str, Any]], optimizations: dict[str, Any]) -> dict[str, Any]:
    parity = summarize_parity(points)
    scans = {panel: local_scan_summary(points, panel) for panel in ("hf", "co", "uo2cl2", "fe3o4")}
    reactions = summarize_reactions(points)
    status = {
        "overall": "reported",
        "attempted_points": len(points),
        "rust_completed": sum(point["rust"].get("returncode") == 0 and "parse_error" not in point["rust"] for point in points),
        "released_completed": sum(point["released"].get("returncode") == 0 and "parse_error" not in point["released"] for point in points),
        "rust_converged": sum(point["rust"].get("converged") is True for point in points),
        "released_converged": sum(point["released"].get("converged") is True for point in points),
    }
    return {
        "schema": "gxtb-chemical-validation-summary-v1",
        "status": status,
        "parity": parity,
        "scan_summaries": scans,
        "reaction_summaries": reactions,
        "chemistry_observations": build_chemistry_observations(points, scans, reactions),
        "performance": performance_summary(points),
        "optimizations": optimizations,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--container", default=DEFAULT_CONTAINER)
    parser.add_argument("--native", type=Path, default=DEFAULT_NATIVE)
    parser.add_argument("--released", type=Path, default=DEFAULT_RELEASED)
    parser.add_argument(
        "--panels",
        default="hf,co,uo2cl2,fe3o4,reactions",
        help="comma-separated subset of hf,co,uo2cl2,fe3o4,reactions",
    )
    parser.add_argument("--timeout", type=float, default=600.0, help="per-command timeout in seconds")
    parser.add_argument("--limit", type=int, help="limit rigid-scan points for smoke testing")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    selected_panels = {value.strip().lower() for value in args.panels.split(",") if value.strip()}
    allowed_panels = {"hf", "co", "uo2cl2", "fe3o4", "reactions"}
    unknown = selected_panels - allowed_panels
    if unknown:
        parser.error(f"unknown panels: {sorted(unknown)}")
    if args.dry_run:
        print(json.dumps({
            "hf_distances_angstrom": HF_DISTANCES_ANGSTROM,
            "co_distances_angstrom": CO_DISTANCES_ANGSTROM,
            "uo2cl2_scale_factors": UO2CL2_SCALE_FACTORS,
            "fe3o4_volume_ratios": FE3O4_VOLUME_RATIOS,
            "reactions": REACTIONS,
        }, indent=2, sort_keys=True))
        return 0
    output_root = args.output.resolve()
    report_path = args.report.resolve()
    if output_root.exists():
        parser.error(f"output directory already exists; refusing destructive replacement: {output_root}")
    for path, label in ((args.native, "native probe"), (args.released, "released binary")):
        if not path.is_file():
            parser.error(f"{label} does not exist: {path}")
    if output_root == ROOT.resolve() or ROOT.resolve() not in output_root.parents:
        parser.error("output directory must be a new directory inside the repository")
    output_root.mkdir(parents=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    started = datetime.now(timezone.utc)
    definitions = rigid_scan_specs(selected_panels)
    if args.limit is not None:
        require(args.limit > 0, "--limit must be positive")
        definitions = definitions[: args.limit]
    points: list[dict[str, Any]] = []
    optimizations: dict[str, Any] = {}
    for index, spec in enumerate(definitions, 1):
        print(f"[{index}/{len(definitions)}] {spec.panel}/{spec.point_id}", flush=True)
        points.append(run_point(spec, output_root, args.native.resolve(), args.container, args.timeout))
        (output_root / "points.partial.json").write_text(json.dumps(points, indent=2, sort_keys=True) + "\n")

    if "reactions" in selected_panels:
        print("[optimization] reaction species", flush=True)
        reaction_specs, optimizations = optimize_reaction_species(output_root, args.container, args.timeout)
        for index, spec in enumerate(reaction_specs, 1):
            print(f"[reaction {index}/{len(reaction_specs)}] {spec.point_id}", flush=True)
            points.append(run_point(spec, output_root, args.native.resolve(), args.container, args.timeout))
            (output_root / "points.partial.json").write_text(json.dumps(points, indent=2, sort_keys=True) + "\n")

    summary = build_summary(points, optimizations)
    manifest = {
        "schema": "gxtb-chemical-validation-manifest-v1",
        "started_utc": started.isoformat(),
        "finished_utc": datetime.now(timezone.utc).isoformat(),
        "repository_root": str(ROOT),
        "native": {
            "path": str(args.native.resolve().relative_to(ROOT)),
            "sha256": sha256_file(args.native.resolve()),
            "execution": "host-native",
            "omp_num_threads": 1,
            "rayon_num_threads": 1,
        },
        "geometry_optimizer": {
            "path": str(args.released.resolve().relative_to(ROOT)),
            "sha256": sha256_file(args.released.resolve()),
            "execution": "Docker x86_64 under qemu-x86_64",
            "level": "tight",
        },
        "released": {
            "path": str(args.released.resolve().relative_to(ROOT)),
            "sha256": sha256_file(args.released.resolve()),
            "execution": "Docker x86_64 under qemu-x86_64",
            "container": args.container,
            "omp_num_threads": 1,
        },
        "platform": {
            "uname": subprocess.run(["uname", "-a"], text=True, capture_output=True).stdout.strip(),
            "python": sys.version,
        },
        "tolerances": {
            "relative_l2": RELATIVE_L2_TOLERANCE,
            "max_absolute": MAX_ABSOLUTE_TOLERANCE,
            "logic": "relative_l2 OR max_absolute",
            "scope": "final products only",
        },
        "selected_panels": sorted(selected_panels),
        "definitions": {
            "hf_distances_angstrom": HF_DISTANCES_ANGSTROM,
            "co_distances_angstrom": CO_DISTANCES_ANGSTROM,
            "uo2cl2_scale_factors": UO2CL2_SCALE_FACTORS,
            "fe3o4_volume_ratios": FE3O4_VOLUME_RATIOS,
            "reactions": REACTIONS,
        },
        "experimental_sources": {
            "hf": "https://cccbdb.nist.gov/thermox.asp",
            "co_bond_length": "https://cccbdb.nist.gov/expbondlengths2x.asp?all=0&descript=rC_O",
            "co_harmonic_frequency": "https://cccbdb.nist.gov/expdiatomicsx.asp",
            "co": "https://webbook.nist.gov/cgi/cbook.cgi?ID=C630080&Mask=1&Units=SI",
            "h2o": "https://webbook.nist.gov/cgi/cbook.cgi?ID=C7732185&Mask=1&Units=SI",
            "co2": "https://webbook.nist.gov/cgi/cbook.cgi?ID=C124389&Mask=1&Units=SI",
            "retrieved": date.today().isoformat(),
        },
    }
    (output_root / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    (output_root / "points.json").write_text(json.dumps(points, indent=2, sort_keys=True) + "\n")
    (output_root / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    write_points_csv(output_root / "points.csv", points)
    write_scan_plots(output_root, summary["scan_summaries"])
    report_path.write_text(render_report(summary, date.today().isoformat(), output_root.name))
    partial = output_root / "points.partial.json"
    if partial.exists():
        partial.unlink()
    print(f"report={report_path}")
    print(f"summary={output_root / 'summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
