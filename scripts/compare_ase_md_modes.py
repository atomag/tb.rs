#!/usr/bin/env python3
"""Compare Rust ASE MD modes against Python ASE reference dynamics."""

from __future__ import annotations

import math
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REF_ASE = ROOT / "ref" / "ase"
sys.path.insert(0, str(REF_ASE))

import numpy as np  # noqa: E402
from ase import Atoms, units  # noqa: E402
from ase.calculators.calculator import Calculator, all_changes  # noqa: E402
from ase.io import write  # noqa: E402
from ase.md.andersen import Andersen  # noqa: E402
from ase.md.langevin import Langevin  # noqa: E402
from ase.md.nptberendsen import NPTBerendsen  # noqa: E402
from ase.md.nvtberendsen import NVTBerendsen  # noqa: E402
from ase.md.verlet import VelocityVerlet  # noqa: E402


class ZeroCalculator(Calculator):
    implemented_properties = ["energy", "forces", "stress"]

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        self.results = {
            "energy": 0.0,
            "forces": np.zeros((len(atoms), 3)),
            "stress": np.zeros((3, 3)),
        }


class RustStyleRng:
    def __init__(self, seed: int):
        self.state = seed if seed != 0 else 0x9E3779B97F4A7C15

    def next_u64(self) -> int:
        x = self.state & 0xFFFFFFFFFFFFFFFF
        x ^= x >> 12
        x ^= (x << 25) & 0xFFFFFFFFFFFFFFFF
        x ^= x >> 27
        self.state = x & 0xFFFFFFFFFFFFFFFF
        return (self.state * 0x2545F4914F6CDD1D) & 0xFFFFFFFFFFFFFFFF

    def uniform_scalar(self) -> float:
        value = (self.next_u64() >> 11) / float(1 << 53)
        return min(max(value, sys.float_info.min), 1.0 - sys.float_info.epsilon)

    def random(self, size=None):
        if size is None:
            return self.uniform_scalar()
        out = np.empty(size, dtype=float)
        for index in np.ndindex(out.shape):
            out[index] = self.uniform_scalar()
        return out

    def standard_normal_scalar(self) -> float:
        u1 = self.uniform_scalar()
        u2 = self.uniform_scalar()
        return math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)

    def standard_normal(self, size=None):
        if size is None:
            return self.standard_normal_scalar()
        out = np.empty(size, dtype=float)
        for index in np.ndindex(out.shape):
            out[index] = self.standard_normal_scalar()
        return out


def h2_atoms() -> Atoms:
    return Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.740848, 0.0, 0.0]], pbc=False)


def he_bulk() -> Atoms:
    return Atoms(
        "He",
        positions=[[0.0, 0.0, 0.0]],
        cell=np.eye(3) * 5.2917721092,
        pbc=True,
    )


def velocities_csv(velocities_angstrom_per_fs: np.ndarray) -> str:
    return ";".join(
        ",".join(f"{value:.16e}" for value in row)
        for row in velocities_angstrom_per_fs
    )


def parse_key_values(text: str) -> dict[str, str]:
    out = {}
    for line in text.splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            out[key.strip()] = value.strip()
    return out


def parse_csv(value: str) -> np.ndarray:
    if not value:
        return np.array([], dtype=float)
    return np.array([float(item) for item in value.split(",")], dtype=float)


def run_rust(case, atoms, velocities_angstrom_per_fs, work_dir: Path):
    input_path = work_dir / f"{case['name']}.{case['format']}"
    if case["format"] == "xyz":
        write(input_path, atoms, format="xyz")
    else:
        write(input_path, atoms, format="vasp", direct=True, sort=False, vasp5=True)

    cmd = [
        "cargo",
        "run",
        "-q",
        "-p",
        "ase",
        "--example",
        "md_compare",
        "--",
        str(input_path),
        case["periodic"],
        case["mode"],
        str(case["steps"]),
        str(case["dt_fs"]),
        str(case["temperature_k"]),
        str(case["taut_fs"]),
        str(case["taup_fs"]),
        str(case["pressure_ev_a3"]),
        str(case["compressibility_a3_ev"]),
        str(case["friction_per_fs"]),
        str(case["andersen_probability"]),
        "true" if case["fix_com"] else "false",
        str(case["seed"]),
        velocities_csv(velocities_angstrom_per_fs),
    ]
    completed = subprocess.run(
        cmd,
        cwd=ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            "Rust MD comparison failed\n"
            f"stdout:\n{completed.stdout}\n"
            f"stderr:\n{completed.stderr}"
        )
    return parse_key_values(completed.stdout)


def run_ase(case, atoms, velocities_angstrom_per_fs):
    atoms = atoms.copy()
    atoms.calc = ZeroCalculator()
    atoms.set_velocities(velocities_angstrom_per_fs / units.fs)

    kwargs = {
        "atoms": atoms,
        "timestep": case["dt_fs"] * units.fs,
    }
    mode = case["mode"]
    if mode == "velocity-verlet":
        dyn = VelocityVerlet(**kwargs, logfile=None)
    elif mode == "nvt-berendsen":
        dyn = NVTBerendsen(
            **kwargs,
            temperature_K=case["temperature_k"],
            taut=case["taut_fs"] * units.fs,
            fixcm=case["fix_com"],
            logfile=None,
        )
    elif mode == "npt-berendsen":
        dyn = NPTBerendsen(
            **kwargs,
            temperature_K=case["temperature_k"],
            pressure_au=case["pressure_ev_a3"],
            taut=case["taut_fs"] * units.fs,
            taup=case["taup_fs"] * units.fs,
            compressibility_au=case["compressibility_a3_ev"],
            fixcm=case["fix_com"],
            logfile=None,
        )
    elif mode == "langevin":
        dyn = Langevin(
            **kwargs,
            temperature_K=case["temperature_k"],
            friction=case["friction_per_fs"] / units.fs,
            fixcm=case["fix_com"],
            rng=RustStyleRng(case["seed"]),
            logfile=None,
        )
    elif mode == "andersen":
        dyn = Andersen(
            **kwargs,
            temperature_K=case["temperature_k"],
            andersen_prob=case["andersen_probability"],
            fixcm=case["fix_com"],
            rng=RustStyleRng(case["seed"]),
            logfile=None,
        )
    else:
        raise ValueError(mode)

    dyn.run(case["steps"])
    return {
        "positions_angstrom": atoms.get_positions().reshape(-1),
        "velocities_angstrom_per_fs": (atoms.get_velocities() * units.fs).reshape(-1),
        "cell_angstrom": np.array(atoms.cell).reshape(-1),
        "final_temperature_k": float(atoms.get_temperature()),
    }


def compare_case(case, work_dir: Path):
    atoms = case["atoms"]()
    velocities = np.array(case["velocities_angstrom_per_fs"], dtype=float)
    rust = run_rust(case, atoms, velocities, work_dir)
    ase = run_ase(case, atoms, velocities)

    rust_positions = parse_csv(rust["positions_angstrom"])
    rust_velocities = parse_csv(rust["velocities_angstrom_per_fs"])
    rust_cell = parse_csv(rust["cell_angstrom"])
    rust_temperature = float(rust["final_temperature_k"])

    pos_diff = float(np.max(np.abs(rust_positions - ase["positions_angstrom"])))
    vel_diff = float(np.max(np.abs(rust_velocities - ase["velocities_angstrom_per_fs"])))
    if rust_cell.size:
        # Rust prints cell vectors as columns, ASE stores them as rows.
        rust_cell_matrix = rust_cell.reshape((3, 3))
        ase_cell = ase["cell_angstrom"].reshape((3, 3))
        cell_diff = float(np.max(np.abs(rust_cell_matrix - ase_cell)))
    else:
        cell_diff = 0.0
    temp_diff = abs(rust_temperature - ase["final_temperature_k"])

    tolerance = case["tolerance"]
    ok = (
        pos_diff <= tolerance
        and vel_diff <= tolerance
        and cell_diff <= tolerance
        and temp_diff <= max(case.get("temperature_tolerance", tolerance), 1.0e-8)
    )
    print(
        f"case={case['name']} pos_diff={pos_diff:.3e} vel_diff={vel_diff:.3e} "
        f"cell_diff={cell_diff:.3e} temp_diff={temp_diff:.3e} ok={ok}"
    )
    if not ok:
        raise AssertionError(f"MD parity failed for {case['name']}")


def main():
    cases = [
        {
            "name": "velocity_verlet",
            "atoms": h2_atoms,
            "format": "xyz",
            "periodic": "none",
            "mode": "velocity-verlet",
            "steps": 3,
            "dt_fs": 0.5,
            "temperature_k": 300.0,
            "taut_fs": 10.0,
            "taup_fs": 100.0,
            "pressure_ev_a3": 0.0,
            "compressibility_a3_ev": 10.0,
            "friction_per_fs": 0.01,
            "andersen_probability": 0.01,
            "fix_com": False,
            "seed": 1,
            "velocities_angstrom_per_fs": [[0.01, 0.0, 0.0], [0.0, 0.02, 0.0]],
            "tolerance": 1.0e-10,
            "temperature_tolerance": 1.0e-4,
        },
        {
            "name": "nvt_berendsen",
            "atoms": h2_atoms,
            "format": "xyz",
            "periodic": "none",
            "mode": "nvt-berendsen",
            "steps": 3,
            "dt_fs": 0.5,
            "temperature_k": 800.0,
            "taut_fs": 10.0,
            "taup_fs": 100.0,
            "pressure_ev_a3": 0.0,
            "compressibility_a3_ev": 10.0,
            "friction_per_fs": 0.01,
            "andersen_probability": 0.01,
            "fix_com": False,
            "seed": 1,
            "velocities_angstrom_per_fs": [[0.01, 0.0, 0.0], [-0.01, 0.0, 0.0]],
            "tolerance": 1.0e-9,
            "temperature_tolerance": 1.0e-4,
        },
        {
            "name": "npt_berendsen",
            "atoms": he_bulk,
            "format": "poscar",
            "periodic": "bulk",
            "mode": "npt-berendsen",
            "steps": 2,
            "dt_fs": 1.0,
            "temperature_k": 300.0,
            "taut_fs": 100.0,
            "taup_fs": 100.0,
            "pressure_ev_a3": 0.01,
            "compressibility_a3_ev": 10.0,
            "friction_per_fs": 0.01,
            "andersen_probability": 0.01,
            "fix_com": False,
            "seed": 1,
            "velocities_angstrom_per_fs": [[0.001, 0.0, 0.0]],
            "tolerance": 1.0e-9,
            "temperature_tolerance": 1.0e-4,
        },
        {
            "name": "langevin",
            "atoms": h2_atoms,
            "format": "xyz",
            "periodic": "none",
            "mode": "langevin",
            "steps": 2,
            "dt_fs": 0.5,
            "temperature_k": 300.0,
            "taut_fs": 10.0,
            "taup_fs": 100.0,
            "pressure_ev_a3": 0.0,
            "compressibility_a3_ev": 10.0,
            "friction_per_fs": 0.01,
            "andersen_probability": 0.01,
            "fix_com": False,
            "seed": 17,
            "velocities_angstrom_per_fs": [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
            "tolerance": 1.0e-9,
            "temperature_tolerance": 1.0e-4,
        },
        {
            "name": "andersen",
            "atoms": h2_atoms,
            "format": "xyz",
            "periodic": "none",
            "mode": "andersen",
            "steps": 2,
            "dt_fs": 0.5,
            "temperature_k": 300.0,
            "taut_fs": 10.0,
            "taup_fs": 100.0,
            "pressure_ev_a3": 0.0,
            "compressibility_a3_ev": 10.0,
            "friction_per_fs": 0.01,
            "andersen_probability": 1.0,
            "fix_com": False,
            "seed": 23,
            "velocities_angstrom_per_fs": [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
            "tolerance": 1.0e-8,
            "temperature_tolerance": 1.0e-4,
        },
    ]
    with tempfile.TemporaryDirectory(prefix="ase-md-compare-") as tmp:
        work_dir = Path(tmp)
        print(f"work_dir={work_dir}")
        for case in cases:
            compare_case(case, work_dir)


if __name__ == "__main__":
    main()
