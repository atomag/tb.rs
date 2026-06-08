#!/usr/bin/env python3
"""Compare Rust ase(rs)+tb.rs NEB against ASE(py)+Fortran tblite.

The test case is the minimal fixed-heavy-atom H-transfer path O-H-O(-):
two oxygen atoms are fixed, one proton transfers between them, and the total
charge is -1.  The Rust side is driven through
crates/ase/examples/gfn2_neb_htransfer.rs.  The Python reference uses the
cloned ASE tree in ref/ase and shells out to ref/tblite/build/app/tblite for
GFN2 energies and forces.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REF_ASE = ROOT / "ref" / "ase"
FORTRAN_TBLITE = ROOT / "ref" / "tblite" / "build" / "app" / "tblite"

sys.path.insert(0, str(REF_ASE))

import numpy as np  # noqa: E402
from ase import Atoms  # noqa: E402
from ase.calculators.calculator import Calculator, all_changes  # noqa: E402
from ase.constraints import FixAtoms  # noqa: E402
from ase.io import write  # noqa: E402
from ase.mep import NEB  # noqa: E402
from ase.optimize import BFGS  # noqa: E402

HARTREE_TO_EV = 27.211_386_245_988
BOHR_TO_ANGSTROM = 0.529_177_210_92
HARTREE_PER_BOHR_TO_EV_PER_ANGSTROM = HARTREE_TO_EV / BOHR_TO_ANGSTROM


class FortranTbliteCalculator(Calculator):
    implemented_properties = ["energy", "forces"]

    def __init__(self, executable: Path, work_root: Path, charge: float, acc: float):
        super().__init__()
        self.executable = executable
        self.work_root = work_root
        self.charge = charge
        self.acc = acc
        self.counter = 0

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        self.counter += 1
        run_dir = self.work_root / f"eval_{self.counter:04d}"
        run_dir.mkdir(parents=True, exist_ok=False)
        input_path = run_dir / "input.xyz"
        json_path = run_dir / "out.json"
        grad_path = run_dir / "grad.txt"
        write(input_path, atoms, format="xyz")

        completed = subprocess.run(
            [
                str(self.executable),
                "run",
                "--method",
                "gfn2",
                "--charge",
                f"{self.charge:g}",
                "--acc",
                str(self.acc),
                "--grad",
                str(grad_path),
                "--json",
                str(json_path),
                "--silent",
                str(input_path),
            ],
            cwd=run_dir,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
        if completed.returncode != 0:
            raise RuntimeError(
                "Fortran tblite failed\n"
                f"stdout:\n{completed.stdout}\n"
                f"stderr:\n{completed.stderr}\n"
            )

        data = json.loads(json_path.read_text())
        gradient = np.array(data["gradient"], dtype=float).reshape((len(atoms), 3))
        self.results = {
            "energy": float(data["energy"]) * HARTREE_TO_EV,
            "forces": -gradient * HARTREE_PER_BOHR_TO_EV_PER_ANGSTROM,
        }


def make_image(h_x: float, h_y: float) -> Atoms:
    atoms = Atoms(
        "OOH",
        positions=[
            [-1.5, 0.0, 0.0],
            [1.5, 0.0, 0.0],
            [h_x, h_y, 0.0],
        ],
    )
    atoms.set_constraint(FixAtoms(indices=[0, 1]))
    return atoms


def make_images() -> list[Atoms]:
    return [
        make_image(-0.55, 0.0),
        make_image(0.0, 0.18),
        make_image(0.55, 0.0),
    ]


def parse_key_values(text: str) -> dict[str, str]:
    parsed: dict[str, str] = {}
    for line in text.splitlines():
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        parsed[key.strip()] = value.strip()
    return parsed


def parse_force_rows(metrics: dict[str, str], prefix: str) -> np.ndarray:
    rows = int(metrics[f"{prefix}_rows"])
    values = []
    for row in range(rows):
        values.append([float(item) for item in metrics[f"{prefix}_{row}"].split(",")])
    return np.array(values)


def force_rms(delta: np.ndarray) -> float:
    return float(math.sqrt(np.mean(delta * delta)))


def max_atom_force_norm(forces: np.ndarray) -> float:
    return float(np.linalg.norm(forces, axis=1).max())


def safe_neb_residual(neb: NEB, forces_ev: np.ndarray) -> float:
    try:
        return float(neb.get_residual())
    except ValueError:
        return max_atom_force_norm(forces_ev)


def run_rust(max_steps: int, fmax: float, maxstep: float, alpha: float, acc: float):
    command = [
        "cargo",
        "run",
        "-q",
        "-p",
        "ase",
        "--example",
        "gfn2_neb_htransfer",
        "--",
        str(max_steps),
        str(fmax),
        str(maxstep),
        str(alpha),
        str(acc),
    ]
    completed = subprocess.run(
        command,
        cwd=ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            "Rust H-transfer NEB example failed\n"
            f"stdout:\n{completed.stdout}\n"
            f"stderr:\n{completed.stderr}\n"
        )
    metrics = parse_key_values(completed.stdout)
    forces = parse_force_rows(metrics, "initial_force_ha_per_bohr")
    return metrics, forces, completed.stdout


def run_reference(work_dir: Path, max_steps: int, fmax: float, maxstep: float, alpha: float, acc: float):
    images = make_images()
    calculators = [
        FortranTbliteCalculator(FORTRAN_TBLITE, work_dir / f"image_{idx}", charge=-1.0, acc=acc)
        for idx in range(len(images))
    ]
    for image, calculator in zip(images, calculators):
        image.calc = calculator

    neb = NEB(
        images,
        k=0.1,
        climb=True,
        method="string",
        precon=None,
        allow_shared_calculator=False,
    )
    initial_forces_ev = neb.get_forces()
    initial_forces_ha = initial_forces_ev / HARTREE_PER_BOHR_TO_EV_PER_ANGSTROM
    initial_residual_ha = safe_neb_residual(neb, initial_forces_ev) / HARTREE_PER_BOHR_TO_EV_PER_ANGSTROM
    initial_saddle = int(neb.imax)
    initial_saddle_energy_ha = neb.get_potential_energy() / HARTREE_TO_EV

    optimizer = BFGS(neb, logfile=None, trajectory=None, maxstep=maxstep, alpha=alpha)
    converged = bool(optimizer.run(fmax=fmax, steps=max_steps))
    saddle = int(neb.imax)
    saddle_h = images[saddle].positions[2]
    final_forces_ev = neb.get_forces()
    residual_ev = safe_neb_residual(neb, final_forces_ev)
    evaluations = sum(calculator.counter for calculator in calculators)

    return {
        "initial_forces_ha_per_bohr": initial_forces_ha,
        "initial_residual_ha_per_bohr": initial_residual_ha,
        "initial_saddle_image": initial_saddle,
        "initial_saddle_energy_ha": initial_saddle_energy_ha,
        "converged": converged,
        "steps": int(optimizer.nsteps),
        "evaluations": evaluations,
        "saddle_image": saddle,
        "saddle_energy_ha": neb.get_potential_energy() / HARTREE_TO_EV,
        "saddle_h_angstrom": np.array(saddle_h, dtype=float),
        "final_residual_ha_per_bohr": residual_ev / HARTREE_PER_BOHR_TO_EV_PER_ANGSTROM,
    }


def main() -> None:
    if not FORTRAN_TBLITE.exists():
        raise SystemExit(f"missing Fortran tblite executable: {FORTRAN_TBLITE}")

    max_steps = 20
    fmax = 0.05
    maxstep = 0.05
    alpha = 70.0
    acc = 0.001

    rust_metrics, rust_initial_forces, rust_stdout = run_rust(
        max_steps, fmax, maxstep, alpha, acc
    )
    with tempfile.TemporaryDirectory(prefix="htransfer-neb-") as tmp:
        reference = run_reference(Path(tmp), max_steps, fmax, maxstep, alpha, acc)

    force_delta = rust_initial_forces - reference["initial_forces_ha_per_bohr"]
    rust_saddle_h = np.array(
        [float(item) for item in rust_metrics["saddle_h_angstrom"].split(",")]
    )
    saddle_h_delta = rust_saddle_h - reference["saddle_h_angstrom"]
    energy_delta = float(rust_metrics["saddle_energy_ha"]) - reference["saddle_energy_ha"]
    residual_delta = (
        float(rust_metrics["final_neb_residual_ha_per_bohr"])
        - reference["final_residual_ha_per_bohr"]
    )

    print("H-transfer NEB parity: O-H-O(-), fixed O atoms, GFN2")
    print(f"controls max_steps={max_steps} fmax={fmax} eV/A maxstep={maxstep} A alpha={alpha} acc={acc}")
    print()
    print("Rust")
    print(
        f"  converged={rust_metrics['converged']} steps={rust_metrics['steps']} "
        f"evals={rust_metrics['evaluations']} saddle_image={rust_metrics['saddle_image']}"
    )
    print(
        f"  saddle_E={float(rust_metrics['saddle_energy_ha']):+.12f} Ha "
        f"H={rust_saddle_h.tolist()} A "
        f"residual={float(rust_metrics['final_neb_residual_ha_per_bohr']):.6e} Ha/Bohr"
    )
    print("ASE(py)+tblite")
    print(
        f"  converged={reference['converged']} steps={reference['steps']} "
        f"evals={reference['evaluations']} saddle_image={reference['saddle_image']}"
    )
    print(
        f"  saddle_E={reference['saddle_energy_ha']:+.12f} Ha "
        f"H={reference['saddle_h_angstrom'].tolist()} A "
        f"residual={reference['final_residual_ha_per_bohr']:.6e} Ha/Bohr"
    )
    print()
    print("Deltas Rust - ASE(py)+tblite")
    print(
        f"  initial NEB force max_abs={np.max(np.abs(force_delta)):.6e} Ha/Bohr "
        f"rms={force_rms(force_delta):.6e} Ha/Bohr"
    )
    print(f"  saddle energy={energy_delta:+.6e} Ha")
    print(
        f"  saddle H displacement max_abs={np.max(np.abs(saddle_h_delta)):.6e} A "
        f"vector={saddle_h_delta.tolist()} A"
    )
    print(f"  final residual={residual_delta:+.6e} Ha/Bohr")

    tolerances = {
        "force": 2.0e-4,
        "energy": 2.0e-4,
        "position": 2.0e-3,
        "residual": 2.0e-4,
    }
    failures = []
    if np.max(np.abs(force_delta)) > tolerances["force"]:
        failures.append("initial NEB forces")
    if abs(energy_delta) > tolerances["energy"]:
        failures.append("saddle energy")
    if np.max(np.abs(saddle_h_delta)) > tolerances["position"]:
        failures.append("saddle position")
    if abs(residual_delta) > tolerances["residual"]:
        failures.append("final residual")
    if failures:
        print()
        print("Rust example output:")
        print(rust_stdout)
        raise SystemExit("parity tolerance failed: " + ", ".join(failures))


if __name__ == "__main__":
    main()
