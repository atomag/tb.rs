#!/usr/bin/env python3
"""Compare Rust ase+tblite GFN2 optimization against ASE+Fortran tblite.

This script uses the cloned Python ASE tree in ref/ase to generate inputs and
run ASE's LBFGS optimizer.  The Fortran reference calculator shells out to the
local ref/tblite/build/app/tblite executable.  The Rust backend is invoked
through crates/ase/examples/gfn2_optimize.rs.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REF_ASE = ROOT / "ref" / "ase"
FORTRAN_TBLITE = ROOT / "ref" / "tblite" / "build" / "app" / "tblite"

sys.path.insert(0, str(REF_ASE))

import numpy as np  # noqa: E402
from ase.build import add_adsorbate, molecule, surface  # noqa: E402
from ase.calculators.calculator import Calculator, all_changes  # noqa: E402
from ase.constraints import FixAtoms  # noqa: E402
from ase.io import read, write  # noqa: E402
from ase.optimize import LBFGSLineSearch  # noqa: E402
from ase.spacegroup import crystal  # noqa: E402

HARTREE_TO_EV = 27.211_386_245_988
BOHR_TO_ANGSTROM = 0.529_177_210_92
HARTREE_PER_BOHR_TO_EV_PER_ANGSTROM = HARTREE_TO_EV / BOHR_TO_ANGSTROM


class FortranTbliteCalculator(Calculator):
    implemented_properties = ["energy", "forces"]

    def __init__(self, executable: Path, work_root: Path, acc: float = 1.0):
        super().__init__()
        self.executable = executable
        self.work_root = work_root
        self.acc = acc
        self.counter = 0

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        self.counter += 1
        run_dir = self.work_root / f"fortran_eval_{self.counter:04d}"
        run_dir.mkdir(parents=True, exist_ok=False)
        input_path = run_dir / "POSCAR"
        json_path = run_dir / "out.json"
        grad_path = run_dir / "grad.txt"
        write(input_path, atoms, format="vasp", direct=True, sort=False, vasp5=True)

        completed = subprocess.run(
            [
                str(self.executable),
                "run",
                "--method",
                "gfn2",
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


def sorted_atoms(atoms, fixed_mask=None):
    indices = sorted(range(len(atoms)), key=lambda idx: (atoms[idx].symbol, idx))
    ordered = atoms[indices]
    if fixed_mask is None:
        return ordered
    return ordered, [bool(fixed_mask[idx]) for idx in indices]


def make_rutile_bulk():
    atoms = crystal(
        ["Ti", "O"],
        basis=[(0.0, 0.0, 0.0), (0.30530, 0.30530, 0.0)],
        spacegroup=136,
        cellpar=[4.59373, 4.59373, 2.95812, 90.0, 90.0, 90.0],
    )
    atoms.pbc = (True, True, True)
    return sorted_atoms(atoms)


def make_water_on_rutile_110():
    rutile = make_rutile_bulk()
    slab = surface(rutile, (1, 1, 0), layers=1, vacuum=5.0)
    # Use 3D periodicity with vacuum because POSCAR/tblite CLI treats VASP
    # inputs as periodic.  This keeps Rust and Fortran reference semantics equal.
    slab.pbc = (True, True, True)
    water = molecule("H2O")
    water.rotate(90, "x")
    xy = 0.5 * (slab.cell[0] + slab.cell[1])
    fixed_mask = [True] * len(slab)
    add_adsorbate(slab, water, height=2.1, position=(xy[0], xy[1]), mol_index=0)
    fixed_mask.extend([False] * len(water))
    slab.pbc = (True, True, True)
    atoms, fixed_mask = sorted_atoms(slab, fixed_mask)
    fixed_indices = [idx for idx, fixed in enumerate(fixed_mask) if fixed]
    return atoms, fixed_indices


def force_metrics(forces):
    norms = np.linalg.norm(forces, axis=1)
    return float(norms.max()), float(math.sqrt(np.mean(norms * norms)))


def periodic_rmsd(left, right):
    if len(left) != len(right):
        raise ValueError("atom count mismatch")
    if left.get_chemical_symbols() != right.get_chemical_symbols():
        raise ValueError("atom symbols/order mismatch")
    cell = left.cell.array
    inv_cell = np.linalg.inv(cell.T)
    diff_cart = right.positions - left.positions
    diff_frac = diff_cart @ inv_cell
    diff_frac -= np.round(diff_frac)
    wrapped = diff_frac @ cell
    return float(math.sqrt(np.mean(np.sum(wrapped * wrapped, axis=1))))


def parse_key_values(text):
    parsed = {}
    for line in text.splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            parsed[key.strip()] = value.strip()
    return parsed


def parse_rust_trace(text):
    trace = []
    for line in text.splitlines():
        if not line.startswith("trace "):
            continue
        row = {}
        for item in line.split()[1:]:
            if "=" not in item:
                continue
            key, value = item.split("=", 1)
            row[key] = value
        trace.append(row)
    return trace


def format_trace_row(prefix, row):
    return (
        f"  {prefix:<7} "
        f"step={int(row['step']):03d} "
        f"evals={int(row['evals']):03d} "
        f"E={float(row['energy_ev']):+.10f} eV "
        f"fmax={float(row['fmax_ev_per_angstrom']):.6f} eV/A "
        f"alpha={float(row['alpha']):.6e} "
        f"maxdisp={float(row['max_displacement_angstrom']):.6e} A "
        f"hist={int(row['history'])} "
        f"s.y={float(row['curvature_ha']):+.6e} Ha"
    )


def run_rust(
    case_name: str,
    atoms,
    work_dir: Path,
    max_steps: int,
    fmax: float,
    maxstep: float,
    alpha: float,
    optimizer: str,
    fixed_indices=None,
):
    input_path = work_dir / f"{case_name}_initial.poscar"
    output_path = work_dir / f"{case_name}_rust_final.poscar"
    write(input_path, atoms, format="vasp", direct=True, sort=False, vasp5=True)
    command = [
        "cargo",
        "run",
        "-q",
        "-p",
        "ase",
        "--example",
        "gfn2_optimize",
        "--",
        str(input_path),
        str(output_path),
        "bulk",
        str(max_steps),
        str(fmax),
        str(maxstep),
        str(alpha),
        optimizer,
    ]
    if fixed_indices:
        command.append(",".join(str(idx) for idx in fixed_indices))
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
            "Rust optimizer failed\n"
            f"stdout:\n{completed.stdout}\n"
            f"stderr:\n{completed.stderr}\n"
        )
    metrics = parse_key_values(completed.stdout)
    trace = parse_rust_trace(completed.stdout)
    final_atoms = sorted_atoms(read(output_path, format="vasp"))
    return metrics, final_atoms, trace


def run_rust_singlepoint(case_name: str, atoms, work_dir: Path):
    metrics, final_atoms, _ = run_rust(
        f"{case_name}_rust_sp",
        atoms,
        work_dir,
        max_steps=1,
        fmax=1.0e9,
        maxstep=0.2,
        alpha=70.0,
        optimizer="lbfgs-line-search",
    )
    return {
        "energy_ev": float(metrics["initial_energy_ev"]),
        "force_max_ev_per_angstrom": float(metrics["final_force_max_ev_per_angstrom"]),
        "force_rms_ev_per_angstrom": float(metrics["final_force_rms_ev_per_angstrom"]),
    }, final_atoms


def run_fortran(
    case_name: str,
    atoms,
    work_dir: Path,
    max_steps: int,
    fmax: float,
    maxstep: float,
    alpha: float,
    fixed_indices=None,
    trace_enabled=False,
):
    calc = FortranTbliteCalculator(FORTRAN_TBLITE, work_dir / f"{case_name}_fortran_evals")
    initial = atoms.copy()
    if fixed_indices:
        initial.set_constraint(FixAtoms(indices=fixed_indices))
    initial.calc = calc
    initial_energy = initial.get_potential_energy()
    trace = []
    previous_positions = initial.get_positions().reshape(-1).copy()
    previous_gradient = -initial.get_forces().reshape(-1).copy()

    def record_trace():
        nonlocal previous_positions, previous_gradient
        if opt.nsteps == 0:
            return
        energy = initial.get_potential_energy()
        forces = initial.get_forces()
        gradient = -forces.reshape(-1)
        positions = initial.get_positions().reshape(-1)
        step_vector = positions - previous_positions
        atom_steps = step_vector.reshape((-1, 3))
        max_displacement = float(np.linalg.norm(atom_steps, axis=1).max())
        curvature = float(np.dot(step_vector, gradient - previous_gradient)) / HARTREE_TO_EV
        fmax_value, _ = force_metrics(forces)
        trace.append(
            {
                "step": opt.nsteps,
                "evals": calc.counter,
                "energy_ev": energy,
                "fmax_ev_per_angstrom": fmax_value,
                "alpha": getattr(opt, "alpha_k", float("nan")),
                "max_displacement_angstrom": max_displacement,
                "history": len(opt.s),
                "curvature_ha": curvature,
            }
        )
        previous_positions = positions.copy()
        previous_gradient = gradient.copy()

    opt = LBFGSLineSearch(
        initial,
        logfile=None,
        trajectory=None,
        maxstep=maxstep,
        alpha=alpha,
        memory=100,
    )
    if trace_enabled:
        opt.attach(record_trace, interval=1)
    converged = opt.run(fmax=fmax, steps=max_steps)
    final_energy = initial.get_potential_energy()
    forces = initial.get_forces()
    fmax_value, frms_value = force_metrics(forces)
    return {
        "initial_energy_ev": initial_energy,
        "final_energy_ev": final_energy,
        "converged": converged,
        "steps": opt.nsteps,
        "evaluations": calc.counter,
        "final_force_max_ev_per_angstrom": fmax_value,
        "final_force_rms_ev_per_angstrom": frms_value,
    }, sorted_atoms(initial), trace


def run_fortran_singlepoint(case_name: str, atoms, work_dir: Path):
    calc = FortranTbliteCalculator(FORTRAN_TBLITE, work_dir / f"{case_name}_fortran_sp")
    trial = atoms.copy()
    trial.calc = calc
    energy = trial.get_potential_energy()
    forces = trial.get_forces()
    fmax_value, frms_value = force_metrics(forces)
    return {
        "energy_ev": float(energy),
        "force_max_ev_per_angstrom": fmax_value,
        "force_rms_ev_per_angstrom": frms_value,
    }, sorted_atoms(trial)


def run_case(
    name: str,
    atoms,
    work_dir: Path,
    max_steps: int,
    fmax: float,
    maxstep: float,
    alpha: float,
    optimizer: str,
    fixed_indices=None,
    trace_enabled=False,
):
    rust_metrics, rust_atoms, rust_trace = run_rust(
        name, atoms, work_dir, max_steps, fmax, maxstep, alpha, optimizer, fixed_indices
    )
    rust_energy = float(rust_metrics["final_energy_ev"])
    print(f"case={name}")
    print(
        "  rust    "
        f"E0={float(rust_metrics['initial_energy_ev']):+.10f} eV "
        f"E={rust_energy:+.10f} eV "
        f"steps={rust_metrics['steps']} "
        f"evals={rust_metrics['evaluations']} "
        f"conv={rust_metrics['converged']} "
        f"fmax={float(rust_metrics['final_force_max_ev_per_angstrom']):.6f} eV/A "
        f"frms={float(rust_metrics['final_force_rms_ev_per_angstrom']):.6f} eV/A"
    )
    fortran_metrics, fortran_atoms, fortran_trace = run_fortran(
        name,
        atoms,
        work_dir,
        max_steps,
        fmax,
        maxstep,
        alpha,
        fixed_indices,
        trace_enabled,
    )

    fortran_energy = float(fortran_metrics["final_energy_ev"])
    rmsd = periodic_rmsd(fortran_atoms, rust_atoms)
    print(
        "  fortran "
        f"E0={fortran_metrics['initial_energy_ev']:+.10f} eV "
        f"E={fortran_energy:+.10f} eV "
        f"steps={fortran_metrics['steps']} "
        f"evals={fortran_metrics['evaluations']} "
        f"conv={fortran_metrics['converged']} "
        f"fmax={fortran_metrics['final_force_max_ev_per_angstrom']:.6f} eV/A "
        f"frms={fortran_metrics['final_force_rms_ev_per_angstrom']:.6f} eV/A"
    )
    if fixed_indices:
        print(f"  constraints fixed_atoms={len(fixed_indices)}")
    if trace_enabled:
        print("  trace")
        max_rows = max(len(rust_trace), len(fortran_trace))
        for idx in range(max_rows):
            if idx < len(rust_trace):
                print(format_trace_row("rust", rust_trace[idx]))
            if idx < len(fortran_trace):
                print(format_trace_row("fortran", fortran_trace[idx]))
    print(f"  delta_E_rust_minus_fortran={rust_energy - fortran_energy:+.10f} eV")
    print(f"  final_periodic_rmsd={rmsd:.8f} A")
    rust_on_rust, _ = run_rust_singlepoint(f"{name}_on_rust_final", rust_atoms, work_dir)
    rust_on_fortran, _ = run_rust_singlepoint(
        f"{name}_on_fortran_final", fortran_atoms, work_dir
    )
    fortran_on_rust, _ = run_fortran_singlepoint(
        f"{name}_on_rust_final", rust_atoms, work_dir
    )
    fortran_on_fortran, _ = run_fortran_singlepoint(
        f"{name}_on_fortran_final", fortran_atoms, work_dir
    )
    print(
        "  cross rust_backend    "
        f"E(rust_geom)={rust_on_rust['energy_ev']:+.10f} eV "
        f"E(fortran_geom)={rust_on_fortran['energy_ev']:+.10f} eV "
        f"delta={rust_on_rust['energy_ev'] - rust_on_fortran['energy_ev']:+.10f} eV"
    )
    print(
        "  cross fortran_backend "
        f"E(rust_geom)={fortran_on_rust['energy_ev']:+.10f} eV "
        f"E(fortran_geom)={fortran_on_fortran['energy_ev']:+.10f} eV "
        f"delta={fortran_on_rust['energy_ev'] - fortran_on_fortran['energy_ev']:+.10f} eV"
    )
    print(flush=True)


def main():
    if not FORTRAN_TBLITE.exists():
        raise SystemExit(f"missing Fortran tblite executable: {FORTRAN_TBLITE}")
    max_steps = int(os.environ.get("ASE_COMPARE_MAX_STEPS", "60"))
    fmax = float(os.environ.get("ASE_COMPARE_FMAX", "0.10"))
    maxstep = float(os.environ.get("ASE_COMPARE_MAXSTEP", "0.10"))
    alpha = float(os.environ.get("ASE_COMPARE_ALPHA", "70.0"))
    optimizer = os.environ.get("ASE_COMPARE_OPTIMIZER", "lbfgs-line-search")
    trace_enabled = os.environ.get("ASE_COMPARE_TRACE", "0") not in {"", "0", "false", "False"}
    requested_cases = {
        item.strip()
        for item in os.environ.get(
            "ASE_COMPARE_CASES", "rutile_bulk,water_rutile_110"
        ).split(",")
        if item.strip()
    }
    with tempfile.TemporaryDirectory(prefix="ase-gfn2-compare-") as tmp:
        work_dir = Path(tmp)
        print(f"work_dir={work_dir}")
        print(f"max_steps={max_steps}")
        print(f"fmax_ev_per_angstrom={fmax}")
        print(f"ase_maxstep_angstrom={maxstep}")
        print(f"alpha={alpha}")
        print(f"rust_optimizer={optimizer}")
        print(f"trace_enabled={trace_enabled}")
        print()
        if "rutile_bulk" in requested_cases:
            run_case(
                "rutile_bulk",
                make_rutile_bulk(),
                work_dir,
                max_steps,
                fmax,
                maxstep,
                alpha,
                optimizer,
                fixed_indices=[],
                trace_enabled=trace_enabled,
            )
        if "water_rutile_110" in requested_cases:
            water_atoms, fixed_indices = make_water_on_rutile_110()
            run_case(
                "water_rutile_110",
                water_atoms,
                work_dir,
                max_steps,
                fmax,
                maxstep,
                alpha,
                optimizer,
                fixed_indices=fixed_indices,
                trace_enabled=trace_enabled,
            )


if __name__ == "__main__":
    main()
