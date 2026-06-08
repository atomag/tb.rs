#!/usr/bin/env python3
"""Compare an end-to-end ASE(rs) workflow against ASE(py).

Workflow:
  1. Optimize left/right ground states on a fixed-heavy-atom analytic H-transfer potential.
  2. Run a short deterministic VelocityVerlet MD segment from the optimized reactant.
  3. Run CI-NEB between optimized endpoints.
  4. Refine the NEB saddle with the dimer method.
  5. Check the saddle vibrational spectrum for exactly one imaginary mode.

The analytic calculator is intentionally small and deterministic. It isolates
optimizer/MD/MEP/vibration behavior from electronic-structure backend noise.
"""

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
from ase.constraints import FixAtoms  # noqa: E402
from ase.md.verlet import VelocityVerlet  # noqa: E402
from ase.mep import DimerControl, MinModeAtoms, MinModeTranslate, NEB  # noqa: E402
from ase.optimize import BFGS  # noqa: E402
from ase.vibrations import Vibrations  # noqa: E402

HARTREE_TO_EV = 27.211_386_245_988
BOHR_TO_ANGSTROM = 0.529_177_210_92
HARTREE_PER_BOHR_TO_EV_PER_ANGSTROM = HARTREE_TO_EV / BOHR_TO_ANGSTROM

A = 0.55
BARRIER = 0.25
KY = 4.0
KZ = 5.0
FMAX = 0.01
MAXSTEP = 0.05
ALPHA = 70.0
GROUND_STEPS = 80
NEB_STEPS = 80
DIMER_STEPS = 60
MD_TIMESTEP_FS = 0.2
MD_STEPS = 8


class AnalyticTransferCalculator(Calculator):
    implemented_properties = ["energy", "forces"]

    def __init__(self):
        super().__init__()
        self.counter = 0

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        self.counter += 1
        pos = atoms.positions[2]
        x, y, z = pos
        reduced = x / A
        energy = BARRIER * (reduced * reduced - 1.0) ** 2 + 0.5 * KY * y * y + 0.5 * KZ * z * z
        forces = np.zeros((len(atoms), 3))
        forces[2, 0] = 4.0 * BARRIER * x / (A * A) * (1.0 - reduced * reduced)
        forces[2, 1] = -KY * y
        forces[2, 2] = -KZ * z
        self.results = {"energy": energy, "forces": forces}


def make_atoms(hx: float, hy: float = 0.0, hz: float = 0.0) -> Atoms:
    atoms = Atoms(
        "OOH",
        positions=[[-1.5, 0.0, 0.0], [1.5, 0.0, 0.0], [hx, hy, hz]],
    )
    atoms.set_constraint(FixAtoms(indices=[0, 1]))
    return atoms


def parse_key_values(text: str) -> dict[str, str]:
    parsed: dict[str, str] = {}
    for line in text.splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            parsed[key.strip()] = value.strip()
    return parsed


def parse_vec(value: str) -> np.ndarray:
    return np.array([float(item) for item in value.split(",")], dtype=float)


def run_rust() -> dict[str, str]:
    completed = subprocess.run(
        [
            "cargo",
            "run",
            "-q",
            "-p",
            "ase",
            "--example",
            "analytic_full_workflow",
        ],
        cwd=ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            "Rust analytic workflow failed\n"
            f"stdout:\n{completed.stdout}\n"
            f"stderr:\n{completed.stderr}"
        )
    return parse_key_values(completed.stdout)


def optimize_ground(atoms: Atoms) -> tuple[Atoms, int, int]:
    calc = AnalyticTransferCalculator()
    atoms.calc = calc
    opt = BFGS(atoms, logfile=None, trajectory=None, maxstep=MAXSTEP, alpha=ALPHA)
    opt.run(fmax=FMAX, steps=GROUND_STEPS)
    return atoms, int(opt.nsteps), calc.counter


def run_md(atoms: Atoms) -> tuple[Atoms, int, float]:
    md_atoms = atoms.copy()
    calc = AnalyticTransferCalculator()
    md_atoms.calc = calc
    v_ang_per_fs = 0.015
    velocities = np.zeros((len(md_atoms), 3))
    velocities[2, 1] = v_ang_per_fs / units.fs
    md_atoms.set_velocities(velocities)
    dyn = VelocityVerlet(md_atoms, timestep=MD_TIMESTEP_FS * units.fs, logfile=None)
    dyn.run(MD_STEPS)
    energy = float(md_atoms.get_potential_energy())
    return md_atoms, calc.counter, energy


def run_neb(left: Atoms, right: Atoms) -> tuple[NEB, list[Atoms], int, int, bool]:
    images = [left.copy(), make_atoms(0.0, 0.18, 0.0), right.copy()]
    calculators = [AnalyticTransferCalculator() for _ in images]
    for image, calc in zip(images, calculators):
        image.calc = calc
    neb = NEB(
        images,
        k=0.1,
        climb=True,
        method="improvedtangent",
        allow_shared_calculator=False,
    )
    opt = BFGS(neb, logfile=None, trajectory=None, maxstep=MAXSTEP, alpha=ALPHA)
    converged = bool(opt.run(fmax=FMAX, steps=NEB_STEPS))
    return neb, images, int(opt.nsteps), sum(calc.counter for calc in calculators), converged


def run_dimer(saddle: Atoms) -> tuple[Atoms, int, int, float, float, bool]:
    dimer_atoms = saddle.copy()
    dimer_atoms.positions[2, 1] += 0.05
    calc = AnalyticTransferCalculator()
    dimer_atoms.calc = calc
    eigenmode = np.zeros((len(dimer_atoms), 3))
    eigenmode[2, 0] = 1.0
    with DimerControl(
        initial_eigenmode_method="displacement",
        displacement_method="vector",
        logfile=None,
        eigenmode_logfile=None,
        mask=[0, 0, 1],
        max_num_rot=3,
        maximum_translation=MAXSTEP,
    ) as control:
        minmode = MinModeAtoms(dimer_atoms, control, eigenmodes=[eigenmode], random_seed=1)
        with MinModeTranslate(minmode, logfile=None, trajectory=None) as opt:
            converged = bool(opt.run(fmax=FMAX, steps=DIMER_STEPS))
        dimer_energy = float(minmode.get_potential_energy())
        result_atoms = minmode.atoms.copy()
        result_atoms.calc = AnalyticTransferCalculator()
        return (
            result_atoms,
            int(opt.nsteps),
            calc.counter,
            float(minmode.get_curvature()),
            dimer_energy,
            converged,
        )


def run_vibrations(atoms: Atoms, tmp: Path) -> tuple[int, float, int]:
    vib_atoms = atoms.copy()
    calc = AnalyticTransferCalculator()
    vib_atoms.calc = calc
    vib = Vibrations(vib_atoms, indices=[2], name=str(tmp / "vib"), delta=0.01)
    vib.run()
    freqs = vib.get_frequencies()
    vib.clean()
    imaginary = [freq for freq in freqs if abs(getattr(freq, "imag", 0.0)) > 1.0e-8]
    lowest = min(
        [(-abs(freq.imag) if abs(getattr(freq, "imag", 0.0)) > 0.0 else float(freq.real)) for freq in freqs]
    )
    return len(imaginary), float(lowest), calc.counter


def run_reference() -> dict[str, object]:
    left, left_steps, left_evals = optimize_ground(make_atoms(-0.80, 0.20, 0.0))
    right, right_steps, right_evals = optimize_ground(make_atoms(0.80, -0.20, 0.0))
    md_atoms, md_evals, md_energy = run_md(left)
    neb, images, neb_steps, neb_evals, neb_converged = run_neb(left, right)
    saddle_image = int(neb.imax)
    dimer_atoms, dimer_steps, dimer_evals, curvature, dimer_energy, dimer_converged = run_dimer(images[saddle_image])
    with tempfile.TemporaryDirectory(prefix="ase-full-workflow-vib-") as tmp:
        imag_count, lowest_freq, vib_evals = run_vibrations(dimer_atoms, Path(tmp))
    return {
        "left_h": left.positions[2].copy(),
        "right_h": right.positions[2].copy(),
        "left_steps": left_steps,
        "right_steps": right_steps,
        "ground_evals": left_evals + right_evals,
        "md_h": md_atoms.positions[2].copy(),
        "md_energy": md_energy,
        "md_evals": md_evals,
        "neb_converged": neb_converged,
        "neb_steps": neb_steps,
        "neb_evals": neb_evals,
        "saddle_image": saddle_image,
        "neb_saddle_h": images[saddle_image].positions[2].copy(),
        "neb_saddle_energy": neb.get_potential_energy(),
        "dimer_converged": dimer_converged,
        "dimer_steps": dimer_steps,
        "dimer_evals": dimer_evals,
        "dimer_h": dimer_atoms.positions[2].copy(),
        "dimer_energy": dimer_energy,
        "dimer_curvature": curvature,
        "imag_count": imag_count,
        "lowest_freq_cm": lowest_freq,
        "vib_evals": vib_evals,
    }


def check_close(name: str, rust: float, ref: float, tol: float) -> None:
    delta = rust - ref
    print(f"  {name}: rust={rust:.12e} ase={ref:.12e} delta={delta:+.3e} tol={tol:.1e}")
    if abs(delta) > tol:
        raise AssertionError(f"{name} delta {delta} exceeds tolerance {tol}")


def check_vec(name: str, rust: np.ndarray, ref: np.ndarray, tol: float) -> None:
    delta = rust - ref
    max_abs = float(np.max(np.abs(delta)))
    print(f"  {name}: rust={rust.tolist()} ase={ref.tolist()} max_abs={max_abs:.3e} tol={tol:.1e}")
    if max_abs > tol:
        raise AssertionError(f"{name} max delta {max_abs} exceeds tolerance {tol}")


def main() -> None:
    rust = run_rust()
    ref = run_reference()

    print("Full ASE workflow parity: ground optimization -> MD -> NEB -> Dimer -> vibration")

    check_vec("left optimized H / A", parse_vec(rust["left_h_angstrom"]), ref["left_h"], 2.0e-5)
    check_vec("right optimized H / A", parse_vec(rust["right_h_angstrom"]), ref["right_h"], 2.0e-5)
    check_vec("MD final H / A", parse_vec(rust["md_h_angstrom"]), ref["md_h"], 5.0e-5)
    check_close("MD final energy / eV", float(rust["md_energy_ev"]), ref["md_energy"], 1.0e-6)

    if rust["neb_converged"] != str(ref["neb_converged"]).lower():
        raise AssertionError(f"NEB convergence mismatch: {rust['neb_converged']} vs {ref['neb_converged']}")
    check_vec("NEB saddle H / A", parse_vec(rust["neb_saddle_h_angstrom"]), ref["neb_saddle_h"], 1.0e-4)
    check_close("NEB saddle energy / eV", float(rust["neb_saddle_energy_ev"]), ref["neb_saddle_energy"], 1.0e-6)

    check_vec("Dimer saddle H / A", parse_vec(rust["dimer_h_angstrom"]), ref["dimer_h"], 2.0e-4)
    check_close("Dimer saddle energy / eV", float(rust["dimer_energy_ev"]), ref["dimer_energy"], 1.0e-6)
    check_close("Dimer curvature", float(rust["dimer_curvature"]), ref["dimer_curvature"], 1.0e-3)
    print(f"  dimer steps: rust={rust['dimer_steps']} ase={ref['dimer_steps']}")
    if int(rust["dimer_steps"]) == 0 or int(ref["dimer_steps"]) == 0:
        raise AssertionError("dimer refinement should perform at least one accepted step")

    rust_imag = int(rust["imaginary_modes"])
    print(f"  imaginary modes: rust={rust_imag} ase={ref['imag_count']}")
    if rust_imag != ref["imag_count"] or rust_imag != 1:
        raise AssertionError("expected exactly one imaginary mode on both sides")
    check_close("lowest frequency / cm^-1", float(rust["lowest_frequency_cm"]), ref["lowest_freq_cm"], 1.0e-2)

    rust_total_evals = sum(
        int(rust[key])
        for key in ["ground_evaluations", "md_evaluations", "neb_evaluations", "dimer_evaluations", "vibration_evaluations"]
    )
    ref_total_evals = (
        ref["ground_evals"] + ref["md_evals"] + ref["neb_evals"] + ref["dimer_evals"] + ref["vib_evals"]
    )
    print(
        "  evaluations: "
        f"rust total={rust_total_evals} ase total={ref_total_evals} "
        f"rust phases={{ground:{rust['ground_evaluations']}, md:{rust['md_evaluations']}, neb:{rust['neb_evaluations']}, dimer:{rust['dimer_evaluations']}, vib:{rust['vibration_evaluations']}}} "
        f"ase phases={{ground:{ref['ground_evals']}, md:{ref['md_evals']}, neb:{ref['neb_evals']}, dimer:{ref['dimer_evals']}, vib:{ref['vib_evals']}}}"
    )
    if rust_total_evals > 3 * ref_total_evals + 20:
        raise AssertionError("Rust workflow used unexpectedly many calculator evaluations")


if __name__ == "__main__":
    main()
