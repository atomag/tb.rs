#!/usr/bin/env python3
"""Compare ASE(rs) material-analysis helpers against ASE(py) conventions."""

from __future__ import annotations

import math
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REF_ASE = ROOT / "ref" / "ase"
sys.path.insert(0, str(REF_ASE))

import numpy as np  # noqa: E402
from ase import Atoms, units  # noqa: E402
from ase.eos import EquationOfState, birchmurnaghan  # noqa: E402
from ase.md.analysis import DiffusionCoefficient  # noqa: E402
from ase.stress import full_3x3_to_voigt_6_strain, voigt_6_to_full_3x3_strain  # noqa: E402

BOHR_TO_ANGSTROM = 0.529_177_210_92


def parse_key_values(text: str) -> dict[str, float]:
    values: dict[str, float] = {}
    for line in text.splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            values[key.strip()] = float(value)
    return values


def run_rust() -> dict[str, float]:
    completed = subprocess.run(
        ["cargo", "run", "-q", "-p", "ase", "--example", "material_analysis"],
        cwd=ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            "Rust material-analysis example failed\n"
            f"stdout:\n{completed.stdout}\n"
            f"stderr:\n{completed.stderr}"
        )
    return parse_key_values(completed.stdout)


def reference_eos() -> tuple[float, float, float]:
    e0 = -5.0
    v0 = 16.0
    b0 = 0.45
    bp = 4.2
    volumes = np.array([13.6, 14.4, 15.2, 16.0, 16.8, 17.6, 18.4])
    energies = birchmurnaghan(volumes, e0, b0, bp, v0)
    eos = EquationOfState(volumes, energies, eos="birchmurnaghan")
    v_fit, e_fit, b_fit = eos.fit(warn=False)
    return float(v_fit), float(e_fit), float(b_fit)


def reference_elastic() -> dict[str, float]:
    c11 = 1.65
    c12 = 0.64
    c44 = 0.79
    c = np.zeros((6, 6))
    for i in range(3):
        c[i, i] = c11
        for j in range(3):
            if i != j:
                c[i, j] = c12
    c[3, 3] = c44
    c[4, 4] = c44
    c[5, 5] = c44
    delta = 1.0e-4
    fitted = np.zeros((6, 6))
    for component in range(6):
        strain_plus = np.zeros(6)
        strain_minus = np.zeros(6)
        strain_plus[component] = delta
        strain_minus[component] = -delta
        assert np.allclose(
            full_3x3_to_voigt_6_strain(voigt_6_to_full_3x3_strain(strain_plus)),
            strain_plus,
        )
        stress_plus = c @ strain_plus
        stress_minus = c @ strain_minus
        fitted[:, component] = (stress_plus - stress_minus) / (2.0 * delta)
    bulk = (
        fitted[0, 0]
        + fitted[1, 1]
        + fitted[2, 2]
        + 2.0 * (fitted[0, 1] + fitted[0, 2] + fitted[1, 2])
    ) / 9.0
    shear = (
        fitted[0, 0]
        + fitted[1, 1]
        + fitted[2, 2]
        - fitted[0, 1]
        - fitted[0, 2]
        - fitted[1, 2]
        + 3.0 * (fitted[3, 3] + fitted[4, 4] + fitted[5, 5])
    ) / 15.0
    return {
        "elastic_c11": float(fitted[0, 0]),
        "elastic_c12": float(fitted[0, 1]),
        "elastic_c44": float(fitted[3, 3]),
        "elastic_bulk_voigt": float(bulk),
        "elastic_shear_voigt": float(shear),
    }


def reference_photo() -> dict[str, float]:
    states = [(2.0, 0.5), (3.0, 1.0)]
    sigma = 0.2
    norm = 1.0 / (sigma * math.sqrt(2.0 * math.pi))

    def intensity(energy: float) -> float:
        return sum(f * norm * math.exp(-0.5 * ((energy - e) / sigma) ** 2) for e, f in states)

    return {
        "photo_oscillator_strength_sum": sum(f for _, f in states),
        "photo_first_bright_ev": 2.0,
        "photo_intensity_2ev": intensity(2.0),
        "photo_intensity_3ev": intensity(3.0),
    }


def reference_md() -> dict[str, float]:
    xs_bohr = [0.0, math.sqrt(6.0), math.sqrt(12.0), math.sqrt(18.0)]
    traj = [
        Atoms("H", positions=[(x * BOHR_TO_ANGSTROM, 0.0, 0.0)])
        for x in xs_bohr
    ]
    dc = DiffusionCoefficient(traj, 1.0 * units.fs)
    dc.calculate(ignore_n_images=0, number_of_segments=1)
    diffusion_ang2_per_fs = dc.get_diffusion_coefficients()[0][0] * units.fs
    return {
        "md_msd_final_bohr2": 18.0,
        "md_diffusion_bohr2_per_fs": diffusion_ang2_per_fs
        / (BOHR_TO_ANGSTROM * BOHR_TO_ANGSTROM),
        "md_vacf0": 0.04,
        "md_vacf_norm_final": 1.0,
    }


def check(name: str, rust: float, ref: float, tol: float) -> None:
    delta = rust - ref
    print(f"  {name}: rust={rust:.12e} ase={ref:.12e} delta={delta:+.3e} tol={tol:.1e}")
    if abs(delta) > tol:
        raise AssertionError(f"{name} delta {delta} exceeds tolerance {tol}")


def main() -> None:
    rust = run_rust()
    eos_v0, eos_e0, eos_b0 = reference_eos()
    refs = {
        "eos_v0": eos_v0,
        "eos_e0": eos_e0,
        "eos_b0": eos_b0,
        **reference_elastic(),
        **reference_photo(),
        **reference_md(),
    }
    tolerances = {
        "eos_v0": 1.0e-7,
        "eos_e0": 1.0e-9,
        "eos_b0": 1.0e-8,
        "elastic_c11": 1.0e-8,
        "elastic_c12": 1.0e-8,
        "elastic_c44": 1.0e-8,
        "elastic_bulk_voigt": 1.0e-8,
        "elastic_shear_voigt": 1.0e-8,
        "photo_oscillator_strength_sum": 1.0e-12,
        "photo_first_bright_ev": 1.0e-12,
        "photo_intensity_2ev": 1.0e-12,
        "photo_intensity_3ev": 1.0e-12,
        "md_msd_final_bohr2": 1.0e-12,
        "md_diffusion_bohr2_per_fs": 1.0e-12,
        "md_vacf0": 1.0e-12,
        "md_vacf_norm_final": 1.0e-12,
    }
    print("Material-analysis parity: EOS + elastic + photo + MD")
    for key, ref in refs.items():
        check(key, rust[key], ref, tolerances[key])


if __name__ == "__main__":
    main()
