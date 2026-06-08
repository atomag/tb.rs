#!/usr/bin/env python3
import pathlib
import subprocess
import sys

import numpy as np


ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ref" / "ase"))

from ase.dft.dos import DOS  # noqa: E402


class FakeCalc:
    def __init__(self):
        self.eigenvalues = np.array(
            [[[-1.0, 1.0, 2.5]], [[-0.5, 1.5, 2.0]]], dtype=float
        )
        self.weights = np.array([1.0], dtype=float)
        self.fermi = 0.25

    def get_k_point_weights(self):
        return self.weights

    def get_number_of_spins(self):
        return self.eigenvalues.shape[0]

    def get_eigenvalues(self, kpt=0, spin=0):
        return self.eigenvalues[spin, kpt]

    def get_fermi_level(self):
        return self.fermi


def parse_rust_output(text):
    rows = []
    for line in text.splitlines():
        parts = line.split()
        if not parts or parts[0] != "DOS":
            continue
        rows.append([float(value) for value in parts[2:]])
    if not rows:
        raise RuntimeError("Rust example produced no DOS rows")
    values = np.array(rows, dtype=float)
    return {
        "energies": values[:, 0],
        "spin0": values[:, 1],
        "spin1": values[:, 2],
        "total": values[:, 3],
        "integrated": values[:, 4],
    }


def cumulative_trapezoid(x, y):
    out = np.zeros_like(y)
    for index in range(1, len(y)):
        out[index] = (
            out[index - 1]
            + 0.5 * (y[index - 1] + y[index]) * (x[index] - x[index - 1])
        )
    return out


def main():
    result = subprocess.run(
        ["cargo", "run", "-q", "-p", "ase", "--example", "electronic_dos"],
        cwd=ROOT,
        check=True,
        text=True,
        stdout=subprocess.PIPE,
    )
    rust = parse_rust_output(result.stdout)

    ase_dos = DOS(FakeCalc(), width=0.2, window=(-2.0, 3.0), npts=51)
    expected = {
        "energies": ase_dos.get_energies(),
        "spin0": ase_dos.get_dos(spin=0),
        "spin1": ase_dos.get_dos(spin=1),
    }
    expected["total"] = expected["spin0"] + expected["spin1"]
    expected["integrated"] = cumulative_trapezoid(
        expected["energies"], expected["total"]
    )

    for key, atol in [
        ("energies", 1.0e-14),
        ("spin0", 1.0e-12),
        ("spin1", 1.0e-12),
        ("total", 1.0e-12),
        ("integrated", 1.0e-12),
    ]:
        diff = np.max(np.abs(rust[key] - expected[key]))
        print(f"{key}_max_abs_diff={diff:.3e}")
        if diff > atol:
            raise SystemExit(f"{key} differs from ASE DOS by {diff:.3e} > {atol:.3e}")

    print("electronic DOS parity with ASE(py): ok")


if __name__ == "__main__":
    main()
