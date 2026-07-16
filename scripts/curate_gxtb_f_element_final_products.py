#!/usr/bin/env python3
"""Curate released EO2Cl2 final products for all 29 g-xTB f elements.

The input is the named released-x86 panel under ``var/gxtb_recovery``.  This
script only parses final public artifacts (engrad, charges, population table,
Molden orbital energies/occupations, and WBO); it does not derive values from
Rust residuals.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import struct
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RAW_ROOT = (
    ROOT
    / "var/gxtb_recovery/o13_alignment/f_element_eo2cl2_release_panel"
)
RAW_SUMMARY = RAW_ROOT / "summary.json"
OUTPUT = (
    ROOT
    / "crates/tb/tests/fixtures/gxtb/o13_properties"
    / "released_f_element_final_products.json"
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def descriptor(shape: list[int], values: list[float]) -> dict[str, object]:
    if len(values) != math.prod(shape):
        raise RuntimeError(f"descriptor extent {len(values)} != shape {shape}")
    payload = struct.pack(f"<{len(values)}d", *values)
    return {
        "shape": shape,
        "sha256": hashlib.sha256(payload).hexdigest(),
        "values": values,
    }


def parse_engrad(path: Path, natoms: int) -> tuple[float, list[float]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    energy_marker = lines.index("# The current total energy in Eh")
    gradient_marker = lines.index("# The current gradient in Eh/bohr")
    coordinate_marker = lines.index(
        "# The atomic numbers and current coordinates in Bohr"
    )
    energy = float(lines[energy_marker + 2])
    gradient = [
        float(line)
        for line in lines[gradient_marker + 2 : coordinate_marker - 1]
        if line.strip() and not line.startswith("#")
    ]
    if len(gradient) != 3 * natoms:
        raise RuntimeError(f"{path}: expected {3 * natoms} gradient values")
    return energy, gradient


def parse_scf_cycles(stdout: str) -> int:
    match = re.search(
        r"^\s*cycle\s+total energy\s+energy error\s+density error\s*$"
        r".*?^[-]+\s*$\n(?P<body>.*?)^[-]+\s*$",
        stdout,
        re.MULTILINE | re.DOTALL | re.IGNORECASE,
    )
    if match is None:
        raise RuntimeError("released stdout is missing the SCF table")
    cycles = [
        int(value)
        for value in re.findall(r"^\s*(\d+)\s+[-+0-9.]", match.group("body"), re.MULTILINE)
    ]
    if not cycles:
        raise RuntimeError("released SCF table has no cycles")
    return cycles[-1]


def flatten_shell_rows(rows: list[dict[str, object]], key: str) -> list[float]:
    values: list[float] = []
    for row in rows:
        values.extend(float(value) for value in row[key])
    return values


def orbital_channels(
    orbitals: list[dict[str, object]], nspin: int
) -> tuple[list[list[float]], list[list[float]]]:
    labels = ["Alpha"] if nspin == 1 else ["Alpha", "Beta"]
    energies: list[list[float]] = []
    occupations: list[list[float]] = []
    for label in labels:
        selected = [orbital for orbital in orbitals if orbital["spin"] == label]
        if not selected:
            raise RuntimeError(f"missing {label} Molden orbital channel")
        energies.append([float(orbital["energy_hartree"]) for orbital in selected])
        occupations.append([float(orbital["occupation"]) for orbital in selected])
    return energies, occupations


def main() -> None:
    raw = json.loads(RAW_SUMMARY.read_text(encoding="utf-8"))
    if raw["summary"]["converged_count"] != 29:
        raise RuntimeError("released all-f panel is incomplete")

    cases = []
    for case in raw["cases"]:
        atomic_number = int(case["atomic_number"])
        symbol = str(case["symbol"])
        natoms = len(case["mulliken_charges"])
        if natoms != 5 or not case["converged"]:
            raise RuntimeError(f"Z={atomic_number} is not a converged five-atom case")
        case_dir = RAW_ROOT / f"z{atomic_number:03d}_{symbol.lower()}o2cl2"
        run_dir = case_dir / "released"
        engrad = run_dir / f"{symbol.lower()}o2cl2.engrad"
        stdout_path = run_dir / "stdout.txt"
        energy, gradient = parse_engrad(engrad, natoms)
        stdout = stdout_path.read_text(encoding="utf-8")
        nspin = 2 if int(case["unpaired"]) else 1
        energies, occupations = orbital_channels(case["orbitals"], nspin)
        shell_populations = flatten_shell_rows(
            case["shell_populations"], "shell_populations"
        )
        if len(shell_populations) != 14:
            raise RuntimeError(f"Z={atomic_number} must expose 14 s/p/d/f shells")
        if not case["wbo"]:
            raise RuntimeError(f"Z={atomic_number} WBO panel is vacuous")
        cases.append(
            {
                "atomic_number": atomic_number,
                "symbol": symbol,
                "charge": int(case["charge"]),
                "unpaired_electrons": int(case["unpaired"]),
                "expected_nspin": nspin,
                "input_sha256": case["input"]["sha256"],
                "released_iterations": parse_scf_cycles(stdout),
                "total_energy_hartree": energy,
                "atomic_gradient_hartree_per_bohr": descriptor(
                    [natoms, 3], gradient
                ),
                "atomic_charges": descriptor(
                    [natoms], [float(value) for value in case["mulliken_charges"]]
                ),
                "shell_populations": descriptor([14], shell_populations),
                "orbital_channels": [
                    {
                        "spin": "alpha" if spin == 0 else "beta",
                        "energies": descriptor(
                            [len(energies[spin])], energies[spin]
                        ),
                        "occupations": descriptor(
                            [len(occupations[spin])], occupations[spin]
                        ),
                    }
                    for spin in range(nspin)
                ],
                "mayer_pairs": case["wbo"],
                "sources": {
                    "engrad": {
                        "path": str(engrad.relative_to(ROOT)),
                        "sha256": sha256(engrad),
                    },
                    "stdout": {
                        "path": str(stdout_path.relative_to(ROOT)),
                        "sha256": sha256(stdout_path),
                    },
                    "molden": {
                        "path": str((run_dir / "molden.input").relative_to(ROOT)),
                        "sha256": sha256(run_dir / "molden.input"),
                    },
                    "wbo": {
                        "path": str((run_dir / "wbo").relative_to(ROOT)),
                        "sha256": sha256(run_dir / "wbo"),
                    },
                },
            }
        )

    payload = {
        "schema": "gxtb-o13-released-f-element-final-products-v1",
        "source_policy": (
            "Named released-x86 final public artifacts only; no values are "
            "derived from Rust residuals."
        ),
        "binary": raw["binary"],
        "raw_panel": {
            "path": str(RAW_SUMMARY.relative_to(ROOT)),
            "sha256": sha256(RAW_SUMMARY),
        },
        "geometry": {
            "unit": "angstrom",
            "description": "Isostructural neutral EO2Cl2; odd Z uses UHF=1.",
            "atomic_numbers_after_heavy_center": [8, 8, 17, 17],
            "positions": [
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 1.76],
                [0.0, 0.0, -1.76],
                [2.4, 0.0, 0.0],
                [-2.4, 0.0, 0.0],
            ],
        },
        # Final-product portability gate; relative and absolute are alternatives.
        "tolerance": {"relative_l2": 5.0e-3, "max_absolute": 5.0e-5},
        "cases": cases,
    }
    expected = list(range(58, 72)) + list(range(89, 104))
    observed = [case["atomic_number"] for case in cases]
    if observed != expected:
        raise RuntimeError(f"all-f panel domain changed: {observed}")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {len(cases)} cases to {OUTPUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
