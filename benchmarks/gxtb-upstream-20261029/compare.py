"""Compare the local released g-xTB binary with the published AtomLi engine."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
EXE = ROOT / "ref/xtb-gxtb/gxtb_arm64_parity_test/bin/xtb"
PYTHON = ROOT.parent / "tako/target/gamma-release/verify-venv/bin/python"
BOHR = 0.529177210903
EV = 27.211386245988


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fixture(name):
    molecule = re.fullmatch(r"cscl-molecule-r([\d.]+)", name)
    if molecule:
        return {"symbols": ["Cs", "Cl"], "positions": [[0, 0, 0], [float(molecule[1]), 0, 0]],
                "periodic": False, "formula_units": 1}
    if name == "cscl-square-r3.5":
        return {"symbols": ["Cs", "Cl", "Cs", "Cl"],
                "positions": [[0, 0, 0], [3.5, 0, 0], [3.5, 3.5, 0], [0, 3.5, 0]],
                "periodic": False, "formula_units": 2}
    match = re.fullmatch(r"cscl-(cluster|bulk)-a([\d.]+)-n([123])", name)
    if not match:
        raise ValueError(f"Unknown fixture: {name}")
    kind, lattice, repetitions = match.groups()
    a, n = float(lattice), int(repetitions)
    atoms = [(symbol, [(i + offset) * a, (j + offset) * a, (k + offset) * a])
             for i in range(n) for j in range(n) for k in range(n)
             for symbol, offset in [("Cs", 0), ("Cl", 0.5)]]
    return {"symbols": [atom[0] for atom in atoms],
            "positions": [atom[1] for atom in atoms], "periodic": kind == "bulk",
            "cell": [[n * a if i == j else 0 for j in range(3)] for i in range(3)],
            "formula_units": n**3, "a_angstrom": a}


def write_geometry(case, data):
    if not data["periodic"]:
        name = "geometry.xyz"
        text = f"{len(data['symbols'])}\nFinite CsCl control\n"
        text += "".join(f"{symbol} " + " ".join(f"{x:.15f}" for x in xyz) + "\n"
                        for symbol, xyz in zip(data["symbols"], data["positions"]))
    else:
        name = "POSCAR"
        text = "CsCl\n1.0\n" + "".join(" ".join(map(str, row)) + "\n" for row in data["cell"])
        text += f"Cs Cl\n{data['formula_units']} {data['formula_units']}\nCartesian\n"
        for element in ["Cs", "Cl"]:
            text += "".join(" ".join(f"{x:.15f}" for x in xyz) + "\n"
                            for symbol, xyz in zip(data["symbols"], data["positions"])
                            if symbol == element)
    path = case / name
    path.write_text(text)
    return path


def parse_original(case, data, text, energy_only=False):
    files = list(case.glob("*.engrad"))
    if len(files) != 1 and not energy_only:
        raise ValueError("The original run must produce one gradient file.")
    gradients = None
    if files:
        values = [line.strip() for line in files[0].read_text().splitlines()
                  if line.strip() and not line.lstrip().startswith("#")]
        count = int(values[0])
        if count != len(data["symbols"]):
            raise ValueError("The original gradient has the wrong atom count.")
        gradients = [[float(x) for x in values[2 + 3*i:5 + 3*i]] for i in range(count)]
    if data["periodic"] and gradients is not None:
        # POSCAR groups atoms by element. Restore the shared fixture order.
        grouped = gradients
        indices = [i for element in ["Cs", "Cl"] for i, symbol in enumerate(data["symbols"])
                   if symbol == element]
        gradients = [None] * count
        for i, gradient in zip(indices, grouped):
            gradients[i] = gradient
    scf = text.split("cycle        total energy")[-1].split("electronic energy")[0]
    cycles = re.findall(r"^\s*(\d+)\s+[-+\d.]+\s+[-+\d.Ee]+\s+[-+\d.Ee]+\s*$", scf, re.M)
    gap = re.findall(r"HOMO-LUMO gap\s+([-+\d.Ee]+)\s+eV", text)
    components = {}
    for label in ["core increment energy", "dispersion energy", "electronic energy"]:
        numbers = re.findall(re.escape(label) + r"\s+([-+\d.Ee]+)\s+Eh", text, re.I)
        if numbers:
            components[label.replace(" ", "_") + "_ha"] = float(numbers[-1])
    energies = re.findall(r"total energy\s+([-+\d.Ee]+)\s+Eh", text, re.I)
    return {"energy_ha": float(energies[-1]), "gradient_ha_bohr": gradients,
            "gap_ev": float(gap[-1]) if gap else None,
            "scf_iterations": int(cycles[-1]) if cycles else None,
            "components": components}


def atomli_worker(input_path, output_path):
    import importlib.metadata
    import atomli_tb
    from atomli import Atoms
    from atomli.calculators import XTB

    data = json.loads(input_path.read_text())
    atoms = Atoms(data["symbols"], positions=data["positions"],
                  cell=data.get("cell"), pbc=data["periodic"])
    kwargs = {"method": "gxtb", "device": "cpu", "root_protection": True}
    if data["periodic"]:
        kwargs["gamma_exchange_radii"] = data["radii_angstrom"]
    atoms.calc = XTB(**kwargs)
    started = time.monotonic()
    energy = float(atoms.get_potential_energy())
    gradient = None if data.get("energy_only") else (-atoms.get_forces() * BOHR / EV).tolist()
    result = {"energy_ha": energy / EV, "gradient_ha_bohr": gradient,
              "scf_iterations": atoms.calc.results.get("scf_iterations"),
              "converged": atoms.calc.results.get("converged"),
              "wall_seconds": time.monotonic() - started,
              "versions": {name: importlib.metadata.version(name) for name in ["atomli", "atomli-tb"]},
              "native_binary": atomli_tb.__file__, "native_binary_sha256": digest(atomli_tb.__file__)}
    if data["periodic"] and not data.get("energy_only"):
        result["stress_ev_angstrom3"] = atoms.get_stress(voigt=False).tolist()
    output_path.write_text(json.dumps(result, indent=2) + "\n")


def run_case(name, backend, radii, energy_only=False):
    data = fixture(name)
    data["energy_only"] = energy_only
    if backend == "atomli" and data["periodic"]:
        if radii is None:
            raise ValueError("The AtomLi periodic model requires explicit radii.")
        data["radii_angstrom"] = radii
    case = HERE / name / (backend + ("-energy" if energy_only else ""))
    case.mkdir(parents=True, exist_ok=False)
    input_path = case / "input.json"
    input_path.write_text(json.dumps(data, indent=2) + "\n")
    geometry = write_geometry(case, data)
    reference = json.loads((ROOT / "benchmarks/gxtb-gamma-truncation-20261029/reference-timing.json").read_text())
    units = data["formula_units"]
    # The finite LANL2DZ timing fixture has 20 AOs per CsCl pair.
    seconds = reference["setup_seconds"] * (units / 8)**2
    seconds += 250 * max(reference["cycle_seconds"]) * (20 * units / reference["ao_count"])**3
    timeout = max(2, min(180, math.ceil(seconds)))
    command = ([str(EXE), geometry.name, "--gxtb", "--etemp", "0", "--acc", "0.001",
                "--sp" if energy_only else "--grad", "--norestart", "--verbose"] if backend == "original" else
               [str(PYTHON), str(Path(__file__).resolve()), "worker", str(input_path), str(case / "result.json")])
    env = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
           "DYLD_LIBRARY_PATH": str(EXE.parent.parent / "lib")}
    metadata = {"command": command, "reference": reference,
                "reference_ao_count_estimate": 20 * units, "ao_count_expected": 13 * units,
                "basis": "q-vSZP", "grid": "none", "spin": 0,
                "k_points": "Gamma only" if data["periodic"] else "none",
                "cycle_equivalents": 250, "timeout_seconds": timeout,
                "reference_budget_seconds": seconds, "execution_cap_seconds": 180,
                "input_sha256": digest(input_path), "runner_sha256": digest(__file__),
                "original_binary_sha256": digest(EXE)}
    (case / "budget.json").write_text(json.dumps(metadata, indent=2) + "\n")
    started = time.monotonic()
    with (case / "stdout.log").open("w") as stdout, (case / "stderr.log").open("w") as stderr:
        try:
            result = subprocess.run(command, cwd=case, env=env, stdout=stdout, stderr=stderr, timeout=timeout)
            code = result.returncode
        except subprocess.TimeoutExpired:
            code = 124
    text = (case / "stdout.log").read_text() + "\n" + (case / "stderr.log").read_text()
    metadata.update(exit_code=code, wall_seconds=time.monotonic() - started,
                    normal_termination=code == 0 and (backend == "atomli" or "normal termination of xtb" in text))
    if metadata["normal_termination"] and backend == "original":
        result = parse_original(case, data, text, energy_only)
        result["converged"] = True
        (case / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    (case / "execution.json").write_text(json.dumps(metadata, indent=2) + "\n")
    output = {"case": name, "backend": backend, **{key: metadata[key] for key in ["exit_code", "wall_seconds", "normal_termination"]}}
    if (case / "result.json").exists():
        value = json.loads((case / "result.json").read_text())
        output.update(energy_ha=value["energy_ha"], scf_iterations=value.get("scf_iterations"))
    print(json.dumps(output), flush=True)
    if not metadata["normal_termination"]:
        print(text[-4000:])
        raise SystemExit(code or 1)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "worker":
        atomli_worker(Path(sys.argv[2]), Path(sys.argv[3]))
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("case")
        parser.add_argument("backend", choices=["original", "atomli"])
        parser.add_argument("--radii", type=float, nargs=2)
        parser.add_argument("--energy-only", action="store_true")
        args = parser.parse_args()
        run_case(args.case, args.backend, args.radii, args.energy_only)
