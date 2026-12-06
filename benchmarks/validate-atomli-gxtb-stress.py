#!/usr/bin/env python3
"""Verify a staged or normally imported Atomli g-xTB engine without changing it."""
import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--plugin", type=Path, help="Load this staged extension explicitly")
    selection.add_argument("--installed", action="store_true", help="Use normal installed-package resolution")
    parser.add_argument("--expect-plugin-sha256", help="Reject an unexpected native producer before calculations")
    parser.add_argument("--fixtures", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--d4-reference", type=Path)
    parser.add_argument("--device", choices=("cpu", "gpu"), default="cpu")
    args = parser.parse_args()
    if args.output.exists():
        raise RuntimeError("Refusing to overwrite prior evidence")
    installed_spec = importlib.util.find_spec("atomli_tb")
    installed = Path(installed_spec.origin) if installed_spec else None
    installed_files = [installed] if installed else []
    if installed and installed.suffix == ".py":
        installed_files.extend(sorted(installed.parent.glob("*.so")))
    before = {str(path): digest(path) for path in installed_files}
    if args.plugin is not None:
        spec = importlib.util.spec_from_file_location("atomli_tb", args.plugin)
        if spec is None or spec.loader is None:
            raise ValueError("Cannot load the specified TB extension")
        module = importlib.util.module_from_spec(spec)
        sys.modules["atomli_tb"] = module
        spec.loader.exec_module(module)
    else:
        module = importlib.import_module("atomli_tb")
    from atomli import Atoms
    from atomli.calculators import XTB
    from atomli.calculators._engine import native_binary_module

    native = native_binary_module(module)
    plugin = Path(native.__file__).resolve()
    producer_sha256 = digest(plugin)
    if args.expect_plugin_sha256 is not None and producer_sha256 != args.expect_plugin_sha256:
        raise ValueError(f"TB producer hash mismatch: loaded {plugin} with SHA256 {producer_sha256}")

    data = json.loads(args.fixtures.read_text())
    report = {
        "plugin": str(plugin),
        "plugin_sha256": producer_sha256,
        "loaded_module": native.__file__,
        "plugin_selection": "installed" if args.installed else "staged",
        "expected_plugin_sha256": args.expect_plugin_sha256,
        "installed_plugin": str(installed),
        "installed_plugin_sha256_before": before,
        "fixture_sha256": digest(args.fixtures),
        "device": args.device,
        "precision": "Public XTB default SCF controls; tight-SCF Rust acceptance is separate",
        "phases": {},
        "physical_thermal_admitted": False,
        "probe_source_sha256": digest(__file__),
    }
    def fresh_atoms(phase, scale=1.0):
        atoms = Atoms(**data[phase], pbc=True)
        if scale != 1.0:
            positions = np.asarray(atoms.get_positions()).copy()
            atoms.set_cell(np.asarray(atoms.get_cell()) * scale, scale_atoms=False)
            atoms.set_positions(positions * scale)
        atoms.calc = XTB(method="gxtb", device=args.device)
        return atoms

    for phase in ("liBcc", "graphite", "lic12", "lic6"):
        row = {
            "outcome": "pending",
            "state_policy": "Fresh calculator for center and every independent strained sample",
            "isotropic_strain": [],
        }
        report["phases"][phase] = row
        try:
            atoms = fresh_atoms(phase)
            sigma = np.asarray(atoms.get_stress()).copy()
            force = np.asarray(atoms.get_forces()).copy()
            energy = float(atoms.get_potential_energy())
            free = float(atoms.get_potential_energy(force_consistent=True))
            volume = float(atoms.get_volume())
            if not (np.isfinite(sigma).all() and np.isfinite(force).all()
                    and np.isfinite(energy) and np.isfinite(free)):
                raise ValueError("Nonfinite public energy or derivative")
            try:
                diagnostics = atoms.calc.get_scf_diagnostics()
            except ValueError as error:
                if "SCF diagnostics" not in str(error):
                    raise
                diagnostics = {"unavailable": str(error)}
            row.update({
                "energy_ev": energy,
                "force_consistent_energy_ev": free,
                "stress_ev_a3": sigma.tolist(),
                "forces_ev_a": force.tolist(),
                "scf_diagnostics": diagnostics,
            })
            for h in (1.0e-4, 5.0e-5, 1.25e-5, 6.25e-6):
                sample = {"h": h, "samples": []}
                row["isotropic_strain"].append(sample)
                for sign in (-1, 1):
                    trial = fresh_atoms(phase, 1.0 + sign * h)
                    value = float(trial.get_potential_energy(force_consistent=True))
                    if not np.isfinite(value):
                        raise ValueError(f"Nonfinite strained energy: h={h}, sign={sign}")
                    sample["samples"].append({"sign": sign, "energy_ev": value})
                values = [entry["energy_ev"] for entry in sample["samples"]]
                fd = (values[1] - values[0]) / (2.0 * h * volume)
                trace = float(np.sum(sigma[:3]))
                sample.update({
                    "analytic_trace_ev_a3": trace,
                    "fd_trace_ev_a3": fd,
                    "error_gpa": abs(fd-trace) * 160.2176634,
                })
            row["outcome"] = "computed_default_scf_diagnostic"
            row["fresh_scf_error_gpa"] = row["isotropic_strain"][0]["error_gpa"]
        except Exception as error:
            row["outcome"] = "blocked"
            row["error_type"] = type(error).__name__
            row["error"] = str(error)
        print(json.dumps({"phase": phase, **row}), flush=True)
    if args.d4_reference:
        from atomli.calculators.dftd4 import DFTD4
        reference = json.loads(args.d4_reference.read_text())
        report["d4_public_parity"] = {}
        report["d4_public_parity_passed"] = True
        for phase, expected in reference["phases"].items():
            atoms = Atoms(**data[phase], pbc=True)
            atoms.calc = DFTD4(method="PBE", atm=True)
            stress = np.asarray(atoms.get_stress())
            force = np.asarray(atoms.get_forces())
            energy = float(atoms.get_potential_energy())
            errors = {
                "energy_ev": abs(energy-expected["energy_ev"]),
                "forces_ev_a": float(np.max(np.abs(force-np.asarray(expected["forces_ev_a"])))),
                "stress_ev_a3": float(np.max(np.abs(stress-np.asarray(expected["stress_ev_a3"])))),
            }
            report["d4_public_parity"][phase] = errors
            report["d4_public_parity_passed"] &= (
                bool(np.isfinite(list(errors.values())).all())
                and max(errors.values()) < 1.0e-8
            )
        report["d4_reference_sha256"] = digest(args.d4_reference)
    report["installed_plugin_sha256_after"] = {
        str(path): digest(path) for path in installed_files
    }
    report["installed_plugin_unchanged"] = report["installed_plugin_sha256_after"] == before
    report["completed"] = True
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, default=str))
    assert report["installed_plugin_unchanged"]
    if args.d4_reference:
        assert report["d4_public_parity_passed"], report["d4_public_parity"]


if __name__ == "__main__":
    main()
