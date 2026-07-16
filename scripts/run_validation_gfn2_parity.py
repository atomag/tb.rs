#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import tempfile
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
VALIDATION_DIR = ROOT_DIR / "ref" / "tblite" / "test" / "validation"
FORTRAN_BUILD_DIR = ROOT_DIR / "ref" / "tblite" / "build"
RUST_BIN = ROOT_DIR / "target" / "release" / "examples" / "parity_properties"
DEFAULT_OUTPUT = ROOT_DIR / "reports" / "parity_tblite_validation_gfn2_current_fortran.md"
BOHR_PER_ANGSTROM = 1.889_726_124_620_440_4


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run upstream tblite validation GFN2 cases against current Fortran tblite."
    )
    parser.add_argument(
        "--cases",
        nargs="*",
        default=[],
        help="Optional validation directory names, e.g. 10_nenacl.",
    )
    parser.add_argument(
        "--output",
        default=str(DEFAULT_OUTPUT),
        help=f"Markdown output path (default: {DEFAULT_OUTPUT})",
    )
    parser.add_argument(
        "--fail-tol-per-atom",
        type=float,
        default=1.0e-8,
        help="Per-atom parity gate for energy, gradient, and virial deltas.",
    )
    parser.add_argument(
        "--fortran-build-dir",
        default=str(FORTRAN_BUILD_DIR),
        help=f"Fortran tblite build directory (default: {FORTRAN_BUILD_DIR})",
    )
    return parser.parse_args()


def ensure_rust_binary() -> None:
    env = os.environ.copy()
    env["RUSTFLAGS"] = "-Awarnings"
    subprocess.run(
        [
            "cargo",
            "build",
            "-q",
            "-p",
            "tb-cli",
            "--release",
            "--features",
            "parity-tools",
            "--example",
            "parity_properties",
        ],
        cwd=ROOT_DIR,
        env=env,
        check=True,
    )
    if not RUST_BIN.is_file():
        raise RuntimeError(f"Rust parity binary not found: {RUST_BIN}")


def discover_cases(selected: list[str]) -> list[Path]:
    if selected:
        return [VALIDATION_DIR / name for name in selected]
    return sorted(path for path in VALIDATION_DIR.iterdir() if (path / "coord").is_file())


def convert_coord_to_xyz(coord: Path, xyz: Path) -> int:
    atoms: list[tuple[str, float, float, float]] = []
    in_coord = False

    for raw in coord.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.lower() == "$coord":
            in_coord = True
            continue
        if line.startswith("$"):
            if in_coord:
                break
            continue
        if not in_coord:
            continue

        fields = line.split()
        if len(fields) < 4:
            raise RuntimeError(f"invalid coord atom line in {coord}: {raw}")
        atoms.append(
            (
                fields[3],
                float(fields[0]) / BOHR_PER_ANGSTROM,
                float(fields[1]) / BOHR_PER_ANGSTROM,
                float(fields[2]) / BOHR_PER_ANGSTROM,
            )
        )

    lines = [str(len(atoms)), f"converted from {coord} (Bohr coord -> Angstrom XYZ)"]
    lines.extend(f"{sym} {x:.16e} {y:.16e} {z:.16e}" for sym, x, y, z in atoms)
    xyz.write_text("\n".join(lines) + "\n")
    return len(atoms)


def charge_args(case_name: str, *, rust: bool) -> list[str]:
    if "+" in case_name:
        return ["--charge=1"] if rust else ["--charge", "1"]
    if "-" in case_name:
        return ["--charge=-1"] if rust else ["--charge", "-1"]
    return []


def parse_rust_output(path: Path) -> dict[str, object]:
    values: dict[str, str] = {}
    for line in path.read_text().splitlines():
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip()

    def parse_csv(name: str) -> list[float]:
        raw = values.get(name, "")
        return [float(item) for item in raw.split(",") if item]

    return {
        "energy": float(values["total_energy_ha"]),
        "converged": values.get("converged", "").lower() == "true",
        "iterations": int(values.get("iterations", "0") or 0),
        "gradient": parse_csv("gradient_data"),
        "stress": parse_csv("stress_data"),
    }


def max_abs_delta(lhs: list[float], rhs: list[float]) -> float:
    if len(lhs) != len(rhs):
        return math.nan
    return max((abs(a - b) for a, b in zip(lhs, rhs)), default=0.0)


def summarize_failure(path: Path) -> str:
    lines = [line.strip() for line in path.read_text().splitlines() if line.strip()]
    return " | ".join(lines[-5:]) if lines else "no diagnostic output"


def main() -> int:
    args = parse_args()
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fortran_bin = Path(args.fortran_build_dir) / "app" / "tblite"
    if not fortran_bin.is_file():
        raise RuntimeError(f"Fortran tblite binary not found: {fortran_bin}")
    ensure_rust_binary()

    rows: list[str] = []
    notes: list[str] = []
    had_failures = False

    with tempfile.TemporaryDirectory(prefix="validation-gfn2-parity-") as tmp:
        tmp_dir = Path(tmp)
        env = os.environ.copy()
        env["OMP_NUM_THREADS"] = "1"
        env["DYLD_LIBRARY_PATH"] = str(Path(args.fortran_build_dir))

        for case in discover_cases(args.cases):
            label = case.name
            coord = case / "coord"
            if not coord.is_file():
                had_failures = True
                rows.append(f"| `{label}` | n/a | n/a | n/a | n/a | n/a | n/a | n/a | fail |")
                notes.append(f"- `{label}` missing validation coord file: `{coord}`")
                continue

            xyz = tmp_dir / f"{label}.xyz"
            nat = convert_coord_to_xyz(coord, xyz)

            rust_log = tmp_dir / f"{label}.rust.txt"
            rust_cmd = [
                str(RUST_BIN),
                str(xyz),
                "--method",
                "gfn2",
                "--guess",
                "sad",
                *charge_args(label, rust=True),
            ]
            rust_run = subprocess.run(
                rust_cmd,
                cwd=ROOT_DIR,
                env=env,
                stdout=rust_log.open("w"),
                stderr=subprocess.STDOUT,
                text=True,
            )

            fortran_json = tmp_dir / f"{label}.fortran.json"
            fortran_grad = tmp_dir / f"{label}.fortran.grad"
            fortran_log = tmp_dir / f"{label}.fortran.log"
            fortran_cmd = [
                str(fortran_bin),
                "run",
                str(coord),
                "--no-restart",
                "--method",
                "gfn2",
                "--guess",
                "sad",
                "--json",
                str(fortran_json),
                "--grad",
                str(fortran_grad),
                "-s",
                *charge_args(label, rust=False),
            ]
            fortran_run = subprocess.run(
                fortran_cmd,
                cwd=ROOT_DIR,
                env=env,
                stdout=fortran_log.open("w"),
                stderr=subprocess.STDOUT,
                text=True,
            )

            if rust_run.returncode != 0 or fortran_run.returncode != 0:
                had_failures = True
                rows.append(f"| `{label}` | {nat} | n/a | n/a | n/a | n/a | n/a | n/a | fail |")
                if rust_run.returncode != 0:
                    notes.append(f"- `{label}` Rust failed: `{summarize_failure(rust_log)}`")
                if fortran_run.returncode != 0:
                    notes.append(
                        f"- `{label}` Fortran failed: `{summarize_failure(fortran_log)}`"
                    )
                continue

            rust = parse_rust_output(rust_log)
            fortran = json.loads(fortran_json.read_text())
            fortran_gradient = [float(x) for x in fortran.get("gradient", [])]
            fortran_stress = [float(x) for x in fortran.get("virial", [])]
            rust_gradient = [float(x) for x in rust["gradient"]]
            rust_stress = [float(x) for x in rust["stress"]]

            energy_delta = float(rust["energy"]) - float(fortran["energy"])
            force_delta = max_abs_delta(rust_gradient, fortran_gradient)
            stress_delta = max_abs_delta(rust_stress, fortran_stress)
            energy_per_atom = abs(energy_delta) / max(1, nat)
            force_per_atom = force_delta / max(1, nat)
            stress_per_atom = stress_delta / max(1, nat)
            converged = bool(rust["converged"])

            parity_fail = (
                math.isnan(force_per_atom)
                or math.isnan(stress_per_atom)
                or energy_per_atom > args.fail_tol_per_atom
                or force_per_atom > args.fail_tol_per_atom
                or stress_per_atom > args.fail_tol_per_atom
            )
            status = "pass" if converged and not parity_fail else "fail"
            if status == "fail":
                had_failures = True
                notes.append(
                    f"- `{label}` failed per-atom gate {args.fail_tol_per_atom:.1e}: "
                    f"|ΔE|/atom={energy_per_atom:.3e}, max|ΔF|/atom={force_per_atom:.3e}, "
                    f"max|Δσ|/atom={stress_per_atom:.3e}; converged={converged}"
                )

            rows.append(
                f"| `{label}` | {nat} | {energy_delta:.12e} | {force_delta:.12e} | "
                f"{stress_delta:.12e} | {int(rust['iterations'])} | "
                f"{str(converged).lower()} | {status} |"
            )

    report = [
        "# Upstream tblite Validation GFN2 Parity vs Current Fortran",
        "",
        f"- Rust binary: `{RUST_BIN.relative_to(ROOT_DIR)}`",
        f"- Fortran binary: `{fortran_bin.relative_to(ROOT_DIR)} run --no-restart --method gfn2 --guess sad --json --grad -s`",
        "- Cases: `ref/tblite/test/validation/*/coord` unless `--cases` is supplied.",
        "- Geometry handling: Fortran reads Turbomole `coord` directly; Rust receives equivalent temporary XYZ Angstrom coordinates.",
        f"- Per-atom fail tolerance: `{args.fail_tol_per_atom:.1e}`",
        "- Threads: `OMP_NUM_THREADS=1` on both sides.",
        "",
        "| Case | Nat | ΔE (Ha) | max|ΔF| | max|Δσ| | Rust Iterations | Rust Converged | Status |",
        "| --- | ---: | ---: | ---: | ---: | ---: | :---: | --- |",
        *rows,
        "",
    ]
    if notes:
        report.extend(["Notes:", *notes, ""])

    output_path.write_text("\n".join(report))
    print(f"Wrote validation parity report: {output_path}")
    return 1 if had_failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
