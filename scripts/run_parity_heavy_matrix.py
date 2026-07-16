#!/usr/bin/env python3

from __future__ import annotations

import json
import os
import subprocess
import tempfile
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
FORTRAN_BUILD_DIR = ROOT_DIR / "tblite" / "build_debug"
FORTRAN_BIN = FORTRAN_BUILD_DIR / "app" / "tblite"
RUST_BIN = ROOT_DIR / "target" / "debug" / "examples" / "parity_properties"
REPORT_DIR = ROOT_DIR / "reports"
REPORT_FILE = REPORT_DIR / "heavy_parity_matrix.md"

CASES = [
    {
        "label": "LaCl3_gas_phase",
        "input": "tests/parity_systems/LaCl3.xyz",
        "rust_args": [],
        "fortran_args": [],
    },
    {
        "label": "CeCl3_gas_phase_spin_polarized",
        "input": "tests/parity_systems/CeCl3.xyz",
        "rust_args": ["--spin-polarized"],
        "fortran_args": ["--spin-polarized"],
    },
    {
        "label": "LaCl3_crystal_PBC",
        "input": "tests/parity_systems/LaCl3_crystal.poscar",
        "rust_args": [],
        "fortran_args": [],
    },
]


def run(cmd: list[str], *, env: dict[str, str] | None = None) -> None:
    subprocess.run(cmd, cwd=ROOT_DIR, env=env, check=True)


def parse_rust_output(path: Path) -> dict[str, object]:
    values: dict[str, str] = {}
    for line in path.read_text().splitlines():
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip()

    def parse_csv(name: str) -> list[float]:
        raw = values.get(name, "")
        if not raw:
            return []
        return [float(item) for item in raw.split(",") if item]

    return {
        "energy": float(values["total_energy_ha"]),
        "converged": values.get("converged", ""),
        "iterations": values.get("iterations", ""),
        "gradient": parse_csv("gradient_data"),
        "stress": parse_csv("stress_data"),
    }


def summarize_failure(path: Path) -> str:
    lines = [line.strip() for line in path.read_text().splitlines() if line.strip()]
    if not lines:
        return "no diagnostic output"
    for line in reversed(lines):
        if (
            "Error:" in line
            or "Fatal" in line
            or "ERROR STOP" in line
            or "not compatible" in line
        ):
            return line
    return lines[-1]


def max_abs_delta(lhs: list[float], rhs: list[float]) -> float:
    if len(lhs) != len(rhs):
        raise RuntimeError(f"shape mismatch: {len(lhs)} != {len(rhs)}")
    if not lhs:
        return 0.0
    return max(abs(a - b) for a, b in zip(lhs, rhs))


def main() -> int:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    if not FORTRAN_BIN.is_file():
        raise RuntimeError(f"Fortran tblite binary not found: {FORTRAN_BIN}")

    env = os.environ.copy()
    env["RUSTFLAGS"] = "-Awarnings"
    run(
        [
            "cargo",
            "build",
            "-q",
            "-p",
            "tb-cli",
            "--features",
            "parity-tools",
            "--example",
            "parity_properties",
        ],
        env=env,
    )

    if not RUST_BIN.is_file():
        raise RuntimeError(f"Rust parity binary not found: {RUST_BIN}")

    rows: list[str] = []
    notes: list[str] = []
    with tempfile.TemporaryDirectory(prefix="heavy-parity-") as tmp:
        tmp_dir = Path(tmp)
        for case in CASES:
            label = case["label"]
            input_path = ROOT_DIR / case["input"]
            rust_out = tmp_dir / f"{label}_rust.txt"
            fortran_json = tmp_dir / f"{label}_fortran.json"
            fortran_log = tmp_dir / f"{label}_fortran.log"
            fortran_grad = tmp_dir / f"{label}_fortran.grad"

            rust_cmd = [
                str(RUST_BIN),
                str(input_path),
                "--method",
                "gfn2",
                "--guess",
                "sad",
                *case["rust_args"],
            ]
            rust_env = os.environ.copy()
            rust_env["OMP_NUM_THREADS"] = "1"
            with rust_out.open("w") as handle:
                rust_rc = subprocess.run(
                    rust_cmd,
                    cwd=ROOT_DIR,
                    env=rust_env,
                    stdout=handle,
                    stderr=subprocess.STDOUT,
                    check=False,
                ).returncode

            fortran_cmd = [
                str(FORTRAN_BIN),
                "run",
                str(input_path),
                "--method",
                "gfn2",
                "--guess",
                "sad",
                "--json",
                str(fortran_json),
                "--grad",
                str(fortran_grad),
                "-s",
                *case["fortran_args"],
            ]
            fortran_env = os.environ.copy()
            fortran_env["OMP_NUM_THREADS"] = "1"
            fortran_env["DYLD_LIBRARY_PATH"] = str(FORTRAN_BUILD_DIR)
            with fortran_log.open("w") as handle:
                fortran_rc = subprocess.run(
                    fortran_cmd,
                    cwd=ROOT_DIR,
                    env=fortran_env,
                    stdout=handle,
                    stderr=subprocess.STDOUT,
                    check=False,
                ).returncode

            if rust_rc != 0 or fortran_rc != 0:
                rows.append(
                    "| {label} | n/a | n/a | n/a | n/a | n/a | fail | n/a |".format(
                        label=label
                    )
                )
                if rust_rc != 0:
                    notes.append(
                        f"- `{label}` Rust failed: `{summarize_failure(rust_out)}`"
                    )
                if fortran_rc != 0:
                    notes.append(
                        f"- `{label}` Fortran failed: `{summarize_failure(fortran_log)}`"
                    )
                continue

            rust = parse_rust_output(rust_out)
            fortran = json.loads(fortran_json.read_text())
            energy_delta = rust["energy"] - float(fortran["energy"])
            gradient_delta = max_abs_delta(
                rust["gradient"], [float(x) for x in fortran["gradient"]]
            )
            stress_delta = max_abs_delta(
                rust["stress"], [float(x) for x in fortran["virial"]]
            )

            rows.append(
                "| {label} | {rust_energy:.12f} | {fortran_energy:.12f} | {energy_delta:+.12e} | "
                "{grad_delta:.12e} | {stress_delta:.12e} | {converged} | {iterations} |".format(
                    label=label,
                    rust_energy=rust["energy"],
                    fortran_energy=float(fortran["energy"]),
                    energy_delta=energy_delta,
                    grad_delta=gradient_delta,
                    stress_delta=stress_delta,
                    converged=rust["converged"],
                    iterations=rust["iterations"],
                )
            )

    report_lines = [
        "# Heavy Parity Matrix vs Fortran tblite",
        "",
        "Cases:",
        "- `LaCl3.xyz` closed-shell gas phase",
        "- `CeCl3.xyz` spin-polarized singlet gas phase (`--spin-polarized` only; `--unpaired 1` is incompatible with the model electron count)",
        "- `LaCl3_crystal.poscar` heavy periodic closed-shell",
        "",
        "| System | Rust Energy (Ha) | Fortran Energy (Ha) | Delta R-F (Ha) | Max Grad Delta | Max Stress Delta | Rust Converged | Rust Iterations |",
        "| --- | ---: | ---: | ---: | ---: | ---: | :---: | ---: |",
        *rows,
        "",
    ]
    if notes:
        report_lines.extend(["Notes:", *notes, ""])
    else:
        report_lines.extend(
            [
                "Notes:",
                "- All listed heavy parity cases now converge on both Rust and Fortran tblite.",
                "",
            ]
        )
    REPORT_FILE.write_text("\n".join(report_lines))
    print(f"Wrote parity report: {REPORT_FILE}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
