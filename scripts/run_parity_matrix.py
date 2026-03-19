#!/usr/bin/env python3

from __future__ import annotations

import json
import os
import subprocess
import tempfile
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
FIXTURE_DIR = ROOT_DIR / "tests" / "parity_systems"
FORTRAN_SOURCE_DIR = ROOT_DIR / "ref" / "tblite"
FORTRAN_BUILD_DIR = FORTRAN_SOURCE_DIR / "build"
FORTRAN_BIN = FORTRAN_BUILD_DIR / "app" / "tblite"
RUST_BIN = ROOT_DIR / "target" / "debug" / "parity_properties"
REPORT_DIR = ROOT_DIR / "reports"
REPORT_FILE = REPORT_DIR / "parity_matrix.md"

CASE_ARGS = {
    "CeCl3.xyz": {
        "rust": ["--spin-polarized"],
        "fortran": ["--spin-polarized"],
    },
    "Fe3O4_magnetite_primitive.poscar": {
        "rust": ["--unpaired", "4", "--spin-polarized"],
        "fortran": ["--spin", "4", "--spin-polarized"],
    },
    "H.xyz": {
        "rust": ["--unpaired", "1"],
        "fortran": ["--spin", "1"],
    },
    "H2O_plus.xyz": {
        "rust": ["--charge=1", "--unpaired", "1", "--spin-polarized"],
        "fortran": ["--charge", "1", "--spin", "1", "--spin-polarized"],
    },
    "NH4_plus.xyz": {
        "rust": ["--charge=1"],
        "fortran": ["--charge", "1"],
    },
    "I9_minus.xyz": {
        "rust": ["--charge=-1"],
        "fortran": ["--charge", "-1"],
    },
    "NO3_minus.xyz": {
        "rust": ["--charge=-1"],
        "fortran": ["--charge", "-1"],
    },
}


def run(cmd: list[str], *, env: dict[str, str] | None = None) -> None:
    subprocess.run(cmd, cwd=ROOT_DIR, env=env, check=True)


def ensure_fortran_binary() -> None:
    if FORTRAN_BIN.is_file():
        return
    if not FORTRAN_SOURCE_DIR.is_dir():
        raise RuntimeError(f"Fortran tblite source directory not found: {FORTRAN_SOURCE_DIR}")

    cache_file = FORTRAN_BUILD_DIR / "CMakeCache.txt"
    if not cache_file.is_file():
        run(["cmake", "-S", str(FORTRAN_SOURCE_DIR), "-B", str(FORTRAN_BUILD_DIR), "-G", "Ninja"])
    run(["cmake", "--build", str(FORTRAN_BUILD_DIR), "--target", "tblite"])

    if not FORTRAN_BIN.is_file():
        raise RuntimeError(f"Fortran tblite binary not found after build: {FORTRAN_BIN}")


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
        if "Error:" in line or "Fatal" in line or "ERROR STOP" in line or "not compatible" in line:
            return line
    return lines[-1]


def max_abs_delta(lhs: list[float], rhs: list[float]) -> float:
    if len(lhs) != len(rhs):
        raise RuntimeError(f"shape mismatch: {len(lhs)} != {len(rhs)}")
    if not lhs:
        return 0.0
    return max(abs(a - b) for a, b in zip(lhs, rhs))


def discover_cases() -> list[Path]:
    return sorted(
        [path for path in FIXTURE_DIR.iterdir() if path.is_file()],
        key=lambda path: path.name,
    )


def main() -> int:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    ensure_fortran_binary()

    env = os.environ.copy()
    env["RUSTFLAGS"] = "-Awarnings"
    run(["cargo", "build", "-q", "-p", "ctb", "--bin", "parity_properties"], env=env)

    if not RUST_BIN.is_file():
        raise RuntimeError(f"Rust parity binary not found: {RUST_BIN}")

    rows: list[str] = []
    notes: list[str] = []
    with tempfile.TemporaryDirectory(prefix="parity-matrix-") as tmp:
        tmp_dir = Path(tmp)
        for input_path in discover_cases():
            case_name = input_path.name
            case_args = CASE_ARGS.get(case_name, {"rust": [], "fortran": []})
            rust_out = tmp_dir / f"{case_name}.rust.txt"
            fortran_json = tmp_dir / f"{case_name}.fortran.json"
            fortran_log = tmp_dir / f"{case_name}.fortran.log"
            fortran_grad = tmp_dir / f"{case_name}.fortran.grad"

            rust_cmd = [
                str(RUST_BIN),
                str(input_path),
                "--method",
                "gfn2",
                "--guess",
                "sad",
                *case_args["rust"],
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
                *case_args["fortran"],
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
                if rust_rc != 0 and fortran_rc != 0:
                    status = "both_failed"
                elif rust_rc != 0:
                    status = "rust_failed"
                else:
                    status = "reference_failed"
                rows.append(
                    f"| `{case_name}` | n/a | n/a | n/a | {status} | n/a | n/a |"
                )
                if rust_rc != 0:
                    notes.append(f"- `{case_name}` Rust failed: `{summarize_failure(rust_out)}`")
                if fortran_rc != 0:
                    notes.append(
                        f"- `{case_name}` Fortran failed: `{summarize_failure(fortran_log)}`"
                    )
                continue

            rust = parse_rust_output(rust_out)
            fortran = json.loads(fortran_json.read_text())
            energy_delta = rust["energy"] - float(fortran["energy"])
            gradient_delta = max_abs_delta(
                rust["gradient"], [float(value) for value in fortran["gradient"]]
            )
            stress_delta = max_abs_delta(
                rust["stress"], [float(value) for value in fortran["virial"]]
            )
            status = "ok" if str(rust["converged"]).lower() == "true" else "rust_not_converged"

            rows.append(
                "| {case} | {energy_delta:+.12e} | {gradient_delta:.12e} | {stress_delta:.12e} | "
                "{status} | {converged} | {iterations} |".format(
                    case=case_name,
                    energy_delta=energy_delta,
                    gradient_delta=gradient_delta,
                    stress_delta=stress_delta,
                    status=status,
                    converged=rust["converged"],
                    iterations=rust["iterations"],
                )
            )

    report_lines = [
        "# Production-Path Parity Matrix vs Fortran tblite",
        "",
        "Reference:",
        "- Rust: `target/debug/parity_properties`",
        f"- Fortran: `{FORTRAN_BIN.relative_to(ROOT_DIR)} run --json --grad -s`",
        "- Threads: `OMP_NUM_THREADS=1` on both sides",
        "- Scope: current `tblite run` production path only; current upstream xTB parametrizations do not instantiate `g` shells",
        "- `g`-shell recurrence parity is validated separately in direct integral helper tests against the Fortran source",
        "",
        "| Fixture | Energy Delta (Ha) | Max Force Delta | Max Stress Delta | Status | Rust Converged | Rust Iterations |",
        "| --- | ---: | ---: | ---: | --- | :---: | ---: |",
        *rows,
        "",
    ]
    if notes:
        report_lines.extend(["Notes:", *notes, ""])

    REPORT_FILE.write_text("\n".join(report_lines))
    print(f"Wrote parity report: {REPORT_FILE}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
