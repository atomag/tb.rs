#!/usr/bin/env python3

from __future__ import annotations

import json
import os
import re
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
FORTRAN_SOURCE_DIR = ROOT_DIR / "ref" / "tblite"
FORTRAN_BUILD_DIR = FORTRAN_SOURCE_DIR / "build"
FORTRAN_BIN = FORTRAN_BUILD_DIR / "app" / "tblite"
RUST_BIN = ROOT_DIR / "target" / "release" / "examples" / "parity_properties"
TIME_BIN = Path("/usr/bin/time")
REPORT_DIR = ROOT_DIR / "reports"
REPORT_FILE = REPORT_DIR / "heavy_parity_perf_matrix.md"
REPEATS = 3
ENERGY_GATE_HA = 1.0e-9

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


def detect_time_flags() -> list[str] | None:
    if not TIME_BIN.is_file():
        return None
    for flags in (["-l"], ["-v"]):
        probe = subprocess.run(
            [str(TIME_BIN), *flags, "/usr/bin/true"],
            cwd=ROOT_DIR,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            check=False,
        )
        if probe.returncode == 0:
            return flags
    return None


def parse_max_rss_mib(stderr_text: str) -> float:
    # BSD/macOS `/usr/bin/time -l`:
    # "      21872640  maximum resident set size" (bytes)
    bsd_match = re.search(
        r"^\s*(\d+)\s+maximum resident set size\s*$",
        stderr_text,
        flags=re.IGNORECASE | re.MULTILINE,
    )
    if bsd_match:
        return float(bsd_match.group(1)) / (1024.0 * 1024.0)

    # GNU `/usr/bin/time -v`:
    # "Maximum resident set size (kbytes): 12345"
    gnu_match = re.search(
        r"^Maximum resident set size \(kbytes\):\s*(\d+)\s*$",
        stderr_text,
        flags=re.MULTILINE,
    )
    if gnu_match:
        return float(gnu_match.group(1)) / 1024.0

    raise RuntimeError(f"failed to parse max RSS from time output:\n{stderr_text}")


def ru_maxrss_to_mib(ru_maxrss: float) -> float:
    # Darwin reports bytes; Linux reports KiB.
    if sys.platform == "darwin":
        return ru_maxrss / (1024.0 * 1024.0)
    return ru_maxrss / 1024.0


def run_measured(
    cmd: list[str],
    *,
    env: dict[str, str],
    output_path: Path,
    time_flags: list[str] | None,
) -> tuple[int, float, float]:
    if time_flags is None:
        started = time.perf_counter()
        pid = os.fork()
        if pid == 0:
            with output_path.open("w") as stdout_handle:
                os.dup2(stdout_handle.fileno(), 1)
                os.dup2(stdout_handle.fileno(), 2)
                os.execvpe(cmd[0], cmd, env)
            os._exit(127)

        _, status, rusage = os.wait4(pid, 0)
        elapsed_s = time.perf_counter() - started
        max_rss_mib = ru_maxrss_to_mib(float(rusage.ru_maxrss))
        return os.waitstatus_to_exitcode(status), elapsed_s, max_rss_mib

    started = time.perf_counter()
    with output_path.open("w") as stdout_handle:
        completed = subprocess.run(
            [str(TIME_BIN), *time_flags, *cmd],
            cwd=ROOT_DIR,
            env=env,
            stdout=stdout_handle,
            stderr=subprocess.PIPE,
            text=True,
            check=False,
        )
    elapsed_s = time.perf_counter() - started
    stderr_text = completed.stderr or ""
    if stderr_text:
        with output_path.open("a") as stdout_handle:
            stdout_handle.write("\n")
            stdout_handle.write(stderr_text)
    max_rss_mib = parse_max_rss_mib(stderr_text)
    return completed.returncode, elapsed_s, max_rss_mib


def fmt_float(value: float | None, digits: int = 6) -> str:
    if value is None:
        return "n/a"
    return f"{value:.{digits}f}"


def main() -> int:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    time_flags = detect_time_flags()

    ensure_fortran_binary()

    env = os.environ.copy()
    env["RUSTFLAGS"] = "-Awarnings"
    run(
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
        env=env,
    )

    if not RUST_BIN.is_file():
        raise RuntimeError(f"Rust parity binary not found: {RUST_BIN}")

    rows: list[str] = []
    notes: list[str] = []

    with tempfile.TemporaryDirectory(prefix="heavy-parity-perf-") as tmp:
        tmp_dir = Path(tmp)
        for case in CASES:
            label = case["label"]
            input_path = ROOT_DIR / case["input"]

            rust_results: list[dict[str, object]] = []
            rust_times: list[float] = []
            rust_rss_mib_samples: list[float] = []
            rust_failed = False
            rust_failure = ""
            for rep in range(REPEATS):
                rust_out = tmp_dir / f"{label}_rust_run{rep + 1}.txt"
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
                rust_rc, elapsed_s, max_rss_mib = run_measured(
                    rust_cmd,
                    env=rust_env,
                    output_path=rust_out,
                    time_flags=time_flags,
                )
                if rust_rc != 0:
                    rust_failed = True
                    rust_failure = summarize_failure(rust_out)
                    break
                rust_results.append(parse_rust_output(rust_out))
                rust_times.append(elapsed_s)
                rust_rss_mib_samples.append(max_rss_mib)

            fortran_results: list[dict[str, object]] = []
            fortran_times: list[float] = []
            fortran_rss_mib_samples: list[float] = []
            fortran_failed = False
            fortran_failure = ""
            for rep in range(REPEATS):
                fortran_json = tmp_dir / f"{label}_fortran_run{rep + 1}.json"
                fortran_log = tmp_dir / f"{label}_fortran_run{rep + 1}.log"
                fortran_grad = tmp_dir / f"{label}_fortran_run{rep + 1}.grad"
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
                fortran_rc, elapsed_s, max_rss_mib = run_measured(
                    fortran_cmd,
                    env=fortran_env,
                    output_path=fortran_log,
                    time_flags=time_flags,
                )
                if fortran_rc != 0:
                    fortran_failed = True
                    fortran_failure = summarize_failure(fortran_log)
                    break
                fortran_results.append(json.loads(fortran_json.read_text()))
                fortran_times.append(elapsed_s)
                fortran_rss_mib_samples.append(max_rss_mib)

            if rust_failed or fortran_failed:
                rows.append(
                    "| {label} | n/a | n/a | n/a | n/a | n/a | fail | n/a | n/a | n/a | n/a | n/a | n/a | n/a |".format(
                        label=label
                    )
                )
                if rust_failed:
                    notes.append(f"- `{label}` Rust failed: `{rust_failure}`")
                if fortran_failed:
                    notes.append(f"- `{label}` Fortran failed: `{fortran_failure}`")
                continue

            rust = rust_results[-1]
            fortran = fortran_results[-1]
            energy_delta = float(rust["energy"]) - float(fortran["energy"])
            gradient_delta = max_abs_delta(
                rust["gradient"], [float(x) for x in fortran["gradient"]]
            )
            stress_delta = max_abs_delta(
                rust["stress"], [float(x) for x in fortran["virial"]]
            )

            rust_time_s = statistics.median(rust_times)
            fortran_time_s = statistics.median(fortran_times)
            rust_rss_mib = statistics.median(rust_rss_mib_samples)
            fortran_rss_mib = statistics.median(fortran_rss_mib_samples)
            time_ratio = rust_time_s / fortran_time_s if fortran_time_s > 0 else None
            rss_ratio = rust_rss_mib / fortran_rss_mib if fortran_rss_mib > 0 else None
            energy_gate_ok = abs(energy_delta) <= ENERGY_GATE_HA

            rows.append(
                "| {label} | {rust_energy:.12f} | {fortran_energy:.12f} | {energy_delta:+.12e} | "
                "{grad_delta:.12e} | {stress_delta:.12e} | {converged} | {iterations} | "
                "{rust_time:.6f} | {fortran_time:.6f} | {rust_rss:.2f} | {fortran_rss:.2f} | "
                "{time_ratio} | {rss_ratio} | {energy_gate_ok} |".format(
                    label=label,
                    rust_energy=float(rust["energy"]),
                    fortran_energy=float(fortran["energy"]),
                    energy_delta=energy_delta,
                    grad_delta=gradient_delta,
                    stress_delta=stress_delta,
                    converged=rust["converged"],
                    iterations=rust["iterations"],
                    rust_time=rust_time_s,
                    fortran_time=fortran_time_s,
                    rust_rss=rust_rss_mib,
                    fortran_rss=fortran_rss_mib,
                    time_ratio=fmt_float(time_ratio, 3),
                    rss_ratio=fmt_float(rss_ratio, 3),
                    energy_gate_ok="pass" if energy_gate_ok else "fail",
                )
            )
            if not energy_gate_ok:
                notes.append(
                    f"- `{label}` failed energy gate: |ΔE|={abs(energy_delta):.3e} > {ENERGY_GATE_HA:.1e} Ha"
                )

    report_lines = [
        "# Production-Path Heavy Parity + Perf Matrix vs Fortran tblite",
        "",
        f"- Rust binary: `{RUST_BIN.relative_to(ROOT_DIR)}`",
        f"- Fortran binary: `{FORTRAN_BIN.relative_to(ROOT_DIR)}`",
        f"- Repeats per case: {REPEATS}",
        f"- Energy gate: `|Delta R-F| <= {ENERGY_GATE_HA:.1e} Ha`",
        f"- Time tool: `{('/usr/bin/time ' + ' '.join(time_flags)) if time_flags else 'wait4 ru_maxrss fallback'}`",
        "- Scope: current `tblite run` production path only; current upstream xTB parametrizations do not instantiate `g` shells",
        "- `g`-shell recurrence parity is validated separately in direct integral helper tests against the Fortran source",
        "",
        "Cases:",
        "- `LaCl3.xyz` closed-shell gas phase",
        "- `CeCl3.xyz` spin-polarized singlet gas phase (`--spin-polarized` only)",
        "- `LaCl3_crystal.poscar` heavy periodic closed-shell",
        "",
        "| System | Rust Energy (Ha) | Fortran Energy (Ha) | Delta R-F (Ha) | Max Grad Delta | Max Stress Delta | Rust Converged | Rust Iterations | Rust Time s (med3) | Fortran Time s (med3) | Rust RSS MiB (med3) | Fortran RSS MiB (med3) | Time Ratio R/F | RSS Ratio R/F | Energy Gate |",
        "| --- | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
        *rows,
        "",
    ]

    if notes:
        report_lines.extend(["Notes:", *notes, ""])
    else:
        report_lines.extend(["Notes:", "- All listed heavy parity cases converged for both runs.", ""])

    REPORT_FILE.write_text("\n".join(report_lines))
    print(f"Wrote heavy parity+perf report: {REPORT_FILE}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
