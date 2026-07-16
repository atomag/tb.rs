#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import math
import os
import re
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from parity_case_args import fortran_args_for, parity_properties_rust_args_for


ROOT_DIR = Path(__file__).resolve().parents[1]
FIXTURE_DIR = ROOT_DIR / "tests" / "parity_systems"
FORTRAN_SOURCE_DIR = ROOT_DIR / "ref" / "tblite"
DEFAULT_FORTRAN_BUILD_DIR = FORTRAN_SOURCE_DIR / "build"
RUST_BIN = ROOT_DIR / "target" / "release" / "examples" / "parity_properties"
TIME_BIN = Path("/usr/bin/time")
REPORT_DIR = ROOT_DIR / "reports"
DEFAULT_REPORT_FILE = REPORT_DIR / "parity_matrix.md"
DEFAULT_REPEATS = 3
DEFAULT_FAIL_TOL_PER_ATOM = 1.0e-8


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run merged parity+timing matrix against Fortran tblite for all parity fixtures."
        )
    )
    parser.add_argument(
        "--cases",
        nargs="*",
        default=[],
        help="Optional fixture basenames under tests/parity_systems/ (default: all .xyz/.poscar).",
    )
    parser.add_argument(
        "--extra-inputs",
        nargs="*",
        default=[],
        help="Additional structure files to run outside tests/parity_systems/.",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=DEFAULT_REPEATS,
        help=f"Timing repeats per case (default: {DEFAULT_REPEATS}).",
    )
    parser.add_argument(
        "--fail-tol-per-atom",
        type=float,
        default=DEFAULT_FAIL_TOL_PER_ATOM,
        help=f"Per-atom fail threshold for parity metrics (default: {DEFAULT_FAIL_TOL_PER_ATOM:g}).",
    )
    parser.add_argument(
        "--output",
        default=str(DEFAULT_REPORT_FILE),
        help=f"Markdown output path (default: {DEFAULT_REPORT_FILE}).",
    )
    parser.add_argument(
        "--fortran-build-dir",
        default=str(DEFAULT_FORTRAN_BUILD_DIR),
        help=f"Fortran tblite build directory (default: {DEFAULT_FORTRAN_BUILD_DIR}).",
    )
    parser.add_argument(
        "--rebuild-fortran",
        action="store_true",
        help="Rebuild Fortran tblite binary before running.",
    )
    return parser.parse_args()


def run(cmd: list[str], *, cwd: Path = ROOT_DIR, env: dict[str, str] | None = None) -> None:
    subprocess.run(cmd, cwd=cwd, env=env, check=True)


def ensure_fortran_binary(build_dir: Path, *, rebuild: bool) -> Path:
    fortran_bin = build_dir / "app" / "tblite"
    if fortran_bin.is_file() and not rebuild:
        return fortran_bin
    if not FORTRAN_SOURCE_DIR.is_dir():
        raise RuntimeError(f"Fortran tblite source directory not found: {FORTRAN_SOURCE_DIR}")

    cache_file = build_dir / "CMakeCache.txt"
    if not cache_file.is_file():
        run(["cmake", "-S", str(FORTRAN_SOURCE_DIR), "-B", str(build_dir), "-G", "Ninja"])
    run(["cmake", "--build", str(build_dir), "--target", "tblite"])

    if not fortran_bin.is_file():
        raise RuntimeError(f"Fortran tblite binary not found after build: {fortran_bin}")
    return fortran_bin


def ensure_rust_binary() -> None:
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
        raise RuntimeError(f"Rust parity binary not found after build: {RUST_BIN}")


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
    bsd_match = re.search(
        r"^\s*(\d+)\s+maximum resident set size\s*$",
        stderr_text,
        flags=re.IGNORECASE | re.MULTILINE,
    )
    if bsd_match:
        return float(bsd_match.group(1)) / (1024.0 * 1024.0)

    gnu_match = re.search(
        r"^Maximum resident set size \(kbytes\):\s*(\d+)\s*$",
        stderr_text,
        flags=re.MULTILINE,
    )
    if gnu_match:
        return float(gnu_match.group(1)) / 1024.0

    raise RuntimeError(f"failed to parse max RSS from time output:\n{stderr_text}")


def ru_maxrss_to_mib(ru_maxrss: float) -> float:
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


def summarize_failure(path: Path) -> str:
    lines = [line.strip() for line in path.read_text().splitlines() if line.strip()]
    if not lines:
        return "no diagnostic output"
    for line in reversed(lines):
        if "Error:" in line or "Fatal" in line or "ERROR STOP" in line or "not compatible" in line:
            return line
    return lines[-1]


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
        "converged": str(values.get("converged", "")).lower() == "true",
        "iterations": int(values.get("iterations", "0") or 0),
        "gradient": parse_csv("gradient_data"),
        "stress": parse_csv("stress_data"),
    }


def max_abs_delta(lhs: list[float], rhs: list[float]) -> float:
    if len(lhs) != len(rhs):
        return math.nan
    if not lhs:
        return 0.0
    return max(abs(a - b) for a, b in zip(lhs, rhs))


def discover_cases(selected: list[str], extra_inputs: list[str]) -> list[Path]:
    if selected:
        cases = [FIXTURE_DIR / case for case in selected]
    else:
        cases = sorted(
            path
            for path in FIXTURE_DIR.iterdir()
            if path.is_file() and path.suffix.lower() in {".xyz", ".poscar"}
        )
    cases.extend(Path(path) if Path(path).is_absolute() else ROOT_DIR / path for path in extra_inputs)
    return cases


def display_label(path: Path) -> str:
    if path.parent == FIXTURE_DIR:
        return path.name
    try:
        return path.relative_to(ROOT_DIR).as_posix()
    except ValueError:
        return str(path)


def config_label(path: Path) -> str:
    return path.name


def fmt_float(value: float | None, digits: int = 6) -> str:
    if value is None or math.isnan(value):
        return "n/a"
    return f"{value:.{digits}f}"


def fmt_sci(value: float | None) -> str:
    if value is None or math.isnan(value):
        return "n/a"
    return f"{value:.12e}"


def main() -> int:
    args = parse_args()
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    build_dir = Path(args.fortran_build_dir)
    fortran_bin = ensure_fortran_binary(build_dir, rebuild=args.rebuild_fortran)
    ensure_rust_binary()
    time_flags = detect_time_flags()
    cases = discover_cases(args.cases, args.extra_inputs)

    rows: list[str] = []
    notes: list[str] = []
    had_failures = False

    with tempfile.TemporaryDirectory(prefix="parity-matrix-") as tmp:
        tmp_dir = Path(tmp)
        for case in cases:
            label = display_label(case)
            if not case.is_file():
                had_failures = True
                rows.append(
                    f"| {label} | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | fail |"
                )
                notes.append(f"- `{label}` fixture not found: `{case}`")
                continue

            rust_case_args = parity_properties_rust_args_for(config_label(case))
            fortran_case_args = fortran_args_for(config_label(case))

            rust_results: list[dict[str, object]] = []
            rust_times: list[float] = []
            rust_rss: list[float] = []
            rust_failed = False
            rust_failure = ""
            for rep in range(args.repeats):
                rust_out = tmp_dir / f"{case.name}.rust.{rep}.txt"
                rust_cmd = [
                    str(RUST_BIN),
                    str(case),
                    "--method",
                    "gfn2",
                    "--guess",
                    "sad",
                    *rust_case_args,
                ]
                rust_env = os.environ.copy()
                rust_env["OMP_NUM_THREADS"] = "1"
                rc, elapsed_s, max_rss_mib = run_measured(
                    rust_cmd, env=rust_env, output_path=rust_out, time_flags=time_flags
                )
                if rc != 0:
                    rust_failed = True
                    rust_failure = summarize_failure(rust_out)
                    break
                rust_results.append(parse_rust_output(rust_out))
                rust_times.append(elapsed_s)
                rust_rss.append(max_rss_mib)

            fortran_results: list[dict[str, object]] = []
            fortran_times: list[float] = []
            fortran_rss: list[float] = []
            fortran_failed = False
            fortran_failure = ""
            for rep in range(args.repeats):
                fortran_json = tmp_dir / f"{case.name}.fortran.{rep}.json"
                fortran_grad = tmp_dir / f"{case.name}.fortran.{rep}.grad"
                fortran_log = tmp_dir / f"{case.name}.fortran.{rep}.log"
                fortran_cmd = [
                    str(fortran_bin),
                    "run",
                    str(case),
                    "--method",
                    "gfn2",
                    "--guess",
                    "sad",
                    "--json",
                    str(fortran_json),
                    "--grad",
                    str(fortran_grad),
                    "-s",
                    *fortran_case_args,
                ]
                fortran_env = os.environ.copy()
                fortran_env["OMP_NUM_THREADS"] = "1"
                fortran_env["DYLD_LIBRARY_PATH"] = str(build_dir)
                rc, elapsed_s, max_rss_mib = run_measured(
                    fortran_cmd, env=fortran_env, output_path=fortran_log, time_flags=time_flags
                )
                if rc != 0:
                    fortran_failed = True
                    fortran_failure = summarize_failure(fortran_log)
                    break
                fortran_results.append(json.loads(fortran_json.read_text()))
                fortran_times.append(elapsed_s)
                fortran_rss.append(max_rss_mib)

            if rust_failed or fortran_failed:
                had_failures = True
                rows.append(
                    f"| {label} | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | fail |"
                )
                if rust_failed:
                    notes.append(f"- `{label}` Rust failed: `{rust_failure}`")
                if fortran_failed:
                    notes.append(f"- `{label}` Fortran failed: `{fortran_failure}`")
                continue

            rust = rust_results[-1]
            fortran = fortran_results[-1]
            fortran_gradient = [float(x) for x in fortran.get("gradient", [])]
            fortran_stress = [float(x) for x in fortran.get("virial", [])]
            rust_gradient = [float(x) for x in rust.get("gradient", [])]
            rust_stress = [float(x) for x in rust.get("stress", [])]
            energy_delta = float(rust["energy"]) - float(fortran["energy"])
            force_delta = max_abs_delta(rust_gradient, fortran_gradient)
            stress_delta = max_abs_delta(rust_stress, fortran_stress)

            nat = max(1, len(fortran_gradient) // 3) if fortran_gradient else 1
            energy_per_atom = abs(energy_delta) / float(nat)
            force_per_atom = force_delta / float(nat) if not math.isnan(force_delta) else math.nan
            stress_per_atom = stress_delta / float(nat) if not math.isnan(stress_delta) else math.nan

            parity_fail = (
                math.isnan(force_per_atom)
                or math.isnan(stress_per_atom)
                or energy_per_atom > args.fail_tol_per_atom
                or force_per_atom > args.fail_tol_per_atom
                or stress_per_atom > args.fail_tol_per_atom
            )
            converged = bool(rust["converged"])
            status = "pass" if converged and not parity_fail else "fail"
            if status == "fail":
                had_failures = True

            rust_time_s = statistics.median(rust_times)
            fortran_time_s = statistics.median(fortran_times)
            rust_rss_mib = statistics.median(rust_rss)
            fortran_rss_mib = statistics.median(fortran_rss)
            time_ratio = rust_time_s / fortran_time_s if fortran_time_s > 0 else None
            rss_ratio = rust_rss_mib / fortran_rss_mib if fortran_rss_mib > 0 else None

            rows.append(
                "| {label} | {energy_delta} | {force_delta} | {stress_delta} | {energy_per_atom} | "
                "{force_per_atom} | {stress_per_atom} | {converged} | {iterations} | "
                "{rust_time:.6f} | {fortran_time:.6f} | {rust_rss:.2f} | {fortran_rss:.2f} | "
                "{time_ratio} | {rss_ratio} | {status} |".format(
                    label=label,
                    energy_delta=fmt_sci(energy_delta),
                    force_delta=fmt_sci(force_delta),
                    stress_delta=fmt_sci(stress_delta),
                    energy_per_atom=fmt_sci(energy_per_atom),
                    force_per_atom=fmt_sci(force_per_atom),
                    stress_per_atom=fmt_sci(stress_per_atom),
                    converged=str(converged).lower(),
                    iterations=int(rust["iterations"]),
                    rust_time=rust_time_s,
                    fortran_time=fortran_time_s,
                    rust_rss=rust_rss_mib,
                    fortran_rss=fortran_rss_mib,
                    time_ratio=fmt_float(time_ratio, 3),
                    rss_ratio=fmt_float(rss_ratio, 3),
                    status=status,
                )
            )

            if math.isnan(force_delta) or math.isnan(stress_delta):
                notes.append(
                    f"- `{label}` shape mismatch: rust grad/stress ({len(rust_gradient)}/{len(rust_stress)}) "
                    f"vs fortran ({len(fortran_gradient)}/{len(fortran_stress)})"
                )
            if not converged:
                notes.append(f"- `{label}` Rust run did not converge.")
            if parity_fail and converged:
                notes.append(
                    f"- `{label}` failed per-atom gate {args.fail_tol_per_atom:.1e}: "
                    f"|ΔE|/atom={energy_per_atom:.3e}, max|ΔF|/atom={force_per_atom:.3e}, "
                    f"max|Δσ|/atom={stress_per_atom:.3e}"
                )

    report_lines = [
        "# Production-Path Parity + Timing Matrix vs Fortran tblite",
        "",
        f"- Rust binary: `{RUST_BIN.relative_to(ROOT_DIR)}`",
        f"- Fortran binary: `{fortran_bin.relative_to(ROOT_DIR)} run --json --grad -s`",
        f"- Repeats per case: {args.repeats}",
        f"- Per-atom fail tolerance: `{args.fail_tol_per_atom:.1e}`",
        f"- Time tool: `{('/usr/bin/time ' + ' '.join(time_flags)) if time_flags else 'wait4 ru_maxrss fallback'}`",
        "- Threads: `OMP_NUM_THREADS=1` on both sides",
        "- Scope: production `parity_properties` path vs Fortran `tblite run` on all parity fixtures",
        f"- Extra inputs: `{len(args.extra_inputs)}`",
        "- Case charge/spin overrides are sourced from `scripts/parity_case_args.py`",
        "",
        "| Fixture | ΔE (Ha) | max|ΔF| | max|Δσ| | |ΔE|/atom | max|ΔF|/atom | max|Δσ|/atom | Rust Converged | Rust Iterations | Rust Time s (med) | Fortran Time s (med) | Rust RSS MiB (med) | Fortran RSS MiB (med) | Time Ratio R/F | RSS Ratio R/F | Status |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
        *rows,
        "",
    ]

    if notes:
        report_lines.extend(["Notes:", *notes, ""])

    output_path.write_text("\n".join(report_lines))
    print(f"Wrote parity matrix report: {output_path}")
    return 1 if had_failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
