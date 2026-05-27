#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

from parity_case_args import tb_run_rust_args_for, fortran_args_for

ROOT_DIR = Path(__file__).resolve().parents[1]
FIXTURE_DIR = ROOT_DIR / "tests" / "parity_systems"
FORTRAN_SOURCE_DIR = ROOT_DIR / "ref" / "tblite"
FORTRAN_BUILD_DIR = FORTRAN_SOURCE_DIR / "build"
FORTRAN_BIN = FORTRAN_BUILD_DIR / "app" / "tblite"
RUST_BIN = ROOT_DIR / "target" / "release" / "tb"
TIME_BIN = Path("/usr/bin/time")
REPORT_DIR = ROOT_DIR / "reports"
REPORT_FILE = REPORT_DIR / "cli_parity_perf_matrix.md"
DEFAULT_ARTIFACT_DIR = REPORT_DIR / "cli_parity_perf_artifacts"
DEFAULT_REPEATS = 3
ONE_CORE_ENV = {
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "RAYON_NUM_THREADS": "1",
    "TB_H0_THREADS": "1",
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


def ensure_rust_binary() -> None:
    env = os.environ.copy()
    env["RUSTFLAGS"] = "-Awarnings"
    run(["cargo", "build", "-q", "-p", "tb", "--release", "--bin", "tb"], env=env)
    if not RUST_BIN.is_file():
        raise RuntimeError(f"Rust tb binary not found after build: {RUST_BIN}")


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


def one_core_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    env = os.environ.copy()
    env.update(ONE_CORE_ENV)
    if extra:
        env.update(extra)
    return env


def summarize_failure(path: Path) -> str:
    lines = [line.strip() for line in path.read_text().splitlines() if line.strip()]
    if not lines:
        return "no diagnostic output"
    for line in reversed(lines):
        if "Error:" in line or "Fatal" in line or "ERROR STOP" in line:
            return line
    return lines[-1]


def discover_cases(selected: list[str]) -> list[Path]:
    if selected:
        return [FIXTURE_DIR / item for item in selected]
    return sorted(
        path for path in FIXTURE_DIR.iterdir() if path.suffix in {".xyz", ".poscar"}
    )


def parse_json(path: Path) -> dict[str, object]:
    return json.loads(path.read_text())


def max_abs_delta(lhs: list[float], rhs: list[float]) -> float:
    if len(lhs) != len(rhs):
        return math.nan
    if not lhs:
        return 0.0
    return max(abs(a - b) for a, b in zip(lhs, rhs))


def fmt_float(value: float | None, digits: int = 6) -> str:
    if value is None:
        return "n/a"
    return f"{value:.{digits}f}"


def safe_label(label: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", label)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run apples-to-apples tb run vs tblite run parity and perf comparisons."
    )
    parser.add_argument(
        "--cases",
        nargs="*",
        default=[],
        help="Optional case filenames under tests/parity_systems/ (default: all .xyz/.poscar fixtures).",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=DEFAULT_REPEATS,
        help=f"Repeats per case for time/RSS medians (default: {DEFAULT_REPEATS}).",
    )
    parser.add_argument(
        "--artifact-dir",
        default=str(DEFAULT_ARTIFACT_DIR),
        help=(
            "Directory for cached per-fixture inputs, JSON, gradients, logs, and manifests "
            f"(default: {DEFAULT_ARTIFACT_DIR})."
        ),
    )
    args = parser.parse_args()

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    artifact_dir = Path(args.artifact_dir)
    if not artifact_dir.is_absolute():
        artifact_dir = ROOT_DIR / artifact_dir
    artifact_dir.mkdir(parents=True, exist_ok=True)
    ensure_fortran_binary()
    ensure_rust_binary()
    time_flags = detect_time_flags()
    cases = discover_cases(args.cases)

    rows: list[str] = []
    notes: list[str] = []
    manifest_cases: list[dict[str, object]] = []

    for case in cases:
        label = case.name
        case_dir = artifact_dir / safe_label(label)
        case_dir.mkdir(parents=True, exist_ok=True)
        cached_input = case_dir / case.name
        shutil.copy2(case, cached_input)
        rust_case_args = tb_run_rust_args_for(label)
        fortran_case_args = fortran_args_for(label)
        case_manifest: dict[str, object] = {
            "label": label,
            "input": str(case.relative_to(ROOT_DIR)),
            "cached_input": str(cached_input.relative_to(ROOT_DIR)),
            "rust_extra_args": rust_case_args,
            "fortran_extra_args": fortran_case_args,
            "repeats": args.repeats,
            "rust_runs": [],
            "fortran_runs": [],
        }

        rust_results: list[dict[str, object]] = []
        rust_times: list[float] = []
        rust_rss: list[float] = []
        rust_failed = False
        rust_failure = ""
        for rep in range(args.repeats):
            rust_json = case_dir / f"rust.{rep}.json"
            rust_grad = case_dir / f"rust.{rep}.txt"
            rust_log = case_dir / f"rust.{rep}.log"
            rust_cmd = [
                str(RUST_BIN),
                "run",
                str(case),
                "--method",
                "gfn2",
                "--guess",
                "sad",
                "--json",
                str(rust_json),
                "--grad",
                str(rust_grad),
                "-s",
                *rust_case_args,
            ]
            rust_env = one_core_env()
            rc, elapsed_s, max_rss_mib = run_measured(
                rust_cmd, env=rust_env, output_path=rust_log, time_flags=time_flags
            )
            case_manifest["rust_runs"].append(
                {
                    "rep": rep,
                    "returncode": rc,
                    "elapsed_s": elapsed_s,
                    "max_rss_mib": max_rss_mib,
                    "json": str(rust_json.relative_to(ROOT_DIR)),
                    "gradient": str(rust_grad.relative_to(ROOT_DIR)),
                    "log": str(rust_log.relative_to(ROOT_DIR)),
                    "command": rust_cmd,
                }
            )
            if rc != 0:
                rust_failed = True
                rust_failure = summarize_failure(rust_log)
                break
            rust_results.append(parse_json(rust_json))
            rust_times.append(elapsed_s)
            rust_rss.append(max_rss_mib)

        fortran_results: list[dict[str, object]] = []
        fortran_times: list[float] = []
        fortran_rss: list[float] = []
        fortran_failed = False
        fortran_failure = ""
        for rep in range(args.repeats):
            fortran_json = case_dir / f"fortran.{rep}.json"
            fortran_grad = case_dir / f"fortran.{rep}.txt"
            fortran_log = case_dir / f"fortran.{rep}.log"
            fortran_cmd = [
                str(FORTRAN_BIN),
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
            fortran_env = one_core_env({"DYLD_LIBRARY_PATH": str(FORTRAN_BUILD_DIR)})
            rc, elapsed_s, max_rss_mib = run_measured(
                fortran_cmd, env=fortran_env, output_path=fortran_log, time_flags=time_flags
            )
            case_manifest["fortran_runs"].append(
                {
                    "rep": rep,
                    "returncode": rc,
                    "elapsed_s": elapsed_s,
                    "max_rss_mib": max_rss_mib,
                    "json": str(fortran_json.relative_to(ROOT_DIR)),
                    "gradient": str(fortran_grad.relative_to(ROOT_DIR)),
                    "log": str(fortran_log.relative_to(ROOT_DIR)),
                    "command": fortran_cmd,
                }
            )
            if rc != 0:
                fortran_failed = True
                fortran_failure = summarize_failure(fortran_log)
                break
            fortran_results.append(parse_json(fortran_json))
            fortran_times.append(elapsed_s)
            fortran_rss.append(max_rss_mib)

        if rust_failed or fortran_failed:
            rows.append(
                f"| {label} | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | fail |"
            )
            case_manifest["status"] = "fail"
            if rust_failed:
                notes.append(f"- `{label}` Rust failed: `{rust_failure}`")
                case_manifest["failure"] = {"side": "rust", "message": rust_failure}
            if fortran_failed:
                notes.append(f"- `{label}` Fortran failed: `{fortran_failure}`")
                case_manifest["failure"] = {"side": "fortran", "message": fortran_failure}
            (case_dir / "manifest.json").write_text(
                json.dumps(case_manifest, indent=2, sort_keys=True) + "\n"
            )
            manifest_cases.append(case_manifest)
            continue

        rust = rust_results[-1]
        fortran = fortran_results[-1]
        rust_energy = float(rust["energy"])
        fortran_energy = float(fortran["energy"])
        rust_grad = [float(x) for x in rust.get("gradient", [])]
        fortran_grad = [float(x) for x in fortran.get("gradient", [])]
        rust_stress = [float(x) for x in rust.get("virial", [])]
        fortran_stress = [float(x) for x in fortran.get("virial", [])]

        energy_delta = rust_energy - fortran_energy
        gradient_delta = max_abs_delta(rust_grad, fortran_grad)
        stress_delta = max_abs_delta(rust_stress, fortran_stress)
        rust_time_s = statistics.median(rust_times)
        fortran_time_s = statistics.median(fortran_times)
        rust_rss_mib = statistics.median(rust_rss)
        fortran_rss_mib = statistics.median(fortran_rss)
        time_ratio = rust_time_s / fortran_time_s if fortran_time_s > 0 else None
        rss_ratio = rust_rss_mib / fortran_rss_mib if fortran_rss_mib > 0 else None

        rows.append(
            "| {label} | {energy_delta:+.12e} | {gradient_delta:.12e} | {stress_delta:.12e} | "
            "{rust_time:.6f} | {fortran_time:.6f} | {rust_rss:.2f} | {fortran_rss:.2f} | "
            "{time_ratio} | {rss_ratio} | ok |".format(
                label=label,
                energy_delta=energy_delta,
                gradient_delta=gradient_delta,
                stress_delta=stress_delta,
                rust_time=rust_time_s,
                fortran_time=fortran_time_s,
                rust_rss=rust_rss_mib,
                fortran_rss=fortran_rss_mib,
                time_ratio=fmt_float(time_ratio, 3),
                rss_ratio=fmt_float(rss_ratio, 3),
            )
        )
        case_manifest["status"] = "ok"
        case_manifest["deltas"] = {
            "energy_ha": energy_delta,
            "max_gradient": gradient_delta,
            "max_stress": stress_delta,
        }
        case_manifest["performance"] = {
            "rust_time_s_median": rust_time_s,
            "fortran_time_s_median": fortran_time_s,
            "rust_rss_mib_median": rust_rss_mib,
            "fortran_rss_mib_median": fortran_rss_mib,
            "time_ratio_rust_over_fortran": time_ratio,
            "rss_ratio_rust_over_fortran": rss_ratio,
        }
        if math.isnan(gradient_delta):
            notes.append(
                f"- `{label}` gradient shape mismatch: Rust={len(rust_grad)} Fortran={len(fortran_grad)}"
            )
        if math.isnan(stress_delta):
            notes.append(
                f"- `{label}` stress shape mismatch: Rust={len(rust_stress)} Fortran={len(fortran_stress)}"
            )
        (case_dir / "manifest.json").write_text(
            json.dumps(case_manifest, indent=2, sort_keys=True) + "\n"
        )
        manifest_cases.append(case_manifest)

    report_lines = [
        "# CLI Parity + Perf Matrix (`tb run` vs `tblite run`)",
        "",
        f"- Rust binary: `{RUST_BIN.relative_to(ROOT_DIR)}`",
        f"- Fortran binary: `{FORTRAN_BIN.relative_to(ROOT_DIR)}`",
        f"- Repeats per case: {args.repeats}",
        f"- Cached artifacts: `{artifact_dir.relative_to(ROOT_DIR)}`",
        f"- Time tool: `{('/usr/bin/time ' + ' '.join(time_flags)) if time_flags else 'wait4 ru_maxrss fallback'}`",
        f"- Threads: `{', '.join(f'{key}={value}' for key, value in ONE_CORE_ENV.items())}`",
        "- Scope: production CLI path only, comparing `tb run` directly against `tblite run`",
        "- Both sides are invoked with `--method gfn2 --guess sad --json <file> --grad <file> -s`, plus shared case-specific charge/spin overrides when required",
        "",
        "| Fixture | Energy Delta (Ha) | Max Grad Delta | Max Stress Delta | Rust Time s | Fortran Time s | Rust RSS MiB | Fortran RSS MiB | Time Ratio R/F | RSS Ratio R/F | Status |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
        *rows,
        "",
    ]

    if notes:
        report_lines.extend(["Notes:", *notes, ""])

    REPORT_FILE.write_text("\n".join(report_lines))
    (artifact_dir / "manifest.json").write_text(
        json.dumps(
            {
                "report": str(REPORT_FILE.relative_to(ROOT_DIR)),
                "repeats": args.repeats,
                "time_tool": "/usr/bin/time " + " ".join(time_flags) if time_flags else "wait4",
                "threads": ONE_CORE_ENV,
                "cases": manifest_cases,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    print(f"Wrote CLI parity+perf report: {REPORT_FILE}")
    print(f"Cached CLI parity+perf artifacts: {artifact_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
