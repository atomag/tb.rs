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
import time
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
FORTRAN_SOURCE_DIR = ROOT_DIR / "ref" / "tblite"
FORTRAN_BUILD_DIR = FORTRAN_SOURCE_DIR / "build"
FORTRAN_BIN = FORTRAN_BUILD_DIR / "app" / "tblite"
GENERATOR = ROOT_DIR / "scripts" / "generate_solvation_parity_fixtures.py"
CHECKED_FIXTURE_DIR = ROOT_DIR / "crates" / "tblite" / "tests" / "fixtures" / "solvation"
REPORT_DIR = ROOT_DIR / "reports"
DEFAULT_ARTIFACT_DIR = REPORT_DIR / "solvation_parity_perf_artifacts"
DEFAULT_JSON = REPORT_DIR / "solvation_parity_perf.json"
DEFAULT_MARKDOWN = REPORT_DIR / "solvation_parity_perf.md"
DEFAULT_ACCURACY = 1.0e-3
TIME_BIN = Path("/usr/bin/time")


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
    started = time.perf_counter()
    if time_flags is None:
        pid = os.fork()
        if pid == 0:
            with output_path.open("w") as stdout_handle:
                os.dup2(stdout_handle.fileno(), 1)
                os.dup2(stdout_handle.fileno(), 2)
                os.chdir(ROOT_DIR)
                os.execvpe(cmd[0], cmd, env)
            os._exit(127)
        _, status, rusage = os.wait4(pid, 0)
        return (
            os.waitstatus_to_exitcode(status),
            time.perf_counter() - started,
            ru_maxrss_to_mib(float(rusage.ru_maxrss)),
        )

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
    return completed.returncode, elapsed_s, parse_max_rss_mib(stderr_text)


def max_abs_delta(lhs: list[float], rhs: list[float]) -> float:
    if len(lhs) != len(rhs):
        return math.nan
    return max((abs(a - b) for a, b in zip(lhs, rhs)), default=0.0)


def result_delta(live: dict[str, object] | None, cached: dict[str, object] | None) -> dict[str, float] | None:
    if live is None or cached is None:
        return None
    live_grad = [float(x) for x in live.get("gradient", [])]
    cached_grad = [float(x) for x in cached.get("gradient", [])]
    live_virial = [float(x) for x in live.get("virial", [])]
    cached_virial = [float(x) for x in cached.get("virial", [])]
    return {
        "energy_ha": float(live["energy"]) - float(cached["energy"]),
        "max_gradient": max_abs_delta(live_grad, cached_grad),
        "max_virial": max_abs_delta(live_virial, cached_virial),
    }


def compare_fortran_cache(live_dir: Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for live_path in sorted(live_dir.glob("*.json")):
        cached_path = CHECKED_FIXTURE_DIR / live_path.name
        if not cached_path.is_file():
            rows.append({"case": live_path.stem, "status": "missing_cached_fixture"})
            continue
        live = json.loads(live_path.read_text())
        cached = json.loads(cached_path.read_text())
        deltas = {
            "vacuum": result_delta(live.get("vacuum"), cached.get("vacuum")),
            "electrostatic_only": result_delta(
                live.get("electrostatic_only"), cached.get("electrostatic_only")
            ),
            "full": result_delta(live.get("full"), cached.get("full")),
        }
        finite_deltas = [
            abs(float(value))
            for stage in deltas.values()
            if stage is not None
            for value in stage.values()
            if not math.isnan(float(value))
        ]
        rows.append(
            {
                "case": live["name"],
                "status": "ok",
                "deltas": deltas,
                "max_abs_delta": max(finite_deltas, default=0.0),
                "live_fixture": str(live_path.relative_to(ROOT_DIR)),
                "checked_fixture": str(cached_path.relative_to(ROOT_DIR)),
            }
        )
    return rows


def performance_summary(times: list[float], rss_values: list[float]) -> dict[str, float]:
    return {
        "elapsed_s_median": statistics.median(times) if times else math.nan,
        "max_rss_mib_median": statistics.median(rss_values) if rss_values else math.nan,
    }


def fmt_float(value: float | None, digits: int = 4) -> str:
    if value is None or math.isnan(value):
        return "n/a"
    return f"{value:.{digits}f}"


def fmt_sci(value: float | None) -> str:
    if value is None or math.isnan(value):
        return "n/a"
    return f"{value:.3e}"


def write_markdown(path: Path, payload: dict[str, object]) -> None:
    rust = payload["rust"]  # type: ignore[index]
    fortran = payload["fortran"]  # type: ignore[index]
    rows = payload["cases"]  # type: ignore[index]
    lines = [
        "# Solvation Fixture Parity + Performance",
        "",
        f"- Rust command: `{payload['rust_command']}`",
        f"- Fortran generator: `{payload['fortran_command']}`",
        f"- Cached artifacts: `{payload['artifact_dir']}`",
        f"- Repeats per suite command: `{payload['repeats']}`",
        f"- Accuracy factor: `{payload['accuracy']}`",
        f"- Time tool: `{payload['time_tool']}`",
        "- Rust parity is checked by the solvation fixture test against checked-in Fortran fixtures.",
        "- Fortran parity is refreshed by regenerating all solvation fixture JSON into the artifact cache and comparing it with the checked-in cache.",
        "",
        "| Suite | Status | Time s | Max RSS MiB |",
        "| --- | --- | ---: | ---: |",
        "| Rust solvation parity test | {status} | {time} | {rss} |".format(
            status=rust["status"],
            time=fmt_float(rust["elapsed_s_median"]),
            rss=fmt_float(rust["max_rss_mib_median"], 2),
        ),
        "| Fortran fixture regeneration | {status} | {time} | {rss} |".format(
            status=fortran["status"],
            time=fmt_float(fortran["elapsed_s_median"]),
            rss=fmt_float(fortran["max_rss_mib_median"], 2),
        ),
        "",
        "| Fixture | Live Fortran vs Checked Cache Max Abs Delta | Live Fixture |",
        "| --- | ---: | --- |",
    ]
    for row in rows:
        lines.append(
            "| {case} | {delta} | `{live}` |".format(
                case=row["case"],
                delta=fmt_sci(float(row.get("max_abs_delta", math.nan))),
                live=row.get("live_fixture", "n/a"),
            )
        )
    path.write_text("\n".join(lines) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run cached Rust/Fortran solvation fixture parity and suite-level perf checks."
    )
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--artifact-dir", default=str(DEFAULT_ARTIFACT_DIR))
    parser.add_argument("--json-output", default=str(DEFAULT_JSON))
    parser.add_argument("--markdown-output", default=str(DEFAULT_MARKDOWN))
    parser.add_argument("--accuracy", type=float, default=DEFAULT_ACCURACY)
    args = parser.parse_args()

    if args.repeats < 1:
        parser.error("--repeats must be >= 1")

    ensure_fortran_binary()
    time_flags = detect_time_flags()
    artifact_dir = Path(args.artifact_dir)
    live_fortran_dir = artifact_dir / "fortran_generated"
    live_fortran_dir.mkdir(parents=True, exist_ok=True)
    artifact_dir.mkdir(parents=True, exist_ok=True)

    rust_cmd = [
        "cargo",
        "test",
        "-p",
        "tblite",
        "--test",
        "solvation_parity",
        "test_solvation_fortran_parity_against_checked_in_fixtures",
        "--",
        "--nocapture",
    ]
    fortran_cmd = [
        "python3",
        str(GENERATOR.relative_to(ROOT_DIR)),
        "--tblite-bin",
        str(FORTRAN_BIN),
        "--output-dir",
        str(live_fortran_dir),
        "--accuracy",
        f"{args.accuracy:g}",
    ]

    rust_times: list[float] = []
    rust_rss: list[float] = []
    rust_status = "pass"
    for rep in range(args.repeats):
        env = os.environ.copy()
        out = artifact_dir / f"rust_solvation_parity.{rep}.log"
        rc, elapsed_s, max_rss_mib = run_measured(
            rust_cmd, env=env, output_path=out, time_flags=time_flags
        )
        rust_times.append(elapsed_s)
        rust_rss.append(max_rss_mib)
        if rc != 0:
            rust_status = "fail"
            break

    fortran_times: list[float] = []
    fortran_rss: list[float] = []
    fortran_status = "pass"
    for rep in range(args.repeats):
        env = os.environ.copy()
        env["OMP_NUM_THREADS"] = "1"
        env["DYLD_LIBRARY_PATH"] = str(FORTRAN_BUILD_DIR)
        out = artifact_dir / f"fortran_solvation_generate.{rep}.log"
        rc, elapsed_s, max_rss_mib = run_measured(
            fortran_cmd, env=env, output_path=out, time_flags=time_flags
        )
        fortran_times.append(elapsed_s)
        fortran_rss.append(max_rss_mib)
        if rc != 0:
            fortran_status = "fail"
            break

    rows = compare_fortran_cache(live_fortran_dir) if fortran_status == "pass" else []
    payload = {
        "artifact_dir": str(artifact_dir.relative_to(ROOT_DIR)),
        "fortran_generated_dir": str(live_fortran_dir.relative_to(ROOT_DIR)),
        "repeats": args.repeats,
        "accuracy": args.accuracy,
        "time_tool": "/usr/bin/time " + " ".join(time_flags) if time_flags else "wait4",
        "rust_command": " ".join(rust_cmd),
        "fortran_command": " ".join(fortran_cmd),
        "rust": {"status": rust_status, **performance_summary(rust_times, rust_rss)},
        "fortran": {"status": fortran_status, **performance_summary(fortran_times, fortran_rss)},
        "cases": rows,
    }

    json_path = Path(args.json_output)
    markdown_path = Path(args.markdown_output)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    write_markdown(markdown_path, payload)
    print(f"Wrote solvation parity+perf JSON: {json_path}")
    print(f"Wrote solvation parity+perf report: {markdown_path}")
    print(f"Cached solvation artifacts: {artifact_dir}")
    return 0 if rust_status == "pass" and fortran_status == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
