#!/usr/bin/env python3
"""Measure the opt-in periodic response case on macOS, in CPU/GPU/GPU/CPU order.

Build the tb release library test executable first. This runner never compiles
inside a timed case. Each process measures one cold call and five reset/replay
calls; reset ensures warm speed comparisons use the same SCF iteration count.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import signal
import statistics
import subprocess
import sys
import time
from typing import Any


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def checked_output(args: list[str], root: Path) -> str:
    return subprocess.run(args, cwd=root, capture_output=True, text=True,
                          check=True, timeout=8).stdout.strip()


def source_manifest(root: Path) -> dict[str, str]:
    data = subprocess.run(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard",
         "--", "Cargo.toml", "Cargo.lock", ".cargo", "crates"],
        cwd=root, capture_output=True, check=True, timeout=8,
    ).stdout
    paths = sorted(set(name.decode() for name in data.split(b"\0") if name))
    return {name: digest(root / name) for name in paths if (root / name).is_file()}


def run_case(executable: Path, root: Path, backend: str, budget: float) -> dict[str, Any]:
    environment = os.environ.copy()
    # Keep thread and diagnostic policies identical across both backends.
    for name in list(environment):
        if name.startswith("TB_DEBUG_"):
            environment.pop(name)
    environment.update({
        "CTB_RESPONSE_BENCH_BACKEND": backend,
        "TB_DEBUG_WEBGPU_TELEMETRY": "1",
        "RAYON_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "VECLIB_MAXIMUM_THREADS": "1",
    })
    command = ["/usr/bin/time", "-l", str(executable),
               "periodic_resident_response_benchmark", "--ignored",
               "--nocapture", "--test-threads=1"]
    started = time.perf_counter()
    process = subprocess.Popen(command, cwd=root, env=environment, text=True,
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                               start_new_session=True)
    timed_out = False
    try:
        stdout, stderr = process.communicate(timeout=budget)
    except subprocess.TimeoutExpired:
        timed_out = True
        os.killpg(process.pid, signal.SIGTERM)
        stdout, stderr = process.communicate()
    elapsed = time.perf_counter() - started
    report: dict[str, Any] = {
        "backend": backend, "command": command, "timeout_s": budget,
        "process_wall_s": elapsed, "exit_code": process.returncode,
        "timed_out": timed_out, "stdout": stdout, "stderr": stderr,
        "environment": {key: value for key, value in environment.items()
                        if key.startswith(("CTB_", "TB_", "RAYON_", "OMP_", "OPENBLAS_", "VECLIB_", "WGPU_", "RUST_"))},
    }
    matches = re.findall(r"RESPONSE_BENCH (\{[^\n]+\})", stdout)
    rss = re.search(r"(\d+)\s+maximum resident set size", stderr)
    if len(matches) == 1:
        report["measurement"] = json.loads(matches[0])
    if rss:
        # Darwin time(1) reports this getrusage field in bytes.
        report["peak_rss_bytes"] = int(rss.group(1))
    report["passed"] = (process.returncode == 0 and not timed_out
                        and len(matches) == 1 and rss is not None
                        and "1 passed; 0 failed" in stdout)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--executable", required=True, type=Path)
    parser.add_argument("--evidence", required=True, type=Path)
    parser.add_argument("--case-timeout", type=float, default=8.0)
    args = parser.parse_args()
    if platform.system() != "Darwin":
        parser.error("the RSS recorder currently uses Darwin time(1)")
    if not 0.0 < args.case_timeout <= 8.0:
        parser.error("case timeout must be positive and at most eight seconds")
    root = Path(__file__).resolve().parents[1]
    executable = args.executable.resolve(strict=True)
    manifest = source_manifest(root)
    fixture = root / "tests/parity_systems/TiO2_rutile.poscar"
    report: dict[str, Any] = {
        "head": checked_output(["git", "rev-parse", "HEAD"], root),
        "source_sha256": hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest(),
        "source_files": manifest,
        "executable": str(executable), "executable_sha256": digest(executable),
        "fixture": str(fixture.relative_to(root)), "fixture_sha256": digest(fixture),
        "distortion_bohr_zero_based": {"atom_2_x": 0.037, "atom_4_y": -0.021},
        "platform": platform.platform(),
        "hardware": checked_output(["sysctl", "machdep.cpu.brand_string", "hw.logicalcpu", "hw.memsize"], root),
        "rustc": checked_output(["rustc", "-Vv"], root),
        "order": ["cpu", "gpu", "gpu", "cpu"], "cases": [],
        "memory_scope": "Peak process RSS includes initialization. GPU response bytes are logical live response buffers including W; cumulative GPU allocation bytes are not a physical VRAM peak.",
    }
    args.evidence.parent.mkdir(parents=True, exist_ok=True)
    for backend in report["order"]:
        case = run_case(executable, root, backend, args.case_timeout)
        report["cases"].append(case)
        args.evidence.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps({"backend": backend, "passed": case["passed"],
                          "peak_rss_bytes": case.get("peak_rss_bytes"),
                          "measurement": case.get("measurement")}), flush=True)
        if not case["passed"]:
            return 1
    report["source_unchanged"] = source_manifest(root) == manifest and digest(executable) == report["executable_sha256"]
    summary: dict[str, Any] = {}
    for backend in ("cpu", "gpu"):
        cases = [case for case in report["cases"] if case["backend"] == backend]
        warm = [value for case in cases for value in case["measurement"]["warm_gradient_s"]]
        summary[backend] = {
            "cold_total_median_s": statistics.median(case["measurement"]["cold_total_s"] for case in cases),
            "warm_median_s": statistics.median(warm),
            "warm_min_s": min(warm), "warm_max_s": max(warm),
            "peak_rss_max_bytes": max(case["peak_rss_bytes"] for case in cases),
            "response_storage_bytes": cases[0]["measurement"]["response_storage_bytes"],
        }
    summary["warm_speedup_cpu_over_gpu"] = summary["cpu"]["warm_median_s"] / summary["gpu"]["warm_median_s"]
    summary["cold_gpu_over_cpu"] = summary["gpu"]["cold_total_median_s"] / summary["cpu"]["cold_total_median_s"]
    report["summary"] = summary
    report["passed"] = report["source_unchanged"]
    args.evidence.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
