#!/usr/bin/env python3
"""Measure overhead for ASE(rs) material-analysis helpers.

This is intentionally a reporting script, not a pass/fail benchmark. It keeps
performance data visible without adding timing-dependent test failures.
"""

from __future__ import annotations

import importlib.util
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUST_EXAMPLE = ROOT / "target" / "release" / "examples" / "material_analysis"
COMPARE_SCRIPT = ROOT / "scripts" / "compare_material_analysis.py"


def build_release() -> None:
    subprocess.run(
        ["cargo", "build", "-p", "ase", "--example", "material_analysis", "--release"],
        cwd=ROOT,
        check=True,
    )


def percentile(values: list[float], percentage: float) -> float:
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round((len(ordered) - 1) * percentage)))
    return ordered[index]


def time_command(command: list[str], count: int) -> dict[str, float]:
    times = []
    for _ in range(count):
        start = time.perf_counter()
        subprocess.run(
            command,
            cwd=ROOT,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
        )
        times.append(time.perf_counter() - start)
    return {
        "best": min(times),
        "median": statistics.median(times),
        "mean": statistics.mean(times),
        "p95": percentile(times, 0.95),
        "max": max(times),
    }


def load_compare_module():
    spec = importlib.util.spec_from_file_location("compare_material_analysis", COMPARE_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def time_ase_reference(count: int) -> dict[str, float]:
    module = load_compare_module()
    module.reference_eos()
    module.reference_elastic()
    module.reference_photo()
    module.reference_md()
    times = []
    for _ in range(count):
        start = time.perf_counter()
        module.reference_eos()
        module.reference_elastic()
        module.reference_photo()
        module.reference_md()
        times.append(time.perf_counter() - start)
    return {
        "best": min(times),
        "median": statistics.median(times),
        "mean": statistics.mean(times),
        "p95": percentile(times, 0.95),
        "max": max(times),
    }


def max_rss_bytes(command: list[str]) -> int | None:
    if not Path("/usr/bin/time").exists():
        return None
    completed = subprocess.run(
        ["/usr/bin/time", "-l", *command],
        cwd=ROOT,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
        check=True,
    )
    for line in completed.stderr.splitlines():
        if "maximum resident set size" in line:
            return int(line.split()[0])
    return None


def rust_inprocess_timing(iterations: int) -> dict[str, float]:
    completed = subprocess.run(
        [str(RUST_EXAMPLE), "--bench", str(iterations)],
        cwd=ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=True,
    )
    values = {}
    for line in completed.stdout.splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            values[key] = float(value)
    return {
        "iterations": float(iterations),
        "seconds": values["bench_seconds"],
        "seconds_per_iteration": values["bench_seconds_per_iteration"],
    }


def print_timing(label: str, timing: dict[str, float]) -> None:
    print(
        f"{label}: "
        f"best={timing['best']:.6f}s median={timing['median']:.6f}s "
        f"mean={timing['mean']:.6f}s p95={timing['p95']:.6f}s max={timing['max']:.6f}s"
    )


def main() -> None:
    rust_count = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    ase_count = int(sys.argv[2]) if len(sys.argv) > 2 else 50
    rust_inprocess_count = int(sys.argv[3]) if len(sys.argv) > 3 else 10_000

    build_release()
    rust_inprocess = rust_inprocess_timing(rust_inprocess_count)
    rust_timing = time_command([str(RUST_EXAMPLE)], rust_count)
    rust_rss = max_rss_bytes([str(RUST_EXAMPLE)])

    ase_timing = time_ase_reference(ase_count)
    ase_rss = max_rss_bytes(
        [
            sys.executable,
            "-c",
            (
                "import importlib.util; "
                f"spec=importlib.util.spec_from_file_location('c', {str(COMPARE_SCRIPT)!r}); "
                "m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m); "
                "m.reference_eos(); m.reference_elastic(); m.reference_photo(); m.reference_md()"
            ),
        ]
    )

    print("Material-analysis overhead")
    print(
        "rust_inprocess_analysis "
        f"count={int(rust_inprocess['iterations'])}: "
        f"total={rust_inprocess['seconds']:.6f}s "
        f"per_iteration={rust_inprocess['seconds_per_iteration']:.9f}s"
    )
    print_timing(f"rust_release_process_runs count={rust_count}", rust_timing)
    if rust_rss is not None:
        print(f"rust_max_rss_bytes={rust_rss}")
    print_timing(f"ase_py_inprocess_reference count={ase_count}", ase_timing)
    if ase_rss is not None:
        print(f"ase_py_max_rss_bytes={ase_rss}")


if __name__ == "__main__":
    main()
