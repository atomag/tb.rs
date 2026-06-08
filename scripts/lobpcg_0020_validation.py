#!/usr/bin/env python3
"""Validation harness for the experimental 0020 SCF subspace/LOBPCG path.

The script intentionally measures both the default production path and explicitly
gated experimental paths.  It records wall time, maximum RSS, SCF debug buckets,
subspace acceptance counters, energy parity, gradient parity, and thread-scaling
efficiency.  It does not enable the experimental path unless environment gates
are supplied by this script.

Typical use from the repository root after a release build:

    scripts/lobpcg_0020_validation.py --case caffeine6 --threads 1,2,4,8

The default case is bench_data/caffeine6_dense.xyz.  The script writes JSON
results into the chosen output directory.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, Iterable, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BIN = ROOT / "target" / "release" / "tb"
DEFAULT_XYZ = ROOT / "bench_data" / "caffeine6_dense.xyz"

ENERGY_RE = re.compile(r"Total Energy:\s+(-?\d+(?:\.\d+)?(?:[Ee][+-]?\d+)?)\s+Ha", re.IGNORECASE)
ITER_RE = re.compile(r"(?:Iterations:|\* finished run on accelerator after)\s+(\d+)\s+(?:iterations)?", re.IGNORECASE)
TIME_BUCKET_RE = re.compile(r"DBG_SCF_TIMING_BUCKET\s+name=([A-Za-z0-9_.]+)\s+total_ms=([0-9.+\-Ee]+)\b.*$", re.MULTILINE)
SUMMARY_RE = re.compile(r"DBG_SCF_SUBSPACE_SUMMARY\s+(.+)")
KEYVAL_RE = re.compile(r"([A-Za-z0-9_]+)=([^\s]+)")
DAVIDSON_RE = re.compile(r"DBG_SCF_DAVIDSON\s+(.+)")
DAVIDSON_REJECT_RE = re.compile(r"DBG_SCF_DAVIDSON_REJECT\s+(.+)")
TIME_RSS_RE = re.compile(r"Maximum resident set size \(kbytes\):\s+(\d+)")


def parse_keyvals(text: str) -> Dict[str, Any]:
    result: Dict[str, Any] = {}
    for key, value in KEYVAL_RE.findall(text):
        try:
            if any(ch in value for ch in ".eE"):
                result[key] = float(value)
            else:
                result[key] = int(value)
        except ValueError:
            result[key] = value
    return result


def parse_tb_output(stdout: str, stderr: str, elapsed: float, returncode: int, rss_kib: Optional[int]) -> Dict[str, Any]:
    text = stdout + "\n" + stderr
    energy_match = ENERGY_RE.search(text)
    iter_match = ITER_RE.search(text)
    summary_match = SUMMARY_RE.search(text)

    buckets: Dict[str, float] = {}
    for name, value in TIME_BUCKET_RE.findall(text):
        try:
            buckets[name] = float(value)
        except ValueError:
            pass

    davidson_lines = [parse_keyvals(m.group(1)) for m in DAVIDSON_RE.finditer(text)]
    davidson_rejects = [parse_keyvals(m.group(1)) for m in DAVIDSON_REJECT_RE.finditer(text)]
    total_davidson_ms = sum(float(row.get("total_ms", 0.0)) for row in davidson_lines)
    correction_ms = sum(float(row.get("correction_ms", 0.0)) for row in davidson_lines)
    project_ms = sum(float(row.get("project_ms", 0.0)) for row in davidson_lines)
    residual_ms = sum(float(row.get("residual_ms", 0.0)) for row in davidson_lines)
    solve_ms = sum(float(row.get("solve_ms", 0.0)) for row in davidson_lines)

    return {
        "returncode": returncode,
        "elapsed_s": elapsed,
        "rss_kib": rss_kib,
        "energy_ha": float(energy_match.group(1)) if energy_match else None,
        "iterations": int(iter_match.group(1)) if iter_match else None,
        "timing_buckets_ms": buckets,
        "subspace_summary": parse_keyvals(summary_match.group(1)) if summary_match else None,
        "davidson_line_count": len(davidson_lines),
        "davidson_reject_count": len(davidson_rejects),
        "davidson_total_ms": total_davidson_ms,
        "davidson_correction_ms": correction_ms,
        "davidson_project_ms": project_ms,
        "davidson_residual_ms": residual_ms,
        "davidson_solve_ms": solve_ms,
        "stdout_tail": stdout[-4000:],
        "stderr_tail": stderr[-4000:],
    }


def run_with_time(cmd: List[str], env: Dict[str, str], out_dir: Path, label: str, timeout_s: int) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    stdout_path = out_dir / f"{label}.stdout.log"
    stderr_path = out_dir / f"{label}.stderr.log"
    time_path = out_dir / f"{label}.time.log"

    time_cmd = ["/usr/bin/time", "-v", "-o", str(time_path)] + cmd
    started = time.perf_counter()
    proc = subprocess.run(
        time_cmd,
        cwd=ROOT,
        env=env,
        text=True,
        capture_output=True,
        timeout=timeout_s,
    )
    elapsed = time.perf_counter() - started
    stdout_path.write_text(proc.stdout)
    stderr_path.write_text(proc.stderr)

    rss_kib = None
    if time_path.exists():
        m = TIME_RSS_RE.search(time_path.read_text())
        if m:
            rss_kib = int(m.group(1))

    parsed = parse_tb_output(proc.stdout, proc.stderr, elapsed, proc.returncode, rss_kib)
    parsed["label"] = label
    parsed["command"] = cmd
    parsed["time_log"] = str(time_path)
    parsed["stdout_log"] = str(stdout_path)
    parsed["stderr_log"] = str(stderr_path)
    return parsed


def base_env() -> Dict[str, str]:
    env = os.environ.copy()
    env.setdefault("TB_DEBUG_SCF_TIMING", "1")
    env.setdefault("TB_DEBUG_SCF_SUBSPACE", "1")
    env.setdefault("TB_DEBUG_SCF_DAVIDSON", "1")
    return env


def strict_lobpcg_env(threads: int, cycles: int) -> Dict[str, str]:
    env = base_env()
    env.update(
        {
            "TB_SCF_SUBSPACE": "1",
            "TB_SCF_SUBSPACE_ALGORITHM": "lobpcg",
            "TB_SCF_SUBSPACE_DAVIDSON": "1",
            "TB_SCF_SUBSPACE_LOBPCG": "1",
            "TB_SCF_SUBSPACE_LOBPCG_CYCLES": str(cycles),
            "TB_SCF_SUBSPACE_THREADS": str(threads),
            "TB_SCF_SUBSPACE_MIN_WORK_PER_THREAD": "1",
            "TB_SCF_SUBSPACE_DAVIDSON_PROBE_FACTOR": "1000000",
        }
    )
    return env


def loose_lobpcg_env(threads: int, cycles: int, residual: str = "1e-6") -> Dict[str, str]:
    env = strict_lobpcg_env(threads, cycles)
    env.update(
        {
            "TB_SCF_SUBSPACE_RESIDUAL": residual,
            "TB_SCF_SUBSPACE_MAX_OCC_DELTA": "1e-3",
            "TB_SCF_SUBSPACE_MAX_REDUCED_DENSITY": "1e-3",
            "TB_SCF_SUBSPACE_MAX_DENSITY": "1e-2",
            "TB_SCF_SUBSPACE_FULL_PERIOD": "6",
        }
    )
    return env


def tb_energy_cmd(xyz: Path) -> List[str]:
    return [str(DEFAULT_BIN), "run", str(xyz), "--accuracy", "1.0"]


def tb_grad_cmd(xyz: Path, grad_file: Path) -> List[str]:
    return [str(DEFAULT_BIN), "run", str(xyz), "--accuracy", "1.0", "--grad", str(grad_file)]


def extract_floats(text: str) -> List[float]:
    return [float(x) for x in re.findall(r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[Ee][-+]?\d+)?", text)]


def compare_float_streams(a: str, b: str) -> Dict[str, Any]:
    fa = extract_floats(a)
    fb = extract_floats(b)
    n = min(len(fa), len(fb))
    diffs = [abs(fa[i] - fb[i]) for i in range(n)]
    sq = sum(d * d for d in diffs)
    return {
        "count_a": len(fa),
        "count_b": len(fb),
        "count_compared": n,
        "text_equal": a == b,
        "max_abs_delta": max(diffs) if diffs else None,
        "rms_delta": math.sqrt(sq / n) if n else None,
    }


def run_gradient_pair(xyz: Path, env_a: Dict[str, str], env_b: Dict[str, str], out_dir: Path, label: str) -> Dict[str, Any]:
    grad_a = out_dir / f"{label}_a.grad"
    grad_b = out_dir / f"{label}_b.grad"
    a = run_with_time(tb_grad_cmd(xyz, grad_a), env_a, out_dir, f"{label}_grad_a", 900)
    b = run_with_time(tb_grad_cmd(xyz, grad_b), env_b, out_dir, f"{label}_grad_b", 900)
    text_a = grad_a.read_text() if grad_a.exists() else ""
    text_b = grad_b.read_text() if grad_b.exists() else ""
    return {
        "label": label,
        "a": a,
        "b": b,
        "grad_file_a": str(grad_a),
        "grad_file_b": str(grad_b),
        "gradient_float_delta": compare_float_streams(text_a, text_b),
        "energy_delta_ha": (b["energy_ha"] - a["energy_ha"]) if a["energy_ha"] is not None and b["energy_ha"] is not None else None,
        "iteration_delta": (b["iterations"] - a["iterations"]) if a["iterations"] is not None and b["iterations"] is not None else None,
    }


def summarize_efficiency(runs: Dict[str, Dict[str, Any]], prefix: str, threads: Iterable[int]) -> List[Dict[str, Any]]:
    base = runs[f"{prefix}_t1"]
    base_wall = base["elapsed_s"]
    base_sub = base.get("timing_buckets_ms", {}).get("eigensolver.solve")
    base_dav = base.get("davidson_total_ms")
    rows = []
    for t in threads:
        row = runs[f"{prefix}_t{t}"]
        speed_wall = base_wall / row["elapsed_s"] if row["elapsed_s"] else None
        speed_sub = base_sub / row.get("timing_buckets_ms", {}).get("eigensolver.solve") if base_sub and row.get("timing_buckets_ms", {}).get("eigensolver.solve") else None
        speed_dav = base_dav / row.get("davidson_total_ms") if base_dav and row.get("davidson_total_ms") else None
        rows.append(
            {
                "threads": t,
                "wall_speedup": speed_wall,
                "wall_efficiency": speed_wall / t if speed_wall is not None else None,
                "eigensolver_solve_speedup": speed_sub,
                "eigensolver_solve_efficiency": speed_sub / t if speed_sub is not None else None,
                "davidson_total_speedup": speed_dav,
                "davidson_total_efficiency": speed_dav / t if speed_dav is not None else None,
            }
        )
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--xyz", type=Path, default=DEFAULT_XYZ)
    parser.add_argument("--out", type=Path, default=ROOT / "target" / "lobpcg_0020_validation")
    parser.add_argument("--threads", default="1,2,4,8")
    parser.add_argument("--timeout", type=int, default=900)
    parser.add_argument("--skip-grad", action="store_true")
    args = parser.parse_args()

    threads = [int(x) for x in args.threads.split(",") if x.strip()]
    args.out.mkdir(parents=True, exist_ok=True)

    if not DEFAULT_BIN.exists():
        raise SystemExit(f"release binary not found: {DEFAULT_BIN}")

    runs: Dict[str, Dict[str, Any]] = {}
    runs["default"] = run_with_time(tb_energy_cmd(args.xyz), base_env(), args.out, "default", args.timeout)

    # Strict path should preserve parity.  It also measures overhead when explicitly forced.
    runs["strict_cycles3_t4"] = run_with_time(tb_energy_cmd(args.xyz), strict_lobpcg_env(4, 3), args.out, "strict_cycles3_t4", args.timeout)

    # One-cycle and three-cycle loose paths expose acceptance/work tradeoffs.
    for t in threads:
        runs[f"loose_cycles1_t{t}"] = run_with_time(tb_energy_cmd(args.xyz), loose_lobpcg_env(t, 1), args.out, f"loose_cycles1_t{t}", args.timeout)
    runs["loose_cycles3_t4"] = run_with_time(tb_energy_cmd(args.xyz), loose_lobpcg_env(4, 3), args.out, "loose_cycles3_t4", args.timeout)

    parity: Dict[str, Any] = {}
    if not args.skip_grad:
        parity["strict_vs_default"] = run_gradient_pair(args.xyz, base_env(), strict_lobpcg_env(4, 3), args.out, "strict_vs_default")
        parity["loose1_t4_vs_default"] = run_gradient_pair(args.xyz, base_env(), loose_lobpcg_env(4, 1), args.out, "loose1_t4_vs_default")

    summary = {
        "xyz": str(args.xyz),
        "runs": runs,
        "parallel_efficiency_loose_cycles1": summarize_efficiency(runs, "loose_cycles1", threads),
        "gradient_parity": parity,
    }
    output = args.out / "lobpcg_0020_validation_summary.json"
    output.write_text(json.dumps(summary, indent=2, sort_keys=True))
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
