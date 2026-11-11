#!/usr/bin/env python3
"""Compare Rust g-xTB (CPU/WebGPU) against the archived Fortran xtb --gxtb baseline.

By default, loads Fortran timings, peak RSS, and energies from
`benchmarks/gxtb-fortran-baseline-20261111.json` without re-running the Fortran binary.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BASELINE = ROOT / "benchmarks/gxtb-fortran-baseline-20261111.json"
DEFAULT_RUSTBIN = ROOT / "target/release/memory-phases-bench"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_rust(
    rust_bin: Path,
    xyz_path: Path,
    charge: int,
    uhf: int,
    op: str,
    method: str,
    mode: str,
    reps: int,
    threads: int,
) -> dict:
    cmd = [
        "/usr/bin/time",
        "-l",
        str(rust_bin),
        method,
        str(xyz_path),
        str(charge),
        str(uhf),
        op,
        mode,
        str(reps),
    ]
    env = {k: v for k, v in os.environ.items() if not k.startswith("TB_")}
    env["TB_THREADS"] = str(threads)
    env["RAYON_NUM_THREADS"] = str(threads)
    t0 = time.perf_counter()
    p = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True)
    wall = time.perf_counter() - t0
    if p.returncode != 0:
        raise RuntimeError(f"Rust command failed ({cmd}):\n{p.stderr}")
    rss_m = re.search(r"(\d+)\s+maximum resident set size", p.stderr)
    rss = int(rss_m.group(1)) if rss_m else None
    rows = [json.loads(line) for line in p.stdout.splitlines() if line.startswith("{")]
    return {
        "proc_wall_s": round(wall, 4),
        "rep_walls_ms": [round(r["wall_s"] * 1000, 2) for r in rows],
        "rss_mb": round(rss / (1024 * 1024), 2) if rss else None,
        "energy": rows[-1]["energy"] if rows else None,
        "iters": rows[-1]["iterations"] if rows else None,
        "nao": rows[-1]["n"] if rows else None,
        "nat": rows[-1]["nat"] if rows else None,
        "rc": p.returncode,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE)
    parser.add_argument("--rust-bin", type=Path, default=DEFAULT_RUSTBIN)
    parser.add_argument("--case", action="append", help="Filter by case name")
    parser.add_argument("--op", choices=("energy", "gradient"), help="Filter by operation")
    parser.add_argument(
        "--print-archived",
        action="store_true",
        help="Print archived baseline comparison without running Rust binary",
    )
    parser.add_argument("--output", type=Path, help="Write JSON comparison output")
    args = parser.parse_args()

    baseline = json.loads(args.baseline.read_text())
    results = []
    for rec in baseline["records"]:
        if args.case and rec["case"] not in args.case:
            continue
        if args.op and rec["op"] != args.op:
            continue
        xyz_path = ROOT / rec["xyz"]
        if sha256(xyz_path) != rec["xyz_sha256"]:
            raise RuntimeError(f"Geometry SHA-256 mismatch for {rec['xyz']}")

        if args.print_archived:
            entry = dict(rec)
        else:
            r1 = run_rust(
                args.rust_bin, xyz_path, rec["charge"], rec["uhf"], rec["op"], "gxtb-cpu", "fresh", 1, 1
            )
            r4 = run_rust(
                args.rust_bin, xyz_path, rec["charge"], rec["uhf"], rec["op"], "gxtb-cpu", "fresh", 1, 4
            )
            g4 = run_rust(
                args.rust_bin, xyz_path, rec["charge"], rec["uhf"], rec["op"], "gxtb-gpu", "warm", 2, 4
            )
            entry = {
                **rec,
                "rust_cpu_1t_fresh": r1,
                "rust_cpu_4t_fresh": r4,
                "rust_gpu_warm2": g4,
            }
        results.append(entry)
        f_best_s = min(entry["fortran_1t"]["wall_s"], entry["fortran_4t"]["wall_s"])
        r_cpu4_s = entry["rust_cpu_4t_fresh"]["rep_walls_ms"][-1] / 1000.0
        r_gpu_s = entry["rust_gpu_warm2"]["rep_walls_ms"][-1] / 1000.0
        print(
            f"{entry['case']:24s} {entry['op']:8s} (nao={entry['nao']:4d}): "
            f"Fortran(1T/4T)={entry['fortran_1t']['wall_s']:.3f}s/{entry['fortran_4t']['wall_s']:.3f}s "
            f"({entry['fortran_1t']['rss_mb']:.1f}/{entry['fortran_4t']['rss_mb']:.1f} MiB) | "
            f"Rust CPU(1T/4T)={entry['rust_cpu_1t_fresh']['rep_walls_ms'][-1]/1000.0:.3f}s/{r_cpu4_s:.3f}s "
            f"({entry['rust_cpu_1t_fresh']['rss_mb']:.1f}/{entry['rust_cpu_4t_fresh']['rss_mb']:.1f} MiB, "
            f"{f_best_s/r_cpu4_s:.2f}x) | "
            f"Rust GPU(cold/warm)={entry['rust_gpu_warm2']['rep_walls_ms'][0]/1000.0:.3f}s/{r_gpu_s:.3f}s "
            f"({entry['rust_gpu_warm2']['rss_mb']:.1f} MiB, {f_best_s/r_gpu_s:.2f}x)"
        )

    if args.output:
        args.output.write_text(
            json.dumps(
                {
                    "baseline_path": str(args.baseline),
                    "rust_bin_sha256": sha256(args.rust_bin) if not args.print_archived else None,
                    "records": results,
                },
                indent=2,
            )
            + "\n"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
