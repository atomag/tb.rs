#!/usr/bin/env python3
"""Audit existing Rust/Fortran D3 drivers using their in-process timing fields.

Run from the workspace root. Parsing, model construction, the reference call,
and warmups are excluded from the reported per-evaluation kernel time. Process
wall/CPU/RSS are recorded separately. Kernel algorithms are left unchanged.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import time
from datetime import datetime, timezone

BINARIES = {
    "rust": Path("target/release/examples/d3_file_benchmark"),
    "fortran": Path("ref/tblite/build/_deps/s-dftd3-build/app/d3-fortran-bench"),
}
CASES = [
    ("caffeine24", "bench_data/caffeine.xyz"),
    ("caffeine96", "bench_data/caffeine4_dense.xyz"),
    ("caffeine192", "bench_data/caffeine8_dense.xyz"),
    ("caffeine288", "bench_data/caffeine12_dense.xyz"),
    ("tio2_12", "target/d3-rust-fortran-bench/inputs/tio2_1x1x2_cluster.xyz"),
    ("tio2_48", "target/d3-rust-fortran-bench/inputs/tio2_2x2x2_cluster.xyz"),
    ("tio2_108", "target/d3-rust-fortran-bench/inputs/tio2_3x3x2_cluster.xyz"),
    ("tio2_192", "target/d3-rust-fortran-bench/inputs/tio2_4x4x2_cluster.xyz"),
]


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def command(args: list[str]) -> str:
    p = subprocess.run(args, text=True, capture_output=True, timeout=15)
    return p.stdout.strip() if p.returncode == 0 else p.stderr.strip()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["serial", "scaling"])
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--frozen", action="store_true", help="Use the preserved baseline snapshot")
    args = parser.parse_args()
    if args.rounds < 2 or args.rounds % 2:
        parser.error("rounds must be even and at least two for reversed pairs")
    out = Path("target/d3-rust-fortran-bench/equal-work-audit")
    out.mkdir(parents=True, exist_ok=True)
    raw_path = out / (args.phase + "-raw.jsonl")
    if raw_path.exists():
        raise FileExistsError(f"Preserve existing evidence: {raw_path}")
    cases = CASES if args.phase == "serial" else [CASES[3], CASES[7]]
    threads = [1] if args.phase == "serial" else [1, 2, 4, 8]
    paths = list(BINARIES.values()) + [Path(p) for _, p in cases]
    paths += list(Path("crates/dftd3/src").rglob("*.rs"))
    paths += list(Path("crates/mctc/src").rglob("*.rs"))
    paths += [Path("Cargo.toml"), Path("Cargo.lock"), Path(__file__),
              Path("crates/tb/examples/d3_file_benchmark.rs"),
              Path("target/d3-rust-fortran-bench/fortran_bench.f90"),
              Path("ref/tblite/build/_deps/s-dftd3-build/libs-dftd3.a"),
              Path("ref/tblite/build/_deps/mctc-lib-build/libmctc-lib.a"),
              Path("ref/tblite/build/_deps/s-dftd3-build/CMakeFiles/s-dftd3-lib.dir/flags.make")]
    binaries = BINARIES.copy()
    if args.frozen:
        frozen = json.loads((out / "frozen-manifest.json").read_text())
        snapshot = out / "snapshot"
        binaries = {name: snapshot / p for name, p in BINARIES.items()}
        cases = [(name, str(snapshot / p)) for name, p in cases]
        paths = [Path(p) for p in frozen] + [Path(__file__)]
        for p, digest in frozen.items():
            if sha(Path(p)) != digest:
                raise ValueError(f"Frozen snapshot changed: {p}")
    hashes = {str(p): sha(p) for p in paths}
    base_env = os.environ.copy()
    for key in list(base_env):
        if key.startswith(("OMP_", "GOMP_", "KMP_")):
            del base_env[key]
    base_env.update(OMP_DYNAMIC="FALSE", OMP_SCHEDULE="static")
    metadata = {
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "phase": args.phase, "rounds": args.rounds, "frozen": args.frozen,
        "git_head": command(["git", "rev-parse", "HEAD"]),
        "git_status": command(["git", "status", "--short"]),
        "cpu": command(["sysctl", "-n", "machdep.cpu.brand_string"]),
        "logical_cpus": os.cpu_count(), "load_start": os.getloadavg(),
        "rustc": command(["rustc", "--version"]),
        "gfortran": command(["gfortran", "--version"]),
        "source_binary_input_sha256_before": hashes,
        "protocol": f"{args.rounds} alternating R/F, F/R pairs; one sample per process; equal iterations; 3 warmups; internal ns/eval; startup excluded",
        "settings": {"s6": 1.0, "s8": 0.7875, "s9": 1.0, "a1": 0.4289,
                     "a2": 4.4407, "alp": 14.0, "cutoffs_bohr": [40, 60, 40],
                     "periodic": False, "OMP_DYNAMIC": "FALSE", "OMP_SCHEDULE": "static"},
        "limitations": ["CPU affinity is not pinned", "Rust computes gradient norm checksums inside timing; Fortran does so outside timing", "norm checks are not componentwise gradient validation"],
    }
    (out / (args.phase + "-metadata.json")).write_text(json.dumps(metadata, indent=2) + "\n")
    records: list[dict] = []
    with raw_path.open("x") as raw:
        def run(backend: str, case: str, path: str, mode: str,
                nt: int, iterations: int, round_no: int) -> dict:
            env = dict(base_env, OMP_NUM_THREADS=str(nt), RAYON_NUM_THREADS=str(nt), TB_THREADS=str(nt))
            argv = ["/usr/bin/time", "-l", str(binaries[backend]), path, mode,
                    str(iterations), "1", "3"]
            start = time.perf_counter()
            p = subprocess.run(argv, env=env, capture_output=True, text=True, timeout=20)
            elapsed = time.perf_counter() - start
            row = dict(backend=backend, case=case, mode=mode, threads=nt,
                       iterations=iterations, round=round_no, argv=argv,
                       process_wall_s=elapsed, returncode=p.returncode,
                       stdout=p.stdout, stderr=p.stderr)
            if p.returncode == 0:
                fields = p.stdout.strip().splitlines()[0].split(",")
                if len(fields) != 12 or fields[0] != backend or fields[1] != mode:
                    raise ValueError(f"Unexpected driver output: {p.stdout}")
                row.update(atoms=int(fields[2]), ns_per_eval=float(fields[6]),
                           energy=float(fields[9]), grad_l2_sq=float(fields[10]), sigma_l2_sq=float(fields[11]))
                for key in ("ns_per_eval", "energy", "grad_l2_sq", "sigma_l2_sq"):
                    if not math.isfinite(row[key]):
                        raise ValueError(f"Nonfinite output: {row}")
                if row["ns_per_eval"] <= 0:
                    raise ValueError("Timer must advance")
                rss = re.search(r"(\d+)\s+maximum resident set size", p.stderr)
                row["peak_rss_bytes"] = int(rss.group(1)) if rss else None
            raw.write(json.dumps(row) + "\n")
            raw.flush()
            if p.returncode:
                raise RuntimeError(f"Driver failed: {row}")
            records.append(row)
            return row

        summaries = []
        for case, path in cases:
            for mode in ("energy", "gradient"):
                pilots = [run(b, case, path, mode, 1, 1, -1) for b in BINARIES]
                iterations = max(1, min(1000, math.ceil(50_000_000 / max(p["ns_per_eval"] for p in pilots))))
                for nt in threads:
                    block = []
                    for rr in range(args.rounds):
                        order = ["rust", "fortran"] if rr % 2 == 0 else ["fortran", "rust"]
                        block.extend(run(b, case, path, mode, nt, iterations, rr) for b in order)
                    r = [x for x in block if x["backend"] == "rust"]
                    f = [x for x in block if x["backend"] == "fortran"]
                    rm = statistics.median(x["ns_per_eval"] for x in r) / 1e6
                    fm = statistics.median(x["ns_per_eval"] for x in f) / 1e6
                    err = max(abs(x["energy"] - y["energy"]) for x, y in zip(r, f))
                    summary = dict(case=case, atoms=r[0]["atoms"], mode=mode, threads=nt,
                                   iterations=iterations, rust_ms=rm, fortran_ms=fm,
                                   rust_over_fortran=rm/fm, max_energy_error_eh=err,
                                   rust_range_ms=[min(x["ns_per_eval"] for x in r)/1e6,max(x["ns_per_eval"] for x in r)/1e6],
                                   fortran_range_ms=[min(x["ns_per_eval"] for x in f)/1e6,max(x["ns_per_eval"] for x in f)/1e6])
                    summaries.append(summary)
                    print(json.dumps(summary), flush=True)
                    if err > 1e-9:
                        raise ValueError(f"Energy parity failed: {summary}")
    hashes_after = {str(p): sha(p) for p in paths}
    metadata.update(finished_utc=datetime.now(timezone.utc).isoformat(), load_end=os.getloadavg(),
                    hashes_unchanged=hashes_after == hashes)
    (out / (args.phase + "-metadata.json")).write_text(json.dumps(metadata, indent=2) + "\n")
    (out / (args.phase + "-summary.json")).write_text(json.dumps(summaries, indent=2) + "\n")
    if hashes_after != hashes:
        raise RuntimeError("Source, binary, or input changed during the audit")
    print(f"SAVED {out}; all source/binary/input hashes unchanged", flush=True)


if __name__ == "__main__":
    main()
