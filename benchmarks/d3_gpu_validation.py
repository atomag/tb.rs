#!/usr/bin/env python3
"""Hardware GPU D3 acceptance against the Rust f64 CPU implementation.

Runs only the Rust acceptance executable. No Fortran executable is invoked.
Each example invocation compares all eight checked-in physical fixtures and
repeats ten resident graphs without intermediate transfers. Reported timing is
host encoding + submission + completion per graph, excluding result readback.
This campaign establishes precision/residency; it is not a CPU/GPU speed claim.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import platform
import statistics
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "benchmarks/d3-rust-delivery-20260909/inputs"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="benchmarks/d3-wgpu-20260909")
    parser.add_argument("--rounds", type=int, default=4)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("rounds must be positive")
    out = (ROOT / args.output).resolve()
    if not out.is_relative_to(ROOT):
        parser.error("output must remain inside the workspace")
    out.mkdir(parents=True, exist_ok=True)
    if (out / "summary.json").exists():
        raise FileExistsError("Preserve the existing campaign; select a new output directory")
    binary = ROOT / "target/release/examples/d3_gpu_acceptance"
    paths = list((ROOT / "crates/dftd3").rglob("*.rs"))
    paths += list((ROOT / "crates/dftd3").rglob("*.wgsl"))
    paths += list((ROOT / "crates/mctc/src").rglob("*.rs"))
    paths += list(INPUT.glob("*.xyz"))
    paths += [ROOT / p for p in ["Cargo.lock", "Cargo.toml", "crates/dftd3/Cargo.toml", "crates/mctc/Cargo.toml"]]
    paths += [binary, Path(__file__).resolve()]
    paths = sorted(set(paths))
    hashes = {str(p.relative_to(ROOT)): sha(p) for p in paths}
    metadata = {
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "platform": platform.platform(), "load_start": os.getloadavg(),
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "rustc": subprocess.check_output(["rustc", "--version"], cwd=ROOT, text=True).strip(),
        "sha256_before": hashes, "rounds": args.rounds,
        "model": "PBE-D3(BJ)+ATM", "cutoffs_bohr": [40, 60, 40],
        "relative_tolerance": 1e-3,
        "gradient_error": "L2 norm difference / CPU L2 norm, plus Linf difference / CPU Linf norm",
        "timing": "Host encode+submit+completion / 10 resident graphs; no intermediate upload/readback; not a pure GPU timestamp",
        "limitations": ["One Apple Metal adapter", "Finite nonperiodic clusters", "Unpinned host scheduling", "Tiny individual components are assessed with normwise and absolute errors"],
    }
    all_rows = []
    for round_index in range(args.rounds):
        start = time.perf_counter()
        p = subprocess.run([str(binary)], cwd=ROOT, capture_output=True, text=True, timeout=15)
        (out / f"run-{round_index}.txt").write_text(p.stdout + p.stderr)
        if p.returncode:
            raise RuntimeError(f"Acceptance failed: {p.returncode}: {p.stderr}")
        lines = p.stdout.splitlines()
        if "ACCEPTED 8 fixtures" not in lines:
            raise RuntimeError("All eight fixtures must actually execute")
        metadata.setdefault("adapter", lines[0])
        reader = csv.DictReader(io.StringIO("\n".join(lines[1:-1])))
        rows = list(reader)
        if len(rows) != 8:
            raise RuntimeError(f"Expected eight records, received {len(rows)}")
        for row in rows:
            for field in list(row):
                if field != "case":
                    row[field] = float(row[field])
                    if not math.isfinite(row[field]):
                        raise RuntimeError(f"Nonfinite acceptance output: {row}")
            for field in ["E_rel", "g_L2_rel", "g_Linf_rel", "sigma_rel", "cn_rel", "bj_rel", "atm_rel"]:
                if row[field] >= 1e-3:
                    raise RuntimeError(f"Precision target failed: {row}")
            row.update(round=round_index, process_wall_s=time.perf_counter()-start)
        all_rows.extend(rows)
    after = {str(p.relative_to(ROOT)): sha(p) for p in paths}
    if after != hashes:
        raise RuntimeError("Source/input/binary changed during acceptance")
    metadata.update(provenance_unchanged=True, load_end=os.getloadavg())
    summaries = []
    for name in dict.fromkeys(row["case"] for row in all_rows):
        rows = [row for row in all_rows if row["case"] == name]
        summary = {key: max(row[key] for row in rows) for key in rows[0] if key not in ["case", "round", "process_wall_s", "resident_wall_ms"]}
        summary["case"] = name
        summary["resident_wall_ms"] = statistics.median(row["resident_wall_ms"] for row in rows)
        summary["min_resident_wall_ms"] = min(row["resident_wall_ms"] for row in rows)
        summary["max_resident_wall_ms"] = max(row["resident_wall_ms"] for row in rows)
        summaries.append(summary)
    for name in ["final-tests.txt", "finite-difference.txt", "clippy.txt", "clippy-final.txt", "acceptance-build.txt"]:
        source = ROOT / "target/d3-wgpu-20260909" / name
        if source.exists():
            (out / name).write_bytes(source.read_bytes())
    (out / "summary.json").write_text(json.dumps({"metadata": metadata, "summary": summaries, "runs": all_rows}, indent=2)+"\n")
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(summaries[0]), lineterminator="\n")
    writer.writeheader(); writer.writerows(summaries)
    (out / "summary.csv").write_text(stream.getvalue())
    print(metadata["adapter"])
    print(stream.getvalue())
    print("Provenance unchanged; all eight fixtures passed", args.rounds, "rounds")
    print("Saved", out.relative_to(ROOT))


if __name__ == "__main__":
    main()
