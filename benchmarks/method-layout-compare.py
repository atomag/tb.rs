#!/usr/bin/env python3
"""Compare immutable memory-phases-bench builds across method-layout changes.

Build both binaries with identical Cargo profiles/features and save them before
running this probe. The timed region belongs to the Rust probe. Fresh mode
rebuilds the session; warm mode reuses geometry and resets electronic state.
First-call latency and process peak RSS are recorded separately. Performance
acceptance uses a paired bootstrap upper bound for repeated-call time.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
CASES = (
    ("gfn2-co2-energy", "gfn2", "CO2.xyz", 0, 0, "energy"),
    ("gfn2-co2-gradient", "gfn2", "CO2.xyz", 0, 0, "gradient"),
    ("gfn2-open-shell", "gfn2-spin", "H2O_plus.xyz", 1, 1, "energy"),
    ("gfn2-periodic", "gfn2", "TiO2_rutile.poscar", 0, 0, "energy"),
    ("gfn2-medium", "gfn2", "07-mb33.xyz", 0, 0, "energy"),
    ("gxtb-control", "gxtb-cpu", "CO2.xyz", 0, 0, "energy"),
)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def numerical_payload(row: dict) -> dict:
    return {key: value for key, value in row.items()
            if key not in ("wall_s", "repetition")}


def compare_pairs(pairs: list[tuple[dict, dict]], bound: float) -> dict:
    logs = [math.log(b["steady_s"] / a["steady_s"]) for a, b in pairs]
    rng = random.Random(0)
    samples = sorted(math.exp(statistics.fmean(rng.choices(logs, k=len(logs))))
                     for _ in range(10000))
    lo, hi = samples[249], samples[9749]
    before = statistics.median(a["steady_s"] for a, _ in pairs)
    after = statistics.median(b["steady_s"] for _, b in pairs)
    return {
        "before_median_s": before,
        "after_median_s": after,
        "median_change_s": after - before,
        "paired_change_pct": 100 * math.expm1(statistics.fmean(logs)),
        "paired_ratio_ci95": [lo, hi],
        "upper_regression_bound_pct": 100 * (hi - 1),
        "noninferiority_pass": hi <= 1 + bound / 100,
        "first_call_before_median_s": statistics.median(a["first_s"] for a, _ in pairs),
        "first_call_after_median_s": statistics.median(b["first_s"] for _, b in pairs),
        "before_peak_rss_bytes": max(a["peak_rss_bytes"] for a, _ in pairs),
        "after_peak_rss_bytes": max(b["peak_rss_bytes"] for _, b in pairs),
        "pairs": len(pairs),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", required=True, type=Path)
    parser.add_argument("--after", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--pairs", type=int, default=12)
    parser.add_argument("--repetitions", type=int, default=96)
    parser.add_argument("--max-regression-pct", type=float, default=3.0)
    parser.add_argument("--case", action="append", choices=[c[0] for c in CASES])
    args = parser.parse_args()
    if sys.platform != "darwin":
        parser.error("peak RSS collection requires macOS /usr/bin/time -l")
    if args.pairs < 4 or args.repetitions < 4:
        parser.error("at least four pairs and four repetitions are required")
    binaries = {key: getattr(args, key).resolve(strict=True) for key in ("before", "after")}
    args.output.mkdir(parents=True, exist_ok=False)
    environment = os.environ.copy()
    environment["LC_ALL"] = "C"
    report = {"binary_sha256": {key: digest(path) for key, path in binaries.items()},
              "probe_sha256": digest(ROOT / "crates/tb/src/bin/memory-phases-bench.rs"),
              "platform": sys.platform, "order": "AB, BA alternating; serialized",
              "max_regression_pct": args.max_regression_pct,
              "environment": {key: value for key, value in environment.items()
                              if key.startswith(("RAYON", "OMP", "TB_"))}, "cases": []}
    (args.output / "provenance.json").write_text(json.dumps(report, indent=2))
    for name, method, geometry, charge, spin, operation in CASES:
        if args.case and name not in args.case:
            continue
        source = ROOT / "tests/parity_systems" / geometry
        for mode in ("fresh", "warm"):
            count = max(12, args.repetitions // 4) if name == "gfn2-periodic" else args.repetitions
            pairs = []
            reference = None
            for pair in range(args.pairs):
                current = {}
                for label in (("before", "after") if pair % 2 == 0 else ("after", "before")):
                    command = ["/usr/bin/time", "-l", str(binaries[label]), method,
                               str(source), str(charge), str(spin), operation, mode, str(count)]
                    stem = args.output / f"{name}-{mode}-{pair:02d}-{label}"
                    started = time.perf_counter()
                    process = subprocess.run(command, cwd=ROOT, env=environment,
                                             capture_output=True, text=True, timeout=60)
                    stem.with_suffix(".stdout.jsonl").write_text(process.stdout)
                    stem.with_suffix(".stderr.txt").write_text(process.stderr)
                    if process.returncode:
                        raise RuntimeError(f"{stem.name}: exit {process.returncode}; see saved stderr")
                    rows = [json.loads(line) for line in process.stdout.splitlines() if line.startswith("{")]
                    if len(rows) != count or any(not math.isfinite(r["wall_s"]) or r["wall_s"] <= 0 for r in rows):
                        raise RuntimeError(f"{stem.name}: missing or invalid timing records")
                    for row in rows:
                        if not row["converged"]:
                            raise RuntimeError(f"{stem.name}: unconverged result")
                        encoded = json.dumps(numerical_payload(row), sort_keys=True, allow_nan=False)
                        if reference is None:
                            reference = encoded
                        if encoded != reference:
                            raise RuntimeError(f"{stem.name}: numerical payload or SCF iterations changed")
                    rss = re.search(r"(?m)^\s*(\d+)\s+maximum resident set size\s*$", process.stderr)
                    if rss is None:
                        raise RuntimeError(f"{stem.name}: missing peak RSS")
                    current[label] = {"first_s": rows[0]["wall_s"],
                                      "steady_s": statistics.median(r["wall_s"] for r in rows[1:]),
                                      "peak_rss_bytes": int(rss.group(1)),
                                      "process_wall_s": time.perf_counter() - started}
                pairs.append((current["before"], current["after"]))
            summary = {"case": name, "mode": mode, "input_sha256": digest(source),
                       "repetitions_per_process": count, "numerical_identity": True,
                       "numerical_payload": json.loads(reference),
                       "pair_measurements": pairs, **compare_pairs(pairs, args.max_regression_pct)}
            report["cases"].append(summary)
            (args.output / "report.json").write_text(json.dumps(report, indent=2))
            print(json.dumps({key: value for key, value in summary.items()
                              if key not in ("pair_measurements", "numerical_payload")}), flush=True)
    report["passed"] = bool(report["cases"]) and all(c["noninferiority_pass"] for c in report["cases"])
    (args.output / "report.json").write_text(json.dumps(report, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
