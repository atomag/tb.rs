#!/usr/bin/env python3
"""Validate and summarize the fixed-binary, reversed-order revgxtb measurements."""
from __future__ import annotations
import argparse
import json
import math
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[1] / "target/revgxtb-opt"
CASES = [("H2O", 0), ("H2O", 2), ("CH4", 1), ("H2O-dimer", 1),
         ("C3H8", 1), ("CH4-dimer", 1)]
FIELDS = ("native_ms", "space_ms", "upload_ms", "model_ms", "solve_ms", "total_ms")


def records(label: str, backend: str, case: str, grid: int) -> tuple[dict, list[dict]]:
    runs, processes = [], []
    for repeat in (2, 3):
        stem = f"{label}-{backend}-{case}-g{grid}-r{repeat}"
        runs.append(json.loads((ROOT / f"{stem}.json").read_text()))
        processes.append(json.loads((ROOT / f"{stem}-process.json").read_text()))
    assert all(p["exit_code"] == 0 for p in processes)
    assert len({p["binary_sha256"] for p in processes}) == 1
    warm = [r for run in runs for r in run["warm"]]
    assert len(warm) == 10
    result = {key: statistics.median(r[key] for r in warm) for key in FIELDS}
    result.update(
        cold_total_ms=[r["cold"]["total_ms"] for r in runs],
        peak_rss_bytes=max(p["metrics"]["maximum resident set size"] for p in processes),
        peak_footprint_bytes=max(p["metrics"]["peak memory footprint"] for p in processes),
        rss_samples=[p["metrics"]["maximum resident set size"] for p in processes],
        footprint_samples=[p["metrics"]["peak memory footprint"] for p in processes],
        binary_sha256=processes[0]["binary_sha256"],
        iterations=warm[0]["iterations"],
        control_bytes=warm[0]["control_bytes"],
    )
    return result, [r for run in runs for r in [run["cold"], *run["warm"]]]


def agreement(reference: dict, actual: list[dict]) -> dict:
    errors = {}
    for field in ("energy", "density", "gradient", "coordinates"):
        expected = reference[field] if isinstance(reference[field], list) else [reference[field]]
        worst = 0.0
        for row in actual:
            values = row[field] if isinstance(row[field], list) else [row[field]]
            assert len(expected) == len(values)
            assert all(math.isfinite(v) for v in values)
            worst = max(worst, max(abs(x-y) for x, y in zip(expected, values)))
        errors[field] = worst
        assert worst < (1e-8 if field == "energy" else 1e-7), (field, worst)
    assert all(row["iterations"] == reference["iterations"] for row in actual)
    return errors


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", default="baseline")
    parser.add_argument("--after", default="optimized")
    parser.add_argument("--output", type=Path, default=ROOT / "summary.json")
    args = parser.parse_args()
    output = []
    for case, grid in CASES:
        current = {}
        for backend in ("cpu", "gpu"):
            before, old = records(args.before, backend, case, grid)
            after, new = records(args.after, backend, case, grid)
            errors = agreement(old[0], old + new)
            row = {"case": case, "grid": grid, "backend": backend,
                   "before": before, "after": after, "errors": errors,
                   "speedup": before["total_ms"] / after["total_ms"],
                   "saved_ms": before["total_ms"] - after["total_ms"],
                   "time_change_pct": 100 * (after["total_ms"] / before["total_ms"] - 1)}
            output.append(row)
            current[backend] = new
            print(f"{case:10} g{grid} {backend} {before['total_ms']:.3f} -> {after['total_ms']:.3f} ms "
                  f"{row['speedup']:.3f}x RSS {before['peak_rss_bytes']/2**20:.2f} -> "
                  f"{after['peak_rss_bytes']/2**20:.2f} MiB footprint "
                  f"{before['peak_footprint_bytes']/2**20:.2f} -> {after['peak_footprint_bytes']/2**20:.2f} MiB")
        cross = agreement(current["cpu"][0], current["gpu"])
        output[-1]["cpu_gpu_errors"] = cross
    args.output.write_text(json.dumps(output, indent=2))
    print("ALL_NUMERICAL_COMPARISONS_PASSED")


if __name__ == "__main__":
    main()
