#!/usr/bin/env python3
"""Reversed-order main-tree acceptance; existing immutable case records are reused."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
RUNNER = HERE / "run.py"


def load(path):
    return json.loads(path.read_text())


def case(label, variant, size, mode, repeats, candidate):
    path = HERE / (label + ".json")
    binary = "../gpu-precision-main-baseline" if variant == "baseline" else candidate
    policy = "cpu" if variant == "cpu" else "resident"
    command = [sys.executable, str(RUNNER), "measure", label, "--binary", binary,
               "--size", str(size), "--mode", mode, "--policy", policy,
               "--repeats", str(repeats), "--timeout", "150"]
    if not path.exists():
        completed = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=160)
        if completed.returncode:
            raise RuntimeError(completed.stdout[-5000:] + completed.stderr[-1500:])
    record = load(path)
    actual = hashlib.sha256((ROOT / record["binary"]).read_bytes()).hexdigest()
    expected_args = dict(binary=binary, size=size, mode=mode, policy=policy, repeats=repeats)
    if not record["passed"] or actual != record["binary_sha256"] or any(
            record["arguments"].get(key) != value for key, value in expected_args.items()):
        raise RuntimeError(f"Invalid or mismatched existing case: {path}")
    print(label, "cycles", [o["iterations"] for o in record["observations"]],
          "warm_ms", record["warm_median_ms"], "rss", record["max_rss_bytes"], flush=True)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("label")
    parser.add_argument("--sizes", type=int, nargs="+", default=[792, 1024])
    parser.add_argument("--modes", nargs="+", default=["runtime-fresh", "runtime-restart", "device-restart", "geometry-update", "fresh-session"])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--candidate", default="../gpu-precision-main-final")
    parser.add_argument("--restart-repeats", type=int, default=6)
    args = parser.parse_args()
    if not args.label.replace("-", "").isalnum() or min(args.repeats, args.restart_repeats) < 2:
        parser.error("Use a simple unique label and at least two observations")
    results = []
    destination = HERE / (args.label + "-summary.json")
    for size in args.sizes:
        for mode in args.modes:
            repeats = args.restart_repeats if mode in ("runtime-restart", "device-restart") else args.repeats
            cpu = case(f"{args.label}-{mode}-{size}-cpu", "cpu", size, mode, repeats, args.candidate)
            orders = {}
            for order, variants in [("ab", ["baseline", "candidate"]), ("ba", ["candidate", "baseline"])]:
                pair = {}
                for variant in variants:
                    pair[variant] = case(f"{args.label}-{mode}-{size}-{order}-{variant}",
                                         variant, size, mode, repeats, args.candidate)
                orders[order] = pair
            limit = 2e-5 if size <= 528 else 5e-5
            errors = {variant: max(abs(a["energy_hartree"] - b["energy_hartree"])
                      for order in orders.values()
                      for a, b in zip(order[variant]["observations"], cpu["observations"]))
                      for variant in ("baseline", "candidate")}
            medians = {variant: statistics.median(o["wall_ms"] for order in orders.values()
                       for o in order[variant]["observations"][1:])
                       for variant in ("baseline", "candidate")}
            delta = medians["candidate"] - medians["baseline"]
            row = dict(size=size, mode=mode, energy_limit=limit, max_cpu_error=errors,
                       numerical_pass=errors["candidate"] <= limit,
                       warm_ms=medians, delta_ms=delta,
                       delta_percent=100.0 * delta / medians["baseline"],
                       peak_rss_bytes={variant: max(order[variant]["max_rss_bytes"] for order in orders.values())
                                      for variant in ("baseline", "candidate")},
                       cpu_warm_ms=cpu["warm_median_ms"], cpu_peak_rss_bytes=cpu["max_rss_bytes"],
                       order_warm_ms={order: {variant: r["warm_median_ms"] for variant, r in records.items()}
                                      for order, records in orders.items()},
                       cycles={order: {variant: [o["iterations"] for o in r["observations"]]
                                       for variant, r in records.items()} for order, records in orders.items()})
            results.append(row)
            destination.write_text(json.dumps(dict(runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                rows=results, all_numerical_pass=all(r["numerical_pass"] for r in results)), indent=2) + "\n")
            print("ACCEPTANCE", json.dumps(row), flush=True)
    return 0 if all(row["numerical_pass"] for row in results) else 1


if __name__ == "__main__":
    sys.exit(main())
