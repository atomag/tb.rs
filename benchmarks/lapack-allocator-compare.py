"""Compare frozen allocator-refactor binaries on Osku; exclude all build work.

Usage: python3 benchmarks/lapack-allocator-compare.py kernel|gradient OUTPUT.json
Artifacts and binary manifests live in target/allocator-lapack-20260925.
For the shortest kernel use --case n66-k66-t1 --repetitions 2000 --warmup 1000.
Use --order BAAB for the complementary reverse-order comparison.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import statistics
import subprocess


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=["kernel", "gradient"])
    parser.add_argument("output", type=Path)
    parser.add_argument("--artifacts", type=Path, default=Path("target/allocator-lapack-20260925"))
    parser.add_argument("--repetitions", type=int, default=7)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--case", action="append", dest="selected_cases")
    parser.add_argument("--order", choices=["ABBA", "BAAB"], default="ABBA")
    args = parser.parse_args()
    if args.repetitions < 3:
        parser.error("at least three observations per process are required")
    if args.warmup < 1 or args.warmup > args.repetitions - 2:
        parser.error("warmup must exclude at least one observation and leave at least two")
    if args.output.exists():
        raise FileExistsError(args.output)
    root = args.artifacts
    baseline_gradient = json.loads((root / "baseline-manifest.json").read_text())
    baseline_kernel = json.loads((root / "baseline-kernel.json").read_text())
    candidate = json.loads((root / "candidate-final-manifest.json").read_text())
    expected = {
        "baseline": baseline_gradient["binary_sha256"] if args.suite == "gradient"
        else baseline_kernel[0]["binary_sha256"],
        "candidate": next(b["sha256"] for b in candidate["builds"] if b["kind"] == args.suite),
    }
    binaries = {
        "baseline": root / ("baseline-" + args.suite),
        "candidate": root / ("candidate-final-" + args.suite),
    }
    for label, path in binaries.items():
        if digest(path) != expected[label]:
            raise ValueError("pinned binary changed: " + str(path))
    if args.suite == "kernel":
        cases = [(f"n{n}-k{k}-t{threads}", threads, [str(n), str(k), str(args.repetitions)])
                 for n, k, threads in [(66, 66, 1), (396, 396, 1), (792, 792, 8), (792, 400, 8)]]
    else:
        cases = [(method + "-" + name, 8,
                  [method, "bench_data/" + name + ".xyz", "0", "0", "gradient", mode, str(args.repetitions)])
                 for method, name, mode in [
                     ("gxtb-cpu", "caffeine", "warm"),
                     ("gxtb-cpu", "caffeine6_dense", "warm"),
                     ("gxtb-cpu", "caffeine12_dense", "warm"),
                     ("gfn2", "caffeine", "fresh")]]
    if args.selected_cases:
        unknown = set(args.selected_cases) - {name for name, _, _ in cases}
        if unknown:
            parser.error("unknown cases: " + ", ".join(sorted(unknown)))
        cases = [case for case in cases if case[0] in args.selected_cases]
    env = {k: v for k, v in os.environ.items() if not k.startswith("TB_DEBUG_")}
    env.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")
    report = {"suite": args.suite, "runner_sha256": digest(__file__), "profile": "release",
              "binary_sha256": expected, "order": [{"A": "baseline", "B": "candidate"}[v] for v in args.order],
              "warmup_observations": args.warmup,
              "repetitions": args.repetitions, "gradient_atol_ha_per_bohr": 1e-3,
              "environment": {k: v for k, v in env.items() if k.startswith(("TB_", "OMP_", "OPENBLAS_", "VECLIB_", "RAYON_"))},
              "runs": [], "summaries": []}
    for case, threads, arguments in cases:
        runs = []
        input_sha256 = digest(arguments[1]) if args.suite == "gradient" else None
        env["TB_THREADS"] = str(threads)
        for sequence, label in enumerate(report["order"]):
            command = ["/usr/bin/time", "-l", str(binaries[label].resolve()), *arguments]
            completed = subprocess.run(command, env=env, capture_output=True, text=True, timeout=180)
            if completed.returncode:
                raise RuntimeError(f"{command}: exit {completed.returncode}\n{completed.stderr}")
            rows = [json.loads(line) for line in completed.stdout.splitlines() if line.startswith("{")]
            if len(rows) != args.repetitions:
                raise ValueError("unexpected observation count")
            for index, row in enumerate(rows):
                if row["repetition"] != index or not math.isfinite(row["wall_s"]) or row["wall_s"] <= 0:
                    raise ValueError("invalid sequence/timing")
                if args.suite == "gradient" and (row["converged"] is not True or not row["gradient"]
                        or len(row["gradient"]) != 3 * row["nat"]
                        or not math.isfinite(row["energy"]) or any(not math.isfinite(v) for v in row["gradient"])):
                    raise ValueError("nonfinite or unconverged gradient")
            rss = re.findall(r"(\d+)\s+maximum resident set size", completed.stderr)
            if len(rss) != 1 or int(rss[0]) <= 0:
                raise ValueError("missing external peak RSS")
            run = {"case": case, "threads": threads, "sequence": sequence, "variant": label,
                   "command": command, "rows": rows, "rss_bytes": int(rss[0]), "stderr": completed.stderr}
            if args.suite == "gradient":
                if digest(arguments[1]) != input_sha256:
                    raise ValueError("molecular input changed during measurement")
                run["input_sha256"] = input_sha256
            runs.append(run)
            report["runs"].append(run)
            args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        metrics = {}
        for label in binaries:
            selected = [r for r in runs if r["variant"] == label]
            metrics[label] = {
                "first_s": statistics.median(r["rows"][0]["wall_s"] for r in selected),
                "subsequent_median_s": statistics.median(v["wall_s"] for r in selected for v in r["rows"][args.warmup:]),
                "process_subsequent_medians_s": [statistics.median(v["wall_s"] for v in r["rows"][args.warmup:]) for r in selected],
                "rss_bytes": [r["rss_bytes"] for r in selected],
            }
            key = "allocations" if args.suite == "kernel" else "iterations"
            metrics[label][key] = sorted({v[key] for r in selected for v in r["rows"][args.warmup:]})
        summary = {"case": case, "threads": threads, **metrics,
                   "change_percent": 100 * (metrics["candidate"]["subsequent_median_s"] / metrics["baseline"]["subsequent_median_s"] - 1)}
        if args.suite == "kernel":
            summary["matching_output_hashes"] = len({v["hash"] for r in runs for v in r["rows"]}) == 1
            summary["max_residual"] = max(v["residual"] for r in runs for v in r["rows"])
            summary["numerical_passed"] = summary["matching_output_hashes"] and summary["max_residual"] < 1e-10
        else:
            reference = runs[0]["rows"][0]
            if any(len(v["gradient"]) != len(reference["gradient"]) for r in runs for v in r["rows"]):
                raise ValueError("gradient dimension mismatch")
            summary["max_gradient_drift_ha_per_bohr"] = max(abs(x - y) for r in runs for v in r["rows"]
                                                            for x, y in zip(v["gradient"], reference["gradient"]))
            summary["max_energy_drift_ha"] = max(abs(v["energy"] - reference["energy"]) for r in runs for v in r["rows"])
            summary["numerical_passed"] = summary["max_gradient_drift_ha_per_bohr"] <= 1e-3
        report["summaries"].append(summary)
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print(json.dumps(summary, allow_nan=False), flush=True)
        if not summary["numerical_passed"]:
            raise ValueError("numerical acceptance failed: " + case)


if __name__ == "__main__":
    main()
