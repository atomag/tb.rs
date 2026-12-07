"""Compare immutable g-xTB CPU builds in ABBA order. Compilation is excluded."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import platform
import statistics
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
THREADS = {
    "TB_THREADS": "1",
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
}


def cases(suite):
    if suite == "density":
        return [(f"{mode}-{n}", "gxtb-cpu-kernels-bench",
                 [mode, str(n), str(reps), "10"], "seconds_per_call")
                for mode in ("density", "weighted")
                for n, reps in ((64, 4000), (256, 600), (768, 80))]
    if suite == "tb3":
        return [(f"tb3-{n}", "gxtb-cpu-kernels-bench",
                 ["tb3", str(n), str(reps), "10"], "seconds_per_call")
                for n, reps in ((64, 50000), (512, 800), (2048, 60))]
    molecules = [
        ("water", 0, 0), ("caffeine", 0, 0),
        ("caffeine5_dense", 0, 0), ("benzyl_radical", 0, 1),
    ]
    if suite == "gradient":
        molecules = molecules[:2] + molecules[3:]
    temperatures = ("0.001", "0.005") if suite == "thermal" else ("0.0",)
    operation = "gradient" if suite == "gradient" else "energy"
    return [(f"{name}-{operation}-kt{kt}", "memory-phases-bench",
             ["gxtb-cpu", str(ROOT / "bench_data" / f"{name}.xyz"),
              str(charge), str(unpaired), operation, "warm",
              str(101 if name == "water" else 6), kt], "wall_s")
            for name, charge, unpaired in molecules
            for kt in temperatures]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--suite", choices=("density", "tb3", "energy", "gradient", "thermal"),
                        required=True)
    parser.add_argument("--rounds", type=int, default=1)
    args = parser.parse_args()
    env = {key: value for key, value in os.environ.items()
           if not key.startswith("TB_DEBUG_")}
    env.update(THREADS)
    builds = {"previous": args.previous.resolve(), "candidate": args.candidate.resolve()}
    report = {
        "suite": args.suite, "order": ["previous", "candidate", "candidate", "previous"],
        "rounds": args.rounds, "threads": THREADS, "platform": platform.platform(),
        "warmup": "kernel: 10 calls; SCF: first repetition of each process",
        "builds": {key: str(path) for key, path in builds.items()},
        "binary_sha256": {}, "cases": [],
    }
    for key, folder in builds.items():
        report["binary_sha256"][key] = {
            name: hashlib.sha256((folder / name).read_bytes()).hexdigest()
            for name in sorted({case[1] for case in cases(args.suite)})
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for name, binary, arguments, clock in cases(args.suite):
        case = {"name": name, "arguments": arguments, "runs": []}
        for _ in range(args.rounds):
            for key in report["order"]:
                start = time.monotonic()
                result = subprocess.run([str(builds[key] / binary), *arguments],
                                        cwd=ROOT, env=env, capture_output=True,
                                        text=True, timeout=120)
                rows = [json.loads(line) for line in result.stdout.splitlines()
                        if line.startswith("{")]
                run = {"build": key, "exit_code": result.returncode,
                       "process_s": time.monotonic() - start,
                       "rows": rows, "stderr": result.stderr}
                case["runs"].append(run)
                if result.returncode or not rows:
                    report["cases"].append(case)
                    args.output.write_text(json.dumps(report, indent=2) + "\n")
                    raise RuntimeError(f"{name}: {key} failed: {result.stderr[-1500:]}")
        timings = {}
        summaries = {}
        for key in builds:
            runs = [r for r in case["runs"] if r["build"] == key]
            values = [row[clock] for run in runs for row in run["rows"]
                      if clock != "wall_s" or row["repetition"] > 0]
            timings[key] = values
            summaries[key] = {"median_s": statistics.median(values),
                              "min_s": min(values), "max_s": max(values),
                              "samples": len(values)}
        summary = {"name": name, **summaries}
        summary["reduction_pct"] = 100 * (
            1 - summaries["candidate"]["median_s"] / summaries["previous"]["median_s"])
        reference = case["runs"][0]["rows"][-1]
        candidates = [row for run in case["runs"] if run["build"] == "candidate"
                      for row in run["rows"]]
        if clock == "wall_s":
            summary["max_energy_abs_diff"] = max(
                abs(row["energy"] - reference["energy"]) for row in candidates)
            summary["iterations"] = {
                key: sorted({row["iterations"] for run in case["runs"]
                             if run["build"] == key for row in run["rows"]})
                for key in builds}
            if reference["gradient"]:
                summary["max_gradient_abs_diff"] = max(
                    abs(a - b) for row in candidates
                    for a, b in zip(row["gradient"], reference["gradient"], strict=True))
        else:
            summary["output_abs_differences"] = {
                field: max(abs(row[field] - reference[field]) for row in candidates)
                for field in ("sum", "sum_squares", "checksum")}
        case["summary"] = summary
        report["cases"].append(case)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
