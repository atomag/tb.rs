#!/usr/bin/env python3
"""Compare immutable memory-phases-bench builds in balanced process order."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import statistics
import subprocess
import time


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def max_error(actual, expected):
    if len(actual) != len(expected):
        raise ValueError("result shape changed")
    return max((abs(a - b) for a, b in zip(actual, expected)), default=0.0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--case", action="append", required=True,
                        help="backend:path:charge:unpaired:energy|gradient:fresh|warm")
    parser.add_argument("--repetitions", type=int, default=5)
    parser.add_argument("--order", choices=("ABBA", "BAAB"), default="ABBA")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--timeout", type=float, default=60.0)
    args = parser.parse_args()
    if args.repetitions < 2 or args.threads < 1 or args.timeout <= 0:
        parser.error("require repetitions >= 2, threads >= 1, and timeout > 0")
    if args.output.exists():
        raise FileExistsError(args.output)
    binaries = {"A": args.baseline.resolve(), "B": args.candidate.resolve()}
    hashes = {key: fingerprint(path) for key, path in binaries.items()}
    env = {key: value for key, value in os.environ.items()
           if not key.startswith("TB_DEBUG_")}
    env.update(TB_THREADS=str(args.threads), OMP_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")
    report = {
        "platform": platform.platform(),
        "baseline": str(binaries["A"]), "candidate": str(binaries["B"]),
        "binary_sha256": hashes, "order": args.order,
        "threads": args.threads, "repetitions": args.repetitions,
        "warmup_rows_per_process": 1, "timeout_s": args.timeout,
        "runs": [], "summaries": [],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    logs = args.output.with_suffix("")
    logs.mkdir(exist_ok=False)

    def save():
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")

    for case_index, case in enumerate(args.case):
        backend, source, charge, unpaired, operation, lifecycle = case.split(":")
        if backend not in ("cpu", "gpu") or operation not in ("energy", "gradient"):
            raise ValueError(f"invalid case: {case}")
        if lifecycle not in ("fresh", "warm"):
            raise ValueError(f"invalid lifecycle: {case}")
        source = Path(source).resolve()
        input_hash = fingerprint(source)
        reference = None
        selected = []
        atol = 1.0e-10 if backend == "cpu" else 1.0e-8
        for sequence, variant in enumerate(args.order):
            command = [str(binaries[variant]), f"gxtb-{backend}", str(source),
                       charge, unpaired, operation, lifecycle, str(args.repetitions)]
            load_before = os.getloadavg()
            started = time.perf_counter()
            result = subprocess.run(command, env=env, text=True, capture_output=True,
                                    timeout=args.timeout)
            prefix = logs / f"{case_index:02d}-{sequence}-{variant}"
            prefix.with_suffix(".stdout").write_text(result.stdout)
            prefix.with_suffix(".stderr").write_text(result.stderr)
            if result.returncode:
                report["failure"] = {
                    "case": case, "variant": variant, "exit_code": result.returncode,
                    "stderr_tail": result.stderr[-4000:],
                }
                save()
                raise RuntimeError(f"benchmark failed; see {prefix}.stderr")
            rows = [json.loads(line) for line in result.stdout.splitlines()
                    if line.startswith("{")]
            if len(rows) != args.repetitions:
                raise ValueError("unexpected observation count")
            for index, row in enumerate(rows):
                values = [row["energy"], row["wall_s"], *row["gradient"],
                          *(row["stress"] or [])]
                if (row["repetition"] != index or not row["converged"]
                        or not all(math.isfinite(value) for value in values)):
                    raise ValueError("invalid or unconverged result")
                if operation == "gradient" and len(row["gradient"]) != 3 * row["nat"]:
                    raise ValueError("missing gradient")
            if reference is None:
                reference = rows[0]
            energy_error = max(abs(row["energy"] - reference["energy"]) for row in rows)
            gradient_error = max(max_error(row["gradient"], reference["gradient"])
                                 for row in rows)
            stress_error = max(max_error(row["stress"] or [], reference["stress"] or [])
                               for row in rows)
            iterations_match = all(row["iterations"] == reference["iterations"] for row in rows)
            accepted = (iterations_match and energy_error <= 1.0e-10
                        and gradient_error <= atol and stress_error <= atol)
            record = {
                "case": case, "variant": variant, "sequence": sequence,
                "command": command, "process_s": time.perf_counter() - started,
                "load_before": load_before, "load_after": os.getloadavg(), "rows": rows,
                "energy_error_ha": energy_error, "gradient_error_ha_per_bohr": gradient_error,
                "stress_error": stress_error, "iterations_match": iterations_match,
                "accepted": accepted, "log_prefix": str(prefix),
            }
            selected.append(record)
            report["runs"].append(record)
            save()
            if not accepted:
                raise ValueError(f"numerical regression in {case}: {record}")
            if fingerprint(source) != input_hash or fingerprint(binaries[variant]) != hashes[variant]:
                raise ValueError("input or executable changed during measurement")
        summary = {
            "case": case, "nao": reference["n"], "nat": reference["nat"],
            "iterations": reference["iterations"], "all_numerical_checks_passed": True,
        }
        for variant in ("A", "B"):
            runs = [row for row in selected if row["variant"] == variant]
            times = [row["wall_s"] for run in runs for row in run["rows"][1:]]
            summary[variant] = {
                "first_s": statistics.median(run["rows"][0]["wall_s"] for run in runs),
                "warm_median_s": statistics.median(times), "warm_samples_s": times,
            }
        summary["warm_time_reduction_percent"] = 100 * (
            1 - summary["B"]["warm_median_s"] / summary["A"]["warm_median_s"])
        report["summaries"].append(summary)
        save()
        print(json.dumps(summary, allow_nan=False), flush=True)
    report["passed"] = True
    save()


if __name__ == "__main__":
    main()
