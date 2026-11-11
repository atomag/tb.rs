import argparse
import json
import math
import os
from pathlib import Path
import platform
import re
import statistics
import subprocess
import time


def timing_series(stderr, prefix, name):
    pattern = re.escape(prefix) + r" name=" + re.escape(name) + r" total_ms=([\d.]+)"
    return [float(value) for value in re.findall(pattern, stderr)]


def projection_series(stderr):
    records = []
    for line in stderr.splitlines():
        if line.startswith("DBG_ACP_PROJECTION "):
            record = {}
            for field in line.split()[1:]:
                key, value = field.split("=", 1)
                record[key] = value if key == "method" else float(value) if key == "total_ms" else int(value)
            records.append(record)
    return records


def compare_outputs(rows, reference, gradient_atol):
    if any(row["iterations"] != reference["iterations"] for row in rows):
        raise ValueError("SCF iteration counts differ")
    energy_error = max(abs(row["energy"] - reference["energy"]) for row in rows)
    gradient_error = max(
        abs(actual - expected)
        for row in rows
        for actual, expected in zip(row["gradient"], reference["gradient"], strict=True)
    )
    if energy_error > 1.0e-10 or gradient_error > gradient_atol:
        raise ValueError(f"numerical acceptance failed: energy={energy_error}, gradient={gradient_error}")
    return energy_error, gradient_error


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--baseline-method", choices=["full", "restricted", "batched"])
    parser.add_argument("--candidate-method", choices=["full", "restricted", "batched"], default="batched")
    parser.add_argument("--inputs", type=Path, default=Path("target/gxtb-acp-projection-20261111/inputs"))
    parser.add_argument("--case", action="append", default=[])
    parser.add_argument("--order", choices=["ABBA", "BAAB"], default="ABBA")
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--timeout", type=float, default=30.0)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.repetitions <= args.warmup or args.warmup < 1 or args.timeout <= 0:
        parser.error("repetitions must exceed a positive warmup count; timeout must be positive")
    cases = args.case or ["cpu:caffeine8_dense:1:warm", "gpu:caffeine8_dense:1:warm"]
    binaries = {"A": args.baseline.resolve(), "B": args.candidate.resolve()}
    for binary in binaries.values():
        if not binary.is_file() or not os.access(binary, os.X_OK):
            raise ValueError(f"executable is unavailable: {binary}")
    binary_metadata = {
        key: {"size": value.stat().st_size, "mtime_ns": value.stat().st_mtime_ns}
        for key, value in binaries.items()
    }
    environment = {key: value for key, value in os.environ.items() if not key.startswith("TB_DEBUG_")}
    environment.update(
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        VECLIB_MAXIMUM_THREADS="1",
        TB_DEBUG_SINGLEPOINT_TIMING="1",
        TB_DEBUG_FINAL_DERIV_TIMING="1",
        TB_DEBUG_GRAD_STAGE="1",
        TB_DEBUG_WEBGPU_TELEMETRY="1",
    )
    report = {
        "platform": platform.platform(),
        "date": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "order": args.order,
        "timeout_s_per_process": args.timeout,
        "repetitions": args.repetitions,
        "warmup_observations": args.warmup,
        "binaries": {key: str(value) for key, value in binaries.items()},
        "binary_metadata": binary_metadata,
        "methods": {"A": args.baseline_method, "B": args.candidate_method},
        "runs": [],
        "summaries": [],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    log_root = args.output.with_suffix("")
    log_root.mkdir(exist_ok=False)
    for case in cases:
        backend, fixture, thread_count, lifecycle = case.split(":")
        if backend not in ["cpu", "gpu"] or lifecycle not in ["fresh", "warm"]:
            raise ValueError(f"invalid case: {case}")
        inputs = (args.inputs / f"{fixture}.xyz").resolve()
        input_bytes = inputs.read_bytes()
        runs = []
        reference = None
        gradient_atol = 1.0e-10 if backend == "cpu" else 1.0e-8
        for sequence, variant in enumerate(args.order):
            env = environment.copy()
            env["TB_THREADS"] = thread_count
            method = report["methods"][variant]
            if method:
                env["TB_DEBUG_ACP_PROJECTION"] = method
            command = [
                "/usr/bin/time", "-l", str(binaries[variant]),
                f"gxtb-{backend}", str(inputs), "0", "0", "gradient",
                lifecycle, str(args.repetitions),
            ]
            load_before = os.getloadavg()
            started = time.perf_counter()
            result = subprocess.run(
                command, env=env, capture_output=True, text=True, timeout=args.timeout,
            )
            prefix = log_root / f"{backend}-{fixture}-t{thread_count}-{lifecycle}-{sequence}-{variant}"
            prefix.with_suffix(".stdout").write_text(result.stdout)
            prefix.with_suffix(".stderr").write_text(result.stderr)
            binary_stat = binaries[variant].stat()
            if (
                binary_stat.st_size != binary_metadata[variant]["size"]
                or binary_stat.st_mtime_ns != binary_metadata[variant]["mtime_ns"]
            ):
                raise ValueError("benchmark executable changed during measurement")
            if result.returncode:
                raise RuntimeError(f"process failed: {command}\n{result.stderr[-3000:]}")
            rows = [json.loads(line) for line in result.stdout.splitlines() if line.startswith("{")]
            if len(rows) != args.repetitions:
                raise ValueError("unexpected observation count")
            for repetition, row in enumerate(rows):
                if (
                    row["repetition"] != repetition
                    or not row["converged"]
                    or len(row["gradient"]) != 3 * row["nat"]
                    or not row["gradient"]
                    or not all(math.isfinite(value) for value in [row["energy"], row["wall_s"], *row["gradient"]])
                ):
                    raise ValueError("invalid calculation output")
            if reference is None:
                reference = rows[0]
            energy_error, gradient_error = compare_outputs(rows, reference, gradient_atol)
            rss = re.findall(r"(\d+)\s+maximum resident set size", result.stderr)
            if len(rss) != 1 or inputs.read_bytes() != input_bytes:
                raise ValueError("missing RSS or changed molecular input")
            run = {
                "case": case, "variant": variant, "sequence": sequence,
                "command": command, "load_before": load_before, "load_after": os.getloadavg(),
                "process_wall_s": time.perf_counter() - started,
                "rss_bytes": int(rss[0]), "rows": rows,
                "energy_error_ha": energy_error, "gradient_error_ha_per_bohr": gradient_error,
                "gradient_atol_ha_per_bohr": gradient_atol,
                "projection": projection_series(result.stderr),
                "stages_ms": {
                    "scf": timing_series(result.stderr, "DBG_SINGLEPOINT_BUCKET", "scf"),
                    "final_derivatives": timing_series(result.stderr, "DBG_SINGLEPOINT_BUCKET", "final_derivatives"),
                    "acp_fused": timing_series(result.stderr, "DBG_GRAD_STAGE", "acp.fused_response"),
                    "fused_h0": timing_series(result.stderr, "DBG_FINAL_DERIV_BUCKET", "hamiltonian.fused_h0"),
                },
                "instructions_retired": re.findall(r"(\d+)\s+instructions retired", result.stderr),
                "cycles_elapsed": re.findall(r"(\d+)\s+cycles elapsed", result.stderr),
                "log_prefix": str(prefix),
            }
            runs.append(run)
            report["runs"].append(run)
            args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        summary = {"case": case, "nao": reference["n"], "iterations": reference["iterations"]}
        for variant in ["A", "B"]:
            selected = [run for run in runs if run["variant"] == variant]
            summary[variant] = {
                "first_s": statistics.median(run["rows"][0]["wall_s"] for run in selected),
                "warm_s": statistics.median(
                    row["wall_s"] for run in selected for row in run["rows"][args.warmup:]
                ),
                "rss_bytes": [run["rss_bytes"] for run in selected],
                "stages_ms": {
                    name: statistics.median(
                        value for run in selected for value in run["stages_ms"][name][args.warmup:]
                    )
                    for name in ["scf", "final_derivatives", "acp_fused", "fused_h0"]
                },
            }
            projection = [
                record for run in selected for record in run["projection"][args.warmup:]
            ]
            if projection:
                summary[variant]["projection_ms"] = statistics.median(record["total_ms"] for record in projection)
                summary[variant]["work"] = {
                    key: sorted({record[key] for record in projection})
                    for key in projection[0] if key != "total_ms"
                }
        summary["saved_s"] = summary["A"]["warm_s"] - summary["B"]["warm_s"]
        summary["time_reduction_percent"] = 100.0 * summary["saved_s"] / summary["A"]["warm_s"]
        summary["max_energy_error_ha"] = max(run["energy_error_ha"] for run in runs)
        summary["max_gradient_error_ha_per_bohr"] = max(run["gradient_error_ha_per_bohr"] for run in runs)
        report["summaries"].append(summary)
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print(json.dumps(summary, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
