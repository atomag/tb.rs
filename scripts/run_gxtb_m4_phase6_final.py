#!/usr/bin/env python3
"""Expectation-first M4 CPU/GPU g-xTB end-to-end benchmark.

The Rust benchmark binary owns all chemistry and timing.  This script only
orchestrates balanced runs, parses diagnostics, evaluates the frozen gate, and
writes machine-readable reports.  It intentionally performs no numerical
chemistry itself.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import shlex
import statistics
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

POLICIES = ("cpu", "legacy", "fused", "overlap", "pipeline")
GPU_POLICIES = tuple(p for p in POLICIES if p != "cpu")

@dataclass(frozen=True)
class SystemCase:
    name: str
    geometry: str
    charge: float
    unpaired: int
    atoms: int
    nao: int

LADDER_CASES = (
    SystemCase("caffeine", "bench_data/caffeine.xyz", 0.0, 0, 24, 66),
    SystemCase(
        "cu_acac2",
        "target/cu_acac2_gpu_cpu_benchmark/cu_acac2_cod_1551137.xyz",
        0.0,
        1,
        29,
        79,
    ),
    SystemCase("caffeine6", "bench_data/caffeine6_dense.xyz", 0.0, 0, 144, 396),
)
SCALING_CASES = (
    SystemCase("caffeine8", "bench_data/caffeine8_dense.xyz", 0.0, 0, 192, 528),
    SystemCase("caffeine12", "bench_data/caffeine12_dense.xyz", 0.0, 0, 288, 792),
)

KV_RE = re.compile(r"([A-Za-z0-9_.-]+)=([^\s]+)")
OBS_PREFIXES = ("DBG_SCF_TIMING", "DBG_SCF_TIMING_BUCKET", "DBG_SINGLEPOINT_", "DBG_WEBGPU_TELEMETRY")


def scalar(value: str) -> Any:
    value = value.rstrip(",")
    if value in {"true", "false"}:
        return value == "true"
    try:
        if any(c in value for c in ".eE"):
            return float(value)
        return int(value)
    except ValueError:
        return value


def parse_kv(line: str) -> dict[str, Any]:
    return {key: scalar(value) for key, value in KV_RE.findall(line)}


def quantile(values: list[float], q: float) -> float:
    if not values:
        return math.nan
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * q
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def stats(values: Iterable[float]) -> dict[str, float | int]:
    xs = [float(x) for x in values]
    if not xs:
        return {"n": 0, "median": math.nan, "mean": math.nan, "stdev": math.nan,
                "min": math.nan, "max": math.nan, "p10": math.nan, "p90": math.nan}
    return {
        "n": len(xs),
        "median": statistics.median(xs),
        "mean": statistics.fmean(xs),
        "stdev": statistics.pstdev(xs),
        "min": min(xs),
        "max": max(xs),
        "p10": quantile(xs, 0.10),
        "p90": quantile(xs, 0.90),
    }


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_diagnostics(stderr: str) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    current: dict[str, Any] = {"singlepoint_buckets": {}, "scf_buckets": {}}

    def finish() -> None:
        nonlocal current
        if current.get("singlepoint_total_ms") is not None or current.get("scf"):
            records.append(current)
        current = {"singlepoint_buckets": {}, "scf_buckets": {}}

    for raw in stderr.splitlines():
        line = raw.strip()
        if line.startswith("DBG_SINGLEPOINT_BUCKET "):
            data = parse_kv(line)
            name = str(data.pop("name"))
            current["singlepoint_buckets"][name] = data
        elif line.startswith("DBG_SCF_TIMING_BUCKET "):
            data = parse_kv(line)
            name = str(data.pop("name"))
            current["scf_buckets"][name] = data
        elif line.startswith("DBG_SCF_TIMING "):
            current["scf"] = parse_kv(line)
        elif line.startswith("DBG_WEBGPU_TELEMETRY "):
            current["telemetry"] = parse_kv(line)
        elif line.startswith("DBG_SINGLEPOINT_TIMING "):
            current["singlepoint_total_ms"] = float(parse_kv(line)["total_ms"])
            finish()
    if current.get("singlepoint_total_ms") is not None or current.get("scf"):
        finish()
    return records


def parse_stdout(stdout: str) -> list[dict[str, Any]]:
    observations = []
    for line in stdout.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if row.get("record") == "observation":
            observations.append(row)
    return observations


def run_command(argv: list[str], *, cwd: Path, env: dict[str, str], timeout: int) -> dict[str, Any]:
    started = time.perf_counter()
    proc = subprocess.run(argv, cwd=cwd, env=env, text=True, capture_output=True, timeout=timeout)
    elapsed = time.perf_counter() - started
    return {
        "argv": argv,
        "exit": proc.returncode,
        "external_wall_s": elapsed,
        "stdout": proc.stdout,
        "stderr": proc.stderr,
    }


def execute_case(
    *, root: Path, binary: Path, out: Path, category: str, case: SystemCase,
    policy: str, block: int, repeats: int, threads: int, timeout: int,
) -> dict[str, Any]:
    env = os.environ.copy()
    env.update({
        "RAYON_NUM_THREADS": str(threads),
        "OMP_NUM_THREADS": str(threads),
        "VECLIB_MAXIMUM_THREADS": str(threads),
        "TB_DEBUG_WEBGPU_TELEMETRY": "1",
        "TB_DEBUG_SCF_TIMING": "1",
        "TB_DEBUG_SINGLEPOINT_TIMING": "1",
    })
    argv = [
        str(binary), "runtime-fresh", str(root / case.geometry), str(case.charge),
        str(case.unpaired), str(repeats), "0.002", policy,
    ]
    result = run_command(argv, cwd=root, env=env, timeout=timeout)
    stem = f"{category}-{case.name}-{policy}-t{threads}-b{block}"
    (out / f"{stem}.stdout.log").write_text(result.pop("stdout"))
    (out / f"{stem}.stderr.log").write_text(result.pop("stderr"))
    stdout = (out / f"{stem}.stdout.log").read_text()
    stderr = (out / f"{stem}.stderr.log").read_text()
    result.update({
        "category": category,
        "case": case.__dict__,
        "policy": policy,
        "block": block,
        "repeats": repeats,
        "threads": threads,
        "observations": parse_stdout(stdout),
        "diagnostics": parse_diagnostics(stderr),
        "stdout_path": str((out / f"{stem}.stdout.log").relative_to(root)),
        "stderr_path": str((out / f"{stem}.stderr.log").relative_to(root)),
    })
    if result["exit"] != 0:
        raise RuntimeError(f"benchmark failed ({stem}), inspect {result['stderr_path']}")
    if len(result["observations"]) != repeats:
        raise RuntimeError(f"{stem}: expected {repeats} observations, got {len(result['observations'])}")
    if len(result["diagnostics"]) != repeats:
        raise RuntimeError(f"{stem}: expected {repeats} diagnostics, got {len(result['diagnostics'])}")
    for obs, diag in zip(result["observations"], result["diagnostics"]):
        obs["diagnostics"] = diag
    return result


def flatten_runs(raw: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for process in raw:
        for observation in process["observations"]:
            rows.append({
                "category": process["category"],
                "case": process["case"],
                "policy": process["policy"],
                "block": process["block"],
                "threads": process["threads"],
                **observation,
            })
    return rows


def group_rows(rows: list[dict[str, Any]]) -> dict[tuple[str, str, str, int], list[dict[str, Any]]]:
    grouped: dict[tuple[str, str, str, int], list[dict[str, Any]]] = {}
    for row in rows:
        key = (row["category"], row["case"]["name"], row["policy"], row["threads"])
        grouped.setdefault(key, []).append(row)
    return grouped


def summarize_group(rows: list[dict[str, Any]]) -> dict[str, Any]:
    warm = [row for row in rows if int(row["repetition"]) > 0]
    cold = [row for row in rows if int(row["repetition"]) == 0]
    bucket_names = sorted({
        name for row in warm for name in row["diagnostics"].get("scf_buckets", {})
    })
    sp_bucket_names = sorted({
        name for row in warm for name in row["diagnostics"].get("singlepoint_buckets", {})
    })
    telemetry_names = sorted({
        name
        for row in warm
        for name, value in row["diagnostics"].get("telemetry", {}).items()
        if isinstance(value, (int, float)) and not isinstance(value, bool)
    })
    return {
        "case": rows[0]["case"],
        "category": rows[0]["category"],
        "policy": rows[0]["policy"],
        "threads": rows[0]["threads"],
        "warm_wall_ms": stats(row["wall_ms"] for row in warm),
        "cold_wall_ms": stats(row["wall_ms"] for row in cold),
        "warm_scf_loop_ms": stats(
            row["diagnostics"].get("scf", {}).get("total_loop_ms", math.nan)
            for row in warm
        ),
        "warm_singlepoint_total_ms": stats(
            row["diagnostics"].get("singlepoint_total_ms", math.nan) for row in warm
        ),
        "iterations": sorted({int(row["iterations"]) for row in rows}),
        "converged": all(bool(row["converged"]) for row in rows),
        "energy_hartree": stats(row["energy_hartree"] for row in rows),
        "scf_buckets": {
            name: stats(
                row["diagnostics"].get("scf_buckets", {}).get(name, {}).get("total_ms", math.nan)
                for row in warm
                if name in row["diagnostics"].get("scf_buckets", {})
            ) for name in bucket_names
        },
        "singlepoint_buckets": {
            name: stats(
                row["diagnostics"].get("singlepoint_buckets", {}).get(name, {}).get("total_ms", math.nan)
                for row in warm
                if name in row["diagnostics"].get("singlepoint_buckets", {})
            ) for name in sp_bucket_names
        },
        "telemetry": {
            name: stats(
                row["diagnostics"].get("telemetry", {}).get(name, math.nan)
                for row in warm
                if isinstance(row["diagnostics"].get("telemetry", {}).get(name), (int, float))
                and not isinstance(row["diagnostics"].get("telemetry", {}).get(name), bool)
            ) for name in telemetry_names
        },
    }


def safe_ratio(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator and math.isfinite(denominator) else math.nan


def geometric_mean(values: Iterable[float]) -> float:
    xs = [x for x in values if x > 0.0 and math.isfinite(x)]
    return math.exp(statistics.fmean(math.log(x) for x in xs)) if xs else math.nan


def exclusive_bottlenecks(summary: dict[str, Any]) -> list[dict[str, float | str]]:
    buckets = summary["scf_buckets"]
    total = float(summary["warm_scf_loop_ms"]["median"])
    groups = {
        "spectral_solve": ["eigensolver.solve", "eigensolver.prepare_overlap", "occupation"],
        "dense_exchange_authority": ["energy.dense_fock", "fock.dense_fock_add"],
        "compact_scc_potential": ["build_scc_potential_with_coulomb"],
        "base_fock_assembly": ["fock.h0_assembly"],
        "mulliken": ["mulliken_refresh"],
        "density_build": ["density_build"],
        "diis_mixer": ["mixer.next", "mixer.get", "mixer.set", "mixer.diff"],
        "other_energy": ["energy.other"],
        "dipole_diagnostics": ["dipole_diagnostics"],
    }
    rows = []
    for name, members in groups.items():
        ms = sum(float(buckets.get(member, {}).get("median", 0.0)) for member in members)
        fraction = safe_ratio(ms, total)
        amdahl = safe_ratio(total, total - ms) if total > ms else math.inf
        rows.append({"name": name, "median_ms": ms, "fraction": fraction, "amdahl_if_eliminated": amdahl})
    rows.sort(key=lambda row: float(row["median_ms"]), reverse=True)
    return rows


def write_csv(path: Path, summaries: dict[str, dict[str, Any]]) -> None:
    fields = [
        "category", "system", "atoms", "nao", "policy", "threads", "converged",
        "iterations", "warm_wall_median_ms", "warm_wall_p10_ms", "warm_wall_p90_ms",
        "cold_wall_median_ms", "warm_scf_median_ms", "energy_median_hartree",
    ]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for key in sorted(summaries):
            row = summaries[key]
            writer.writerow({
                "category": row["category"],
                "system": row["case"]["name"],
                "atoms": row["case"]["atoms"],
                "nao": row["case"]["nao"],
                "policy": row["policy"],
                "threads": row["threads"],
                "converged": row["converged"],
                "iterations": ";".join(map(str, row["iterations"])),
                "warm_wall_median_ms": row["warm_wall_ms"]["median"],
                "warm_wall_p10_ms": row["warm_wall_ms"]["p10"],
                "warm_wall_p90_ms": row["warm_wall_ms"]["p90"],
                "cold_wall_median_ms": row["cold_wall_ms"]["median"],
                "warm_scf_median_ms": row["warm_scf_loop_ms"]["median"],
                "energy_median_hartree": row["energy_hartree"]["median"],
            })


def md_table(headers: list[str], rows: list[list[Any]]) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    out.extend("| " + " | ".join(str(value) for value in row) + " |" for row in rows)
    return "\n".join(out)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--binary", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--threads", type=int, default=12)
    parser.add_argument("--blocks", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=4)
    parser.add_argument("--scaling-blocks", type=int, default=1)
    parser.add_argument("--scaling-repeats", type=int, default=3)
    parser.add_argument("--thread-sweep", default="1,4,8,12,16")
    parser.add_argument("--timeout", type=int, default=900)
    parser.add_argument("--skip-run", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    binary = (args.binary or root / "target/release/gxtb-gpu-lifecycle-bench").resolve()
    out = (args.output or root / "target/assistant_exec/m4_phase6_final_2026-08-29").resolve()
    out.mkdir(parents=True, exist_ok=True)
    expectation_path = out / "expectation.json"
    if not expectation_path.exists():
        raise SystemExit(f"expectation must be frozen before execution: {expectation_path}")
    expectation = json.loads(expectation_path.read_text())
    for case in (*LADDER_CASES, *SCALING_CASES):
        if not (root / case.geometry).exists():
            raise SystemExit(f"missing geometry: {case.geometry}")
    if not binary.exists():
        raise SystemExit(f"missing benchmark binary: {binary}")

    raw_path = out / "raw_processes.json"
    raw: list[dict[str, Any]] = []
    if args.skip_run:
        raw = json.loads(raw_path.read_text())
    else:
        # Full five-policy ladder, with reversed policy order in the second block.
        for block in range(args.blocks):
            for case in LADDER_CASES:
                order = list(POLICIES)
                if block % 2:
                    order.reverse()
                for policy in order:
                    print(f"RUN ladder {case.name} {policy} block={block}", flush=True)
                    raw.append(execute_case(
                        root=root, binary=binary, out=out, category="ladder", case=case,
                        policy=policy, block=block, repeats=args.repeats,
                        threads=args.threads, timeout=args.timeout,
                    ))
        # Larger scaling points need only the pure CPU and current best production candidate.
        for block in range(args.scaling_blocks):
            for case in SCALING_CASES:
                order = ["cpu", "pipeline"] if block % 2 == 0 else ["pipeline", "cpu"]
                for policy in order:
                    print(f"RUN scaling {case.name} {policy} block={block}", flush=True)
                    raw.append(execute_case(
                        root=root, binary=binary, out=out, category="scaling", case=case,
                        policy=policy, block=block, repeats=args.scaling_repeats,
                        threads=args.threads, timeout=args.timeout,
                    ))
        # Host-thread sensitivity for the crossover system.
        sweep_threads = [int(value) for value in args.thread_sweep.split(",") if value]
        sweep_case = next(case for case in LADDER_CASES if case.name == "caffeine6")
        for index, threads in enumerate(sweep_threads):
            order = ["cpu", "pipeline"] if index % 2 == 0 else ["pipeline", "cpu"]
            for policy in order:
                print(f"RUN thread-sweep {sweep_case.name} {policy} threads={threads}", flush=True)
                raw.append(execute_case(
                    root=root, binary=binary, out=out, category="thread_sweep", case=sweep_case,
                    policy=policy, block=0, repeats=3, threads=threads, timeout=args.timeout,
                ))
        raw_path.write_text(json.dumps(raw, indent=2, allow_nan=False))

    rows = flatten_runs(raw)
    grouped = group_rows(rows)
    summaries: dict[str, dict[str, Any]] = {}
    for (category, case_name, policy, threads), group in grouped.items():
        summaries[f"{category}/{case_name}/{policy}/t{threads}"] = summarize_group(group)

    # Standardized ladder comparison.
    comparisons: dict[str, Any] = {}
    accuracy_errors = []
    large_speedups = []
    all_converged = True
    for case in LADDER_CASES:
        cpu = summaries[f"ladder/{case.name}/cpu/t{args.threads}"]
        gpu_candidates = [summaries[f"ladder/{case.name}/{policy}/t{args.threads}"] for policy in GPU_POLICIES]
        fastest = min(gpu_candidates, key=lambda row: row["warm_wall_ms"]["median"])
        cpu_ms = float(cpu["warm_wall_ms"]["median"])
        gpu_ms = float(fastest["warm_wall_ms"]["median"])
        cpu_energy = float(cpu["energy_hartree"]["median"])
        gpu_energy = float(fastest["energy_hartree"]["median"])
        error = abs(gpu_energy - cpu_energy)
        speedup = safe_ratio(cpu_ms, gpu_ms)
        if case.nao >= 396:
            large_speedups.append(speedup)
        accuracy_errors.append(error)
        all_converged &= cpu["converged"] and fastest["converged"]
        comparisons[case.name] = {
            "case": case.__dict__, "cpu_policy": "cpu", "gpu_policy": fastest["policy"],
            "cpu_warm_median_ms": cpu_ms, "gpu_warm_median_ms": gpu_ms,
            "cpu_over_gpu_speedup": speedup, "gpu_minus_cpu_ms": gpu_ms - cpu_ms,
            "cpu_cold_median_ms": cpu["cold_wall_ms"]["median"],
            "gpu_cold_median_ms": fastest["cold_wall_ms"]["median"],
            "energy_abs_error_hartree": error,
            "cpu_iterations": cpu["iterations"], "gpu_iterations": fastest["iterations"],
            "gpu_telemetry": fastest["telemetry"],
            "gpu_bottlenecks": exclusive_bottlenecks(fastest),
            "cpu_bottlenecks": exclusive_bottlenecks(cpu),
        }

    scaling_comparisons = {}
    for case in SCALING_CASES:
        cpu = summaries[f"scaling/{case.name}/cpu/t{args.threads}"]
        gpu = summaries[f"scaling/{case.name}/pipeline/t{args.threads}"]
        speedup = safe_ratio(cpu["warm_wall_ms"]["median"], gpu["warm_wall_ms"]["median"])
        large_speedups.append(speedup)
        error = abs(float(gpu["energy_hartree"]["median"]) - float(cpu["energy_hartree"]["median"]))
        accuracy_errors.append(error)
        all_converged &= cpu["converged"] and gpu["converged"]
        scaling_comparisons[case.name] = {
            "case": case.__dict__,
            "cpu_warm_median_ms": cpu["warm_wall_ms"]["median"],
            "gpu_warm_median_ms": gpu["warm_wall_ms"]["median"],
            "cpu_over_gpu_speedup": speedup,
            "energy_abs_error_hartree": error,
            "cpu_iterations": cpu["iterations"], "gpu_iterations": gpu["iterations"],
            "gpu_telemetry": gpu["telemetry"],
            "gpu_bottlenecks": exclusive_bottlenecks(gpu),
            "cpu_bottlenecks": exclusive_bottlenecks(cpu),
        }

    sweep = {}
    for key, summary in summaries.items():
        if summary["category"] != "thread_sweep":
            continue
        sweep[f"{summary['policy']}/t{summary['threads']}"] = {
            "policy": summary["policy"], "threads": summary["threads"],
            "warm_wall_median_ms": summary["warm_wall_ms"]["median"],
            "warm_scf_median_ms": summary["warm_scf_loop_ms"]["median"],
        }
    best_thread = {}
    for policy in ("cpu", "pipeline"):
        candidates = [row for row in sweep.values() if row["policy"] == policy]
        best_thread[policy] = min(candidates, key=lambda row: row["warm_wall_median_ms"])

    policy_source = (root / "crates/tb/src/scf/types.rs").read_text()
    structural = {
        "resident_policy_present": "Resident" in policy_source,
        "chunked_policy_present": "Chunk" in policy_source,
        "batched_policy_present": "Batch" in policy_source,
    }
    threshold = expectation["acceptance_thresholds"]
    scientific_pass = (
        all_converged
        and max(accuracy_errors, default=math.inf) <= float(threshold["energy_abs_error_hartree_max"])
    )
    large_geomean = geometric_mean(large_speedups)
    performance_pass = large_geomean >= float(threshold["large_system_geomean_speedup_min"])
    structural_pass = all(structural.values())
    final_pass = scientific_pass and performance_pass and structural_pass

    result = {
        "schema": 1,
        "experiment": "M4 Phase 6 end-to-end CPU/GPU final gate",
        "timestamp_unix": time.time(),
        "expectation": expectation,
        "hardware": expectation["hardware"],
        "source": {
            "git_head": subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, text=True, capture_output=True, check=True).stdout.strip(),
            "git_status_short": subprocess.run(["git", "status", "--short"], cwd=root, text=True, capture_output=True, check=True).stdout.splitlines(),
            "binary": str(binary.relative_to(root)),
            "binary_sha256": sha256(binary),
        },
        "protocol": {
            "mode": "persistent_runtime_fresh_state",
            "standard_threads": args.threads,
            "blocks": args.blocks,
            "repeats_per_block": args.repeats,
            "warmup_rule": "discard repetition 0 independently in every process",
            "balanced_order": "policy order reversed on alternating blocks",
            "chemistry_authority": "Rust benchmark binary; Python only orchestrates and analyzes",
            "cpu_definition": "ScfGxtbOneElectronPolicy::CpuF64 plus ScfGxtbScfPolicy::CpuF64",
        },
        "comparisons": comparisons,
        "scaling_comparisons": scaling_comparisons,
        "thread_sweep": {"rows": sweep, "best": best_thread},
        "summaries": summaries,
        "gate": {
            "scientific_pass": scientific_pass,
            "performance_pass": performance_pass,
            "structural_pass": structural_pass,
            "final_pass": final_pass,
            "large_system_geomean_speedup": large_geomean,
            "max_energy_abs_error_hartree": max(accuracy_errors, default=math.nan),
            "structural_features": structural,
            "interpretation": (
                "accepted" if final_pass else
                "current production policies do not yet satisfy the full resident/chunked/batched Phase 6 contract"
            ),
        },
    }
    (out / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    write_csv(out / "summary.csv", summaries)

    ladder_rows = []
    for name, row in comparisons.items():
        ladder_rows.append([
            name, row["case"]["nao"], f"{row['cpu_warm_median_ms']:.3f}",
            row["gpu_policy"], f"{row['gpu_warm_median_ms']:.3f}",
            f"{row['cpu_over_gpu_speedup']:.3f}x", f"{row['energy_abs_error_hartree']:.2e}",
        ])
    scale_rows = []
    for name, row in scaling_comparisons.items():
        scale_rows.append([
            name, row["case"]["nao"], f"{row['cpu_warm_median_ms']:.3f}",
            f"{row['gpu_warm_median_ms']:.3f}", f"{row['cpu_over_gpu_speedup']:.3f}x",
        ])
    report = [
        "# M4 Phase 6 end-to-end CPU/GPU final gate",
        "",
        f"Hardware: {expectation['hardware']['chip']}, {expectation['hardware']['cpu_cores']} CPU cores, "
        f"{expectation['hardware']['gpu_cores']} GPU cores, {expectation['hardware']['memory_gib']} GiB unified memory.",
        "",
        "## Standardized fresh-state production comparison",
        "",
        md_table(
            ["System", "NAO", "CPU ms", "Fastest GPU policy", "GPU ms", "CPU/GPU", "|ΔE| Ha"],
            ladder_rows,
        ),
        "",
        "A value above 1.0 in CPU/GPU means the GPU path is faster.",
        "",
        "## Larger scaling points",
        "",
        md_table(["System", "NAO", "CPU ms", "Pipeline ms", "CPU/GPU"], scale_rows),
        "",
        "## Gate",
        "",
        f"- Scientific parity: `{scientific_pass}`.",
        f"- Large-system geometric-mean speedup: `{large_geomean:.3f}x` "
        f"(minimum `{threshold['large_system_geomean_speedup_min']}x`).",
        f"- Resident/chunked/batched production policy structure: `{structural_pass}`.",
        f"- Final Phase 6 acceptance: `{final_pass}`.",
        "",
        "## Best host thread counts on caffeine6",
        "",
        md_table(
            ["Policy", "Threads", "Warm wall ms"],
            [[policy, row["threads"], f"{row['warm_wall_median_ms']:.3f}"] for policy, row in best_thread.items()],
        ),
        "",
        "## Largest measured remaining GPU-path costs",
        "",
    ]
    for name in ("caffeine6",):
        report.append(f"### {name}")
        for row in comparisons[name]["gpu_bottlenecks"][:6]:
            report.append(
                f"- `{row['name']}`: {row['median_ms']:.3f} ms, "
                f"{100.0 * row['fraction']:.1f}% of measured SCF loop, "
                f"Amdahl ceiling {row['amdahl_if_eliminated']:.3f}x if fully removed."
            )
        report.append("")
    report.extend([
        "## Artifacts",
        "",
        "- `results.json`: complete statistics, telemetry, gate evaluation, and source metadata.",
        "- `summary.csv`: flat warm/cold timing table.",
        "- `raw_processes.json`: parsed observations and diagnostics for every process.",
        "- `*.stdout.log`, `*.stderr.log`: raw immutable benchmark logs.",
    ])
    (out / "report.md").write_text("\n".join(report) + "\n")
    print(json.dumps({
        "results": str(out / "results.json"),
        "report": str(out / "report.md"),
        "summary": str(out / "summary.csv"),
        "gate": result["gate"],
        "comparisons": {
            name: {k: row[k] for k in ("gpu_policy", "cpu_warm_median_ms", "gpu_warm_median_ms", "cpu_over_gpu_speedup")}
            for name, row in comparisons.items()
        },
        "scaling": scaling_comparisons,
    }, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
