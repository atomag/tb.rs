"""Run one serial baseline/candidate lifecycle pair with durable raw evidence."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import statistics
import subprocess
import time

parser = argparse.ArgumentParser()
parser.add_argument("size", choices=["66", "264", "330", "396", "528", "792", "1024"])
parser.add_argument("--mode", default="runtime-fresh", choices=["runtime-fresh", "runtime-restart", "geometry-update", "fresh-session"])
parser.add_argument("--order", default="ab", choices=["ab", "ba"])
parser.add_argument("--cpu", action="store_true")
parser.add_argument("--numerical-fix", action="store_true", help="Require CPU accuracy while recording changed baseline outputs")
parser.add_argument("--cpu-energy-atol", type=float, help="Explicit absolute CPU energy gate in Hartree")
parser.add_argument("--output", type=Path)
parser.add_argument("--manifest", type=Path, default=Path("benchmarks/gxtb-tracklist-20260907-candidate-manifest.json"))
args = parser.parse_args()
if args.numerical_fix and not args.cpu:
    parser.error("--numerical-fix requires --cpu and its explicit energy tolerance")
if args.cpu and (args.cpu_energy_atol is None or not math.isfinite(args.cpu_energy_atol)
                 or args.cpu_energy_atol <= 0):
    parser.error("--cpu requires a finite positive --cpu-energy-atol")
if not args.cpu and args.cpu_energy_atol is not None:
    parser.error("--cpu-energy-atol requires --cpu")
fixtures = {
    "66": "caffeine.xyz", "264": "caffeine4_dense.xyz", "330": "caffeine5_dense.xyz",
    "396": "caffeine6_dense.xyz", "528": "caffeine8_dense.xyz", "792": "caffeine12_dense.xyz",
    "1024": "caffeine15_h2_17_1024ao.xyz",
}
fixture = Path("bench_data") / fixtures[args.size]
output = args.output or Path("benchmarks") / f"gxtb-tracklist-20260907-{args.mode}-{args.size}-{args.order}.json"
repeats = 3
expected_observations = repeats + int(args.mode == "geometry-update")
expected_mode = {"runtime-fresh": "persistent_runtime_fresh_state",
                 "runtime-restart": "persistent_runtime_restart",
                 "geometry-update": "persistent_runtime_geometry_update_restart",
                 "fresh-session": "fresh_session"}[args.mode]
if output.exists():
    raise FileExistsError(f"Preserving existing measurement: {output}")
manifest = json.loads(args.manifest.read_text())
variants = ["baseline", "candidate"] if args.order == "ab" else ["candidate", "baseline"]
if args.cpu:
    variants.append("cpu")
env = {key: value for key, value in os.environ.items() if not key.startswith("TB_DEBUG_")}
env["TB_GXTB_BENCH_EIGENSOLVER"] = "sygvd"
env.update(RAYON_NUM_THREADS="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
           VECLIB_MAXIMUM_THREADS="1", TB_DEBUG_WEBGPU_TELEMETRY="1")
record = {
    "conditions": {"threads": 1, "repeats": repeats, "expected_observations": expected_observations,
                   "max_iterations": 250, "telemetry": True, "cpu_eigensolver": "sygvd",
                   "profile": "release-lto", "serial_process_order": variants,
                   "timing": "first observation and median of all subsequent observations reported separately",
                   "initial_preparation_in_wall_time": args.mode == "fresh-session",
                   "geometry_replacement_in_warm_wall_time": args.mode == "geometry-update",
                   "fixed_restart_restore_in_wall_time": False,
                   "legacy_prediction_note": "the binary's unconditional first-observation initialization label does not apply to persistent modes; their preparation precedes the timer",
                   "memory": "external process peak RSS; API buffers are separate accounting"},
    "manifest": str(args.manifest), "manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
    "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    "fixture": str(fixture), "input_sha256": hashlib.sha256(fixture.read_bytes()).hexdigest(),
    "mode": args.mode, "ao_count": int(args.size), "runs": [],
    "comparison_contract": "numerical_fix_cpu_accuracy" if args.numerical_fix else "bitwise_outputs",
}
for variant in variants:
    key = "candidate" if variant == "cpu" else variant
    binary = Path(manifest[key]["path"])
    sha = hashlib.sha256(binary.read_bytes()).hexdigest()
    if sha != manifest[key]["sha256"]:
        raise RuntimeError(f"Pinned binary changed: {binary}")
    command = ["/usr/bin/time", "-l", str(binary), args.mode, str(fixture), "0", "0", str(repeats), "0.002",
               "cpu" if variant == "cpu" else "resident", "250"]
    started = time.perf_counter()
    with subprocess.Popen(command, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          text=True, start_new_session=True) as process:
        try:
            stdout, stderr = process.communicate(timeout=300)
            code = process.returncode
        except subprocess.TimeoutExpired:
            # Terminate this measurement's process group, including the timed child.
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            stdout, stderr = process.communicate(timeout=10)
            code = 124
    records, parse_errors = [], []
    for line in stdout.splitlines():
        if line.startswith("{"):
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as error:
                parse_errors.append(str(error))
    observations = [item for item in records if isinstance(item, dict) and item.get("record") == "observation"]
    rss = re.findall(r"(\d+)\s+maximum resident set size", stderr)
    validation_errors = list(parse_errors)
    if code != 0:
        validation_errors.append(f"process exit {code}")
    if len(rss) != 1 or int(rss[0]) <= 0:
        validation_errors.append("missing or invalid process peak RSS")
    if len(observations) != expected_observations:
        validation_errors.append(f"expected {expected_observations} observations, got {len(observations)}")
    for index, item in enumerate(observations):
        try:
            if item.get("mode") != expected_mode or item.get("pipeline") != (
                    "cpu_f64" if variant == "cpu" else "resident_scf"):
                raise ValueError("unexpected lifecycle mode or execution backend")
            if type(item["repetition"]) is not int or item["repetition"] != index:
                raise ValueError("invalid repetition sequence")
            if item["converged"] is not True:
                raise ValueError("SCF did not converge")
            if type(item["iterations"]) is not int or not 0 < item["iterations"] <= 250:
                raise ValueError("invalid iteration count")
            for key in ["energy_hartree", "wall_ms"]:
                if type(item[key]) not in (int, float) or not math.isfinite(item[key]):
                    raise ValueError(f"invalid {key}")
            if item["wall_ms"] <= 0:
                raise ValueError("nonpositive wall time")
            if variant != "cpu":
                gpu = item["gpu"]
                for key in ["submissions", "hard_waits", "readback_calls", "readback_bytes"]:
                    if type(gpu[key]) is not int or gpu[key] <= 0:
                        raise ValueError(f"invalid GPU {key}")
        except (KeyError, TypeError, ValueError, OverflowError) as error:
            validation_errors.append(f"observation {index}: {error}")
    if not validation_errors and args.mode != "geometry-update":
        repeated = observations[1:] if args.mode == "runtime-restart" else observations
        if len({(item["energy_hartree"], item["iterations"]) for item in repeated}) != 1:
            validation_errors.append("identical-input repetitions changed energy or cycles")
    valid = not validation_errors
    summary = {
        "variant": variant, "exit_code": code, "valid": valid,
        "first_run_ms": observations[0]["wall_ms"] if valid else None,
        "cold_ms": observations[0]["wall_ms"] if valid and args.mode == "fresh-session" else None,
        "parse_errors": parse_errors, "validation_errors": validation_errors,
        "warm_ms": statistics.median(item["wall_ms"] for item in observations[1:]) if valid else None,
        "cycles": [item.get("iterations") for item in observations],
        "energies_hartree": [item.get("energy_hartree") for item in observations],
        "max_rss_bytes": int(rss[-1]) if rss else None,
        "warm_gpu": observations[-1].get("gpu") if observations else None,
        "cold_gpu": observations[0].get("gpu") if observations else None,
    }
    record["runs"].append({"summary": summary, "command": command, "binary_sha256": sha,
                           "elapsed_s": time.perf_counter() - started, "records": records,
                           "stdout": stdout, "stderr": stderr})
    output.write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps({key: summary[key] for key in (
        "variant", "exit_code", "valid", "first_run_ms", "warm_ms", "cycles",
        "energies_hartree", "max_rss_bytes", "validation_errors")}), flush=True)
by_name = {run["summary"]["variant"]: run["summary"] for run in record["runs"]}
a, b = by_name["baseline"], by_name["candidate"]
record["paired_physical_outputs_identical"] = (a["valid"] and b["valid"]
    and a["cycles"] == b["cycles"] and a["energies_hartree"] == b["energies_hartree"])
cpu_passed = True
if "cpu" in by_name:
    cpu = by_name["cpu"]
    comparable = b["valid"] and cpu["valid"]
    deltas = [gpu - reference for gpu, reference in
              zip(b["energies_hartree"], cpu["energies_hartree"])] if comparable else []
    cpu_passed = comparable and len(deltas) == expected_observations and all(
        abs(delta) <= args.cpu_energy_atol for delta in deltas)
    record["cpu_comparison"] = {
        "valid": comparable, "energy_atol_hartree": args.cpu_energy_atol,
        "energy_passed": cpu_passed, "energy_deltas_hartree": deltas,
        "iteration_deltas": [gpu - reference for gpu, reference in
                             zip(b["cycles"], cpu["cycles"])] if comparable else [],
        "iteration_parity": comparable and b["cycles"] == cpu["cycles"],
        "scope": "CPU energy gate; iteration parity is reported separately",
    }
record["baseline_candidate_energy_deltas_hartree"] = [candidate - baseline for candidate, baseline in
    zip(b["energies_hartree"], a["energies_hartree"])] if a["valid"] and b["valid"] else []
record["baseline_candidate_iteration_deltas"] = [candidate - baseline for candidate, baseline in
    zip(b["cycles"], a["cycles"])] if a["valid"] and b["valid"] else []
record["baseline_run_valid"] = a["valid"]
record["paired_measurement_valid"] = a["valid"] and b["valid"]
# A historical baseline may contain the defect being repaired. Its failed run
# stays in the record and cannot support a paired timing or memory comparison.
record["accepted"] = (cpu_passed and b["valid"]
    and (record["paired_physical_outputs_identical"] or args.numerical_fix))
output.write_text(json.dumps(record, indent=2) + "\n")
print("PAIRED_PHYSICAL_OUTPUTS_IDENTICAL", record["paired_physical_outputs_identical"], flush=True)
if "cpu_comparison" in record:
    print("CPU_COMPARISON", json.dumps(record["cpu_comparison"]), flush=True)
print("ACCEPTED", record["accepted"], flush=True)
raise SystemExit(0 if record["accepted"] else 1)
