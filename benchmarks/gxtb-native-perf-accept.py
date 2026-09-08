"""Measure one immutable native-GPU/CPU pair with explicit correctness and resource gates."""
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

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("size", type=int, choices=[66, 264, 330, 396, 528, 792])
parser.add_argument("--manifest", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--order", choices=["cpu-gpu", "gpu-cpu"], required=True)
parser.add_argument("--mode", choices=["runtime-fresh", "runtime-restart", "device-restart", "geometry-update", "fresh-session"], default="runtime-fresh")
parser.add_argument("--repeats", type=int, default=5)
args = parser.parse_args()
if args.repeats < 3:
    parser.error("at least three observations per process are required")
if args.output.exists():
    raise FileExistsError(args.output)
manifest = json.loads(args.manifest.read_text())
if manifest["profile"] != "release-lto":
    parser.error("acceptance requires a release-lto manifest")
binary = Path(manifest["candidate"]["path"])
def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
if digest(binary) != manifest["candidate"]["sha256"]:
    raise ValueError("pinned binary digest changed")
fixtures = {66: "caffeine.xyz", 264: "caffeine4_dense.xyz", 330: "caffeine5_dense.xyz",
            396: "caffeine6_dense.xyz", 528: "caffeine8_dense.xyz", 792: "caffeine12_dense.xyz"}
fixture = Path("bench_data") / fixtures[args.size]
mode_label = {"runtime-fresh": "persistent_runtime_fresh_state",
              "runtime-restart": "persistent_runtime_restart", "device-restart": "persistent_device_restart",
              "geometry-update": "persistent_runtime_geometry_update_restart", "fresh-session": "fresh_session"}[args.mode]
count = args.repeats + int(args.mode == "geometry-update")
atol = 2e-5 if args.size <= 528 else 5e-5
order = args.order.split("-")
env = {k: v for k, v in os.environ.items() if not k.startswith("TB_DEBUG_")}
env.update(TB_DEBUG_WEBGPU_TELEMETRY="1", TB_GXTB_BENCH_EIGENSOLVER="sygvd",
           RAYON_NUM_THREADS="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")
record = {"size": args.size, "mode": args.mode, "order": order,
          "manifest": str(args.manifest), "manifest_sha256": digest(args.manifest),
          "binary": manifest["candidate"], "runner_sha256": digest(__file__),
          "fixture": str(fixture), "input_sha256": digest(fixture), "host": manifest["host"],
          "conditions": {"profile": "release-lto", "threads": 1, "repeats": args.repeats,
                         "expected_observations": count, "max_iterations": 250,
                         "telemetry": True, "energy_atol_hartree": atol,
                         "cpu_eigensolver": "sygvd", "rss": "external whole-process peak",
                         "timing": "first observation separately; median of subsequent observations",
                         "fixed_restart_restore_timed": False,
                         "geometry_replacement_timed": args.mode == "geometry-update"}, "runs": []}
for variant in order:
    policy = "cpu" if variant == "cpu" else "resident"
    command = ["/usr/bin/time", "-l", str(binary), args.mode, str(fixture), "0", "0",
               str(args.repeats), "0.002", policy, "250"]
    started = time.perf_counter()
    with subprocess.Popen(command, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          text=True, start_new_session=True) as child:
        try:
            stdout, stderr = child.communicate(timeout=300)
            code = child.returncode
        except subprocess.TimeoutExpired:
            os.killpg(child.pid, signal.SIGTERM)
            try:
                stdout, stderr = child.communicate(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                stdout, stderr = child.communicate()
            code = 124
    errors = []
    rows = []
    for line in stdout.splitlines():
        if line.startswith("{"):
            try:
                rows.append(json.loads(line, parse_constant=lambda value: None))
            except json.JSONDecodeError as error:
                errors.append(str(error))
    obs = [r for r in rows if isinstance(r, dict) and r.get("record") == "observation"]
    rss = re.findall(r"(\d+)\s+maximum resident set size", stderr)
    if code != 0 or len(obs) != count or len(rss) != 1 or int(rss[0]) <= 0:
        errors.append(f"invalid execution, observation count or RSS: exit={code}, observations={len(obs)}")
    for index, item in enumerate(obs):
        try:
            if type(item["repetition"]) is not int or item["repetition"] != index or item["converged"] is not True:
                raise ValueError("invalid sequence or convergence")
            if type(item["iterations"]) is not int or not 0 < item["iterations"] <= 250:
                raise ValueError("invalid cycle count")
            if item["mode"] != mode_label or item["pipeline"] != ("cpu_f64" if variant == "cpu" else "resident_scf"):
                raise ValueError("unexpected execution path")
            if any(type(item[k]) not in (int, float) or not math.isfinite(item[k]) for k in ["energy_hartree", "wall_ms"]) or item["wall_ms"] <= 0:
                raise ValueError("invalid energy or time")
            if variant == "gpu":
                gpu = item["gpu"]
                for key in ["submissions", "hard_waits", "readback_calls", "readback_bytes"]:
                    if type(gpu[key]) is not int or gpu[key] <= 0:
                        raise ValueError(f"invalid telemetry {key}")
                if index and args.mode in ["runtime-fresh", "runtime-restart", "device-restart"]:
                    if gpu["buffer_allocations"] != 0 or gpu["pipeline_compilations"] != 0:
                        raise ValueError("warm execution allocated GPU resources")
        except (KeyError, TypeError, ValueError) as error:
            errors.append(f"observation {index}: {error}")
    if not errors and args.mode in ["runtime-fresh", "runtime-restart", "fresh-session"]:
        repeated = obs[1:] if args.mode == "runtime-restart" else obs
        if len({(o["energy_hartree"], o["iterations"]) for o in repeated}) != 1:
            errors.append("identical input changed energy or cycle count")
    summary = {"variant": variant, "valid": not errors, "exit_code": code, "errors": errors,
               "first_ms": obs[0]["wall_ms"] if not errors else None,
               "warm_ms": statistics.median(o["wall_ms"] for o in obs[1:]) if not errors else None,
               "max_rss_bytes": int(rss[0]) if len(rss)==1 else None,
               "cycles": [o.get("iterations") for o in obs]}
    record["runs"].append({"summary": summary, "command": command, "elapsed_s": time.perf_counter()-started,
                           "observations": obs, "stdout": stdout, "stderr": stderr})
    args.output.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    print(json.dumps(summary), flush=True)
by_name = {r["summary"]["variant"]: r for r in record["runs"]}
cpu, gpu = by_name["cpu"], by_name["gpu"]
valid = cpu["summary"]["valid"] and gpu["summary"]["valid"]
deltas = [g["energy_hartree"]-c["energy_hartree"] for g,c in zip(gpu["observations"],cpu["observations"])] if valid else []
physical = valid and len(deltas)==count and all(abs(d)<=atol for d in deltas)
time_ratio = gpu["summary"]["warm_ms"]/cpu["summary"]["warm_ms"] if valid else None
rss_ratio = gpu["summary"]["max_rss_bytes"]/cpu["summary"]["max_rss_bytes"] if valid else None
record.update(physical_passed=physical, energy_deltas_hartree=deltas, time_ratio=time_ratio, rss_ratio=rss_ratio,
              speed_passed=valid and time_ratio<1, memory_passed=valid and rss_ratio<2)
record["target_passed"] = physical and record["speed_passed"] and record["memory_passed"]
args.output.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
print(json.dumps({k:record[k] for k in ["physical_passed","time_ratio","rss_ratio","speed_passed","memory_passed","target_passed"]}),flush=True)
raise SystemExit(0 if record["target_passed"] else 1)
