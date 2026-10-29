"""Run one isolated before/after Gamma calculation with fixed numerical controls."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import resource
import subprocess
import time


ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("label")
parser.add_argument("binary", choices=["baseline", "candidate"])
parser.add_argument("--repeats", type=int, choices=[2, 3, 5], required=True)
parser.add_argument("--mode", choices=["base", "xy", "optical"], default="base")
args = parser.parse_args()
path = HERE / "performance" / args.label
path.mkdir(parents=True, exist_ok=False)
binary = ROOT / ("target/gxtb-upstream-" + args.binary + "-tests")
n = args.repeats
rd, rc = {2: (6, 8), 3: (10, 12), 5: (19, 21)}[n]
reference = json.loads((ROOT / "benchmarks/gxtb-gamma-truncation-20261029/reference-timing.json").read_text())
nao = 13 * n**3
scf_calls = 1 if args.mode == "base" else 2
cycle_seconds = max(reference["cycle_seconds"]) * (nao / reference["ao_count"])**3
budget = math.ceil(scf_calls * (250 * cycle_seconds + reference["setup_seconds"] * (nao / reference["ao_count"])**2))
timeout = min(180, max(2, budget))
env = {key: value for key, value in os.environ.items() if not key.startswith("CTB_GAMMA_")}
env.update(CTB_GAMMA_REPEATS=str(n), CTB_GAMMA_RD=str(rd), CTB_GAMMA_RC=str(rc),
           CTB_GAMMA_A="8.5", CTB_GAMMA_MODE=args.mode, CTB_GAMMA_STEP="0.001",
           CTB_GAMMA_FULL_SPECTRUM="1", CTB_GAMMA_REPORT=str(path / "result.json"),
           OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", RAYON_NUM_THREADS="1",
           TB_DEBUG_GXTB_KFOCK_TIMING="1")
command = [str(binary), "gamma_truncated_bulk_probe", "--ignored", "--nocapture", "--test-threads=1"]
record = {"binary": str(binary), "binary_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
          "command": command, "backend": "native CPU f64", "hardware": "Apple M4 Max",
          "basis": "q-vSZP", "atoms": 2*n**3, "ao_count": nao, "spin": 0,
          "grid": "none", "k_points": "one explicit-supercell Gamma state",
          "electronic_temperature_ha": 0, "radii_bohr": [rd, rc],
          "eigensolver": "native full spectrum", "energy_threshold_ha": 1e-10,
          "density_threshold": 1e-8, "one_dense_matrix_bytes": 8*nao**2,
          "reference": reference, "reference_cycle_seconds_estimate": cycle_seconds,
          "cycle_equivalents": 250*scf_calls, "reference_budget_seconds": budget,
          "timeout_seconds": timeout, "compilation_separate": True,
          "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
(path / "budget.json").write_text(json.dumps(record, indent=2) + "\n")
started = time.monotonic()
with (path / "stdout.log").open("w") as stream:
    try:
        code = subprocess.run(command, cwd=ROOT, env=env, stdout=stream,
                              stderr=subprocess.STDOUT, timeout=timeout).returncode
    except subprocess.TimeoutExpired:
        code = 124
record.update(exit_code=code, wall_seconds=time.monotonic()-started,
              peak_rss_bytes=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
text = (path / "stdout.log").read_text()
if code == 0 and not re.search(r"running 1 test\b", text):
    raise RuntimeError("The requested numerical test did not run.")
if code == 0:
    result = json.loads((path / "result.json").read_text())
    points = [result["base"]] if args.mode == "base" else result["points"]
    if not all(point["converged"] for point in points):
        raise RuntimeError("The benchmark requires converged electronic states.")
    record["scf_iterations"] = [point["iterations"] for point in points]
(path / "execution.json").write_text(json.dumps(record, indent=2) + "\n")
print(json.dumps({"label": args.label, **{key: record[key] for key in
      ["exit_code", "atoms", "ao_count", "wall_seconds", "peak_rss_bytes"]},
      "scf_iterations": record.get("scf_iterations")}), flush=True)
if code:
    print(text[-4000:])
raise SystemExit(code)
