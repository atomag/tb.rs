#!/usr/bin/env python3
"""All-column physical audits; diagnostic timings are never speed evidence."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
LIMITS = dict(metric_full=2e-6, projector_max=2e-6, residual_full=2e-5,
              mixed_residual_full=2e-5, fock_max=1e-6, shell_max=1e-6, atom_max=1e-6)
ELECTRON_LIMIT = 5e-5
SAME_DENSITY_ENERGY_LIMIT = 2e-5


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=["final", "baseline"], default="final")
    parser.add_argument("--geometry-only", action="store_true")
    args = parser.parse_args()
    prefix = "physical" if args.variant == "final" else "physical-baseline"
    build = json.loads((HERE / (args.variant+".json")).read_text())
    binary = ROOT / build["binary"]
    assert digest(binary) == build["binary_sha256"]
    env = {k:v for k,v in os.environ.items() if not k.startswith("TB_")}
    controls = dict(build["controls"], TB_DEBUG_RESIDENT_PARITY="1")
    env.update(controls)
    rows = []
    for n, name in [(792,"caffeine12_dense.xyz"),(1024,"caffeine15_h2_17_1024ao.xyz")]:
        for mode, repeats in [("runtime-fresh",1),("device-restart",3),("geometry-update",2)]:
            if args.geometry_only and mode != "geometry-update":
                continue
            path = HERE / f"{prefix}-{n}-{mode}.json"
            fixture = ROOT / "bench_data" / name
            command = [str(binary),mode,str(fixture),"0","0",str(repeats),"0.002","resident","250"]
            if not path.exists():
                p = subprocess.run(command,cwd=ROOT,env=env,capture_output=True,text=True,timeout=120)
                r = dict(command=command,controls=controls,binary_sha256=digest(binary),
                         fixture_sha256=digest(fixture),exit_code=p.returncode,stdout=p.stdout,stderr=p.stderr,
                         audit_sha256=digest(Path(__file__)),diagnostic_not_timing_evidence=True)
                path.write_text(json.dumps(r,indent=2)+"\n")
            r = json.loads(path.read_text())
            assert r["exit_code"] == 0 and r["binary_sha256"] == build["binary_sha256"]
            fields = []
            pending_energy = None
            for line in r["stderr"].splitlines():
                if line.startswith("RESIDENT_ENERGY "):
                    assert pending_energy is None, "unpaired energy record"
                    pending_energy = {k:float(v) for k,v in re.findall(r"([a-zA-Z_]+)=([-+0-9.eE]+)",line)}
                    continue
                if not line.startswith("RESIDENT_PARITY "):
                    continue
                assert pending_energy is not None, "missing energy record"
                numbers = dict(pending_energy)
                pending_energy = None
                numbers.update({k:float(v) for k,v in re.findall(r"([a-zA-Z_]+)=([-+0-9.eE]+)",line)})
                gates = {key: 0 <= numbers[key] <= bound for key,bound in LIMITS.items()}
                gates.update(columns=numbers["columns"] == n,
                    electrons=abs(numbers["electrons"]-numbers["expected"]) <= ELECTRON_LIMIT,
                    same_density_energy=abs(numbers["cpu_total"]-numbers["device_total"]) <= SAME_DENSITY_ENERGY_LIMIT,
                    finite=all(math.isfinite(v) for v in numbers.values()))
                fields.append(dict(metrics=numbers,gates=gates))
            assert pending_energy is None, "unpaired terminal energy record"
            expected_count = repeats + int(mode == "geometry-update")
            row = dict(n=n,mode=mode,limits=LIMITS,electron_limit=ELECTRON_LIMIT,
                same_density_energy_limit=SAME_DENSITY_ENERGY_LIMIT,observations=fields,
                expected_observations=expected_count,source_sha256=digest(path))
            row["passed"] = len(fields) == expected_count and all(all(o["gates"].values()) for o in fields)
            rows.append(row)
            (HERE/(prefix+"-summary.json")).write_text(json.dumps(rows,indent=2,allow_nan=False)+"\n")
            print(n,mode,"passed",row["passed"],"count",len(fields),flush=True)
            if not row["passed"]:
                print("FAILED GATES", [{k:v for k,v in o["gates"].items() if not v} for o in fields],flush=True)
    return 0 if all(row["passed"] for row in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
