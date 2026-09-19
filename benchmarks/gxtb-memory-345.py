#!/usr/bin/env python3
"""Serial immutable release A/B probes. Compilation is excluded from timing."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "var/memory-345"
CASES = {
    "gpu_caffeine": ("gxtb-gpu", "bench_data/caffeine.xyz", 0, 0, "energy"),
    "gpu_dense396": ("gxtb-gpu", "bench_data/caffeine6_dense.xyz", 0, 0, "energy"),
    "gpu_sparse396": ("gxtb-gpu", "var/memory-345/inputs/caffeine6_separated.xyz", 0, 0, "energy"),
    "cpu_caffeine_grad": ("gxtb-cpu", "bench_data/caffeine.xyz", 0, 0, "gradient"),
    "gxtb_fecl2_grad": ("gxtb-cpu", "crates/tb/tests/fixtures/gxtb/fecl2_high_spin/fecl2.xyz", 0, 4, "gradient"),
    "gfn2_fecl2_grad": ("gfn2-spin", "crates/tb/tests/fixtures/gxtb/fecl2_high_spin/fecl2.xyz", 0, 4, "gradient"),
    "gfn2_fe3o4": ("gfn2-spin", "bench_data/pbc_supercells/Fe3O4_1x1x2.poscar", 0, 8, "energy"),
    "gfn2_fe3o4_grad": ("gfn2-spin", "app/tests/fixtures/gxtb/fe3o4_pbc/Fe3O4.poscar", 0, 4, "gradient"),
    "gfn2_bulk_grad": ("gfn2-spin", "bench_data/pbc_supercells/Fe3O4_1x1x2.poscar", 0, 8, "gradient"),
}


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def run(phase, case, campaign, order="abba", repetitions=3, binary_dir=None):
    if phase not in (3, 4, 5) or case not in CASES or set(order) != {"a", "b"}:
        raise ValueError("phase/case/order must select both A and B")
    if repetitions < 1:
        raise ValueError("repetitions must be positive")
    if platform.system() != "Darwin":
        raise RuntimeError("This RSS campaign requires macOS time -l")
    method, filename, charge, spin, operation = CASES[case]
    binary_root = OUT if binary_dir is None else Path(binary_dir).resolve()
    binaries = {"a": binary_root / f"phase{phase-1}-e2e", "b": binary_root / f"phase{phase}-e2e"}
    hashes = {tag: digest(path) for tag, path in binaries.items()}
    env = {key: value for key, value in os.environ.items() if not key.startswith("TB_")}
    env.update(TB_THREADS="4", LC_ALL="C")
    record = dict(phase=phase, case=case, platform=platform.platform(), cpu_count=os.cpu_count(),
                  binary_sha256=hashes, input=filename, input_sha256=digest(ROOT / filename),
                  thread_budget=4, order=order,
                  inherited_diagnostics_removed=sorted(key for key in os.environ if key.startswith("TB_")), runs=[])
    destination = OUT / f"{campaign}-phase{phase}-{case}.json"
    if destination.exists():
        raise RuntimeError(f"evidence already exists: {destination}")
    for tag in order:
        command = ["/usr/bin/time", "-l", str(binaries[tag]), method, filename, str(charge),
                   str(spin), operation, "warm", str(repetitions)]
        started = time.perf_counter()
        try:
            process = subprocess.run(command, cwd=ROOT, env=env, capture_output=True,
                                     text=True, timeout=45, shell=False)
            result = dict(exit_code=process.returncode, stdout=process.stdout,
                          stderr=process.stderr, timed_out=False)
        except subprocess.TimeoutExpired as error:
            def text(value):
                return value.decode() if isinstance(value, bytes) else value or ""
            result = dict(exit_code=None, stdout=text(error.stdout), stderr=text(error.stderr), timed_out=True)
        result.update(tag=tag, process_wall_s=time.perf_counter()-started, command=command)
        rows = []
        for line in result["stdout"].splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if row.get("phase_probe") == "e2e":
                rows.append(row)
        result["observations"] = rows
        rss = re.search(r"(\d+)\s+maximum resident set size", result["stderr"])
        result["rss_bytes"] = int(rss.group(1)) if rss else None
        result["accepted"] = (result["exit_code"] == 0 and len(rows) == repetitions
                              and all(row["converged"] for row in rows))
        record["runs"].append(result)
        destination.write_text(json.dumps(record, indent=2)+"\n")
        print(json.dumps(dict(phase=phase, case=case, tag=tag, accepted=result["accepted"],
              rss_bytes=result["rss_bytes"], times=[row["wall_s"] for row in rows],
              energies=[row["energy"] for row in rows], iterations=[row["iterations"] for row in rows])), flush=True)
        if not result["accepted"]:
            print(result["stderr"][-2000:], flush=True)
            break
    assert hashes == {tag: digest(path) for tag, path in binaries.items()}
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", type=int, choices=(3, 4, 5))
    parser.add_argument("case", choices=CASES)
    parser.add_argument("--campaign", required=True)
    parser.add_argument("--order", default="abba")
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--binary-dir", type=Path,
                        help="Directory containing the preserved adjacent-phase binaries")
    args = parser.parse_args()
    record = run(args.phase, args.case, args.campaign, args.order, args.repetitions, args.binary_dir)
    raise SystemExit(0 if all(row["accepted"] for row in record["runs"]) else 1)
