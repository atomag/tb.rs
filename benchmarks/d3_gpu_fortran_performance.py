"""Periodic D3 GPU/Fortran equal-work speed and memory comparison on macOS.

Production kernels are unchanged. Every timed evaluation computes energy,
Cartesian gradient and all virial components in ReferenceV121 convention.
GPU modes distinguish batched residency, single-submission completion latency,
and complete host result materialization. Process RSS/footprint and declared
GPU buffer sizes are recorded separately and must never be added together.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import platform
import re
import signal
import statistics
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
REF = ROOT / "benchmarks/d3-periodic-wgpu-20260909"
GPU = ROOT / "target/release/examples/d3_periodic_benchmark"
FORTRAN = ROOT / "target/d3-gpu-fortran-performance/fortran-benchmark"
CASES = ["rutile6", "perturbed6", "sheared6", "rutile12", "perturbed48", "perturbed192", "long6"]
VERSIONS = [("fortran", "evaluate", 1), ("gpu", "resident", 1), ("fortran", "evaluate", 2),
            ("gpu", "host", 1), ("fortran", "evaluate", 4), ("gpu", "latency", 1), ("fortran", "evaluate", 8)]


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def metrics(a: list[float], b: list[float]) -> dict[str, float]:
    if len(a) != len(b) or not a:
        raise ValueError("invalid result array shape")
    delta = [x-y for x,y in zip(a,b)]
    return {"relative_l2": math.sqrt(sum(x*x for x in delta)/max(sum(x*x for x in b), 1e-60)),
            "relative_linf": max(abs(x) for x in delta)/max(max(abs(x) for x in b), 1e-30),
            "max_absolute": max(abs(x) for x in delta)}


def evaluate(backend: str, mode: str, threads: int, case: str, iterations: int, samples: int,
             expected: dict, identities: dict[str, str]) -> dict:
    exe = FORTRAN if backend == "fortran" else GPU
    inp = REF / "inputs" / f"{case}.pbc"
    for path in [exe, inp]:
        if sha(path) != identities[str(path.relative_to(ROOT))]:
            raise RuntimeError(f"benchmark input or binary changed: {path}")
    env = dict(os.environ, OMP_NUM_THREADS=str(threads), OMP_DYNAMIC="FALSE", OMP_SCHEDULE="static",
               OMP_PROC_BIND="FALSE", DFTD3_NUM_THREADS="1", RAYON_NUM_THREADS="1", TB_THREADS="1")
    argv = ["/usr/bin/time", "-l", str(exe), str(inp), mode, str(iterations), str(samples)]
    start = time.perf_counter()
    with subprocess.Popen(argv, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          text=True, start_new_session=True) as child:
        try:
            stdout, stderr = child.communicate(timeout=20)
        except subprocess.TimeoutExpired:
            # The group contains only this benchmark and its /usr/bin/time parent.
            os.killpg(child.pid, signal.SIGKILL)
            stdout, stderr = child.communicate()
            raise RuntimeError(f"Benchmark exceeded 20-second process budget: {argv}\n{stdout}\n{stderr}") from None
        process = subprocess.CompletedProcess(argv, child.returncode, stdout, stderr)
    wall = time.perf_counter()-start
    if process.returncode:
        raise RuntimeError(f"Benchmark exit {process.returncode}: {argv}\n{process.stdout}\n{process.stderr}")
    info, timings, values, counters = {}, [], None, {}
    for line in process.stdout.splitlines():
        key, _, value = line.partition(" ")
        if key == "RESULT":
            values = [float(x) for x in value.split()]
        elif key == "SAMPLE_MS":
            timings.append(float(value))
        elif key == "ADAPTER":
            info[key] = value
        elif key in ["ATOMS", "THREADS", "OWNED_BYTES", "CONTEXT_MS", "INIT_MS", "FIRST_MS", "FIRST_READBACK_MS"]:
            info[key] = float(value)
    for line in process.stderr.splitlines():
        m = re.match(r"\s*(\d+)\s+(maximum resident set size|peak memory footprint|instructions retired|cycles elapsed)\s*$", line)
        if m:
            counters[m.group(2)] = int(m.group(1))
        m = re.match(r"\s*([\d.]+) real\s+([\d.]+) user\s+([\d.]+) sys", line)
        if m:
            counters.update(zip(["wall_s", "user_s", "system_s"], map(float, m.groups())))
    if "maximum resident set size" not in counters:
        raise RuntimeError("macOS time did not return process peak RSS")
    errors = {}
    if mode not in ["context", "init"]:
        n = expected["n"]
        if values is None or len(values) != 10+3*n or not all(math.isfinite(x) for x in values):
            raise RuntimeError("missing or invalid full numerical result")
        if len(timings) != samples or not all(math.isfinite(x) and x > 0 for x in timings):
            raise RuntimeError("invalid timed sample count or timer")
        if backend == "fortran" and info["THREADS"] != threads:
            raise RuntimeError("actual OpenMP team differs from requested size")
        reference = [expected["energy"], *expected["gradient"], *expected["sigma"]]
        for quantity, begin, end in [("energy", 0, 1), ("gradient", 1, 1+3*n), ("virial", 1+3*n, 10+3*n)]:
            error = metrics(values[begin:end], reference[begin:end])
            tolerance = 1e-8 if backend == "fortran" else 1e-3
            if error["relative_l2"] >= tolerance or error["relative_linf"] >= tolerance:
                raise RuntimeError(f"numerical gate failed: {case} {backend} {quantity} {error}")
            errors[quantity] = error
    return dict(backend=backend, mode=mode, threads=threads, case=case, iterations=iterations,
                samples=timings, median_ms=statistics.median(timings) if timings else None,
                process_wall_s=wall, info=info, counters=counters, errors=errors, values=values,
                argv=argv, stdout=process.stdout, stderr=process.stderr,
                total_dispersion_evaluations=4+iterations*samples if timings else 0)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="benchmarks/d3-gpu-fortran-performance-20260909")
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--cases", nargs="+", choices=CASES, default=CASES)
    args = parser.parse_args()
    if platform.system() != "Darwin" or args.rounds < 1:
        parser.error("this process memory protocol requires macOS and positive rounds")
    out = (ROOT/args.output).resolve()
    if not out.is_relative_to(ROOT):
        parser.error("output must stay inside the repository")
    out.mkdir(parents=True, exist_ok=True)
    if (out/"results.json").exists():
        raise FileExistsError("Use a new output directory to preserve previous measurements")
    reference = json.loads((REF/"reference.json").read_text())
    expected = {row["name"]: row for row in reference["cases"]}
    paths = list((ROOT/"crates/dftd3/src").rglob("*.rs")) + list((ROOT/"crates/dftd3/src").rglob("*.wgsl"))
    paths += list((ROOT/"crates/mctc/src").rglob("*.rs"))
    paths += list((REF/"inputs").glob("*.pbc")) + [REF/"reference.json", GPU, FORTRAN, Path(__file__).resolve()]
    paths += [ROOT/p for p in ["Cargo.lock", "Cargo.toml", "crates/dftd3/Cargo.toml",
               "crates/dftd3/examples/d3_periodic_benchmark.rs", "benchmarks/d3-gpu-fortran-performance-20260909/fortran_benchmark.f90",
               "ref/tblite/build/_deps/s-dftd3-build/libs-dftd3.a", "ref/tblite/build/_deps/mctc-lib-build/libmctc-lib.a",
               "ref/tblite/build/_deps/s-dftd3-build/CMakeFiles/s-dftd3-lib.dir/flags.make"]]
    paths = sorted(set(paths))
    identities = {str(path.relative_to(ROOT)): sha(path) for path in paths}
    for case in args.cases:
        if identities[str((REF/"inputs"/f"{case}.pbc").relative_to(ROOT))] != expected[case]["input_sha256"]:
            raise RuntimeError("fixture differs from pinned numerical reference")
    meta = dict(started_utc=datetime.now(timezone.utc).isoformat(), platform=platform.platform(),
                hashes=identities, git_head=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
                rustc=subprocess.check_output(["rustc","--version"],cwd=ROOT,text=True).strip(),
                gfortran=subprocess.check_output(["gfortran","--version"],cwd=ROOT,text=True).splitlines()[0],
                model="PBE-D3(BJ)+ATM; energy + Cartesian gradients + 9 virial components; ReferenceV121",
                rounds=args.rounds, samples_per_run=3, warmups=3, initial_reference_evaluations=1,
                cases=args.cases, load_start=os.getloadavg(), periodic_cutoffs="25/50/25 bohr; long6 uses 40/60/40",
                order="case and backend order reversed on alternating rounds; no overlapping benchmark processes",
                affinity="OS scheduled; OpenMP proc binding disabled",
                memory="/usr/bin/time -l process maximum RSS and footprint in bytes; GPU declared resident buffer bytes reported separately",
                timing="in-process ms per complete evaluation, excluding initial model/device setup, reference and warmups",
                omp=dict(OMP_DYNAMIC="FALSE", OMP_SCHEDULE="static", OMP_PROC_BIND="FALSE"))
    meta["hardware"] = {key: subprocess.check_output(["sysctl","-n",key],text=True).strip() for key in
                         ["machdep.cpu.brand_string","hw.physicalcpu","hw.logicalcpu","hw.memsize","hw.perflevel0.physicalcpu","hw.perflevel1.physicalcpu"]}
    pilots, runs, baseline, counts = [], [], [], {}
    for case in args.cases:
        pilot = evaluate("fortran","evaluate",1,case,2,1,expected[case],identities)
        pilots.append(pilot)
        counts[case] = max(1,min(32,math.ceil(100.0/pilot["median_ms"])))
        print("PILOT",case,"ftn1_ms",pilot["median_ms"],"equal_iterations",counts[case],flush=True)
    meta["iterations_per_case"] = counts
    for round_index in range(args.rounds):
        cases = args.cases if round_index%2 == 0 else list(reversed(args.cases))
        versions = VERSIONS if round_index%2 == 0 else list(reversed(VERSIONS))
        for case in cases:
            for backend,mode,threads in versions:
                row = evaluate(backend,mode,threads,case,counts[case],3,expected[case],identities)
                row["round"] = round_index
                runs.append(row)
            print("ROUND",round_index,case,[(r["backend"],r["mode"],r["threads"],round(r["median_ms"],4)) for r in runs[-len(versions):]],flush=True)
            (out/"partial.json").write_text(json.dumps(dict(metadata=meta,pilots=pilots,runs=runs),indent=2)+"\n")
    for case in args.cases:
        for backend,mode,threads in [("gpu","init",1),("fortran","init",1),("fortran","init",8)]:
            baseline.append(evaluate(backend,mode,threads,case,1,1,expected[case],identities))
    for _ in range(3):
        baseline.append(evaluate("gpu","context",1,args.cases[0],1,1,expected[args.cases[0]],identities))
    if {str(p.relative_to(ROOT)):sha(p) for p in paths} != identities:
        raise RuntimeError("Source, binary or fixture changed during performance campaign")
    meta.update(provenance_unchanged=True,load_end=os.getloadavg(),finished_utc=datetime.now(timezone.utc).isoformat())
    summaries = []
    for case in args.cases:
        for backend,mode,threads in VERSIONS:
            rows = [r for r in runs if (r["case"],r["backend"],r["mode"],r["threads"]) == (case,backend,mode,threads)]
            summary = dict(case=case,atoms=expected[case]["n"],backend=backend,mode=mode,threads=threads,
                           median_ms=statistics.median(r["median_ms"] for r in rows),
                           min_round_ms=min(r["median_ms"] for r in rows),max_round_ms=max(r["median_ms"] for r in rows),
                           median_peak_rss_bytes=statistics.median(r["counters"]["maximum resident set size"] for r in rows),
                           max_peak_rss_bytes=max(r["counters"]["maximum resident set size"] for r in rows),
                           median_peak_footprint_bytes=statistics.median(r["counters"].get("peak memory footprint",0) for r in rows),
                           declared_gpu_bytes=rows[0]["info"].get("OWNED_BYTES",0),
                           context_ms=statistics.median(r["info"].get("CONTEXT_MS",0) for r in rows),
                           init_ms=statistics.median(r["info"]["INIT_MS"] for r in rows),
                           first_eval_ms=statistics.median(r["info"]["FIRST_MS"] for r in rows),
                           first_readback_ms=statistics.median(r["info"].get("FIRST_READBACK_MS",0) for r in rows))
            for quantity in ["energy","gradient","virial"]:
                summary[quantity+"_max_rel"] = max(r["errors"][quantity]["relative_l2"] for r in rows)
            summaries.append(summary)
    (out/"results.json").write_text(json.dumps(dict(metadata=meta,summary=summaries,pilots=pilots,runs=runs,memory_baselines=baseline),indent=2)+"\n")
    buffer = io.StringIO(); writer = csv.DictWriter(buffer,fieldnames=list(summaries[0]),lineterminator="\n")
    writer.writeheader();writer.writerows(summaries)
    (out/"summary.csv").write_text(buffer.getvalue())
    print("PROVENANCE_UNCHANGED",out.relative_to(ROOT),flush=True)
    print("SUMMARY",json.dumps(summaries),flush=True)

if __name__ == "__main__":
    main()
