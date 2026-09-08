#!/usr/bin/env python3
"""Rust-only D3 scaling. Measures the driver's in-process ns/evaluation column.

The driver performs a reference call outside its timed loop. External process
latency therefore includes additional evaluations and must never be labelled
single-evaluation latency. No Fortran executable is invoked by this script.
"""
import argparse
import errno
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import statistics
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "target/d3-rust-fortran-bench"
CASES = {
    "caffeine": ["bench_data/caffeine.xyz", "bench_data/caffeine4_dense.xyz",
                 "bench_data/caffeine8_dense.xyz", "bench_data/caffeine12_dense.xyz"],
    "tio2": [f"target/d3-rust-fortran-bench/inputs/tio2_{n}x{n}x2_cluster.xyz" for n in [1,2,3,4]],
}

def digest(path):
    for attempt in range(3):
        try:
            return hashlib.sha256(path.read_bytes()).hexdigest()
        except OSError as error:
            if error.errno not in (errno.ENFILE, errno.EMFILE) or attempt == 2:
                raise
            time.sleep(0.05 * (attempt + 1))
    raise AssertionError("unreachable")

def metadata():
    result = {"platform": platform.platform(), "captured_at": time.time(),
              "git_head": subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
              "rustc": subprocess.check_output(["rustc","--version"],cwd=ROOT,text=True).strip(),
              "source_sha256": {str(p.relative_to(ROOT)): digest(p) for p in sorted((ROOT/"crates/dftd3").rglob("*.rs"))},
              "cargo_lock_sha256": digest(ROOT/"Cargo.lock"), "loadavg": os.getloadavg(),
              "driver_sha256": digest(ROOT/"crates/tb/examples/d3_file_benchmark.rs"),
              "manifest_sha256": digest(ROOT/"crates/dftd3/Cargo.toml"),
              "model": "PBE-D3(BJ)+ATM", "cutoffs_bohr": [40.0,60.0,40.0],
              "affinity": "OS scheduled; physical-core affinity was not imposed"}
    if platform.system() == "Darwin":
        result["hardware"] = {}
        for key in ["machdep.cpu.brand_string","hw.physicalcpu","hw.logicalcpu","hw.memsize","hw.perflevel0.physicalcpu","hw.perflevel1.physicalcpu"]:
            p = subprocess.run(["sysctl","-n",key],capture_output=True,text=True,check=False)
            result["hardware"][key] = p.stdout.strip() if p.returncode == 0 else None
    return result

def run(exe, binary_sha, path, input_sha, mode, threads, iterations, samples=3, warmups=3):
    if digest(exe) != binary_sha or digest(path) != input_sha:
        raise RuntimeError("binary/input changed before benchmark")
    env = dict(os.environ, DFTD3_NUM_THREADS=str(threads), TB_THREADS=str(threads),
               RAYON_NUM_THREADS=str(threads), OMP_NUM_THREADS="1")
    args = [str(exe),str(path),mode,str(iterations),str(samples),str(warmups)]
    command = ["/usr/bin/time","-l",*args] if platform.system() == "Darwin" else args
    started = time.perf_counter()
    p = subprocess.run(command,cwd=ROOT,env=env,capture_output=True,text=True,timeout=20)
    wall = time.perf_counter()-started
    if p.returncode:
        raise RuntimeError(f"benchmark failed ({p.returncode}): {p.stderr}")
    if digest(exe) != binary_sha or digest(path) != input_sha:
        raise RuntimeError("binary/input changed during benchmark")
    lines = [line for line in p.stdout.splitlines() if line.startswith("rust,")]
    if len(lines) != 1: raise RuntimeError(f"unexpected output: {p.stdout}")
    fields = lines[0].split(",")
    values = [float(fields[i]) for i in [6,7,8,9,10,11]]
    if not all(math.isfinite(x) for x in values) or values[0] <= 0:
        raise RuntimeError("nonfinite result or invalid timer")
    counters = {}
    for line in p.stderr.splitlines():
        m = re.match(r"\s*(\d+)\s+(maximum resident set size|instructions retired|cycles elapsed|peak memory footprint)\s*$",line)
        if m: counters[m.group(2)] = int(m.group(1))
        m = re.match(r"\s*([\d.]+) real\s+([\d.]+) user\s+([\d.]+) sys",line)
        if m: counters.update(zip(["real_s","user_s","sys_s"],map(float,m.groups())))
    return {"threads":threads,"atoms":int(fields[2]),"iterations":iterations,"samples":samples,
            "warmups":warmups,"ns":values[0],"min_ns":values[1],"max_ns":values[2],
            "energy":values[3],"gradient_l2_sq":values[4],"sigma_l2_sq":values[5],
            "process_wall_s":wall,"calls_in_process":1+warmups+iterations*samples,
            "counters":counters,"stdout":p.stdout,"stderr":p.stderr,"args":args}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family",choices=CASES,required=True)
    parser.add_argument("--mode",choices=["energy","gradient"],required=True)
    parser.add_argument("--rounds",type=int,default=4)
    parser.add_argument("--tag",default="v1")
    parser.add_argument("--resume", action="store_true", help="resume only unfinished cases with identical hashes")
    args = parser.parse_args()
    if args.rounds < 2: parser.error("at least two reversed rounds are required")
    before = BASE/"rust-original"
    after = ROOT/"target/release/examples/d3_file_benchmark"
    versions = [("before",before,1)] + [("after",after,n) for n in [1,2,4,8]]
    hashes = {str(exe):digest(exe) for _,exe,_ in versions}
    result = {"metadata":metadata(),"binary_sha256":hashes,"family":args.family,
              "mode":args.mode,"rounds":args.rounds,"cases":[]}
    output = BASE/f"rust-only-{args.tag}-{args.family}-{args.mode}.json"
    if output.exists():
        if not args.resume: raise RuntimeError(f"result already exists: {output}")
        saved = json.loads(output.read_text())
        if saved["binary_sha256"] != hashes or saved["rounds"] != args.rounds:
            raise RuntimeError("resume requires identical binaries and round count")
        if saved["metadata"]["source_sha256"] != result["metadata"]["source_sha256"]:
            raise RuntimeError("D3 source changed since the saved campaign")
        result = saved
        result.setdefault("resume_events", []).append({"at": time.time(), "reason": "resume unfinished cases after interrupted run"})
    elif args.resume:
        raise RuntimeError("no result exists to resume")
    done = {c["input"]:c["sha256"] for c in result["cases"]}
    for filename in CASES[args.family]:
        path = ROOT/filename; sha = digest(path)
        if filename in done:
            if done[filename] != sha: raise RuntimeError("completed input changed before resume")
            continue
        case = {"input":filename,"sha256":sha,"pilot":[],"runs":[],"summary":[]}
        counts = {}
        for label,exe,threads in versions:
            pilot = run(exe,hashes[str(exe)],path,sha,args.mode,threads,1,1,3)
            pilot["version"] = label; case["pilot"].append(pilot)
            counts[(label,threads)] = max(1,min(5000,math.ceil(40_000_000/pilot["ns"])))
        reference = case["pilot"][0]
        for round_index in range(args.rounds):
            order = versions if round_index%2 == 0 else list(reversed(versions))
            for label,exe,threads in order:
                row = run(exe,hashes[str(exe)],path,sha,args.mode,threads,counts[(label,threads)])
                row.update(version=label,round=round_index)
                for field,tolerance in [("energy",2e-11),("gradient_l2_sq",2e-12),("sigma_l2_sq",2e-11)]:
                    if abs(row[field]-reference[field]) > tolerance:
                        raise RuntimeError(f"numerical mismatch {filename} {field}: {row[field]} vs {reference[field]}")
                case["runs"].append(row)
        for label,_,threads in versions:
            rows = [r for r in case["runs"] if r["version"]==label and r["threads"]==threads]
            med = statistics.median(r["ns"] for r in rows)
            summary = {"version":label,"threads":threads,"atoms":rows[0]["atoms"],
                       "median_ms":med/1e6,"min_round_ms":min(r["ns"] for r in rows)/1e6,
                       "max_round_ms":max(r["ns"] for r in rows)/1e6,
                       "max_rss_bytes":max((r["counters"].get("maximum resident set size",0) for r in rows)),
                       "process_cycles_per_evaluation":statistics.median(r["counters"].get("cycles elapsed",0)/r["calls_in_process"] for r in rows)}
            case["summary"].append(summary)
        result["cases"].append(case)
        output.write_text(json.dumps(result,indent=2))
        print(filename,args.mode,[(r["version"],r["threads"],round(r["median_ms"],6)) for r in case["summary"]],flush=True)
    final = metadata()
    for key in ["source_sha256", "cargo_lock_sha256", "driver_sha256", "manifest_sha256", "rustc"]:
        if final[key] != result["metadata"][key]:
            raise RuntimeError(f"provenance changed during campaign: {key}")
    if {str(exe):digest(exe) for _,exe,_ in versions} != hashes:
        raise RuntimeError("benchmark binary changed before finalization")
    result["metadata"]["provenance_unchanged"] = True
    result["metadata"]["loadavg_end"] = final["loadavg"]
    result["metadata"]["completed_at"] = time.time()
    output.write_text(json.dumps(result,indent=2))
    print(output.relative_to(ROOT),flush=True)

if __name__ == "__main__": main()
