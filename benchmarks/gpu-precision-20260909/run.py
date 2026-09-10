#!/usr/bin/env python3
"""Source-pinned, serial native-GPU precision experiments. Run from repository root."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import sys
import time
import zipfile

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / "target/gpu-precision-20260909"
TARGET = ROOT / "target/gpu-precision-build"
EVIDENCE = ROOT / "benchmarks/gpu-precision-20260909"
FIXTURES = {66: "caffeine.xyz", 264: "caffeine4_dense.xyz", 330: "caffeine5_dense.xyz",
            396: "caffeine6_dense.xyz", 528: "caffeine8_dense.xyz", 792: "caffeine12_dense.xyz",
            1024: "caffeine15_h2_17_1024ao.xyz"}

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def sources():
    paths = [p for base in ("crates", "app", "tools", "ref") for p in (WORK/base).rglob("*") if p.is_file()]
    paths.extend(WORK/p for p in ("Cargo.toml", "Cargo.lock", "rust-toolchain.toml"))
    return {str(p.relative_to(WORK)): digest(p) for p in sorted(paths)}

def execute(command, cwd, env, timeout):
    start = time.perf_counter()
    try:
        p = subprocess.run(command, cwd=cwd, env=env, capture_output=True, text=True, timeout=timeout)
        result = dict(exit_code=p.returncode, stdout=p.stdout, stderr=p.stderr, timed_out=False)
    except subprocess.TimeoutExpired as e:
        def text(v):
            return v.decode(errors="replace") if isinstance(v, bytes) else v or ""
        result = dict(exit_code=None, stdout=text(e.stdout), stderr=text(e.stderr), timed_out=True)
    result.update(command=command, wall_s=time.perf_counter()-start)
    return result

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("build", "measure", "test"))
    parser.add_argument("label")
    parser.add_argument("--profile", choices=("dev", "release", "release-lto"), default="release-lto")
    parser.add_argument("--binary", default="baseline")
    parser.add_argument("--size", type=int, choices=FIXTURES, default=1024)
    parser.add_argument("--policy", choices=("cpu", "resident"), default="resident")
    parser.add_argument("--mode", choices=("runtime-fresh", "runtime-restart", "device-restart", "geometry-update", "fresh-session"), default="runtime-fresh")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--env", action="append", default=[])
    parser.add_argument("--filter", action="append", default=[])
    parser.add_argument("--timeout", type=float, default=180)
    args = parser.parse_args()
    if not re.fullmatch(r"[a-z0-9-]+", args.label) or args.repeats < 1:
        parser.error("label must be lowercase alphanumeric/hyphen and repeats positive")
    output = EVIDENCE / (args.label + ".json")
    if output.exists():
        raise FileExistsError(output)
    env = {k:v for k,v in os.environ.items() if not k.startswith("TB_")}
    controls = dict(TB_DEBUG_WEBGPU_TELEMETRY="1", TB_GXTB_BENCH_EIGENSOLVER="sygvd",
                    TB_THREADS="1", RAYON_NUM_THREADS="1", OMP_NUM_THREADS="1",
                    OPENBLAS_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")
    for item in args.env:
        k, v = item.split("=", 1)
        if not k.startswith("TB_DEBUG_"):
            parser.error("experimental controls must use TB_DEBUG_ prefix")
        controls[k] = v
    env.update(controls)
    record = dict(runner_sha256=digest(__file__), controls=controls, arguments=vars(args))
    if args.action in ("build", "test"):
        before = sources()
        command = ["cargo", "build" if args.action == "build" else "test", "--offline", "--config",
                   f'source.vendored-sources.directory="{ROOT / "vendor"}"', "--target-dir", str(TARGET),
                   "--profile", args.profile]
        if args.action == "build":
            command += ["-p", "tb-cli", "--features", "gpu-pipeline-bench", "--bin", "gxtb-gpu-lifecycle-bench"]
        else:
            if len(args.filter) != 1:
                parser.error("test needs one --filter")
            command += ["-p", "tb", "--lib", "--features", "webgpu", args.filter[0], "--", "--nocapture", "--test-threads=1"]
        record.update(execute(command, WORK, env, args.timeout))
        record.update(source_hashes=before, source_unchanged=sources() == before)
        passed = record["exit_code"] == 0 and record["source_unchanged"]
        if args.action == "build" and passed:
            binary = TARGET / ("debug" if args.profile == "dev" else args.profile) / "gxtb-gpu-lifecycle-bench"
            pin = WORK / args.label
            if pin.exists():
                raise FileExistsError(pin)
            shutil.copy2(binary, pin)
            record.update(binary=str(pin.relative_to(ROOT)), binary_sha256=digest(pin))
            archive = WORK / (args.label + "-source.zip")
            with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_DEFLATED) as z:
                for name in before:
                    z.write(WORK/name, name)
            record.update(source_archive=str(archive.relative_to(ROOT)), source_archive_sha256=digest(archive))
        if args.action == "test":
            counts = re.findall(r"test result: ok\. (\d+) passed; (\d+) failed", record["stdout"])
            passed &= len(counts) == 1 and int(counts[0][0]) > 0 and int(counts[0][1]) == 0
    else:
        binary = (WORK / args.binary).resolve()
        binary.relative_to(ROOT)
        fixture = ROOT / "bench_data" / FIXTURES[args.size]
        before = digest(binary)
        command = ["/usr/bin/time", "-l", str(binary), args.mode, str(fixture), "0", "0",
                   str(args.repeats), "0.002", args.policy, "250"]
        record.update(execute(command, ROOT, env, args.timeout))
        observations = [json.loads(s) for s in record["stdout"].splitlines() if s.startswith("{")]
        observations = [o for o in observations if o.get("record") == "observation"]
        rss = re.findall(r"(\d+)\s+maximum resident set size", record["stderr"])
        record.update(binary=str(binary.relative_to(ROOT)), binary_sha256=before,
                      binary_unchanged=digest(binary) == before, fixture_sha256=digest(fixture),
                      observations=observations, max_rss_bytes=int(rss[0]) if len(rss) == 1 else None)
        expected = args.repeats + int(args.mode == "geometry-update")
        passed = (record["exit_code"] == 0 and record["binary_unchanged"] and len(observations) == expected
                  and record["max_rss_bytes"] is not None and all(o["converged"] and 0 < o["iterations"] <= 250
                  and math.isfinite(o["energy_hartree"]) and math.isfinite(o["wall_ms"]) for o in observations))
        record["warm_median_ms"] = statistics.median(o["wall_ms"] for o in observations[1:]) if len(observations)>1 else None
    record["passed"] = bool(passed)
    output.write_text(json.dumps(record, indent=2, allow_nan=False)+"\n")
    print(json.dumps({k:v for k,v in record.items() if k not in ("source_hashes", "stdout", "stderr", "observations")}))
    if "observations" in record:
        print("observations", [(o["iterations"], o["wall_ms"], o["energy_hartree"]) for o in record["observations"]])
    print(record["stderr"][-4500:] if not passed else record["stderr"][-800:])
    return 0 if passed else 1

if __name__ == "__main__":
    sys.exit(main())
