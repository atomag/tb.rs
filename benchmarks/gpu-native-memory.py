#!/usr/bin/env python3
"""Immutable native-GPU memory experiment records; run from repository root."""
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

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "benchmarks/gpu-native-memory"
FIXTURES = {66: "caffeine.xyz", 528: "caffeine8_dense.xyz", 792: "caffeine12_dense.xyz", 1024: "caffeine15_h2_17_1024ao.xyz"}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sources():
    paths = [p for base in ("crates", "app", "tools", "ref") for p in (ROOT/base).rglob("*") if p.is_file()]
    paths += [ROOT/p for p in ("Cargo.toml", "Cargo.lock", "rust-toolchain.toml")]
    return {str(p.relative_to(ROOT)): digest(p) for p in sorted(paths)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["build", "measure"])
    parser.add_argument("label")
    parser.add_argument("--binary", type=Path)
    parser.add_argument("--size", type=int, choices=FIXTURES, default=1024)
    parser.add_argument("--mode", choices=["runtime-fresh", "runtime-restart", "device-restart", "geometry-update", "fresh-session"], default="runtime-fresh")
    parser.add_argument("--policy", choices=["cpu", "resident"], default="resident")
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if not re.fullmatch(r"[a-z0-9-]+", args.label) or args.repeats < 2:
        parser.error("Use a unique simple label and at least two observations")
    OUT.mkdir(exist_ok=True)
    output = OUT / (args.label + ".json")
    if output.exists():
        raise FileExistsError(output)
    env = {k: v for k, v in os.environ.items() if not k.startswith("TB_")}
    controls = dict(TB_DEBUG_WEBGPU_TELEMETRY="1", TB_GXTB_BENCH_EIGENSOLVER="sygvd", TB_THREADS="1",
                    RAYON_NUM_THREADS="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")
    env.update(controls)
    record = dict(runner_sha256=digest(Path(__file__)), controls=controls)
    if args.action == "build":
        before = sources()
        command = ["cargo", "build", "--offline", "--profile", "release-lto", "-p", "tb-cli",
                   "--features", "gpu-pipeline-bench", "--bin", "gxtb-gpu-lifecycle-bench"]
        timeout = 180
    else:
        if args.binary is None:
            parser.error("measure requires --binary")
        binary = args.binary.resolve()
        binary.relative_to(ROOT)
        fixture = ROOT / "bench_data" / FIXTURES[args.size]
        before = digest(binary)
        command = ["/usr/bin/time", "-l", str(binary), args.mode, str(fixture), "0", "0", str(args.repeats), "0.002", args.policy, "250"]
        timeout = 150
    started = time.perf_counter()
    try:
        p = subprocess.run(command, cwd=ROOT, env=env, text=True, capture_output=True, timeout=timeout)
        record.update(exit_code=p.returncode, stdout=p.stdout, stderr=p.stderr, timed_out=False)
    except subprocess.TimeoutExpired as exc:
        text = lambda v: v.decode(errors="replace") if isinstance(v, bytes) else v or ""
        record.update(exit_code=None, stdout=text(exc.stdout), stderr=text(exc.stderr), timed_out=True)
    record.update(command=command, elapsed_s=time.perf_counter()-started)
    passed = record["exit_code"] == 0
    if args.action == "build":
        record.update(source_hashes=before, source_unchanged=before == sources())
        passed &= record["source_unchanged"]
        if passed:
            binary = ROOT / "target" / ("gpu-native-memory-" + args.label)
            archive = binary.with_suffix(".zip")
            if binary.exists() or archive.exists():
                raise FileExistsError(binary)
            shutil.copy2(ROOT / "target/release-lto/gxtb-gpu-lifecycle-bench", binary)
            with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_DEFLATED) as z:
                for path in before:
                    z.write(ROOT / path, path)
            record.update(binary=str(binary.relative_to(ROOT)), binary_sha256=digest(binary),
                          source_archive=str(archive.relative_to(ROOT)), source_archive_sha256=digest(archive))
    else:
        observations = [json.loads(line) for line in record["stdout"].splitlines() if line.startswith("{")]
        observations = [o for o in observations if o.get("record") == "observation"]
        rss = re.findall(r"(\d+)\s+maximum resident set size", record["stderr"])
        record.update(binary=str(binary.relative_to(ROOT)), binary_sha256=before, binary_unchanged=before == digest(binary),
                      fixture=str(fixture.relative_to(ROOT)), fixture_sha256=digest(fixture), size=args.size,
                      mode=args.mode, policy=args.policy, observations=observations,
                      max_rss_bytes=int(rss[0]) if len(rss) == 1 else None)
        passed &= (record["binary_unchanged"] and record["max_rss_bytes"] is not None
                   and len(observations) == args.repeats + int(args.mode == "geometry-update")
                   and all(o["converged"] and 0 < o["iterations"] <= 250
                           and math.isfinite(o["energy_hartree"]) and math.isfinite(o["wall_ms"]) and o["wall_ms"] > 0 for o in observations))
        record["warm_median_ms"] = statistics.median(o["wall_ms"] for o in observations[1:]) if len(observations) > 1 else None
    record["execution_pass"] = bool(passed)
    output.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    print(json.dumps({k: v for k, v in record.items() if k not in ("source_hashes", "observations", "stdout", "stderr")}), flush=True)
    if not passed:
        print(record["stderr"][-5000:])
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
