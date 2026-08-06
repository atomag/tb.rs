#!/usr/bin/env python3
"""g-xTB duplicate-work removal benchmark (Linux).

Adapted from .oracle/measurements/gxtb-duplicate-removal-2026-08-06/benchmark.mjs.

Peak RSS comes from os.wait4() ru_maxrss for the measured child process, not
from GNU time 1.7, whose "Maximum resident set size" is a documented 4x
overstatement on Linux.
"""

import hashlib
import json
import os
import re
import statistics
import subprocess
import sys
import tempfile
import time

HOME = os.path.expanduser("~")
ROOT = os.path.join(HOME, "ctb-bench")
FIXTURES = os.path.join(ROOT, "fixtures")
REPETITIONS = int(os.environ.get("GXTB_BENCH_REPETITIONS", "5"))
THREADS = int(os.environ.get("GXTB_BENCH_THREADS", "4"))

IMPLEMENTATIONS = [
    {"id": "baseline", "binary": os.path.join(ROOT, "baseline/target/release-lto/tb")},
    {"id": "candidate", "binary": os.path.join(ROOT, "candidate/target/release-lto/tb")},
]

CASES = [
    {
        "id": "caffeine12_288",
        "atoms": 288,
        "kind": "molecular",
        "geometry": os.path.join(ROOT, "candidate/bench_data/caffeine12_dense.xyz"),
        "timeout": 600,
    },
    {
        "id": "eugenol_cluster_384",
        "atoms": 384,
        "kind": "molecular",
        "geometry": os.path.join(FIXTURES, "eugenol_cluster.xyz"),
        "timeout": 600,
    },
    {
        "id": "rho2_rutile_1x1x2",
        "atoms": 6,
        "kind": "periodic",
        "geometry": os.path.join(FIXTURES, "RhO2_rutile_1x1x2.poscar"),
        "timeout": 300,
    },
]


def sha256(path):
    with open(path, "rb") as handle:
        return hashlib.sha256(handle.read()).hexdigest()


def summarize(values):
    return {
        "minimum": min(values),
        "median": statistics.median(values),
        "mean": statistics.fmean(values),
        "maximum": max(values),
        "stdev": statistics.stdev(values) if len(values) > 1 else 0.0,
    }


def parse_stdout(text):
    energy = re.search(r"Total Energy:\s+([-+0-9.eE]+)\s+Ha", text)
    gradient = re.search(r"Gradient norm:\s+([-+0-9.eE]+)\s+\(Hartree/bohr\)", text)
    iterations = re.search(r"Iterations:\s+(\d+)", text)
    return {
        "converged": "Converged: true" in text,
        "energyHartree": float(energy.group(1)) if energy else None,
        "gradientNormHartreePerBohr": float(gradient.group(1)) if gradient else None,
        "iterations": int(iterations.group(1)) if iterations else None,
    }


def parse_tagged_values(path):
    with open(path, "r") as handle:
        lines = handle.read().split("\n")

    def values_after(label, count):
        for index, line in enumerate(lines):
            if line.startswith(label):
                return [float(item.strip()) for item in lines[index + 1 : index + 1 + count]]
        return None

    gradient_count = 0
    for line in lines:
        if line.startswith("gradient"):
            shape = re.search(r":(\d+),(\d+)\s*$", line)
            if shape:
                gradient_count = int(shape.group(1)) * int(shape.group(2))
            break
    energy = values_after("energy", 1)
    return {
        "energy": energy[0] if energy else None,
        "gradient": values_after("gradient", gradient_count) if gradient_count else None,
        "virial": values_after("virial", 9),
    }


def run_case(implementation, case, measured, repetition, work_directory):
    tag = os.path.join(
        work_directory,
        "%s-%s-%s.tag" % (case["id"], implementation["id"], repetition if measured else "warmup"),
    )
    out_path = os.path.join(work_directory, "out.txt")
    env = dict(os.environ)
    env.update(
        {
            "TB_THREADS": str(THREADS),
            "OMP_NUM_THREADS": str(THREADS),
            "OPENBLAS_NUM_THREADS": str(THREADS),
            "GOTO_NUM_THREADS": str(THREADS),
            "VECLIB_MAXIMUM_THREADS": str(THREADS),
        }
    )
    argv = [implementation["binary"], "run", "-m", "gxtb", "--grad", tag, case["geometry"]]

    with open(out_path, "wb") as sink:
        started = time.perf_counter()
        process = subprocess.Popen(
            argv, cwd=work_directory, env=env, stdout=sink, stderr=subprocess.STDOUT
        )
        # wait4 gives rusage for exactly this child; ru_maxrss is KiB on Linux.
        _, status, rusage = os.wait4(process.pid, 0)
        wall_seconds = time.perf_counter() - started
    process.returncode = os.WEXITSTATUS(status) if os.WIFEXITED(status) else -1

    with open(out_path, "r", errors="replace") as handle:
        combined = handle.read()
    parsed = parse_stdout(combined)
    tagged = parse_tagged_values(tag) if process.returncode == 0 and os.path.exists(tag) else None
    completed = (
        process.returncode == 0
        and parsed["converged"]
        and parsed["energyHartree"] is not None
        and tagged is not None
        and tagged.get("gradient") is not None
    )
    sample = {
        "fixture": case["id"],
        "implementation": implementation["id"],
        "measured": measured,
        "repetition": repetition,
        "completed": completed,
        "status": process.returncode,
        "wallSeconds": wall_seconds,
        "peakRssBytes": rusage.ru_maxrss * 1024,
        "userSeconds": rusage.ru_utime,
        "systemSeconds": rusage.ru_stime,
    }
    sample.update(parsed)
    sample["tagged"] = tagged
    sample["diagnosticTail"] = None if completed else combined[-4096:]
    return sample


def relative_scalar(left, right):
    return abs(left - right) / max(abs(left), sys.float_info.min)


def relative_vector(left, right):
    difference = sum((a - b) ** 2 for a, b in zip(left, right)) ** 0.5
    scale = sum(a * a for a in left) ** 0.5
    return difference / max(scale, sys.float_info.min)


def main():
    for implementation in IMPLEMENTATIONS:
        if not os.path.exists(implementation["binary"]):
            raise SystemExit("missing binary: %s" % implementation["binary"])
    for case in CASES:
        if not os.path.exists(case["geometry"]):
            raise SystemExit("missing fixture: %s" % case["geometry"])

    work_directory = tempfile.mkdtemp(prefix="gxtb-dedup-")
    raw = []
    for case in CASES:
        for implementation in IMPLEMENTATIONS:
            warmup = run_case(implementation, case, False, 0, work_directory)
            raw.append(warmup)
            if not warmup["completed"]:
                raise SystemExit(
                    "%s %s warmup failed: %s"
                    % (case["id"], implementation["id"], warmup["diagnosticTail"])
                )
        for repetition in range(1, REPETITIONS + 1):
            order = IMPLEMENTATIONS if repetition % 2 else list(reversed(IMPLEMENTATIONS))
            for implementation in order:
                sample = run_case(implementation, case, True, repetition, work_directory)
                raw.append(sample)
                if not sample["completed"]:
                    raise SystemExit(
                        "%s %s repetition %d failed: %s"
                        % (case["id"], implementation["id"], repetition, sample["diagnosticTail"])
                    )
        sys.stderr.write("done %s\n" % case["id"])
        sys.stderr.flush()

    summary = {}
    for case in CASES:
        by_implementation = {}
        for implementation in IMPLEMENTATIONS:
            samples = [
                sample
                for sample in raw
                if sample["fixture"] == case["id"]
                and sample["implementation"] == implementation["id"]
                and sample["measured"]
            ]
            by_implementation[implementation["id"]] = {
                "samples": len(samples),
                "wallSeconds": summarize([s["wallSeconds"] for s in samples]),
                "peakRssMiB": summarize([s["peakRssBytes"] / 1024 / 1024 for s in samples]),
                "userSeconds": summarize([s["userSeconds"] for s in samples]),
                "energyHartree": samples[0]["energyHartree"],
                "gradientNormHartreePerBohr": samples[0]["gradientNormHartreePerBohr"],
                "iterations": samples[0]["iterations"],
                "tagged": samples[0]["tagged"],
            }
        baseline = by_implementation["baseline"]
        candidate = by_implementation["candidate"]
        summary[case["id"]] = {
            "kind": case["kind"],
            "atoms": case["atoms"],
            "baseline": baseline,
            "candidate": candidate,
            "change": {
                "wallReduction": 1
                - candidate["wallSeconds"]["median"] / baseline["wallSeconds"]["median"],
                "rssReduction": 1
                - candidate["peakRssMiB"]["median"] / baseline["peakRssMiB"]["median"],
                "energyRelative": relative_scalar(
                    baseline["energyHartree"], candidate["energyHartree"]
                ),
                "gradientRelativeFrobenius": relative_vector(
                    baseline["tagged"]["gradient"], candidate["tagged"]["gradient"]
                ),
                "virialRelativeFrobenius": (
                    relative_vector(baseline["tagged"]["virial"], candidate["tagged"]["virial"])
                    if baseline["tagged"]["virial"] and candidate["tagged"]["virial"]
                    else None
                ),
                "iterationDelta": candidate["iterations"] - baseline["iterations"],
            },
        }

    output = {
        "generatedAt": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "host": "mango (Linux x86_64, 64 cores)",
        "loadAverageAtStart": os.getloadavg(),
        "workload": "g-xTB energy plus analytical gradient",
        "threads": THREADS,
        "repetitions": REPETITIONS,
        "warmupsPerImplementationAndFixture": 1,
        "timingScope": "end-to-end native process wall time",
        "rssDefinition": "os.wait4 ru_maxrss for the measured child (KiB on Linux)",
        "parameterChanges": "none",
        "profile": {
            "name": "release-lto",
            "optLevel": 3,
            "lto": "fat",
            "codegenUnits": 1,
            "panic": "abort",
        },
        "implementations": {
            implementation["id"]: {
                "binary": implementation["binary"],
                "sha256": sha256(implementation["binary"]),
            }
            for implementation in IMPLEMENTATIONS
        },
        "cases": CASES,
        "summary": summary,
        "raw": raw,
    }

    with open(os.path.join(ROOT, "results.json"), "w") as handle:
        json.dump(output, handle, indent=2)
        handle.write("\n")
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
