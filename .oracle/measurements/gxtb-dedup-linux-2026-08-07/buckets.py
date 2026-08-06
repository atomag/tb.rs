#!/usr/bin/env python3
"""Attribute the g-xTB duplicate-work removal to its two SCF buckets.

The end-to-end wall time may not resolve a change this size, so this run uses
the crate's own per-bucket timers to measure exactly the two call sites that
were changed:

  DBG_SCC_POTENTIAL_BUCKET name=gxtb_repulsion / shell_tb   (potential build)
  DBG_SCF_ENERGY_BUCKET    name=gxtb_repulsion / shell_tb   (energy build)

Timer overhead is present in both implementations equally, so the bucket delta
is comparable even though the absolute total is inflated relative to a clean run.
"""

import collections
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
REPETITIONS = int(os.environ.get("GXTB_BUCKET_REPETITIONS", "3"))
THREADS = int(os.environ.get("GXTB_BENCH_THREADS", "4"))

IMPLEMENTATIONS = [
    ("baseline", os.path.join(ROOT, "baseline/target/release-lto/tb")),
    ("candidate", os.path.join(ROOT, "candidate/target/release-lto/tb")),
]

CASES = [
    ("caffeine12_288", os.path.join(ROOT, "candidate/bench_data/caffeine12_dense.xyz")),
    ("eugenol_cluster_384", os.path.join(FIXTURES, "eugenol_cluster.xyz")),
    ("rho2_rutile_1x1x2", os.path.join(FIXTURES, "RhO2_rutile_1x1x2.poscar")),
]

BUCKET_PATTERN = re.compile(
    r"DBG_(SCC_POTENTIAL|SCF_ENERGY)_BUCKET name=([a-z0-9_]+) total_ms=([0-9.eE+-]+)"
)
INTEREST = {"gxtb_repulsion", "shell_tb"}


def run(binary, geometry, work_directory, tag_name):
    tag = os.path.join(work_directory, tag_name)
    env = dict(os.environ)
    env.update(
        {
            "TB_THREADS": str(THREADS),
            "OMP_NUM_THREADS": str(THREADS),
            "OPENBLAS_NUM_THREADS": str(THREADS),
            "TB_DEBUG_SCC_POTENTIAL_TIMING": "1",
            "TB_DEBUG_SCF_ENERGY_TIMING": "1",
        }
    )
    started = time.perf_counter()
    result = subprocess.run(
        [binary, "run", "-m", "gxtb", "--grad", tag, geometry],
        cwd=work_directory,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        encoding="utf-8",
        errors="replace",
    )
    wall = time.perf_counter() - started
    if result.returncode != 0:
        raise SystemExit("run failed: %s" % result.stdout[-3000:])
    totals = collections.defaultdict(float)
    counts = collections.defaultdict(int)
    for source, name, value in BUCKET_PATTERN.findall(result.stdout):
        if name in INTEREST:
            key = "%s.%s" % ("potential" if source == "SCC_POTENTIAL" else "energy", name)
            totals[key] += float(value)
            counts[key] += 1
    return {"wallSeconds": wall, "bucketMs": dict(totals), "bucketCalls": dict(counts)}


def main():
    work_directory = tempfile.mkdtemp(prefix="gxtb-buckets-")
    report = {}
    for case_id, geometry in CASES:
        per_implementation = {}
        for name, binary in IMPLEMENTATIONS:
            run(binary, geometry, work_directory, "%s-%s-warm.tag" % (case_id, name))
            samples = [
                run(binary, geometry, work_directory, "%s-%s-%d.tag" % (case_id, name, index))
                for index in range(REPETITIONS)
            ]
            keys = sorted({key for sample in samples for key in sample["bucketMs"]})
            per_implementation[name] = {
                "wallSecondsMedian": statistics.median([s["wallSeconds"] for s in samples]),
                "bucketMsMedian": {
                    key: statistics.median([s["bucketMs"].get(key, 0.0) for s in samples])
                    for key in keys
                },
                "bucketCalls": samples[0]["bucketCalls"],
            }
        baseline = per_implementation["baseline"]["bucketMsMedian"]
        candidate = per_implementation["candidate"]["bucketMsMedian"]
        report[case_id] = {
            "baseline": per_implementation["baseline"],
            "candidate": per_implementation["candidate"],
            "bucketDeltaMs": {
                key: candidate.get(key, 0.0) - baseline.get(key, 0.0)
                for key in sorted(set(baseline) | set(candidate))
            },
            "changedBucketTotalMs": {
                "baseline": sum(baseline.values()),
                "candidate": sum(candidate.values()),
            },
        }
        sys.stderr.write("done %s\n" % case_id)
        sys.stderr.flush()

    with open(os.path.join(ROOT, "buckets.json"), "w") as handle:
        json.dump(report, handle, indent=2)
        handle.write("\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
