#!/usr/bin/env python3
"""Six-displacement acceptance; keep medians and complete-sequence costs separate."""
import hashlib
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
RAW = ROOT / "benchmarks/gpu-native-memory"
RUNNER = ROOT / "benchmarks/gpu-native-memory.py"
REPEATS = 6
LABEL = "final2-geometry6"


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def read(path: Path) -> dict:
    return json.loads(path.read_text())


def main() -> None:
    builds = {key: read(RAW / f"{name}.json") for key, name in {
        "baseline": "final", "compact": "terminal-compact0", "final2": "terminal-final2"
    }.items()}
    for build in builds.values():
        require(build["execution_pass"] is True, "Failed build")
        require(digest(ROOT / build["binary"]) == build["binary_sha256"], "Changed binary")

    def measure(n: int, variant: str, order: str, policy: str = "resident") -> dict:
        name = f"{LABEL}-{n}-{order}-{variant}-{policy}"
        path = RAW / f"{name}.json"
        build = builds[variant]
        if not path.exists():
            subprocess.run([
                sys.executable, str(RUNNER), "measure", name,
                "--binary", build["binary"], "--size", str(n),
                "--mode", "geometry-update", "--repeats", str(REPEATS), "--policy", policy,
            ], cwd=ROOT, check=True, capture_output=True, text=True, timeout=180)
        record = read(path)
        require(record["execution_pass"] is True, f"Execution failure: {name}")
        require(record["binary_sha256"] == build["binary_sha256"], f"Binary mismatch: {name}")
        require(record["controls"] == build["controls"], f"Control mismatch: {name}")
        require((record["size"], record["mode"], record["policy"]) ==
                (n, "geometry-update", policy), f"Case mismatch: {name}")
        require(record["fixture_sha256"] == digest(ROOT / record["fixture"]), f"Fixture mismatch: {name}")
        require(len(record["observations"]) == REPEATS + 1, f"Observation count: {name}")
        for observation in record["observations"]:
            require(observation["converged"] is True, f"Unconverged: {name}")
            require(all(math.isfinite(observation[k]) for k in ("wall_ms", "energy_hartree")), f"Nonfinite: {name}")
            require(observation["wall_ms"] > 0 and observation["iterations"] > 0, f"Invalid observation: {name}")
        record["evidence_path"] = str(path.relative_to(ROOT))
        record["evidence_sha256"] = digest(path)
        return record

    rows = []
    for n in (792, 1024):
        cpu = measure(n, "final2", "cpu", "cpu")
        orders = {}
        for order, variants in (("bcf", ("baseline", "compact", "final2")),
                                ("fcb", ("final2", "compact", "baseline"))):
            orders[order] = {v: measure(n, v, order) for v in variants}
        variants = {}
        for variant in builds:
            records = [orders[order][variant] for order in orders]
            signatures = [[(o["iterations"], o["energy_hartree"]) for o in r["observations"]] for r in records]
            errors = [abs(o["energy_hartree"] - cpu["observations"][i]["energy_hartree"])
                      for r in records for i, o in enumerate(r["observations"])]
            warm = [o for r in records for o in r["observations"][1:]]
            residency = all(all(o["gpu"][k] == 0 for k in
                              ("buffer_allocations", "pipeline_compilations", "device_requests")) for o in warm)
            result = {
                "max_cpu_error": max(errors), "cpu_energy_limit": 5e-5,
                "order_identity": signatures[0] == signatures[1],
                "warm_residency_pass": residency,
                "warm_median_ms": statistics.median(o["wall_ms"] for o in warm),
                "max_rss_bytes": max(r["max_rss_bytes"] for r in records),
                "orders": {order: {
                    "sequence_ms": sum(o["wall_ms"] for o in orders[order][variant]["observations"][1:]),
                    "warm_cycles": [o["iterations"] for o in orders[order][variant]["observations"][1:]],
                    "evidence_path": orders[order][variant]["evidence_path"],
                    "evidence_sha256": orders[order][variant]["evidence_sha256"],
                } for order in orders},
            }
            result["passed"] = max(errors) <= 5e-5 and result["order_identity"] and residency
            variants[variant] = result
        row = {"n": n, "variants": variants, "cpu_evidence": cpu["evidence_path"],
               "cpu_sha256": cpu["evidence_sha256"], "passed": all(v["passed"] for v in variants.values())}
        rows.append(row)
        summary = {"repeats": REPEATS, "geometry_delta_bohr": 0.002,
                   "script_sha256": digest(Path(__file__)), "rows": rows,
                   "all_passed": all(r["passed"] for r in rows)}
        (HERE / f"{LABEL}-summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
        print(json.dumps(row, allow_nan=False), flush=True)
        require(row["passed"], f"Six-update acceptance failure at {n} AO")


if __name__ == "__main__":
    main()
