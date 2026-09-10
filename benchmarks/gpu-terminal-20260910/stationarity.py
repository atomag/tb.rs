#!/usr/bin/env python3
"""Acceptance for the GPU-native physical terminal state.

The SCF density is stationary iff occupied-virtual rotations have vanished.  Rotations
inside equally occupied blocks leave P invariant, so full-column canonical residuals are
recorded but are deliberately not convergence gates.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
RAW = ROOT / "benchmarks/gpu-native-memory"
LIMITS = {
    "device_stationarity": 1.9e-5,
    "host_stationarity": 2.0e-5,
    "certificate_agreement": 1.0e-6,
    "metric_full": 2.0e-6,
    "projector_max": 2.0e-6,
    "fock_max": 1.0e-6,
    "shell_max": 1.0e-6,
    "atom_max": 1.0e-6,
    "electron_error": 5.0e-5,
    "same_density_energy": 2.0e-5,
}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fields(line: str) -> dict[str, float]:
    return {k: float(v) for k, v in re.findall(r"([A-Za-z_]+)=([-+0-9.eE]+|nan|inf)", line)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("label")
    parser.add_argument("--build", default="terminal-stationarity0")
    parser.add_argument(
        "--modes", nargs="+",
        choices=["runtime-fresh", "runtime-restart", "device-restart", "geometry-update"],
        default=["runtime-fresh", "runtime-restart", "device-restart", "geometry-update"],
    )
    args = parser.parse_args()
    build = json.loads((RAW / f"{args.build}.json").read_text())
    binary = ROOT / build["binary"]
    assert build["execution_pass"] and digest(binary) == build["binary_sha256"]
    controls = dict(build["controls"], TB_DEBUG_RESIDENT_PARITY="1")
    env = {k: v for k, v in os.environ.items() if not k.startswith("TB_")}
    env.update(controls)
    rows = []
    cases = [(792, "caffeine12_dense.xyz"), (1024, "caffeine15_h2_17_1024ao.xyz")]
    repetitions = {"runtime-fresh": 2, "runtime-restart": 5, "device-restart": 6, "geometry-update": 6}
    for n, name in cases:
        for mode in args.modes:
            repeats = repetitions[mode]
            path = HERE / f"{args.label}-{n}-{mode}.json"
            fixture = ROOT / "bench_data" / name
            command = [str(binary), mode, str(fixture), "0", "0", str(repeats), "0.002", "resident", "250"]
            if not path.exists():
                run = subprocess.run(command, cwd=ROOT, env=env, capture_output=True, text=True, timeout=180)
                path.write_text(json.dumps({
                    "command": command,
                    "controls": controls,
                    "binary_sha256": digest(binary),
                    "fixture_sha256": digest(fixture),
                    "exit_code": run.returncode,
                    "stdout": run.stdout,
                    "stderr": run.stderr,
                    "script_sha256": digest(Path(__file__)),
                    "diagnostic_not_timing": True,
                }, indent=2) + "\n")
            record = json.loads(path.read_text())
            assert record["command"] == command and record["controls"] == controls
            assert record["binary_sha256"] == build["binary_sha256"]
            assert record["fixture_sha256"] == digest(fixture)
            observations = []
            certificate = energy = stationarity = None
            for line in record["stderr"].splitlines():
                if line.startswith("RESIDENT_TERMINAL "):
                    assert certificate is None
                    certificate = fields(line)
                elif line.startswith("RESIDENT_ENERGY "):
                    assert energy is None
                    energy = fields(line)
                elif line.startswith("RESIDENT_STATIONARITY "):
                    assert stationarity is None
                    stationarity = fields(line)
                elif line.startswith("RESIDENT_PARITY "):
                    assert certificate is not None and energy is not None and stationarity is not None
                    metric = dict(energy, **fields(line))
                    correction_count = certificate["corrections"]
                    gates = {
                        "device_stationarity": 0 <= certificate["final_stationarity"] <= LIMITS["device_stationarity"],
                        "host_stationarity": 0 <= stationarity["ov_max"] <= LIMITS["host_stationarity"],
                        "certificate_agreement": abs(certificate["final_stationarity"] - stationarity["ov_max"]) <= LIMITS["certificate_agreement"],
                        "metric_full": 0 <= metric["metric_full"] <= LIMITS["metric_full"],
                        "projector_max": 0 <= metric["projector_max"] <= LIMITS["projector_max"],
                        "fock_max": 0 <= metric["fock_max"] <= LIMITS["fock_max"],
                        "shell_max": 0 <= metric["shell_max"] <= LIMITS["shell_max"],
                        "atom_max": 0 <= metric["atom_max"] <= LIMITS["atom_max"],
                        "electrons": abs(metric["electrons"] - metric["expected"]) <= LIMITS["electron_error"],
                        "same_density_energy": abs(metric["cpu_total"] - metric["device_total"]) <= LIMITS["same_density_energy"],
                        "columns": metric["columns"] == n,
                        "controller": certificate["enabled"] == 1 and certificate["failed"] == 0 and 0 <= correction_count <= 4,
                        "post_correction_quality": correction_count == 0 or (
                            0 <= certificate["metric"] <= 1.0e-6
                            and 0 <= certificate["electron_error"] <= LIMITS["electron_error"]
                        ),
                        "finite": all(math.isfinite(v) for d in (certificate, energy, stationarity, metric) for v in d.values()),
                    }
                    observations.append({
                        "certificate": certificate,
                        "stationarity": stationarity,
                        "metrics": metric,
                        "gates": gates,
                        "gauge_diagnostics": {
                            "within_max": stationarity["within_max"],
                            "eigenvalue_drift": stationarity["eigenvalue_drift"],
                            "rayleigh_residual": stationarity["rayleigh_residual"],
                            "all_column_generalized_residual": metric["residual_full"],
                        },
                    })
                    certificate = energy = stationarity = None
            expected = repeats + int(mode == "geometry-update")
            row = {
                "n": n,
                "mode": mode,
                "observations": observations,
                "expected_observations": expected,
                "passed": record["exit_code"] == 0
                    and certificate is None and energy is None and stationarity is None
                    and len(observations) == expected
                    and all(all(o["gates"].values()) for o in observations),
                "source_sha256": digest(path),
            }
            rows.append(row)
            summary = {
                "limits": LIMITS,
                "binary_sha256": build["binary_sha256"],
                "source_archive_sha256": build["source_archive_sha256"],
                "rows": rows,
                "all_passed": all(r["passed"] for r in rows),
            }
            (HERE / f"{args.label}-summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
            corrections = [int(o["certificate"]["corrections"]) for o in observations]
            max_ov = max((o["stationarity"]["ov_max"] for o in observations), default=None)
            max_all = max((o["metrics"]["residual_full"] for o in observations), default=None)
            print(n, mode, "pass", row["passed"], "corrections", corrections,
                  "max_ov", max_ov, "max_all_column", max_all, flush=True)
            if not row["passed"]:
                print("FAILED", record["exit_code"],
                      [{k: v for k, v in o["gates"].items() if not v} for o in observations],
                      record["stderr"][-1800:], flush=True)
    return 0 if all(r["passed"] for r in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
