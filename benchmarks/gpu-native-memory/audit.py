#!/usr/bin/env python3
"""Evidence integrity is distinct from the strict physical acceptance result."""
import hashlib
import json
import math
from pathlib import Path
import zipfile

ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent


def load(name):
    return json.loads((HERE/name).read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    builds={v:load(v+".json") for v in ("baseline","final")}
    for b in builds.values():
        assert b["execution_pass"] and b["source_unchanged"]
        assert digest(ROOT/b["binary"]) == b["binary_sha256"]
        assert digest(ROOT/b["source_archive"]) == b["source_archive_sha256"]
        with zipfile.ZipFile(ROOT/b["source_archive"]) as archive:
            assert set(archive.namelist()) == set(b["source_hashes"])
            for name,sha in b["source_hashes"].items():
                assert hashlib.sha256(archive.read(name)).hexdigest() == sha
    assert all(digest(ROOT/name)==sha for name,sha in builds["final"]["source_hashes"].items())
    matrices=[load("final-matrix-summary.json"),load("small-controls-summary.json")]
    assert all(m["exact_energy_cycles"] for m in matrices)
    assert len(matrices[0]["rows"]) == 10 and len(matrices[1]["rows"]) == 4
    processes=observations=warm=0
    for prefix,matrix in zip(("final-matrix","small-controls"),matrices):
        for row in matrix["rows"]:
            for order in ("ab","ba"):
                for variant in builds:
                    path=HERE/f'{prefix}-{row["n"]}-{row["mode"]}-{order}-{variant}.json'
                    r=json.loads(path.read_text())
                    assert digest(path) == row["source_records"][order+"-"+variant]
                    assert r["execution_pass"] and r["binary_sha256"] == builds[variant]["binary_sha256"]
                    assert r["fixture_sha256"] == digest(ROOT/r["fixture"])
                    assert all(o["converged"] and math.isfinite(o["energy_hartree"]) for o in r["observations"])
                    if variant == "final" and row["mode"] != "fresh-session":
                        for o in r["observations"][1:]:
                            assert all(o["gpu"][k]==0 for k in ("buffer_allocations","pipeline_compilations","device_requests"))
                            warm+=1
                    processes+=1
                    observations+=len(r["observations"])
    cpu_results=[]
    for n in (66,528,792,1024):
        cpu=load(f"cpu-final-{n}.json")
        prefix="small-controls" if n<792 else "final-matrix"
        gpu=load(f"{prefix}-{n}-runtime-fresh-ab-final.json")
        assert cpu["execution_pass"] and cpu["binary_sha256"]==builds["final"]["binary_sha256"]
        assert cpu["fixture_sha256"]==gpu["fixture_sha256"]
        tolerance=2e-5 if n<=528 else 5e-5
        error=max(abs(g["energy_hartree"]-c["energy_hartree"]) for g in gpu["observations"] for c in cpu["observations"])
        assert error<=tolerance
        cpu_results.append(dict(n=n,error_hartree=error,limit_hartree=tolerance,
            gpu_cycles=[o["iterations"] for o in gpu["observations"]],cpu_cycles=[o["iterations"] for o in cpu["observations"]],
            cpu_warm_ms=cpu["warm_median_ms"]))
    physical=load("physical-summary.json")
    baseline=load("physical-baseline-summary.json")
    assert len(physical)==6 and len(baseline)==2
    equality=[]
    maxima=[]
    failed=0
    for row in physical:
        assert len(row["observations"])==row["expected_observations"]
        failures=[k for o in row["observations"] for k,v in o["gates"].items() if not v]
        failed+=sum(not all(o["gates"].values()) for o in row["observations"])
        if row["mode"] == "geometry-update":
            reference=next(r for r in baseline if r["n"]==row["n"])
            equal=[o["metrics"] for o in row["observations"]]==[o["metrics"] for o in reference["observations"]]
            assert equal, "new physical change relative to baseline"
            equality.append(dict(n=row["n"],identical_full_state=equal,failed_gates=failures))
        else:
            assert row["passed"], "fresh or device-restart physical regression"
        maxima.append(dict(n=row["n"],mode=row["mode"],passed=row["passed"],
            raw_residual=max(o["metrics"]["residual_full"] for o in row["observations"]),
            mixed_residual=max(o["metrics"]["mixed_residual_full"] for o in row["observations"]),
            metric=max(o["metrics"]["metric_full"] for o in row["observations"])))
    assert load("fast-regression-v2.json")["passed"]
    assert all(load(name+".json")["exit_code"]==0 for name in ("doctests","consumers"))
    result=dict(artifact_integrity_passed=True,behavioral_parity_passed=True,fresh_cpu_energy_passed=True,
        strict_full_physical_gate_passed=all(r["passed"] for r in physical),
        physical_observations=sum(len(r["observations"]) for r in physical),failed_physical_observations=failed,
        geometry_baseline_equivalence=equality,physical_maxima=maxima,
        matrix_processes=processes,matrix_observations=observations,warm_zero_allocation_observations=warm,
        cpu_comparisons=cpu_results,source_file_count=len(builds["final"]["source_hashes"]),
        baseline_sha256=builds["baseline"]["binary_sha256"],final_sha256=builds["final"]["binary_sha256"])
    (HERE/"final-audit.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(json.dumps(result,indent=2))


if __name__ == "__main__":
    main()
