#!/usr/bin/env python3
"""Audit the final main-tree precision experiment after serial acceptance finishes."""
import hashlib
import json
import math
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
MODES = ("runtime-fresh", "runtime-restart", "device-restart", "geometry-update", "fresh-session")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_text())


def main():
    records = {}
    for variant, filename in (("baseline", "main-baseline-build.json"), ("candidate", "main-final-v1-build.json")):
        r = load(HERE / filename)
        assert r["exit_code"] == 0 and r["source_unchanged"], filename
        assert digest(ROOT/r["binary"]) == r["binary_sha256"]
        assert digest(ROOT/r["source_archive"]) == r["source_archive_sha256"]
        with zipfile.ZipFile(ROOT/r["source_archive"]) as archive:
            assert set(archive.namelist()) == set(r["source_hashes"])
            assert all(hashlib.sha256(archive.read(name)).hexdigest() == sha
                       for name, sha in r["source_hashes"].items())
        records[variant] = r
    candidate = records["candidate"]
    current_mismatches = [name for name, sha in candidate["source_hashes"].items()
                          if not (ROOT/name).is_file() or digest(ROOT/name) != sha]
    assert not current_mismatches, current_mismatches
    matrix = load(HERE/"main-matrix1-summary.json")
    assert matrix["all_numerical_pass"] and len(matrix["rows"]) == 10
    assert {(r["size"], r["mode"]) for r in matrix["rows"]} == {(n,m) for n in (792,1024) for m in MODES}
    evidence_hashes = {}
    warm = []
    processes = 0
    observations = 0
    for n in (792,1024):
        for mode in MODES:
            cpu_path = HERE/f"main-matrix1-{mode}-{n}-cpu.json"
            cpu = load(cpu_path)
            evidence_hashes[cpu_path.name] = digest(cpu_path)
            assert cpu["passed"] and cpu["binary_sha256"] == candidate["binary_sha256"]
            processes += 1
            observations += len(cpu["observations"])
            for order in ("ab","ba"):
                for variant in ("baseline","candidate"):
                    path = HERE/f"main-matrix1-{mode}-{n}-{order}-{variant}.json"
                    r = load(path)
                    evidence_hashes[path.name] = digest(path)
                    assert r["passed"] and r["binary_unchanged"]
                    assert r["binary_sha256"] == records[variant]["binary_sha256"]
                    assert r["fixture_sha256"] == cpu["fixture_sha256"]
                    assert len(r["observations"]) == len(cpu["observations"])
                    assert all(math.isfinite(o["wall_ms"]) and o["wall_ms"] > 0
                               and abs(o["energy_hartree"]-reference["energy_hartree"]) <= 5e-5
                               for o,reference in zip(r["observations"],cpu["observations"]))
                    processes += 1
                    observations += len(r["observations"])
                    if variant == "candidate" and mode != "fresh-session":
                        for o in r["observations"][1:]:
                            gpu = o["gpu"]
                            assert gpu["buffer_allocations"] == 0 and gpu["pipeline_compilations"] == 0
                            assert gpu["device_requests"] == 0
                            warm.append(dict(size=n,mode=mode,order=order,repetition=o["repetition"],
                                iterations=o["iterations"],wall_ms=o["wall_ms"],gpu=gpu))
            for variant in ("baseline","candidate"):
                a=load(HERE/f"main-matrix1-{mode}-{n}-ab-{variant}.json")["observations"]
                b=load(HERE/f"main-matrix1-{mode}-{n}-ba-{variant}.json")["observations"]
                assert [(o["iterations"],o["energy_hartree"]) for o in a] == [(o["iterations"],o["energy_hartree"]) for o in b]
    full_state = load(HERE/"main-v1-full-state-summary.json")
    assert len(full_state) == 4 and all(r["passed"] for r in full_state)
    assert sum(len(r["observations"]) for r in full_state) == 8
    for record in full_state:
        path=HERE/(record["label"]+".json")
        assert load(path)["binary_sha256"] == candidate["binary_sha256"]
        evidence_hashes[path.name]=digest(path)
    regression = load(HERE/"main-fast-regression-v6.json")
    assert regression["passed"]
    for name in ("main-doctests.json","main-consumers.json","main-restart-generation-test-v2.json"):
        assert load(HERE/name)["exit_code"] == 0
        evidence_hashes[name]=digest(HERE/name)
    for name in ("main-fast-regression-v6.json","main-v1-full-state-summary.json","main-matrix1-summary.json",
                 "run.py","accept.py","audit.py"):
        evidence_hashes[name]=digest(HERE/name)
    result=dict(passed=True, process_count=processes, matrix_observation_count=observations,
        full_state_observation_count=8, warm_residency_observation_count=len(warm),
        source_file_count=len(candidate["source_hashes"]), current_source_mismatches=current_mismatches,
        baseline={k:records["baseline"][k] for k in ("binary","binary_sha256","source_archive","source_archive_sha256")},
        candidate={k:candidate[k] for k in ("binary","binary_sha256","source_archive","source_archive_sha256")},
        warm_residency=warm, evidence_hashes=evidence_hashes)
    (HERE/"final-audit.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps({k:v for k,v in result.items() if k not in ("warm_residency","evidence_hashes")},indent=2))


if __name__ == "__main__":
    main()
