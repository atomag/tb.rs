"""Archive periodic D3 GPU acceptance against previously captured Fortran references.

Builds the Rust hardware test, runs seven fixtures repeatedly, and validates
independent CPU/Fortran and GPU/CPU checks. Never reruns or replaces Fortran
references. Timing is encode + submit + completion per resident graph, with
result readback excluded; it is not a hardware timestamp or a speedup claim.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import platform
import re
import statistics
import subprocess
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "benchmarks/d3-periodic-wgpu-20260909"
CASES = ["rutile6", "perturbed6", "sheared6", "rutile12", "perturbed48", "perturbed192", "long6"]
TEST = "webgpu::periodic::tests::hardware_periodic_fortran_all_fixtures"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(argv: list[str], timeout: int = 30) -> subprocess.CompletedProcess[str]:
    return subprocess.run(argv, cwd=ROOT, text=True, capture_output=True, timeout=timeout, check=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="benchmarks/d3-periodic-wgpu-20260909")
    parser.add_argument("--rounds", type=int, default=4)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("rounds must be positive")
    out = (ROOT / args.output).resolve()
    if not out.is_relative_to(ROOT):
        parser.error("output must stay in the workspace")
    out.mkdir(parents=True, exist_ok=True)
    if (out / "summary.json").exists():
        raise FileExistsError("Select a fresh output directory to preserve existing results")
    capture = json.loads((REFERENCE / "reference.json").read_text())
    expected = {case["name"]: case for case in capture["cases"]}
    if set(expected) != set(CASES):
        raise RuntimeError("Missing reference fixtures")
    for name, case in expected.items():
        if sha(REFERENCE / "inputs" / f"{name}.pbc") != case["input_sha256"]:
            raise RuntimeError(f"Reference geometry changed: {name}")
    ref_binary = ROOT / "target/d3-periodic-wgpu/reference"
    if sha(ref_binary) != capture["driver_sha256"] or sha(REFERENCE / "reference.f90") != capture["driver_source_sha256"]:
        raise RuntimeError("Captured Fortran driver provenance changed")
    build_argv = ["cargo", "test", "--release", "-p", "dftd3", "--features", "webgpu", "--lib", "--no-run", "--message-format=json"]
    build = run(build_argv, 30)
    (out / "acceptance-build.txt").write_text(build.stderr)
    build.check_returncode()
    binaries = []
    for line in build.stdout.splitlines():
        item = json.loads(line)
        if item.get("reason") == "compiler-artifact" and item.get("executable") and item["target"]["name"] == "dftd3" and item.get("profile", {}).get("test"):
            binaries.append(Path(item["executable"]))
    if len(binaries) != 1:
        raise RuntimeError(f"Expected one D3 test executable, received {binaries}")
    binary = binaries[0]
    sources = list((ROOT / "crates/dftd3").rglob("*.rs")) + list((ROOT / "crates/dftd3").rglob("*.wgsl"))
    sources += list((ROOT / "crates/mctc/src").rglob("*.rs"))
    sources += list((REFERENCE / "inputs").glob("*.pbc")) + list((REFERENCE / "reference").glob("*.txt"))
    sources += [ROOT / p for p in ["Cargo.toml", "Cargo.lock", "crates/dftd3/Cargo.toml", "crates/mctc/Cargo.toml",
                "ref/tblite/build/_deps/s-dftd3-build/libs-dftd3.a", "ref/tblite/build/_deps/mctc-lib-build/libmctc-lib.a",
                "ref/tblite/build/_deps/s-dftd3-src/src/dftd3/damping/atm.f90"]]
    sources += [REFERENCE / "reference.json", REFERENCE / "reference.f90", ref_binary, binary, Path(__file__).resolve()]
    sources = sorted(set(sources))
    hashes = {str(path.relative_to(ROOT)): sha(path) for path in sources}
    version = run(["rustc", "--version"]); version.check_returncode()
    fortran_version = run(["gfortran", "--version"]); fortran_version.check_returncode()
    metadata = dict(started_utc=datetime.now(timezone.utc).isoformat(), platform=platform.platform(),
                    source_binary_reference_sha256=hashes, rustc=version.stdout.strip(), gfortran=fortran_version.stdout.strip(),
                    rounds=args.rounds, build_argv=build_argv, load_start=os.getloadavg(),
                    gradient_convention="ReferenceV121; energy-consistent gradients are separately tested via EnergyDerivative",
                    model="PBE-D3(BJ)+ATM; 25/50/25 bohr except long6 40/60/40 bohr",
                    relative_tolerance=1e-3,
                    errors="Energy scalar; gradient L2/Linf normalized; sigma Frobenius/Linf normalized; max absolute also retained",
                    timing="Host encode + submit + completion divided by three resident evaluations; readback excluded")
    results = []
    pattern = re.compile(r"^(CPU_FORTRAN|GPU_CPU|PERIODIC)(?: atoms=\d+)? (energy|gradient|sigma) L2=(\S+) Linf=(\S+) abs=(\S+)$")
    for round_index in range(args.rounds):
        p = run([str(binary), "--exact", TEST, "--ignored", "--nocapture", "--test-threads=1"], 15)
        (out / f"run-{round_index}.txt").write_text(p.stdout + p.stderr)
        p.check_returncode()
        if "1 passed; 0 failed; 0 ignored" not in p.stdout:
            raise RuntimeError("Hardware acceptance did not actually run")
        cases = {}
        current = None
        for line in p.stdout.splitlines():
            if "ADAPTER Some(" in line:
                metadata["adapter"] = line[line.index("ADAPTER"):]
            if line.startswith("FIXTURE "):
                current = line.split()[1]
                cases[current] = {"name": current, "round": round_index, "metrics": {}}
            m = pattern.match(line)
            if m:
                source, quantity, l2, linf, absolute = m.groups()
                value = dict(L2=float(l2), Linf=float(linf), absolute=float(absolute))
                if not all(math.isfinite(v) for v in value.values()):
                    raise RuntimeError("Nonfinite comparison")
                limit = 1e-8 if source == "CPU_FORTRAN" else 1e-3
                if value["L2"] >= limit or value["Linf"] >= limit:
                    raise RuntimeError(f"Precision gate failed: {current} {source} {quantity} {value}")
                cases[current]["metrics"][source + "_" + quantity] = value
            if line.startswith("GPU_ARRAY "):
                _, name, array = line.split(" ", 2)
                values = json.loads(array)
                if len(values) != 1 + 3 * expected[name]["n"] + 9 or not all(math.isfinite(x) for x in values):
                    raise RuntimeError("Invalid full GPU result array")
                cases[name]["gpu_values"] = values
            if line.startswith("RESIDENT_WALL_MS "):
                _, name, value = line.split()
                cases[name]["resident_wall_ms"] = float(value)
            if line.startswith("ACCEPT "):
                _, name, memory, _ = line.split()
                cases[name]["resident_bytes"] = int(memory.split("=")[1])
        if set(cases) != set(CASES):
            raise RuntimeError(f"Incomplete cases: {cases.keys()}")
        for name in CASES:
            case = cases[name]
            if len(case["metrics"]) != 9 or "gpu_values" not in case or "resident_bytes" not in case:
                raise RuntimeError(f"Incomplete case {name}")
            if case["resident_wall_ms"] <= 0:
                raise RuntimeError("Timer must advance")
            results.append(case)
        e6 = cases["rutile6"]["gpu_values"][0]
        e12 = cases["rutile12"]["gpu_values"][0]
        if abs(e12 / (2 * e6) - 1) >= 1e-6:
            raise RuntimeError("Periodic supercell energy extensivity failed")
    after = {str(path.relative_to(ROOT)): sha(path) for path in sources}
    if after != hashes:
        raise RuntimeError("Provenance changed during the measurement")
    summaries = []
    for name in CASES:
        rows = [row for row in results if row["name"] == name]
        summary = dict(case=name, atoms=expected[name]["n"], energy_fortran=expected[name]["energy"], energy_gpu=rows[0]["gpu_values"][0])
        for source in ["PERIODIC", "GPU_CPU", "CPU_FORTRAN"]:
            for quantity in ["energy", "gradient", "sigma"]:
                for measure in ["L2", "Linf", "absolute"]:
                    summary[f"{source}_{quantity}_{measure}"] = max(row["metrics"][source+"_"+quantity][measure] for row in rows)
        summary.update(resident_wall_ms=statistics.median(row["resident_wall_ms"] for row in rows),
                       resident_wall_min_ms=min(row["resident_wall_ms"] for row in rows), resident_wall_max_ms=max(row["resident_wall_ms"] for row in rows),
                       resident_bytes=max(row["resident_bytes"] for row in rows))
        summaries.append(summary)
    for name in ["final-tests.txt", "clippy-final.txt", "lifecycle-tests.txt"]:
        (out / name).write_bytes((ROOT / "target/d3-periodic-wgpu" / name).read_bytes())
    metadata.update(provenance_unchanged=True, finished_utc=datetime.now(timezone.utc).isoformat(), load_end=os.getloadavg(),
                    supercell_energy_extensivity_passed=True)
    (out / "summary.json").write_text(json.dumps(dict(metadata=metadata, summary=summaries, runs=results), indent=2) + "\n")
    buffer = io.StringIO(); writer = csv.DictWriter(buffer, fieldnames=list(summaries[0]), lineterminator="\n")
    writer.writeheader(); writer.writerows(summaries)
    (out / "summary.csv").write_text(buffer.getvalue())
    print(metadata["adapter"])
    for row in summaries:
        print(row["case"], "Erel", row["PERIODIC_energy_L2"], "grel", row["PERIODIC_gradient_L2"], "sigma_rel", row["PERIODIC_sigma_L2"], "ms", row["resident_wall_ms"])
    print("TEST_BINARY_SHA256", sha(binary))
    print("PROVENANCE_UNCHANGED; seven fixtures passed", args.rounds, "rounds; saved", out.relative_to(ROOT))


if __name__ == "__main__":
    main()
