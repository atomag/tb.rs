#!/usr/bin/env python3
import csv, hashlib, json, math, os, platform, statistics, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "benchmarks/d3-cso-z-cpu-20260909"
RUST = ROOT / "target/release/examples/d3_cpu_damping_benchmark"
FORTRAN = ROOT / "target/simple-dftd3-1.6.0/build-omp-bench/d3_cso_z_fortran_benchmark"
THREADS = [1, 4, 8]
SCHEMES = ["cso", "z"]
MODES = ["energy", "gradient"]
ROUNDS = 4
SAMPLES = 3
WARMUPS = 3
TARGET_NS = 60_000_000.0


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_inputs():
    caffeine_xyz = ROOT / "bench_data/caffeine12_dense.xyz"
    pbc = ROOT / "benchmarks/d3-periodic-wgpu-20260909/inputs/perturbed192.pbc"
    inputs = OUT / "inputs"
    inputs.mkdir(parents=True, exist_ok=True)

    lines = caffeine_xyz.read_text().splitlines()
    n = int(lines[0].strip())
    symbol = {"H": 1, "C": 6, "N": 7, "O": 8}
    rows = []
    conv = 1.8897261246257702
    for line in lines[2:2+n]:
        fields = line.split()
        rows.append((symbol[fields[0]], *(float(x) * conv for x in fields[1:4])))
    caf = inputs / "caffeine288.bench"
    with caf.open("w") as f:
        f.write(f"{n} 0\n40 60 40\n")
        f.write("0 0 0 0 0 0 0 0 0\n")
        for row in rows:
            f.write("{} {:.17e} {:.17e} {:.17e}\n".format(*row))

    values = [float(x) for x in pbc.read_text().split()]
    n = int(values[0])
    assert values[1:4] == [1.0, 1.0, 1.0]
    cutoff = values[4:7]
    lattice = values[13:22]
    tio = inputs / "tio2_perturbed192.bench"
    with tio.open("w") as f:
        f.write(f"{n} 1\n{cutoff[0]:.17e} {cutoff[1]:.17e} {cutoff[2]:.17e}\n")
        f.write(" ".join(f"{x:.17e}" for x in lattice) + "\n")
        for atom in range(n):
            i = 22 + 4 * atom
            f.write(f"{int(values[i])} {values[i+1]:.17e} {values[i+2]:.17e} {values[i+3]:.17e}\n")
    return [("caffeine288", caf), ("tio2_perturbed192", tio)]


def parse(line):
    fields = line.strip().split(",")
    if len(fields) != 16:
        raise RuntimeError(f"unexpected benchmark output: {line}")
    return {
        "backend": fields[0], "scheme": fields[1], "mode": fields[2],
        "atoms": int(fields[3]), "periodic": int(fields[4]), "threads": int(fields[5]),
        "iterations": int(fields[6]), "samples": int(fields[7]), "warmups": int(fields[8]),
        "median_ns": float(fields[9]), "min_ns": float(fields[10]), "max_ns": float(fields[11]),
        "energy": float(fields[12]), "gradient_l2_sq": float(fields[13]),
        "sigma_l2_sq": float(fields[14]), "sink": float(fields[15]),
    }


def invoke(backend, path, scheme, mode, threads, iterations, samples=SAMPLES, warmups=WARMUPS):
    if backend == "rust":
        cmd = [str(RUST), str(path), scheme, mode, str(threads), str(iterations), str(samples), str(warmups)]
        env = dict(os.environ, DFTD3_NUM_THREADS=str(threads), TB_THREADS=str(threads), RAYON_NUM_THREADS=str(threads), OMP_NUM_THREADS="1")
    else:
        cmd = [str(FORTRAN), str(path), scheme, mode, str(iterations), str(samples), str(warmups)]
        env = dict(os.environ, OMP_NUM_THREADS=str(threads), OMP_DYNAMIC="FALSE", OMP_SCHEDULE="dynamic,1")
    p = subprocess.run(cmd, cwd=ROOT, env=env, text=True, capture_output=True, timeout=120, check=False)
    if p.returncode:
        raise RuntimeError(f"{backend} failed: {p.stderr}\n{p.stdout}")
    lines = [line for line in p.stdout.splitlines() if line.startswith(backend + ",")]
    if len(lines) != 1:
        raise RuntimeError(f"unexpected {backend} output: {p.stdout}")
    row = parse(lines[0])
    if row["threads"] != threads or not math.isfinite(row["median_ns"]) or row["median_ns"] <= 0:
        raise RuntimeError("invalid timing row")
    return row


def main():
    inputs = make_inputs()
    if not RUST.exists() or not FORTRAN.exists():
        raise RuntimeError("build Rust and Fortran benchmark executables first")
    metadata = {
        "captured_at": time.time(), "platform": platform.platform(),
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "rustc": subprocess.check_output(["rustc", "--version"], cwd=ROOT, text=True).strip(),
        "gfortran": subprocess.check_output(["gfortran", "--version"], cwd=ROOT, text=True).splitlines()[0],
        "rust_sha256": sha(RUST), "fortran_sha256": sha(FORTRAN),
        "driver_rust_sha256": sha(ROOT / "crates/dftd3/examples/d3_cpu_damping_benchmark.rs"),
        "driver_fortran_sha256": sha(OUT / "fortran_driver.f90"),
        "simple_dftd3_tag": "v1.6.0", "simple_dftd3_revision": "6004cfd62ad2a248ad32167392bd08c674da6161",
        "fortran_env": {"OMP_DYNAMIC": "FALSE", "OMP_SCHEDULE": "dynamic,1"},
        "thread_counts": THREADS, "rounds": ROUNDS, "samples": SAMPLES, "warmups": WARMUPS,
        "z_parameters": {"s6": 1.0, "s8": 1.0, "s9": 1.0, "a1": 200770.0, "alp": 14.0},
        "cso_parameters": {"method": "PBE", "s6": 1.0, "s9": 1.0, "a1": 0.24, "a2": 2.5, "a3": 0.0, "a4": 6.25, "alp": 14.0},
        "inputs": {name: {"path": str(path.relative_to(ROOT)), "sha256": sha(path)} for name, path in inputs},
    }
    raw = []
    calibrated = {}
    for name, path in inputs:
        for scheme in SCHEMES:
            for mode in MODES:
                for backend in ["rust", "fortran"]:
                    for threads in THREADS:
                        pilot = invoke(backend, path, scheme, mode, threads, 1, 1, 2)
                        iterations = max(1, min(500, math.ceil(TARGET_NS / pilot["median_ns"])))
                        calibrated[(name, scheme, mode, backend, threads)] = iterations
                        pilot.update(case=name, phase="pilot")
                        raw.append(pilot)
    for round_index in range(ROUNDS):
        order = [(b, t) for b in ["rust", "fortran"] for t in THREADS]
        if round_index % 2:
            order.reverse()
        for name, path in inputs:
            for scheme in SCHEMES:
                for mode in MODES:
                    for backend, threads in order:
                        iterations = calibrated[(name, scheme, mode, backend, threads)]
                        row = invoke(backend, path, scheme, mode, threads, iterations)
                        row.update(case=name, phase="measure", round=round_index)
                        raw.append(row)
    measured = [row for row in raw if row["phase"] == "measure"]
    summary = []
    for name, _ in inputs:
        for scheme in SCHEMES:
            for mode in MODES:
                refs = [r for r in measured if r["case"] == name and r["scheme"] == scheme and r["mode"] == mode]
                rust_ref = next(r for r in refs if r["backend"] == "rust" and r["threads"] == 1)
                for row in refs:
                    for field, rel_tol, abs_tol in [("energy", 2e-11, 2e-13), ("gradient_l2_sq", 2e-8, 2e-14), ("sigma_l2_sq", 2e-8, 2e-13)]:
                        scale = max(abs(rust_ref[field]), 1e-30)
                        if abs(row[field] - rust_ref[field]) > max(abs_tol, rel_tol * scale):
                            raise RuntimeError(f"numerical mismatch {name} {scheme} {mode} {row['backend']} {row['threads']} {field}: {row[field]} vs {rust_ref[field]}")
                for backend in ["rust", "fortran"]:
                    base = statistics.median(r["median_ns"] for r in refs if r["backend"] == backend and r["threads"] == 1)
                    for threads in THREADS:
                        vals = [r["median_ns"] for r in refs if r["backend"] == backend and r["threads"] == threads]
                        med = statistics.median(vals)
                        summary.append({"case": name, "scheme": scheme, "mode": mode, "backend": backend, "threads": threads,
                                        "median_ns": med, "min_round_ns": min(vals), "max_round_ns": max(vals), "speedup_vs_1t": base / med})
    for row in summary:
        other = next(x for x in summary if x["case"] == row["case"] and x["scheme"] == row["scheme"] and x["mode"] == row["mode"] and x["threads"] == row["threads"] and x["backend"] != row["backend"])
        if row["backend"] == "rust":
            row["rust_vs_fortran"] = other["median_ns"] / row["median_ns"]
    result = {"metadata": metadata, "raw": raw, "summary": summary}
    (OUT / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    fields = ["case", "scheme", "mode", "backend", "threads", "median_ns", "min_round_ns", "max_round_ns", "speedup_vs_1t", "rust_vs_fortran"]
    with (OUT / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        for row in summary:
            writer.writerow(row)
    print(json.dumps({"summary": summary, "metadata": metadata}, indent=2))

if __name__ == "__main__":
    main()
