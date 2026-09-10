#!/usr/bin/env python3
"""Serial A/B and B/A lifecycle acceptance against immutable binaries."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
RUNNER = ROOT / "benchmarks/gpu-native-memory.py"
MODES = ["runtime-fresh", "device-restart", "runtime-restart", "geometry-update", "fresh-session"]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def case(label, variant, size, mode, repeats):
    path = HERE / (label + ".json")
    build = json.loads((HERE / (variant + ".json")).read_text())
    if not path.exists():
        subprocess.run([sys.executable, str(RUNNER), "measure", label, "--binary", build["binary"],
            "--size", str(size), "--mode", mode, "--repeats", str(repeats)],
            cwd=ROOT, check=True, stdout=subprocess.DEVNULL, timeout=160)
    r = json.loads(path.read_text())
    assert r["execution_pass"] and r["binary_sha256"] == build["binary_sha256"] == digest(ROOT / build["binary"])
    assert r["size"] == size and r["mode"] == mode and r["policy"] == "resident"
    assert len(r["observations"]) == repeats + int(mode == "geometry-update")
    assert r["fixture_sha256"] == digest(ROOT / r["fixture"])
    print(label, "warm_ms", r["warm_median_ms"], "cycles", [o["iterations"] for o in r["observations"]],
          "peak_rss", r["max_rss_bytes"], flush=True)
    return r


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("label")
    parser.add_argument("--sizes", type=int, nargs="+", default=[792, 1024])
    parser.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    args = parser.parse_args()
    if not args.label.replace("-", "").isalnum():
        parser.error("Use a simple unique label")
    rows = []
    for n in args.sizes:
        for mode in args.modes:
            repeats = 5 if mode in ("device-restart", "runtime-restart") else 3
            pairs = {}
            for order, variants in [("ab", ["baseline", "final"]), ("ba", ["final", "baseline"])]:
                pairs[order] = {v: case(f"{args.label}-{n}-{mode}-{order}-{v}",v,n,mode,repeats) for v in variants}
            sequences = [[(o["iterations"],o["energy_hartree"]) for o in pairs[order][v]["observations"]]
                         for order in ("ab", "ba") for v in ("baseline", "final")]
            exact = all(seq == sequences[0] for seq in sequences[1:])
            assert all(math.isfinite(energy) for seq in sequences for _, energy in seq)
            medians = {v: statistics.median(o["wall_ms"] for order in pairs.values()
                for o in order[v]["observations"][1:]) for v in ("baseline", "final")}
            row = dict(n=n,mode=mode,exact_energy_cycles=exact,warm_median_ms=medians,
                delta_percent=100*(medians["final"] / medians["baseline"] - 1),
                per_order_ms={k:{v:r["warm_median_ms"] for v,r in pair.items()} for k,pair in pairs.items()},
                peak_rss_bytes={v:max(pair[v]["max_rss_bytes"] for pair in pairs.values()) for v in medians},
                first_allocation_bytes={v:pairs["ab"][v]["observations"][0]["gpu"]["buffer_bytes"] for v in medians},
                cycle_sequences=sequences,
                source_records={f"{order}-{v}":digest(HERE/f"{args.label}-{n}-{mode}-{order}-{v}.json")
                    for order in pairs for v in medians})
            if mode != "fresh-session":
                row["warm_zero_allocations"] = all(o["gpu"]["buffer_allocations"] == 0
                    and o["gpu"]["pipeline_compilations"] == 0 and o["gpu"]["device_requests"] == 0
                    for pair in pairs.values() for o in pair["final"]["observations"][1:])
            rows.append(row)
            (HERE / (args.label+"-summary.json")).write_text(json.dumps(dict(rows=rows,
                exact_energy_cycles=all(r["exact_energy_cycles"] for r in rows)),indent=2)+"\n")
            print("SUMMARY", json.dumps(row), flush=True)
            if not exact:
                raise RuntimeError("Performance-only candidate changed energy or cycles; investigate before acceptance")
    return 0


if __name__ == "__main__":
    sys.exit(main())
