#!/usr/bin/env python3
"""Compare Rust g-xTB macrocycle JSONL traces against closed-binary dumps.

Rust JSONL is emitted by setting both
  TB_SCF_TRACE_MACROCYCLES=1
  TB_SCF_TRACE_MACROCYCLE_MATRICES_JSONL=1

Binary JSON/JSON.GZ is produced by tools/gxtb_combine_binary_macrotrace.py.
The comparator intentionally reports residuals; it does not assert parity unless
the caller supplies thresholds.
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
from pathlib import Path
from typing import Any

def load_binary(path: Path) -> dict[str, Any]:
    if str(path).endswith(".gz"):
        with gzip.open(path, "rt") as handle:
            return json.load(handle)
    return json.loads(path.read_text())

def load_rust_jsonl(path: Path) -> list[dict[str, Any]]:
    traces = []
    for line in path.read_text(errors="ignore").splitlines():
        if line.startswith('{"event":"rust_macrocycle_trace"'):
            traces.append(json.loads(line))
    return traces

def residual(a: list[float], b: list[float]) -> dict[str, float | int | str]:
    if len(a) != len(b):
        return {"error": f"length mismatch {len(a)} != {len(b)}"}
    if not a:
        return {"n": 0, "max_abs": 0.0, "rms": 0.0}
    diffs = [x - y for x, y in zip(a, b)]
    return {
        "n": len(a),
        "max_abs": max(abs(x) for x in diffs),
        "rms": math.sqrt(sum(x * x for x in diffs) / len(diffs)),
    }

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--binary", required=True, type=Path)
    ap.add_argument("--rust-jsonl", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--cycles", type=int, default=None)
    args = ap.parse_args()

    binary = load_binary(args.binary)
    rust = load_rust_jsonl(args.rust_jsonl)
    ncycles = min(binary["cycles"], len(rust))
    if args.cycles is not None:
        ncycles = min(ncycles, args.cycles)

    rows = []
    for idx in range(ncycles):
        bcycle = binary["macrocycles"][idx]
        rcycle = rust[idx]
        # Compare the matrix entering the generalized eigensolver.
        b_fock = bcycle["solve_fock"]["values_colmajor"]
        r_fock = rcycle["solved_fock"][0]["values_colmajor"]
        b_den = bcycle["density"]["values_colmajor"]
        r_den = rcycle["density"][0]["values_colmajor"]
        rows.append(
            {
                "cycle": idx + 1,
                "fock_solve": residual(b_fock, r_fock),
                "density": residual(b_den, r_den),
                "binary_total_energy_hartree": bcycle["scalar"]["total_energy_hartree"],
                "rust_scf_energy_hartree": rcycle["energy"],
            }
        )

    args.out.write_text(
        json.dumps(
            {
                "cycles_compared": ncycles,
                "binary_cycles": binary["cycles"],
                "rust_cycles": len(rust),
                "rows": rows,
            },
            indent=2,
        )
    )
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
