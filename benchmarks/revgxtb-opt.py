#!/usr/bin/env python3
"""Run one revgxtb backend/case in isolation; preserve raw time -l output."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "target/revgxtb-opt"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("label")
    parser.add_argument("backend", choices=("cpu", "gpu"))
    parser.add_argument("case")
    parser.add_argument("grid", type=int)
    parser.add_argument("--round", type=int, default=0)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    binary = OUT / args.label
    if not binary.is_file():
        raise SystemExit(f"Missing benchmark executable: {binary}")
    stem = f"{args.label}-{args.backend}-{args.case}-g{args.grid}-r{args.round}"
    output = OUT / f"{stem}.json"
    if output.exists():
        raise SystemExit(f"Evidence already exists: {output}")
    env = os.environ.copy()
    env.update(TB_REV_CASE=args.case, TB_REV_GRID=str(args.grid),
               TB_REV_GPU=str(int(args.backend == "gpu")),
               TB_REV_REPEAT=str(args.repeats), TB_REV_OUTPUT=str(output))
    command = ["/usr/bin/time", "-l", str(binary), "measure_revgxtb_case",
               "--exact", "--ignored", "--nocapture", "--test-threads=1"]
    start = time.monotonic()
    result = subprocess.run(command, cwd=ROOT, env=env, capture_output=True,
                            text=True, timeout=90, check=False)
    elapsed = time.monotonic() - start
    metrics: dict[str, int] = {}
    for key in ("maximum resident set size", "peak memory footprint",
                "instructions retired", "cycles elapsed"):
        match = re.search(r"^\s*(\d+)\s+" + key + r"\s*$", result.stderr, re.MULTILINE)
        if match:
            metrics[key] = int(match[1])
    record = {"command": command, "elapsed_s": elapsed,
              "exit_code": result.returncode, "stdout": result.stdout,
              "stderr": result.stderr, "metrics": metrics,
              "binary_sha256": hashlib.sha256(binary.read_bytes()).hexdigest()}
    (OUT / f"{stem}-process.json").write_text(json.dumps(record, indent=2))
    if result.returncode:
        print(result.stderr[-5000:])
        raise SystemExit(result.returncode)
    evidence = json.loads(output.read_text())
    print(json.dumps({"label": args.label, "backend": args.backend,
                      "case": args.case, "grid": args.grid,
                      "medians": evidence["medians"], "metrics": metrics}, sort_keys=True))


if __name__ == "__main__":
    main()
