#!/usr/bin/env python3
"""Measure a macOS release unit-target rebuild; this is a probe, not an acceptance gate.

External dependency artifacts remain available. Compiler-result caching and Rust
incremental compilation are disabled. --touch changes mtime only, never source bytes.
/usr/bin/time reports a process RSS high-water mark, not summed concurrent RSS.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", action="append", required=True)
    parser.add_argument("--manifest-path", type=Path, default=ROOT / "Cargo.toml")
    parser.add_argument("--target-dir", type=Path, default=ROOT / "target")
    parser.add_argument("--features")
    parser.add_argument("--cargo-config", action="append", default=[])
    parser.add_argument("--touch", type=Path, action="append", default=[])
    parser.add_argument("--evidence", type=Path, required=True)
    args = parser.parse_args()
    if platform.system() != "Darwin":
        parser.error("this probe uses macOS /usr/bin/time -l; use the maintained gate on other hosts")
    if args.evidence.exists():
        parser.error(f"evidence already exists: {args.evidence}")
    touched = {}
    for path in args.touch:
        path = path.resolve(strict=True)
        touched[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
        path.touch()
    command = ["/usr/bin/time", "-l", "cargo", "test", "--offline", "--locked",
               "--manifest-path", str(args.manifest_path.resolve()),
               "--target-dir", str(args.target_dir.resolve()), "--release",
               "--lib", "--no-run", "--timings", "--message-format=json"]
    for package in args.package:
        command.extend(["-p", package])
    for config in args.cargo_config:
        command.extend(["--config", config])
    if args.features:
        command.extend(["--features", args.features])
    env = os.environ.copy()
    env["RUSTC_WRAPPER"] = ""
    env["RUSTC_WORKSPACE_WRAPPER"] = ""
    env["CARGO_INCREMENTAL"] = "0"
    started = time.monotonic()
    result = subprocess.run(command, cwd=ROOT, env=env, capture_output=True, text=True)
    elapsed = time.monotonic() - started
    metrics = {}
    for name in ("maximum resident set size", "peak memory footprint",
                 "instructions retired", "cycles elapsed"):
        match = re.search(r"^\s*(\d+)\s+" + re.escape(name) + r"\s*$", result.stderr, re.MULTILINE)
        if match:
            metrics[name] = int(match[1])
    timing_path = args.target_dir / "cargo-timings/cargo-timing.html"
    units = []
    if result.returncode == 0 and timing_path.is_file():
        source = timing_path.read_text().split("const UNIT_DATA = ", 1)
        if len(source) == 2:
            units, _ = json.JSONDecoder().raw_decode(source[1])
    content_unchanged = all(hashlib.sha256(Path(path).read_bytes()).hexdigest() == sha
                            for path, sha in touched.items())
    record = {"command": command, "elapsed_s": elapsed, "exit_code": result.returncode,
              "compiler_result_cache": False, "incremental": False,
              "dependency_artifacts_retained": True, "touched_sha256": touched,
              "touched_content_unchanged": content_unchanged, "metrics": metrics,
              "units": units, "stdout": result.stdout, "stderr": result.stderr}
    args.evidence.parent.mkdir(parents=True, exist_ok=True)
    args.evidence.write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps({"elapsed_s": elapsed, "exit_code": result.returncode,
                      "metrics": metrics, "source_unchanged": content_unchanged,
                      "units": [(u["name"], u["target"], u["duration"]) for u in units]}, indent=2))
    if not content_unchanged:
        raise RuntimeError("source changed while the build was running; discard this measurement")
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
