#!/usr/bin/env python3
"""Check active runtime vocabulary; requires the workspace nightly Rust toolchain.

Run with ``python3 scripts/check_runtime_vocabulary.py``. All three checks run
by default. ``--cpu-only`` omits the optional WebGPU configuration.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys
import tempfile


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu-only", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    manifest = root / "Cargo.toml"
    # Use the parent as cwd: Cargo resolves this checkout's locked dependencies
    # without depending on the optional, potentially partial vendor directory.
    cwd = root.parent
    configurations = [
        ("tb-cpu", "tb", ["--no-default-features"]),
        ("stda", "stda", []),
    ]
    if not args.cpu_only:
        configurations.insert(1, ("tb-webgpu", "tb", ["--features", "webgpu"]))
    with tempfile.TemporaryDirectory(prefix="ctb-runtime-vocabulary-") as directory:
        temporary = Path(directory)
        expanded_paths = []
        for label, package, features in configurations:
            expanded = temporary / f"{label}.rs"
            log = temporary / f"{label}.log"
            command = [
                "cargo", "rustc", "--locked", "--manifest-path", str(manifest),
                "-p", package, "--lib", *features, "--", "-Zunpretty=expanded",
            ]
            with expanded.open("w") as output, log.open("w") as diagnostics:
                result = subprocess.run(
                    command, cwd=cwd, stdout=output, stderr=diagnostics,
                    check=False, timeout=180,
                )
            if result.returncode:
                print(log.read_text(), file=sys.stderr)
                return result.returncode
            if expanded.stat().st_size == 0:
                print(f"{label}: compiler produced an empty expansion", file=sys.stderr)
                return 1
            expanded_paths.append(str(expanded))
            print(f"expanded {label}", flush=True)
        if not args.cpu_only:
            shaders = sorted((root / "crates/tb/shaders/native_f32/wgsl").glob("*.wgsl"))
            if not shaders:
                print("no WGSL shader inputs found", file=sys.stderr)
                return 1
            expanded_paths.extend(str(shader) for shader in shaders)
            print(f"checking {len(shaders)} WGSL sources", flush=True)
        command = [
            "cargo", "run", "--locked", "--quiet", "--manifest-path", str(manifest),
            "-p", "architecture-audit", "--", "--check-runtime-vocabulary", *expanded_paths,
        ]
        return subprocess.run(command, cwd=cwd, check=False, timeout=60).returncode


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, subprocess.TimeoutExpired) as error:
        print(f"runtime vocabulary check failed: {error}", file=sys.stderr)
        raise SystemExit(1) from error
