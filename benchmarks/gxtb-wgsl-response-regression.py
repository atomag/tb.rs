#!/usr/bin/env python3
"""Build and run direct WGSL response tests serially, retaining gate evidence."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "var/wgsl-response-tests"

def run(argv: list[str], timeout: float, env: dict[str, str]) -> tuple[int, str, str, float]:
    started = time.perf_counter()
    process = subprocess.Popen(argv, cwd=ROOT, env=env, text=True,
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                               start_new_session=True)
    try:
        stdout, stderr = process.communicate(timeout=timeout)
        code = process.returncode
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGTERM)
        try:
            stdout, stderr = process.communicate(timeout=2)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            stdout, stderr = process.communicate()
        stderr += f"\nTIMEOUT after {timeout:g} seconds\n"
        code = 124
    return code, stdout, stderr, time.perf_counter() - started

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-build", action="store_true")
    parser.add_argument("--from-disk", action="store_true", help="explicit shader development mode")
    parser.add_argument("--filter", default="direct_wgsl_")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.pop("CTB_WGSL_TEST_FROM_DISK", None)
    if args.from_disk:
        env["CTB_WGSL_TEST_FROM_DISK"] = "1"
    report: dict = {"shader_source": "disk" if args.from_disk else "embedded", "tests": []}
    if not args.no_build:
        command = ["cargo", "test", "--locked", "--offline", "--config",
                   'source.vendored-sources.directory="var/periodic-response-vendor"',
                   "-p", "tb", "--lib", "--features", "webgpu", "--no-run", "--message-format=json"]
        code, stdout, stderr, elapsed = run(command, 30, env)
        (OUT / "build.stdout").write_text(stdout)
        (OUT / "build.stderr").write_text(stderr)
        report["build"] = {"returncode": code, "seconds": elapsed, "argv": command}
        print(stderr[-3000:], flush=True)
        if code:
            for line in stdout.splitlines():
                try:
                    item = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if item.get("reason") == "compiler-message" and item["message"]["level"] == "error":
                    print(item["message"].get("rendered", item["message"]["message"]))
            (OUT / "report.json").write_text(json.dumps(report, indent=2))
            return code
        executables = [item["executable"] for line in stdout.splitlines()
                       if line.startswith("{") and (item := json.loads(line)).get("executable")]
        if len(executables) != 1:
            raise RuntimeError(f"expected one test executable, got {executables}")
        (OUT / "executables.json").write_text(json.dumps(executables))
    executable = json.loads((OUT / "executables.json").read_text())[0]
    report["binary"] = {"path": executable, "sha256": hashlib.sha256(Path(executable).read_bytes()).hexdigest()}
    sources = sorted((ROOT / "crates/tb/shaders/native_f32/wgsl").glob("gxtb_response_*.wgsl"))
    report["sources"] = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    code, listing, stderr, _ = run([executable, args.filter, "--list"], 8, env)
    names = [line.removesuffix(": test") for line in listing.splitlines() if line.endswith(": test")]
    if code or not names:
        raise RuntimeError(f"test discovery failed or selected zero tests: {listing}\n{stderr}")
    failed = 0
    for index, name in enumerate(names):
        code, stdout, stderr, elapsed = run([executable, name, "--exact", "--nocapture", "--test-threads=1"], 8, env)
        (OUT / f"test-{index:03}.stdout").write_text(stdout)
        (OUT / f"test-{index:03}.stderr").write_text(stderr)
        passed = code == 0 and "1 passed; 0 failed" in stdout
        failed += not passed
        report["tests"].append({"name": name, "returncode": code, "passed": passed, "seconds": elapsed,
                                "stdout": stdout, "stderr": stderr})
        print(f"{'PASS' if passed else 'FAIL'} {name} {elapsed:.3f}s\n{stderr}", flush=True)
        (OUT / "report.json").write_text(json.dumps(report, indent=2))
    print(f"WGSL_GATE selected={len(names)} passed={len(names)-failed} failed={failed}", flush=True)
    return 1 if failed else 0

if __name__ == "__main__":
    sys.exit(main())
