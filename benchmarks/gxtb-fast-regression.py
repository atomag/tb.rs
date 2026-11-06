#!/usr/bin/env python3
"""Bounded maintained tb/WebGPU regression; large acceptance audits stay opt-in."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

# Kernel tests remain mandatory after moving to independently compiled owners.
OWNER_PACKAGES = ("tb-core", "tb-scf", "tb-gfn2", "tb-gxtb", "tb-wgxtb", "tb-shaders")

SERIAL_FILTERS = (
    "webgpu",
    "resident",
    "gpu",
    "f32_native",
    "gxtb_macrocycle_trace_captures_fe3o4_pbc_spin_channels_and_level_order",
    "gxtb_periodic_mgo_scf_is_inversion_symmetric",
    "nacl_w_only_h0_writer_respects_image_complete_cubic_symmetry",
    "nacl_density_only_h0_writer_respects_image_complete_cubic_symmetry",
)


def run(command, timeout, env=None):
    started = time.perf_counter()
    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=timeout,
            env=env,
        )
    except subprocess.TimeoutExpired as error:
        return {
            "command": command,
            "timeout_s": timeout,
            "elapsed_s": time.perf_counter() - started,
            "timed_out": True,
            "exit_code": None,
            "stdout": error.stdout.decode() if isinstance(error.stdout, bytes) else error.stdout or "",
            "stderr": error.stderr.decode() if isinstance(error.stderr, bytes) else error.stderr or "",
        }
    return {
        "command": command,
        "timeout_s": timeout,
        "elapsed_s": time.perf_counter() - started,
        "timed_out": False,
        "exit_code": result.returncode,
        "stdout": result.stdout,
        "stderr": result.stderr,
    }


def test_executable(build_timeout, cargo_config=(), profile=None, manifest=None):
    command = [
        "cargo", "test", "--offline", "-p", "tb", "--lib", "--features", "tb/webgpu",
        "--no-run", "--message-format=json",
    ]
    for package in OWNER_PACKAGES:
        command.extend(["-p", package])
    if manifest is not None:
        command.extend(["--manifest-path", str(manifest)])
    for config in cargo_config:
        command.extend(["--config", config])
    if profile is not None:
        command.extend(["--profile", profile])
    build = run(command, build_timeout)
    if build["timed_out"] or build["exit_code"] != 0:
        return None, build
    executable = None
    owners = {}
    expected = {name.replace("-", "_"): name for name in OWNER_PACKAGES}
    for line in build["stdout"].splitlines():
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if (
            record.get("reason") == "compiler-artifact"
            and record.get("profile", {}).get("test")
            and record.get("executable")
        ):
            name = record.get("target", {}).get("name")
            if name == "tb":
                executable = record["executable"]
            elif name in expected:
                owners[expected[name]] = record["executable"]
    build["owner_executables"] = owners
    build["missing_owner_packages"] = sorted(set(OWNER_PACKAGES) - set(owners))
    if build["missing_owner_packages"]:
        return None, build
    return executable, build


def json_test_events(output):
    events = []
    for line in output.splitlines():
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if record.get("type") == "test" and record.get("event") in {"ok", "failed", "ignored"}:
            events.append(record)
    return events


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--build-timeout", type=float, default=180.0,
                        help="Build/compile budget in seconds (default: 180)")
    parser.add_argument("--serial-timeout", type=float, default=55.0)
    parser.add_argument("--cpu-timeout", type=float, default=30.0)
    parser.add_argument("--critical-ms", type=int, default=8000)
    parser.add_argument("--evidence", type=Path)
    parser.add_argument("--cargo-config", action="append", default=[], help="Cargo configuration override")
    parser.add_argument("--profile", help="Cargo build profile; the default remains the test profile")
    parser.add_argument("--manifest-path", type=Path, help="Explicit workspace manifest when invoked outside the checkout")
    args = parser.parse_args()

    executable, build = test_executable(args.build_timeout, args.cargo_config, args.profile, args.manifest_path)
    record = {"build": build}
    if not executable:
        if args.evidence:
            args.evidence.parent.mkdir(parents=True, exist_ok=True)
            args.evidence.write_text(json.dumps(record, indent=2) + "\n")
        print(json.dumps({"stage": "build", "passed": False, "record": record}, indent=2))
        return 1

    listed = run([executable, "--list", "--format", "terse"], 10.0)
    names = [
        line.rsplit(": test", 1)[0]
        for line in listed["stdout"].splitlines()
        if line.endswith(": test")
    ]
    serial_names = [name for name in names if any(token in name for token in SERIAL_FILTERS)]
    cpu_names = [name for name in names if not any(token in name for token in SERIAL_FILTERS)]
    if listed["timed_out"] or listed["exit_code"] != 0 or len(serial_names) + len(cpu_names) != len(names):
        print(json.dumps({"stage": "list", "passed": False, "record": listed}, indent=2))
        return 1

    owner_lists = {}
    for package, owner_executable in build["owner_executables"].items():
        owner_list = run([owner_executable, "--list", "--format", "terse"], 10.0)
        owner_names = [line.rsplit(": test", 1)[0] for line in owner_list["stdout"].splitlines()
                       if line.endswith(": test")]
        if owner_list["exit_code"] != 0 or owner_list["timed_out"] or not owner_names:
            print(json.dumps({"stage": "owner-list", "package": package, "passed": False,
                              "record": owner_list}, indent=2))
            return 1
        owner_lists[package] = owner_names

    env = os.environ.copy()
    env["RUST_TEST_TIME_UNIT"] = f"1000,{args.critical_ms}"
    serial_command = [
        executable,
        *SERIAL_FILTERS,
        "-Z", "unstable-options", "--format=json", "--report-time", "--ensure-time",
        "--test-threads", "1",
    ]
    serial = run(serial_command, args.serial_timeout, env)
    serial_events = json_test_events(serial["stdout"])
    serial_failed = [event.get("name") for event in serial_events if event.get("event") == "failed"]

    cpu_command = [executable]
    for token in SERIAL_FILTERS:
        cpu_command.extend(["--skip", token])
    cpu_command.extend(["-Z", "unstable-options", "--format=json", "--report-time"])
    cpu_started = time.perf_counter()
    cpu = run(cpu_command, args.cpu_timeout)
    cpu_events = json_test_events(cpu["stdout"])
    cpu_failed = [event.get("name") for event in cpu_events if event.get("event") == "failed"]
    owner_runs = {}
    owners_passed = True
    for package, owner_executable in build["owner_executables"].items():
        remaining = args.cpu_timeout - (time.perf_counter() - cpu_started)
        if remaining <= 0:
            owner_runs[package] = {"timed_out": True, "reason": "shared CPU phase budget exhausted"}
            owners_passed = False
            break
        result = run([owner_executable, "-Z", "unstable-options", "--format=json", "--report-time"], remaining)
        events = json_test_events(result["stdout"])
        result["listed_tests"] = len(owner_lists[package])
        result["event_counts"] = {kind: sum(e.get("event") == kind for e in events)
                                  for kind in ("ok", "failed", "ignored")}
        owner_runs[package] = result
        owners_passed &= (not result["timed_out"] and result["exit_code"] == 0
                          and result["event_counts"]["failed"] == 0
                          and len(events) == len(owner_lists[package]))
    cpu_phase_elapsed = time.perf_counter() - cpu_started
    owners_passed &= len(owner_runs) == len(OWNER_PACKAGES) and cpu_phase_elapsed <= args.cpu_timeout

    record.update(
        {
            "test_executable": executable,
            "owner_runs": owner_runs,
            "owner_listed_tests": sum(map(len, owner_lists.values())),
            "cpu_phase_elapsed_s": cpu_phase_elapsed,
            "listed_tests": len(names),
            "serial_selected": len(serial_names),
            "cpu_selected": len(cpu_names),
            "serial": serial,
            "serial_event_counts": {
                event: sum(item.get("event") == event for item in serial_events)
                for event in ("ok", "failed", "ignored")
            },
            "serial_slowest": sorted(
                (
                    (float(event.get("exec_time", 0.0)), event.get("name"))
                    for event in serial_events
                    if event.get("event") == "ok"
                ),
                reverse=True,
            )[:12],
            "cpu": cpu,
            "cpu_event_counts": {
                event: sum(item.get("event") == event for item in cpu_events)
                for event in ("ok", "failed", "ignored")
            },
            "cpu_slowest": sorted(
                (
                    (float(event.get("exec_time", 0.0)), event.get("name"))
                    for event in cpu_events
                    if event.get("event") == "ok"
                ),
                reverse=True,
            )[:12],
        }
    )
    passed = (
        not serial["timed_out"]
        and serial["exit_code"] == 0
        and not serial_failed
        and not cpu["timed_out"]
        and cpu["exit_code"] == 0
        and not cpu_failed
        and owners_passed
        and len(serial_events) == len(serial_names)
        and len(cpu_events) == len(cpu_names)
    )
    record["passed"] = passed
    if args.evidence:
        args.evidence.parent.mkdir(parents=True, exist_ok=True)
        args.evidence.write_text(json.dumps(record, indent=2) + "\n")
    summary = {
        "passed": passed,
        "listed_tests": len(names),
        "serial_selected": len(serial_names),
        "serial_elapsed_s": serial["elapsed_s"],
        "serial_counts": record["serial_event_counts"],
        "serial_slowest": record["serial_slowest"][:5],
        "cpu_selected": len(cpu_names),
        "cpu_elapsed_s": cpu["elapsed_s"],
        "cpu_phase_elapsed_s": cpu_phase_elapsed,
        "owner_listed_tests": record["owner_listed_tests"],
        "owner_counts": {package: result.get("event_counts", {})
                         for package, result in owner_runs.items()},
        "cpu_counts": record["cpu_event_counts"],
        "cpu_slowest": record["cpu_slowest"][:5],
    }
    print(json.dumps(summary, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
