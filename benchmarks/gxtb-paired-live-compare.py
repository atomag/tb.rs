#!/usr/bin/env python3
"""Compare warm calculation servers in alternating order, one request at a time."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import selectors
import statistics
import subprocess
import time


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def gpu_related_processes():
    # Process presence is a diagnostic hint; it does not measure GPU activity.
    result = subprocess.run(
        ["ps", "-axo", "pid,pcpu,comm"], capture_output=True, text=True, timeout=5
    )
    return [
        line.strip() for line in result.stdout.splitlines()
        if "MTLCompilerService" in line or ("/examples/" in line and "bench" in line)
    ]


class Server:
    def __init__(self, executable, case, log_path, env, timeout):
        backend, source, charge, spin, operation = case.split(":")
        self.timeout = timeout
        self.log = log_path.open("w")
        self.process = subprocess.Popen(
            [str(executable), "gxtb-" + backend, source, charge, spin,
             operation, "warm", "serve"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log,
            text=True, bufsize=1, env=env,
        )
        self.selector = selectors.DefaultSelector()
        self.selector.register(self.process.stdout, selectors.EVENT_READ)

    def run(self):
        self.process.stdin.write("run\n")
        self.process.stdin.flush()
        deadline = time.monotonic() + self.timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not self.selector.select(remaining):
                raise TimeoutError("calculation server response timed out")
            line = self.process.stdout.readline()
            if not line:
                raise RuntimeError("calculation server exited; inspect its stderr log")
            if line.startswith("{"):
                return json.loads(line)

    def close(self):
        if self.process.poll() is None:
            try:
                self.process.stdin.write("quit\n")
                self.process.stdin.flush()
                self.process.wait(timeout=5)
            except (BrokenPipeError, subprocess.TimeoutExpired):
                self.process.kill()
                self.process.wait(timeout=5)
        self.selector.close()
        self.log.close()


def errors(row, reference, backend, operation):
    def vector_error(actual, expected):
        if len(actual) != len(expected):
            raise ValueError("result shape changed")
        return max((abs(a - b) for a, b in zip(actual, expected)), default=0.0)

    values = [row["energy"], row["wall_s"], *row["gradient"], *(row["stress"] or [])]
    finite = all(math.isfinite(value) for value in values)
    shape = operation != "gradient" or len(row["gradient"]) == 3 * row["nat"]
    energy = abs(row["energy"] - reference["energy"])
    gradient = vector_error(row["gradient"], reference["gradient"])
    stress = vector_error(row["stress"] or [], reference["stress"] or [])
    same_iterations = row["iterations"] == reference["iterations"]
    atol = 1e-10 if backend == "cpu" else 1e-8
    accepted = (row["converged"] and finite and shape and same_iterations
                and energy <= 1e-10 and gradient <= atol and stress <= atol)
    return dict(accepted=accepted, energy_error_ha=energy,
                gradient_error=gradient, stress_error=stress,
                iterations_match=same_iterations)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", action="append", required=True,
                        help="label:immutable-memory-phases-bench-path; first is reference")
    parser.add_argument("--case", action="append", required=True,
                        help="cpu|gpu:absolute-input:charge:unpaired:energy|gradient")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=12)
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--timeout", type=float, default=45)
    parser.add_argument("--telemetry", action="store_true")
    args = parser.parse_args()
    if args.rounds < 3 or args.warmups < 1 or args.timeout <= 0:
        parser.error("require rounds >= 3, warmups >= 1, timeout > 0")
    revisions = {}
    for item in args.revision:
        label, source = item.split(":", 1)
        if label in revisions:
            parser.error("revision labels must be unique")
        revisions[label] = Path(source).resolve()
    if len(revisions) < 2 or args.output.exists():
        parser.error("require at least two revisions and a new output path")
    labels = list(revisions)
    env = {key: value for key, value in os.environ.items()
           if not key.startswith("TB_DEBUG_")}
    env.update(TB_THREADS="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               VECLIB_MAXIMUM_THREADS="1")
    if args.telemetry:
        env["TB_DEBUG_WEBGPU_TELEMETRY"] = "1"
    hashes = {label: fingerprint(path) for label, path in revisions.items()}
    report = dict(revisions={key: str(value) for key, value in revisions.items()},
                  binary_sha256=hashes, rounds=args.rounds, warmups=args.warmups,
                  telemetry=args.telemetry, cases=[], summaries=[])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    logs = args.output.with_suffix("")
    logs.mkdir(exist_ok=False)

    def save():
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")

    for case_index, case in enumerate(args.case):
        backend, source, charge, spin, operation = case.split(":")
        if backend not in ("cpu", "gpu") or operation not in ("energy", "gradient"):
            raise ValueError("invalid case")
        source = str(Path(source).resolve())
        case = ":".join((backend, source, charge, spin, operation))
        input_hash = fingerprint(Path(source))
        servers = {}
        selected = dict(case=case, input_sha256=input_hash, warmups=[], rounds=[])
        report["cases"].append(selected)
        reference = None
        try:
            for label, executable in revisions.items():
                servers[label] = Server(executable, case,
                                        logs / f"{case_index:02d}-{label}.stderr",
                                        env, args.timeout)
            for warmup in range(args.warmups):
                for label in labels:
                    row = servers[label].run()
                    if reference is None:
                        reference = row
                    check = errors(row, reference, backend, operation)
                    selected["warmups"].append(dict(label=label, row=row, **check))
                    save()
                    if not check["accepted"]:
                        raise ValueError(f"numerical regression during warmup: {case}, {label}")
            for round_index in range(args.rounds):
                offset = round_index % len(labels)
                order = labels[offset:] + labels[:offset]
                if (round_index // len(labels)) % 2:
                    order.reverse()
                activity_before = gpu_related_processes() if backend == "gpu" else []
                result = dict(index=round_index, order=order,
                              load_before=os.getloadavg(),
                              activity_before=activity_before, measurements={})
                selected["rounds"].append(result)
                for label in order:
                    row = servers[label].run()
                    check = errors(row, reference, backend, operation)
                    result["measurements"][label] = dict(row=row, **check)
                    save()
                    if not check["accepted"]:
                        raise ValueError(f"numerical regression: {case}, {label}")
                result["activity_after"] = gpu_related_processes() if backend == "gpu" else []
                result["load_after"] = os.getloadavg()
                result["gpu_related_process_observed"] = bool(
                    result["activity_before"] or result["activity_after"])
                save()
            summary = dict(case=case, n=reference["n"], nat=reference["nat"],
                           iterations=reference["iterations"], numerical_pass=True,
                           gpu_related_process_rounds=sum(r["gpu_related_process_observed"]
                                                for r in selected["rounds"]),
                           median_s={}, median_paired_reduction_percent={})
            for label in labels:
                times = [r["measurements"][label]["row"]["wall_s"]
                         for r in selected["rounds"]]
                summary["median_s"][label] = statistics.median(times)
                if label != labels[0]:
                    paired = [100 * (1 - r["measurements"][label]["row"]["wall_s"]
                                     / r["measurements"][labels[0]]["row"]["wall_s"])
                              for r in selected["rounds"]]
                    summary["median_paired_reduction_percent"][label] = statistics.median(paired)
            report["summaries"].append(summary)
            if fingerprint(Path(source)) != input_hash:
                raise ValueError("input changed during measurement")
            save()
            print(json.dumps(summary), flush=True)
        except Exception as error:
            report["failure"] = dict(case=case, error=str(error))
            save()
            raise
        finally:
            for server in servers.values():
                server.close()
    if any(fingerprint(path) != hashes[label] for label, path in revisions.items()):
        raise ValueError("executable changed during measurement")
    report["all_numerical_checks_passed"] = True
    save()


if __name__ == "__main__":
    main()
