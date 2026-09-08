"""Exercise the real runner with controlled child output; no GPU work is launched."""
import contextlib
import copy
import hashlib
import io
import json
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "benchmarks/gxtb-tracklist-20260907-run.py"


class RunnerAcceptance(unittest.TestCase):
    def run_case(self, *, mutation=None, cpu_delta=0.0, mode="runtime-fresh",
                 extra_line="", rss=True, timeout=False, omit_tolerance=False,
                 numerical_fix=False, baseline_delta=0.0, use_cpu=True, failed_variant=None):
        label = {"runtime-fresh": "persistent_runtime_fresh_state",
                 "runtime-restart": "persistent_runtime_restart",
                 "geometry-update": "persistent_runtime_geometry_update_restart",
                 "fresh-session": "fresh_session"}[mode]
        count = 4 if mode == "geometry-update" else 3
        samples = [{"record": "observation", "mode": label, "pipeline": "resident_scf",
                    "repetition": i, "converged": True,
                    "iterations": 14, "energy_hartree": -678.0, "wall_ms": 1.0,
                    "gpu": {"submissions": 8, "hard_waits": 1, "readback_calls": 1,
                            "readback_bytes": 7184}} for i in range(count)]
        if mutation:
            mutation(samples)
        calls = []

        class Child:
            returncode = 0
            pid = 123456789

            def __init__(self, command, **kwargs):
                calls.append(command)
                self.cpu = command[-2] == "cpu"
                self.baseline = len(calls) == 1
                variant = "cpu" if self.cpu else "baseline" if self.baseline else "candidate"
                self.returncode = int(variant == failed_variant)
                self.first = True

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def communicate(self, timeout=None):
                if timeout == 300 and self.first and timed_out:
                    self.first = False
                    raise subprocess.TimeoutExpired(calls[-1], timeout)
                data = copy.deepcopy(samples)
                if self.baseline and baseline_delta:
                    for item in data:
                        item["energy_hartree"] += baseline_delta
                if self.cpu:
                    for item in data:
                        if isinstance(item.get("energy_hartree"), (int, float)):
                            item["energy_hartree"] += cpu_delta
                        item["gpu"] = None
                        item["pipeline"] = "cpu_f64"
                return ("\n".join(json.dumps(item) for item in data) + "\n" + extra_line,
                        "1048576 maximum resident set size\n" if rss else "")

        timed_out = timeout
        with tempfile.TemporaryDirectory(dir=ROOT / "benchmarks", prefix="runner-test-") as directory:
            binary = Path(directory) / "mock-binary"
            binary.write_bytes(b"controlled runner test input")
            identity = {"path": str(binary), "sha256": hashlib.sha256(binary.read_bytes()).hexdigest()}
            manifest = Path(directory) / "manifest.json"
            manifest.write_text(json.dumps({"baseline": identity, "candidate": identity}))
            output = Path(directory) / "record.json"
            argv = [str(RUNNER), "66", "--mode", mode, "--manifest", str(manifest),
                    "--output", str(output)]
            if use_cpu:
                argv += ["--cpu"]
            if numerical_fix:
                argv += ["--numerical-fix"]
            if use_cpu and not omit_tolerance:
                argv += ["--cpu-energy-atol", "0.00002"]
            with patch.object(sys, "argv", argv), patch("subprocess.Popen", Child), \
                    patch("os.killpg") as kill, contextlib.redirect_stdout(io.StringIO()), \
                    contextlib.redirect_stderr(io.StringIO()), contextlib.chdir(ROOT):
                with self.assertRaises(SystemExit) as stopped:
                    runpy.run_path(str(RUNNER), run_name="__main__")
            result = json.loads(output.read_text()) if output.exists() else None
            return stopped.exception.code, result, len(calls), kill.call_count

    def test_valid_pair_and_cpu_gate(self):
        code, record, calls, _ = self.run_case()
        self.assertEqual(code, 0)
        self.assertEqual(calls, 3)
        self.assertTrue(record["cpu_comparison"]["energy_passed"])

    def test_cpu_discrepancy_fails_even_with_identical_gpu_pair(self):
        code, record, _, _ = self.run_case(cpu_delta=0.001)
        self.assertEqual(code, 1)
        self.assertTrue(record["paired_physical_outputs_identical"])
        self.assertFalse(record["cpu_comparison"]["energy_passed"])

    def test_numerical_fix_retains_cpu_gate_and_reports_changed_baseline(self):
        for enabled, delta, expected in [(False, 0.0, 1), (True, 0.0, 0), (True, 0.001, 1)]:
            with self.subTest(enabled=enabled, delta=delta):
                code, record, _, _ = self.run_case(numerical_fix=enabled,
                    baseline_delta=0.01, cpu_delta=delta)
                self.assertEqual(code, expected)
                self.assertFalse(record["paired_physical_outputs_identical"])
                self.assertEqual(record["accepted"], expected == 0)
                self.assertEqual(len(record["baseline_candidate_energy_deltas_hartree"]), 3)

    def test_numerical_fix_requires_independent_cpu_before_execution(self):
        code, record, calls, _ = self.run_case(numerical_fix=True, use_cpu=False)
        self.assertEqual((code, calls), (2, 0))
        self.assertIsNone(record)

    def test_wrong_backend_mode_and_nondeterminism_fail(self):
        for mutation in [lambda rows: rows[0].update(pipeline="legacy_bridge"),
                         lambda rows: rows[0].update(mode="fresh_session"),
                         lambda rows: rows[1].update(energy_hartree=-678.00001)]:
            code, record, _, _ = self.run_case(mutation=mutation, numerical_fix=True)
            self.assertEqual(code, 1)
            self.assertFalse(record["accepted"])

    def test_defective_baseline_cannot_mask_candidate_or_cpu_failures(self):
        for variant, fix, expected in [("baseline", True, 0), ("baseline", False, 1),
                                       ("candidate", True, 1), ("cpu", True, 1)]:
            with self.subTest(variant=variant, numerical_fix=fix):
                code, record, _, _ = self.run_case(failed_variant=variant, numerical_fix=fix)
                self.assertEqual(code, expected)
                self.assertEqual(record["accepted"], expected == 0)
                if variant == "baseline":
                    self.assertFalse(record["baseline_run_valid"])
                    self.assertFalse(record["paired_measurement_valid"])
                    self.assertTrue(record["runs"][0]["summary"]["validation_errors"])

    def test_geometry_warmup_and_three_updates(self):
        code, record, _, _ = self.run_case(mode="geometry-update")
        self.assertEqual(code, 0)
        self.assertEqual(record["conditions"]["expected_observations"], 4)

    def test_invalid_records_preserve_evidence(self):
        mutations = {
            "missing energy": lambda rows: rows[0].pop("energy_hartree"),
            "boolean iterations": lambda rows: rows[0].update(iterations=True),
            "boolean repetition": lambda rows: rows[0].update(repetition=False),
            "nonboolean convergence": lambda rows: rows[0].update(converged=1),
            "nonfinite energy": lambda rows: rows[0].update(energy_hartree=float("nan")),
            "null timing": lambda rows: rows[0].update(wall_ms=None),
            "zero timing": lambda rows: rows[0].update(wall_ms=0),
            "missing telemetry": lambda rows: rows[0].update(gpu=None),
            "invalid telemetry": lambda rows: rows[0]["gpu"].update(hard_waits=False),
            "truncated observations": lambda rows: rows.pop(),
            "duplicate observation": lambda rows: rows.append(copy.deepcopy(rows[-1])),
        }
        for name, mutation in mutations.items():
            with self.subTest(name=name):
                code, record, _, _ = self.run_case(mutation=mutation)
                self.assertEqual(code, 1)
                self.assertFalse(record["runs"][0]["summary"]["valid"])
                self.assertTrue(record["runs"][0]["stdout"])
                self.assertTrue(record["runs"][0]["summary"]["validation_errors"])

    def test_malformed_json_and_missing_rss_fail(self):
        for kwargs in [{"extra_line": "{broken"}, {"rss": False}]:
            with self.subTest(kwargs=kwargs):
                code, record, _, _ = self.run_case(**kwargs)
                self.assertEqual(code, 1)
                self.assertFalse(record["runs"][0]["summary"]["valid"])

    def test_timeout_kills_only_created_child_group_and_records_failure(self):
        code, record, calls, kills = self.run_case(timeout=True)
        self.assertEqual((code, calls, kills), (1, 3, 3))
        self.assertTrue(all(run["summary"]["exit_code"] == 124 for run in record["runs"]))

    def test_cpu_requires_explicit_tolerance_before_execution(self):
        code, record, calls, _ = self.run_case(omit_tolerance=True)
        self.assertEqual((code, calls), (2, 0))
        self.assertIsNone(record)


if __name__ == "__main__":
    unittest.main()
