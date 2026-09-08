"""Fault-inject the real CPU/native-GPU acceptance runner without executing GPU work."""
import contextlib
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
RUNNER = ROOT / "benchmarks/gxtb-native-perf-accept.py"

class Acceptance(unittest.TestCase):
    def run_case(self, *, gpu_ms=5.0, gpu_rss=1500, delta=0.0, mutation=None,
                 order="cpu-gpu", timeout=False, rss=True):
        calls = []
        class Child:
            returncode = 0
            pid = 123456789
            def __init__(self, command, **kwargs):
                calls.append(command)
                self.cpu = command[-2] == "cpu"
                self.first = True
            def __enter__(self):
                return self
            def __exit__(self, *args):
                return False
            def communicate(self, timeout=None):
                if timed_out and self.first:
                    self.first = False
                    raise subprocess.TimeoutExpired(calls[-1], timeout)
                rows = [{"record":"observation", "repetition":i, "converged":True,
                         "iterations":14, "mode":"persistent_runtime_fresh_state",
                         "pipeline":"cpu_f64" if self.cpu else "resident_scf",
                         "energy_hartree":-100.0+(0.0 if self.cpu else delta),
                         "wall_ms":10.0 if self.cpu else gpu_ms,
                         "gpu":None if self.cpu else {"submissions":2,"hard_waits":2,
                           "readback_calls":2,"readback_bytes":100,"buffer_allocations":0,
                           "pipeline_compilations":0}} for i in range(3)]
                if mutation and not self.cpu:
                    mutation(rows)
                return "\n".join(json.dumps(r) for r in rows), (f"{1000 if self.cpu else gpu_rss} maximum resident set size\n" if rss else "")
        timed_out = timeout
        with tempfile.TemporaryDirectory(dir=ROOT/"benchmarks",prefix="accept-test-") as td:
            binary = Path(td)/"fixture-binary"
            binary.write_bytes(b"test input")
            manifest = Path(td)/"manifest.json"
            manifest.write_text(json.dumps({"profile":"release-lto","host":{},"candidate":{
                "path":str(binary),"sha256":hashlib.sha256(binary.read_bytes()).hexdigest()}}))
            output = Path(td)/"result.json"
            argv = [str(RUNNER),"66","--manifest",str(manifest),"--output",str(output),
                    "--order",order,"--repeats","3"]
            with patch.object(sys,"argv",argv), patch("subprocess.Popen",Child), \
                    patch("os.killpg") as kill, contextlib.chdir(ROOT), \
                    contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(SystemExit) as result:
                    runpy.run_path(str(RUNNER),run_name="__main__")
            return result.exception.code,json.loads(output.read_text()),len(calls),kill.call_count

    def test_both_process_orders_pass(self):
        for order in ["cpu-gpu","gpu-cpu"]:
            code,record,calls,_=self.run_case(order=order)
            self.assertEqual((code,calls),(0,2))
            self.assertTrue(record["target_passed"])
            self.assertEqual(record["order"],order.split("-"))

    def test_speed_memory_and_accuracy_are_independent_gates(self):
        for change,key in [({"gpu_ms":10.0},"speed_passed"),
                           ({"gpu_rss":2000},"memory_passed"),
                           ({"delta":0.001},"physical_passed")]:
            code,record,_,_=self.run_case(**change)
            self.assertEqual(code,1)
            self.assertFalse(record[key])
            self.assertFalse(record["target_passed"])

    def test_nonfinite_wrong_backend_and_invalid_sequence_preserve_failure(self):
        for mutation in [lambda r:r[0].update(energy_hartree=float("nan")),
                         lambda r:r[0].update(pipeline="cpu_f64"),
                         lambda r:r[1].update(repetition=True),
                         lambda r:r[1].update(energy_hartree=-100.000001)]:
            code,record,_,_=self.run_case(mutation=mutation)
            self.assertEqual(code,1)
            self.assertFalse(record["target_passed"])
            self.assertTrue(next(r["summary"]["errors"] for r in record["runs"] if r["summary"]["variant"]=="gpu"))

    def test_missing_rss_and_timeout_fail(self):
        for change in [{"rss":False},{"timeout":True}]:
            code,record,_,kills=self.run_case(**change)
            self.assertEqual(code,1)
            self.assertFalse(record["target_passed"])
            if change.get("timeout"):
                self.assertEqual(kills,2)

if __name__=="__main__":
    unittest.main()
