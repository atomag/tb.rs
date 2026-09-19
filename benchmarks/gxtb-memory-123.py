#!/usr/bin/env python3
"""Isolated memory probes; run from ctb.rs after preserving both test binaries.

The baseline and candidate must include the same ignored memory123 tests.
Caller-thread allocation high-water, device buffer size and process RSS are
separate quantities. This benchmark does not establish whole-SCF speedups.
"""
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "var/memory-123"
BINARIES = {tag: OUT / (tag + "-tests") for tag in ("baseline", "candidate")}
ORDER = ("baseline", "candidate", "candidate", "baseline")
CASES = (("cpu_diis", 1), ("cpu_diis", 2), ("gpu_diis", 1), ("gpu_materialize", 1))


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1048576), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run_probe(tag, case, n, spin):
    env = os.environ.copy()
    env.update(TB_MEMORY_N=str(n), TB_MEMORY_SPIN=str(spin), LC_ALL="C")
    command = ["/usr/bin/time", "-l", str(BINARIES[tag]), "memory123_" + case,
               "--ignored", "--nocapture", "--test-threads=1"]
    started = time.perf_counter()
    result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True,
                            env=env, timeout=40, shell=False)
    wall = time.perf_counter() - started
    values = [json.loads(line.split("MEMORY123 ", 1)[1])
              for line in result.stdout.splitlines() if "MEMORY123 " in line]
    rss = re.search(r"(\d+)\s+maximum resident set size", result.stderr)
    row = dict(tag=tag, case=case, n=n, spin=spin, command=command,
               exit_code=result.returncode, wall_s=wall, stdout=result.stdout,
               stderr=result.stderr, rss_bytes=int(rss.group(1)) if rss else None)
    if result.returncode or len(values) != 1 or rss is None:
        raise RuntimeError(json.dumps(row, indent=2))
    row["measurement"] = values[0]
    assert values[0]["case"] == case and values[0]["n"] == n
    return row


def main():
    if platform.system() != "Darwin":
        raise RuntimeError("This archived RSS campaign uses macOS time -l units")
    hashes = {tag: sha256(path) for tag, path in BINARIES.items()}
    record = dict(platform=platform.platform(), binary_sha256=hashes,
                  order=ORDER, runs=[])
    for n in (512, 1024):
        for case, spin in CASES:
            descriptor = dict(schema="memory123-v1", case=case, n=n, spin=spin,
                materialize="hydrogen basis; diagonal and first neighbors; S=1/.03125; moments=(k+1)/128; H0=.125",
                diis="seven history slots; CPU vectors touched with .125; GPU explicitly cleared")
            input_hash = hashlib.sha256(json.dumps(descriptor, sort_keys=True).encode()).hexdigest()
            for tag in ORDER:
                row = run_probe(tag, case, n, spin)
                row.update(input_descriptor=descriptor, input_descriptor_sha256=input_hash)
                record["runs"].append(row)
                (OUT / "final-abba.json").write_text(json.dumps(record, indent=2) + "\n")
                print(json.dumps({k: row[k] for k in
                    ("tag", "case", "n", "spin", "rss_bytes", "wall_s", "measurement")}), flush=True)
    assert hashes == {tag: sha256(path) for tag, path in BINARIES.items()}


if __name__ == "__main__":
    main()
