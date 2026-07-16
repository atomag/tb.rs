#!/usr/bin/env python3
"""Capture and compose O10.1 fixed-density classical-owner fixtures.

Docker is used only as the amd64/QEMU execution envelope. The container is
expected to have been created with ptrace and all security confinement disabled.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import shlex
import struct
import subprocess
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURE_ROOT = REPO_ROOT / "crates/tb/tests/fixtures/gxtb"
TRACE_ROOT = REPO_ROOT / "var/gxtb_recovery/o10_classical"
X86_BINARY = REPO_ROOT / "ref/xtb-gxtb/gxtb_x64/bin/xtb"
GDB_SCRIPT = TRACE_ROOT / "capture_potential.gdb"

CASES = {
    "water": {"xyz": "water.xyz", "arguments": []},
    "methane": {"xyz": "methane.xyz", "arguments": []},
    "water_cation": {
        "xyz": "water.xyz",
        "arguments": ["--chrg", "1", "--uhf", "1"],
    },
    "hydroxyl_radical": {
        "xyz": "hydroxyl.xyz",
        "arguments": ["--chrg", "0", "--uhf", "1"],
    },
    "so2": {"xyz": "so2.xyz", "arguments": ["--chrg", "0", "--uhf", "0"]},
    "sf6": {"xyz": "sf6.xyz", "arguments": ["--chrg", "0", "--uhf", "0"]},
}

ENERGY_WRITERS = {"d4s_rev": "dispersion", "repulsion": "repulsion"}
POTENTIAL_OUTPUTS = ["vat", "vsh", "vao", "vdp", "vqp"]
DOCKER_FLAGS = [
    "--privileged",
    "--cap-add=SYS_PTRACE",
    "--security-opt seccomp=unconfined",
    "--security-opt apparmor=unconfined",
    "--security-opt label=disable",
]
CORE_INCREMENT_RE = re.compile(
    r"^core increment energy\s+([+-]?[0-9.]+(?:[Ee][+-]?[0-9]+)?)\s+Eh\s*$",
    re.MULTILINE,
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def f64_sha256(values: list[float]) -> str:
    return hashlib.sha256(struct.pack(f"<{len(values)}d", *values)).hexdigest()


def finite(value: Any, label: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{label} is non-finite: {value!r}")
    return result


def tagged_potential_records(transcript: str, label: str) -> list[dict[str, Any]]:
    records = []
    for line in transcript.splitlines():
        if not line.startswith("{"):
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if record.get("tag") == "O10_CLASSICAL_POTENTIAL":
            records.append(record)
    if [record.get("writer") for record in records] != ["d4s_rev", "repulsion"]:
        raise ValueError(
            f"{label}: expected exactly ordered D4/repulsion potential records, got "
            f"{[record.get('writer') for record in records]!r}"
        )
    return records


def capture_case(case: str, container: str) -> str:
    config = CASES[case]
    binary = "/work/ref/xtb-gxtb/gxtb_x64/bin/xtb"
    xyz = f"/work/crates/tb/tests/fixtures/gxtb/{case}/{config['xyz']}"
    invocation = [binary, "--gxtb", "--sp", "--molden", "0.0"]
    invocation.extend(config["arguments"])
    invocation.append(xyz)
    qemu_command = " ".join(shlex.quote(value) for value in ["qemu-x86_64", "-g", "1234", *invocation])
    shell_command = (
        "cd /work; "
        f"export OMP_NUM_THREADS=1 O10_CASE={shlex.quote(case)}; "
        f"{qemu_command} >/tmp/o10-{case}.stdout 2>/tmp/o10-{case}.stderr & "
        "qpid=$!; sleep 0.2; "
        "gdb-multiarch -q -x var/gxtb_recovery/o10_classical/capture_potential.gdb "
        "ref/xtb-gxtb/gxtb_x64/bin/xtb; "
        "gdb_status=$?; wait $qpid; qemu_status=$?; "
        "test $gdb_status -eq 0 -a $qemu_status -eq 0"
    )
    last_error = ""
    for attempt in range(1, 4):
        result = subprocess.run(
            ["docker", "exec", container, "sh", "-lc", shell_command],
            cwd=REPO_ROOT,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            check=False,
        )
        last_error = result.stdout
        if result.returncode == 0:
            tagged_potential_records(result.stdout, f"{case} capture attempt {attempt}")
            return result.stdout
    raise RuntimeError(
        f"{case}: x86 QEMU/GDB capture failed after three attempts:\n{last_error}"
    )


def scalar_writer(record: dict[str, Any], writer: str) -> dict[str, Any]:
    returned = finite(record["cumulative_total_hartree"], f"{writer} energy return")
    delta = finite(record["delta_hartree"], f"{writer} energy delta")
    entry = returned - delta
    error = abs(entry + delta - returned)
    if error > 1.0e-12:
        raise ValueError(f"{writer}: scalar recomposition error {error:.16e}")
    return {
        "writer": writer,
        "binary_writer": record["writer"],
        "return_pc": record["return_pc"],
        "entry_hartree": entry,
        "return_hartree": returned,
        "delta_hartree": delta,
        "entry_sha256": f64_sha256([entry]),
        "return_sha256": f64_sha256([returned]),
        "delta_sha256": f64_sha256([delta]),
        "recomposition_max_abs": error,
    }


def normalized_potential_writer(record: dict[str, Any]) -> dict[str, Any]:
    if record["changed_potential_outputs"] != ["vat"]:
        raise ValueError(
            f"{record['case']} {record['writer']}: unexpected changed potential outputs "
            f"{record['changed_potential_outputs']!r}"
        )
    outputs = record["potential_outputs"]
    if list(outputs) != POTENTIAL_OUTPUTS:
        raise ValueError(
            f"{record['case']} {record['writer']}: potential output order/inventory "
            f"{list(outputs)!r}, expected {POTENTIAL_OUTPUTS!r}"
        )
    for name, output in outputs.items():
        error = finite(output["recomposition_max_abs"], f"{record['writer']} {name}")
        if error > 1.0e-12:
            raise ValueError(
                f"{record['case']} {record['writer']} {name}: recomposition {error:.16e}"
            )
    return {
        key: value
        for key, value in record.items()
        if key not in {"tag", "case", "qat", "qsh"}
    }


def atomic_increment(case: str) -> dict[str, Any]:
    stdout_path = FIXTURE_ROOT / case / "reference/stdout.txt"
    stdout = stdout_path.read_text(encoding="utf-8")
    matches = CORE_INCREMENT_RE.findall(stdout)
    if len(matches) != 1:
        raise ValueError(f"{case}: expected one core-increment line, found {matches!r}")
    value = finite(matches[0], f"{case} core increment")
    return {
        "energy_hartree": value,
        "energy_sha256": f64_sha256([value]),
        "binary_label": "core increment energy",
        "source": str(stdout_path.relative_to(REPO_ROOT)),
        "source_sha256": sha256_file(stdout_path),
        "printed_decimal": matches[0],
    }


def build_fixture(case: str) -> dict[str, Any]:
    root = FIXTURE_ROOT / case
    owner_path = root / "one_electron.json"
    electronic_path = root / "electronic_subtotal.json"
    transcript_path = TRACE_ROOT / f"{case}.gdb.txt"
    owner = json.loads(owner_path.read_text(encoding="utf-8"))
    electronic = json.loads(electronic_path.read_text(encoding="utf-8"))
    transcript = transcript_path.read_text(encoding="utf-8")
    potentials = tagged_potential_records(transcript, case)

    for field in [
        "accepted_density_sha256",
        "invocation_state_sha256",
        "source_hashes_sha256",
    ]:
        if electronic[field] != owner[field]:
            raise ValueError(f"{case}: electronic subtotal {field} does not bind O0")
    for record in potentials:
        if record["accepted_density_sha256"] != owner["accepted_density_sha256"]:
            raise ValueError(f"{case} {record['writer']}: potential does not bind O0 density")

    qat = potentials[0]["qat"]
    qsh = potentials[0]["qsh"]
    for record in potentials[1:]:
        if record["qat"] != qat or record["qsh"] != qsh:
            raise ValueError(f"{case}: classical writers did not consume one accepted q state")

    by_name = {record["writer"]: record for record in electronic["binary_writer_trace"]}
    energy_writers = []
    for writer, trace_name in ENERGY_WRITERS.items():
        energy_writers.append(scalar_writer(by_name[trace_name], writer))

    config = CASES[case]
    invocation = [
        "/work/ref/xtb-gxtb/gxtb_x64/bin/xtb",
        "--gxtb",
        "--sp",
        "--molden",
        "0.0",
        *config["arguments"],
        f"/work/crates/tb/tests/fixtures/gxtb/{case}/{config['xyz']}",
    ]
    return {
        "schema_version": 1,
        "owner_fixture": case,
        "method": "g-xTB O10.1 fixed-density classical boundaries",
        "accepted_scf_call_index": owner["accepted_scf_call_index"],
        "accepted_density_sha256": owner["accepted_density_sha256"],
        "invocation_state_sha256": owner["invocation_state_sha256"],
        "source_hashes_sha256": owner["source_hashes_sha256"],
        "atomic_increment": atomic_increment(case),
        "accepted_charge_state": {
            "source": potentials[0]["accepted_state_source"],
            "accepted_density_sha256": owner["accepted_density_sha256"],
            "qat": qat,
            "qsh": qsh,
        },
        "energy_writers": energy_writers,
        "potential_writers": [normalized_potential_writer(record) for record in potentials],
        "d4_writeback_inventory": {
            "potential_channels_snapshotted": POTENTIAL_OUTPUTS,
            "changed_potential_channels": ["vat"],
            "cache_mutations": ["gwvec", "vvec", "dgwdq"],
            "cache_classification": "evaluation cache, not an independent Fock owner",
        },
        "x86_capture_provenance": {
            "architecture": "x86_64",
            "binary": "ref/xtb-gxtb/gxtb_x64/bin/xtb",
            "binary_sha256": sha256_file(X86_BINARY),
            "gdb_script": "var/gxtb_recovery/o10_classical/capture_potential.gdb",
            "gdb_script_sha256": sha256_file(GDB_SCRIPT),
            "transcript": f"var/gxtb_recovery/o10_classical/{case}.gdb.txt",
            "transcript_sha256": sha256_file(transcript_path),
            "invocation": invocation,
            "omp_num_threads": 1,
            "docker_container": "gxtb-o8-x86",
            "docker_purpose": "amd64/QEMU execution only; not isolation",
            "docker_flags": DOCKER_FLAGS,
            "qemu": "qemu-x86_64 -g 1234",
            "gdb": "gdb-multiarch target remote :1234",
            "rizin": "0.9.1 x86-64 symbol/disassembly triage",
        },
    }


def serialized(fixture: dict[str, Any]) -> str:
    return json.dumps(fixture, indent=2, ensure_ascii=False) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--capture", action="store_true")
    parser.add_argument("--container", default="gxtb-o8-x86")
    parser.add_argument("--case", choices=sorted(CASES), action="append")
    args = parser.parse_args()
    if args.check and args.capture:
        parser.error("--check and --capture are mutually exclusive")
    cases = args.case or list(CASES)
    if args.capture:
        TRACE_ROOT.mkdir(parents=True, exist_ok=True)
        for case in cases:
            transcript = capture_case(case, args.container)
            target = TRACE_ROOT / f"{case}.gdb.txt"
            target.write_text(transcript, encoding="utf-8")
            print(target.relative_to(REPO_ROOT))

    changed = []
    for case in cases:
        target = FIXTURE_ROOT / case / "classical_boundaries.json"
        content = serialized(build_fixture(case))
        if args.check:
            if not target.is_file() or target.read_text(encoding="utf-8") != content:
                changed.append(str(target.relative_to(REPO_ROOT)))
        else:
            target.write_text(content, encoding="utf-8")
            print(target.relative_to(REPO_ROOT))
    if changed:
        for path in changed:
            print(f"out of date: {path}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
