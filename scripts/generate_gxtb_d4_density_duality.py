#!/usr/bin/env python3
"""Generate the O10.2 released D4 density/energy/potential duality fixture."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shlex
import struct
import subprocess
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
ROOT = REPO_ROOT / "crates/tb/tests/fixtures/gxtb/water"
TRACE_ROOT = REPO_ROOT / "var/gxtb_recovery/o10_classical"
SCRIPT = TRACE_ROOT / "capture_d4_density_dual.gdb"
BINARY = REPO_ROOT / "ref/xtb-gxtb/gxtb_x64/bin/xtb"
STEP = 1.0e-3
SAMPLES = {"minus": -STEP, "base": 0.0, "plus": STEP}
POTENTIAL_OUTPUTS = ["vat", "vsh", "vao", "vdp", "vqp"]
DOCKER_FLAGS = [
    "--privileged",
    "--cap-add=SYS_PTRACE",
    "--security-opt seccomp=unconfined",
    "--security-opt apparmor=unconfined",
    "--security-opt label=disable",
]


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


def trace_path(label: str) -> Path:
    return TRACE_ROOT / f"water_d4_density_{label}.gdb.txt"


def read_records(label: str) -> dict[str, dict[str, Any]]:
    tags: dict[str, dict[str, Any]] = {}
    for line in trace_path(label).read_text(encoding="utf-8").splitlines():
        if not line.startswith("{"):
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        tag = record.get("tag")
        if tag in {
            "O10_D4_DENSITY_RESTORE",
            "O10_D4_DENSITY_ENERGY",
            "O10_D4_DENSITY_POTENTIAL",
        }:
            if tag in tags:
                raise ValueError(f"{label}: duplicate {tag}")
            tags[tag] = record
    expected = {
        "O10_D4_DENSITY_RESTORE",
        "O10_D4_DENSITY_ENERGY",
        "O10_D4_DENSITY_POTENTIAL",
    }
    if set(tags) != expected:
        raise ValueError(f"{label}: record tags {set(tags)!r}, expected {expected!r}")
    return tags


def capture(label: str, step: float, container: str) -> None:
    invocation = [
        "qemu-x86_64",
        "-g",
        "1234",
        "ref/xtb-gxtb/gxtb_x64/bin/xtb",
        "--gxtb",
        "--sp",
        "--molden",
        "0.0",
        "crates/tb/tests/fixtures/gxtb/water/water.xyz",
    ]
    qemu = " ".join(shlex.quote(value) for value in invocation)
    shell = (
        "cd /work; "
        f"export OMP_NUM_THREADS=1 O10_CASE=water O10_DENSITY_STEP={step:.17g} "
        "O10_DENSITY_INDEX=0; "
        f"{qemu} >/tmp/o10-d4-{label}.stdout 2>/tmp/o10-d4-{label}.stderr & "
        "qpid=$!; sleep 0.2; "
        "gdb-multiarch -q -x var/gxtb_recovery/o10_classical/capture_d4_density_dual.gdb "
        "ref/xtb-gxtb/gxtb_x64/bin/xtb; "
        "gdb_status=$?; wait $qpid; qemu_status=$?; "
        "test $gdb_status -eq 0 -a $qemu_status -eq 0"
    )
    last_output = ""
    for attempt in range(1, 4):
        result = subprocess.run(
            ["docker", "exec", container, "sh", "-lc", shell],
            cwd=REPO_ROOT,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            check=False,
        )
        last_output = result.stdout
        if result.returncode == 0:
            trace_path(label).write_text(result.stdout, encoding="utf-8")
            read_records(label)
            return
    raise RuntimeError(f"{label}: x86 density-duality capture failed:\n{last_output}")


def scalar_energy_writer(record: dict[str, Any]) -> dict[str, Any]:
    entry = sum(finite(value, "D4 energy entry") for value in record["energy_entry"]["values"])
    returned = sum(
        finite(value, "D4 energy return") for value in record["energy_return"]["values"]
    )
    delta = finite(record["energy_delta_total"], "D4 energy delta")
    error = abs(entry + delta - returned)
    if error > 1.0e-12:
        raise ValueError(f"D4 scalar energy recomposition {error:.16e}")
    return {
        "writer": "d4s_rev",
        "entry_hartree": entry,
        "return_hartree": returned,
        "delta_hartree": delta,
        "entry_sha256": f64_sha256([entry]),
        "return_sha256": f64_sha256([returned]),
        "delta_sha256": f64_sha256([delta]),
        "recomposition_max_abs": error,
        "atomwise_entry": record["energy_entry"],
        "atomwise_return": record["energy_return"],
        "atomwise_delta_sha256": record["energy_delta_sha256"],
        "atomwise_delta": record["energy_delta"],
    }


def potential_writer(record: dict[str, Any]) -> dict[str, Any]:
    if list(record["potential_outputs"]) != POTENTIAL_OUTPUTS:
        raise ValueError("D4 potential output inventory changed")
    if record["changed_potential_outputs"] != ["vat"]:
        raise ValueError("D4 density probe must write only vat")
    return {
        "writer": "d4s_rev",
        **{
            key: value
            for key, value in record.items()
            if key
            not in {
                "tag",
                "case",
                "step",
                "qat",
                "qsh",
            }
        },
    }


def build_fixture() -> dict[str, Any]:
    owner = json.loads((ROOT / "one_electron.json").read_text(encoding="utf-8"))
    solve = json.loads((ROOT / "solve_fock.json").read_text(encoding="utf-8"))
    fsolve = json.loads((ROOT / "fsolve_cycle1.json").read_text(encoding="utf-8"))
    samples = {}
    for label, expected_step in SAMPLES.items():
        records = read_records(label)
        restore = records["O10_D4_DENSITY_RESTORE"]
        energy = records["O10_D4_DENSITY_ENERGY"]
        potential = records["O10_D4_DENSITY_POTENTIAL"]
        for record in [restore, energy, potential]:
            if abs(finite(record["step"], f"{label} step") - expected_step) > 1.0e-18:
                raise ValueError(f"{label}: captured wrong perturbation step")
        if energy["qat"] != potential["qat"] or energy["qsh"] != potential["qsh"]:
            raise ValueError(f"{label}: D4 energy/potential did not consume one charge state")
        samples[label] = {
            "step": expected_step,
            "density_sha256": restore["restored_density_sha256"],
            "density_value": restore["restored_value"],
            "qat": potential["qat"],
            "qsh": potential["qsh"],
            "d4_energy_writer": scalar_energy_writer(energy),
            "d4_potential_writer": potential_writer(potential),
        }

    eplus = samples["plus"]["d4_energy_writer"]["delta_hartree"]
    eminus = samples["minus"]["d4_energy_writer"]["delta_hartree"]
    numerical = (eplus - eminus) / (2.0 * STEP)
    qplus = samples["plus"]["qat"]["values"]
    qminus = samples["minus"]["qat"]["values"]
    dqdp = [(plus - minus) / (2.0 * STEP) for plus, minus in zip(qplus, qminus)]
    base_vat = samples["base"]["d4_potential_writer"]["vat_delta"]
    analytic = sum(dedq * derivative for dedq, derivative in zip(base_vat, dqdp))
    response = max(
        abs(plus - minus)
        for plus, minus in zip(
            samples["plus"]["d4_potential_writer"]["vat_delta"],
            samples["minus"]["d4_potential_writer"]["vat_delta"],
        )
    )
    return {
        "schema_version": 1,
        "owner_fixture": "water",
        "method": "released g-xTB D4 AO-density energy/potential duality",
        "accepted_density_sha256": owner["accepted_density_sha256"],
        "invocation_state_sha256": owner["invocation_state_sha256"],
        "source_hashes_sha256": owner["source_hashes_sha256"],
        "density_perturbation": {
            "flat_index": 0,
            "ao_row": 0,
            "ao_col": 0,
            "spin": 0,
            "step": STEP,
            "overlap_diagonal": fsolve["overlap"][0][0],
            "charge_chain": "dq_O/dP_00=-S_00=-1",
        },
        "samples": samples,
        "released_central_difference": {
            "density_energy_derivative": numerical,
            "charge_derivative": dqdp,
            "analytic_density_derivative_from_vat": analytic,
            "duality_abs_error": abs(numerical - analytic),
        },
        "potential_writeback_change_max_abs": response,
        "classification": "density-dependent self-consistent D4 vat owner is active",
        "x86_capture_provenance": {
            "architecture": "x86_64",
            "binary": "ref/xtb-gxtb/gxtb_x64/bin/xtb",
            "binary_sha256": sha256_file(BINARY),
            "gdb_script": "var/gxtb_recovery/o10_classical/capture_d4_density_dual.gdb",
            "gdb_script_sha256": sha256_file(SCRIPT),
            "transcripts": {
                label: {
                    "path": str(trace_path(label).relative_to(REPO_ROOT)),
                    "sha256": sha256_file(trace_path(label)),
                }
                for label in SAMPLES
            },
            "omp_num_threads": 1,
            "docker_container": "gxtb-o8-x86",
            "docker_purpose": "amd64/QEMU execution only; not isolation",
            "docker_flags": DOCKER_FLAGS,
            "qemu": "qemu-x86_64 -g 1234",
            "gdb": "gdb-multiarch target remote :1234",
        },
    }


def serialized(value: dict[str, Any]) -> str:
    return json.dumps(value, indent=2, ensure_ascii=False) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--capture", action="store_true")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--container", default="gxtb-o8-x86")
    args = parser.parse_args()
    if args.capture and args.check:
        parser.error("--capture and --check are mutually exclusive")
    if args.capture:
        for label, step in SAMPLES.items():
            capture(label, step, args.container)
            print(trace_path(label).relative_to(REPO_ROOT))
    content = serialized(build_fixture())
    target = ROOT / "d4_density_duality.json"
    if args.check:
        if not target.is_file() or target.read_text(encoding="utf-8") != content:
            print(f"out of date: {target.relative_to(REPO_ROOT)}")
            return 1
    else:
        target.write_text(content, encoding="utf-8")
        print(target.relative_to(REPO_ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
