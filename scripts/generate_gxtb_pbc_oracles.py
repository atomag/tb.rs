#!/usr/bin/env python3
"""Capture the five O12.1 periodic g-xTB oracles from the released x86 binary.

Docker is only the amd64/QEMU execution envelope.  The named container must
already be privileged, expose SYS_PTRACE, and have seccomp/AppArmor/label
confinement disabled.  The capture intentionally fails if that contract is not
met; there is no native-architecture or reconstructed-state fallback.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import shlex
import shutil
import struct
import subprocess
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
FIXTURE_ROOT = ROOT / "crates/tb/tests/fixtures/gxtb/pbc_o12"
RAW_ROOT = ROOT / "var/gxtb_recovery/o12_periodic/raw"
BINARY = ROOT / "ref/xtb-gxtb/gxtb_x64/bin/xtb"
GDB_SCRIPT = ROOT / "var/gxtb_recovery/o12_periodic/capture_final_state.gdb"

CASES: dict[str, dict[str, Any]] = {
    "nacl_rocksalt": {
        "input": "crates/tb/tests/fixtures/gxtb/pbc_o12/nacl_rocksalt/NaCl.poscar",
        "arguments": [],
        "class": "ionic",
        "charge": 0,
        "unpaired": 0,
    },
    "diamond_si": {
        "input": "crates/tb/tests/fixtures/gxtb/pbc_o12/diamond_si/diamond_si.poscar",
        "arguments": [],
        "class": "covalent",
        "charge": 0,
        "unpaired": 0,
    },
    "fe3o4": {
        "input": "app/tests/fixtures/gxtb/fe3o4_pbc/Fe3O4.poscar",
        "arguments": ["--uhf", "4"],
        "class": "periodic_spin",
        "charge": 0,
        "unpaired": 4,
    },
    "nacoo2_layered": {
        "input": "tests/parity_systems/NaCoO2_layered.poscar",
        "arguments": [],
        "class": "layered_transition_metal_oxide",
        "charge": 0,
        "unpaired": 0,
    },
    "tio2_rutile": {
        "input": "tests/parity_systems/TiO2_rutile.poscar",
        "arguments": [],
        "class": "transition_metal_oxide",
        "charge": 0,
        "unpaired": 0,
    },
}

ATOMIC_NUMBER = {
    "C": 6,
    "O": 8,
    "Na": 11,
    "Si": 14,
    "Cl": 17,
    "Ti": 22,
    "Fe": 26,
    "Co": 27,
    "La": 57,
}

FLOAT_RE = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[EeDd][+-]?\d+)?"
CYCLE_RE = re.compile(
    rf"^\s*(\d+)\s+({FLOAT_RE})\s+({FLOAT_RE})\s+({FLOAT_RE})\s*$",
    re.MULTILINE,
)


def run(command: list[str], *, check: bool = True) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(
        command,
        cwd=ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    if check and result.returncode != 0:
        raise RuntimeError(
            f"command failed ({result.returncode}): {' '.join(command)}\n{result.stdout}"
        )
    return result


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def f64_sha256(values: list[float]) -> str:
    return hashlib.sha256(struct.pack(f"<{len(values)}d", *values)).hexdigest()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def container_contract(container: str) -> dict[str, Any]:
    payload = json.loads(run(["docker", "inspect", container]).stdout)[0]
    host = payload["HostConfig"]
    cap_add = set(host.get("CapAdd") or [])
    security = set(host.get("SecurityOpt") or [])
    require(host.get("Privileged") is True, f"{container} is not privileged")
    require(
        "CAP_SYS_PTRACE" in cap_add or "SYS_PTRACE" in cap_add,
        f"{container} lacks SYS_PTRACE: {sorted(cap_add)}",
    )
    required_security = {
        "seccomp=unconfined",
        "apparmor=unconfined",
        "label=disable",
    }
    require(
        required_security <= security,
        f"{container} security confinement is not fully disabled: {sorted(security)}",
    )
    return {
        "container": container,
        "architecture": "x86_64",
        "emulator": "qemu-x86_64",
        "debugger": "gdb-multiarch",
        "omp_num_threads": 1,
        "ptrace": True,
        "privileged": True,
        "security_confinement": "disabled",
        "security_options": sorted(security),
    }


def parse_poscar(path: Path) -> dict[str, Any]:
    lines = [line.strip() for line in path.read_text().splitlines() if line.strip()]
    require(len(lines) >= 8, f"{path}: truncated POSCAR")
    scale = float(lines[1])
    require(scale > 0.0, f"{path}: only positive POSCAR scales are supported")
    lattice = [
        [scale * float(value) for value in lines[index].split()[:3]]
        for index in range(2, 5)
    ]
    symbols = lines[5].split()
    counts = [int(value) for value in lines[6].split()]
    require(len(symbols) == len(counts), f"{path}: element/count mismatch")
    cursor = 7
    if lines[cursor].lower().startswith("s"):
        cursor += 1
    direct = lines[cursor].lower().startswith("d")
    cartesian = lines[cursor].lower().startswith(("c", "k"))
    require(direct or cartesian, f"{path}: unsupported coordinate mode {lines[cursor]!r}")
    cursor += 1
    natoms = sum(counts)
    coordinates = [
        [float(value) for value in lines[cursor + index].split()[:3]]
        for index in range(natoms)
    ]
    atomic_numbers: list[int] = []
    atom_symbols: list[str] = []
    for symbol, count in zip(symbols, counts):
        require(symbol in ATOMIC_NUMBER, f"{path}: atomic number for {symbol} is not mapped")
        atomic_numbers.extend([ATOMIC_NUMBER[symbol]] * count)
        atom_symbols.extend([symbol] * count)
    if direct:
        positions = [
            [
                sum(coordinate[axis] * lattice[axis][cart] for axis in range(3))
                for cart in range(3)
            ]
            for coordinate in coordinates
        ]
    else:
        positions = [[scale * value for value in coordinate] for coordinate in coordinates]
    return {
        "comment": lines[0],
        "atomic_numbers": atomic_numbers,
        "atom_symbols": atom_symbols,
        "lattice_angstrom": [value for row in lattice for value in row],
        "cartesian_positions_angstrom": [value for row in positions for value in row],
    }


def parse_energy(path: Path) -> float:
    rows = [line.split() for line in path.read_text().splitlines()]
    values = [row for row in rows if len(row) == 4 and row[0].isdigit()]
    require(len(values) == 1, f"{path}: expected one energy row")
    energy = float(values[0][1].replace("D", "E"))
    require(math.isfinite(energy), f"{path}: non-finite energy")
    return energy


def parse_engrad(path: Path, natoms: int) -> list[float]:
    lines = path.read_text().splitlines()
    marker = next(
        index for index, line in enumerate(lines) if "current gradient in Eh/bohr" in line
    )
    values: list[float] = []
    for line in lines[marker + 1 :]:
        stripped = line.strip()
        if stripped.startswith("#") and values:
            break
        try:
            values.append(float(stripped.replace("D", "E")))
        except ValueError:
            continue
    require(len(values) == 3 * natoms, f"{path}: gradient extent {len(values)}")
    require(all(math.isfinite(value) for value in values), f"{path}: non-finite gradient")
    return values


def parse_gradlatt(path: Path) -> list[float]:
    rows: list[list[float]] = []
    for line in path.read_text().splitlines():
        fields = line.split()
        if len(fields) != 3:
            continue
        try:
            rows.append([float(value.replace("D", "E")) for value in fields])
        except ValueError:
            continue
    require(len(rows) == 6, f"{path}: expected lattice plus derivative rows, got {len(rows)}")
    values = [value for row in rows[-3:] for value in row]
    require(all(math.isfinite(value) for value in values), f"{path}: non-finite gradlatt")
    return values


def descriptor_channel(descriptor: dict[str, Any], channel: int) -> list[float]:
    shape = descriptor["shape"]
    require(len(shape) == 2 and shape[1] >= channel + 1, f"invalid descriptor shape {shape}")
    extent = int(shape[0])
    values = [float(value) for value in descriptor["values"]]
    require(len(values) == extent * int(shape[1]), "descriptor value extent")
    require(f64_sha256(values) == descriptor["sha256"], "descriptor hash mismatch")
    return values[channel * extent : (channel + 1) * extent]


def capture_case(case: str, config: dict[str, Any], container: str) -> Path:
    raw = RAW_ROOT / case
    if raw.exists():
        shutil.rmtree(raw)
    raw.mkdir(parents=True)
    input_path = f"/work/{config['input']}"
    raw_path = f"/work/{raw.relative_to(ROOT)}"
    arguments = ["--gxtb", "--grad", "--norestart", *config["arguments"], input_path]
    invocation = " ".join(
        shlex.quote(value)
        for value in [
            "qemu-x86_64",
            "-g",
            "1234",
            "/work/ref/xtb-gxtb/gxtb_x64/bin/xtb",
            *arguments,
        ]
    )
    shell = (
        f"mkdir -p {shlex.quote(raw_path)}; cd {shlex.quote(raw_path)}; "
        f"export O12_CAPTURE_PATH={shlex.quote(raw_path + '/final_state.json')} "
        f"O12_CASE={shlex.quote(case)} "
        "XTBPATH=/work/ref/xtb-gxtb/gxtb_x64/share/xtb OMP_NUM_THREADS=1; "
        f"{invocation} >run.stdout 2>run.stderr & qpid=$!; "
        "sleep 0.2; "
        "gdb-multiarch -q "
        "-x /work/var/gxtb_recovery/o12_periodic/capture_final_state.gdb "
        "/work/ref/xtb-gxtb/gxtb_x64/bin/xtb >gdb.stdout 2>&1; "
        "gdb_status=$?; wait $qpid; qemu_status=$?; "
        "test $gdb_status -eq 0 -a $qemu_status -eq 0"
    )
    result = run(["docker", "exec", container, "sh", "-lc", shell], check=False)
    if result.returncode != 0:
        gdb_log = (raw / "gdb.stdout").read_text() if (raw / "gdb.stdout").exists() else ""
        run_log = (raw / "run.stdout").read_text() if (raw / "run.stdout").exists() else ""
        raise RuntimeError(
            f"{case}: x86 capture failed ({result.returncode})\n{result.stdout}\n{gdb_log}\n{run_log[-4000:]}"
        )
    required = ["energy", "gradient", "gradlatt", "final_state.json", "run.stdout"]
    for name in required:
        require((raw / name).is_file(), f"{case}: missing released output {name}")
    return raw


def capture_lacl3_nonconvergence(container: str) -> Path:
    case = "lacl3_crystal_nonconvergence"
    raw = RAW_ROOT / case
    if raw.exists():
        shutil.rmtree(raw)
    raw.mkdir(parents=True)
    raw_path = f"/work/{raw.relative_to(ROOT)}"
    shell = (
        f"mkdir -p {shlex.quote(raw_path)}; cd {shlex.quote(raw_path)}; "
        f"export O12_CAPTURE_PATH={shlex.quote(raw_path + '/final_state.json')} "
        f"O12_CASE={case} "
        "XTBPATH=/work/ref/xtb-gxtb/gxtb_x64/share/xtb OMP_NUM_THREADS=1; "
        "qemu-x86_64 -g 1234 /work/ref/xtb-gxtb/gxtb_x64/bin/xtb "
        "--gxtb --grad --norestart /work/tests/parity_systems/LaCl3_crystal.poscar "
        ">run.stdout 2>run.stderr & qpid=$!; "
        "sleep 0.2; "
        "gdb-multiarch -q "
        "-x /work/var/gxtb_recovery/o12_periodic/capture_final_state.gdb "
        "/work/ref/xtb-gxtb/gxtb_x64/bin/xtb >gdb.stdout 2>&1; "
        "gdb_status=$?; wait $qpid; qemu_status=$?; "
        "test $gdb_status -eq 0 -a $qemu_status -eq 128"
    )
    result = run(["docker", "exec", container, "sh", "-lc", shell], check=False)
    require(result.returncode == 0, f"LaCl3 negative capture contract changed:\n{result.stdout}")
    stdout = (raw / "run.stdout").read_text()
    cycles = [int(match.group(1)) for match in CYCLE_RE.finditer(stdout)]
    require(cycles and cycles[-1] == 250, "LaCl3 no longer terminates at cycle 250")
    require("SCF not converged in 250 cycles" in stdout, "LaCl3 failure reason changed")
    final_state = json.loads((raw / "final_state.json").read_text())
    require(int(final_state["cycle"]) == 250, "LaCl3 final-state capture cycle changed")
    target = FIXTURE_ROOT / case
    reference = target / "reference"
    reference.mkdir(parents=True, exist_ok=True)
    raw_hashes = {}
    for name in ["run.stdout", "run.stderr", "gdb.stdout", "final_state.json"]:
        shutil.copyfile(raw / name, reference / name)
        raw_hashes[name] = sha256_file(raw / name)
    source = ROOT / "tests/parity_systems/LaCl3_crystal.poscar"
    blocked = {
        "schema": "gxtb-o12-periodic-blocked-case-v1",
        "case": "lacl3_crystal",
        "input": {
            "path": str(source.relative_to(ROOT)),
            "sha256": sha256_file(source),
            "charge": 0,
            "unpaired_electrons": 0,
            "released_cli_arguments": [],
        },
        "status": "released_x86_scf_nonconverged_250_cycles",
        "terminal_cycle": 250,
        "normal_oracle_forbidden": True,
        "reason": "tblite_calculator_singlepoint: SCF not converged in 250 cycles",
        "binary_sha256": sha256_file(BINARY),
        "gdb_script_sha256": sha256_file(GDB_SCRIPT),
        "raw_evidence_sha256": raw_hashes,
    }
    (target / "blocked.json").write_text(json.dumps(blocked, indent=2) + "\n")
    return target / "blocked.json"


def curate_case(case: str, config: dict[str, Any], raw: Path, binary_sha256: str) -> None:
    source = ROOT / config["input"]
    geometry = parse_poscar(source)
    natoms = len(geometry["atomic_numbers"])
    engrad = next(raw.glob("*.engrad"))
    gradient = parse_engrad(engrad, natoms)
    lattice_gradient = parse_gradlatt(raw / "gradlatt")
    final_state = json.loads((raw / "final_state.json").read_text())
    require(final_state["case"] == case, f"{case}: final-state label")
    atomic_charge = descriptor_channel(final_state["qat"], 0)
    shell_charge = descriptor_channel(final_state["qsh"], 0)
    require(len(atomic_charge) == natoms, f"{case}: atomic charge extent")
    require(
        abs(sum(atomic_charge) - config["charge"]) <= 1.0e-8,
        f"{case}: accepted atomic charge sum {sum(atomic_charge):.16e}",
    )
    stdout = (raw / "run.stdout").read_text()
    cycles = [int(match.group(1)) for match in CYCLE_RE.finditer(stdout)]
    require(cycles, f"{case}: no SCF cycle records")
    require(cycles[-1] == int(final_state["cycle"]), f"{case}: final cycle mismatch")

    target = FIXTURE_ROOT / case
    reference = target / "reference"
    reference.mkdir(parents=True, exist_ok=True)
    raw_names = [
        "energy",
        "gradient",
        "gradlatt",
        "final_state.json",
        "run.stdout",
        "run.stderr",
        "gdb.stdout",
        engrad.name,
    ]
    raw_hashes: dict[str, str] = {}
    for name in raw_names:
        source_raw = raw / name
        require(source_raw.is_file(), f"{case}: missing raw evidence {name}")
        shutil.copyfile(source_raw, reference / name)
        raw_hashes[name] = sha256_file(source_raw)

    oracle = {
        "schema": "gxtb-o12-periodic-case-v1",
        "case": case,
        "class": config["class"],
        "binary_sha256": binary_sha256,
        "input": {
            "path": config["input"],
            "sha256": sha256_file(source),
            "periodic": "bulk",
            "charge": config["charge"],
            "unpaired_electrons": config["unpaired"],
            "released_cli_arguments": config["arguments"],
            **geometry,
        },
        "released": {
            "scf_cycles": cycles[-1],
            "total_energy_hartree": parse_energy(raw / "energy"),
            "atomic_charge": atomic_charge,
            "shell_charge": shell_charge,
            "spin_atomic_population": (
                descriptor_channel(final_state["qat"], 1)
                if int(final_state["qat"]["shape"][1]) > 1
                else []
            ),
            "spin_shell_population": (
                descriptor_channel(final_state["qsh"], 1)
                if int(final_state["qsh"]["shape"][1]) > 1
                else []
            ),
            "atomic_gradient_hartree_per_bohr": gradient,
            "atomic_force_hartree_per_bohr": [-value for value in gradient],
            "raw_lattice_gradient_hartree_per_bohr": lattice_gradient,
        },
        "stress_contract": {
            "status": "raw_lattice_gradient_frozen_conversion_pending_o12_5",
            "authoritative_source": "reference/gradlatt",
            "forbidden_until_o12_5": [
                "stress_sign_assumption",
                "volume_normalization_assumption",
                "symmetrization_assumption",
            ],
        },
        "tolerances": {
            "energy_abs_hartree": 1.0e-8,
            "charge_max_abs_e": 1.0e-7,
            "atomic_gradient_max_abs_hartree_per_bohr": 1.0e-7,
            "raw_lattice_gradient_max_abs_hartree_per_bohr": 1.0e-7,
        },
        "capture": {
            "final_state_pc": final_state["pc"],
            "final_state_cycle": final_state["cycle"],
            "gdb_script": str(GDB_SCRIPT.relative_to(ROOT)),
            "gdb_script_sha256": sha256_file(GDB_SCRIPT),
            "raw_evidence_sha256": raw_hashes,
        },
    }
    (target / "released.json").write_text(json.dumps(oracle, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--container", default="gxtb-o11-x86")
    parser.add_argument("--case", action="append", choices=sorted(CASES))
    args = parser.parse_args()

    contract = container_contract(args.container)
    require(BINARY.is_file(), f"missing released x86 binary {BINARY}")
    require(GDB_SCRIPT.is_file(), f"missing GDB script {GDB_SCRIPT}")
    version_output = run(
        [
            "docker",
            "exec",
            args.container,
            "sh",
            "-lc",
            "XTBPATH=/work/ref/xtb-gxtb/gxtb_x64/share/xtb OMP_NUM_THREADS=1 "
            "qemu-x86_64 /work/ref/xtb-gxtb/gxtb_x64/bin/xtb --version",
        ]
    ).stdout
    version_match = re.search(r"xtb version ([^\n]+?) compiled", version_output)
    require(version_match is not None, "failed to parse released x86 version")
    version = version_match.group(1).strip()
    require(version == "6.7.1 (26dd68d)", f"unexpected released binary version {version}")
    binary_sha256 = sha256_file(BINARY)

    selected = args.case or list(CASES)
    for case in selected:
        raw = capture_case(case, CASES[case], args.container)
        curate_case(case, CASES[case], raw, binary_sha256)
        print(f"captured {case}")

    if not args.case:
        blocked_lacl3 = capture_lacl3_nonconvergence(args.container)
        manifest = {
            "schema": "gxtb-o12-periodic-oracles-v1",
            "binary": {
                "path": str(BINARY.relative_to(ROOT)),
                "version": version,
                "sha256": binary_sha256,
            },
            "capture": contract,
            "cases": list(CASES),
            "ownership_scope": {
                "o12_1": "energy, accepted qat/qsh, atomic gradient, raw lattice gradient",
                "o12_2": "exact translations, central-cell rules, neighbor order, cutoffs, pair counts",
                "o12_5": "raw lattice gradient to virial/stress sign, volume, units, symmetry",
            },
            "blocked_release_cases": {
                "lacl3_crystal": {
                    "input": "tests/parity_systems/LaCl3_crystal.poscar",
                    "status": "released_x86_scf_nonconverged_250_cycles",
                    "normal_oracle_forbidden": True,
                    "evidence": str(blocked_lacl3.relative_to(ROOT)),
                }
            },
        }
        FIXTURE_ROOT.mkdir(parents=True, exist_ok=True)
        (FIXTURE_ROOT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
