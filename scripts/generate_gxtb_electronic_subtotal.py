#!/usr/bin/env python3
"""Compose O8.3 fixed-density electronic-subtotal fixtures from x86 GDB traces."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURE_ROOT = REPO_ROOT / "crates/tb/tests/fixtures/gxtb"
TRACE_ROOT = REPO_ROOT / "var/gxtb_recovery/o8_electronic_subtotal"
X86_BINARY = REPO_ROOT / "ref/xtb-gxtb/gxtb_x64/bin/xtb"
GDB_SCRIPT = TRACE_ROOT / "capture.gdb"

OWNER_LABELS = [
    "h0_acp",
    "tb1",
    "tb2",
    "tb3",
    "tb4",
    "aes",
    "released_exchange",
    "spin",
]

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

SNAPSHOT_ORDER = [
    "post_trace_seed_and_h0",
    "post_tb1",
    "post_tb2",
    "post_aes",
    "post_tb3",
    "post_tb4",
    "post_dispersion",
    "post_exchange",
    "post_repulsion",
    "post_spin",
    "post_interactions",
]

SNAPSHOT_WRITERS = [
    "h0_trace",
    "tb1",
    "tb2",
    "aes",
    "tb3",
    "tb4",
    "dispersion",
    "exchange",
    "repulsion",
    "spin",
    "interactions",
]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_tagged_trace(path: Path) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    snapshots: dict[str, Any] = {}
    nd_snapshots: dict[str, Any] = {}
    records: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.startswith("{"):
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        tag = record.get("tag")
        if tag == "O8_SNAPSHOT":
            label = record["label"]
            if label in snapshots:
                raise ValueError(f"{path}: duplicate O8 snapshot {label}")
            snapshots[label] = record
        elif tag == "O8_ND_SNAPSHOT":
            label = record["label"]
            if label in nd_snapshots:
                raise ValueError(f"{path}: duplicate O8 ND snapshot {label}")
            nd_snapshots[label] = record
        elif tag in {"O8_DENSITY_RESTORE", "O8_SCALAR"}:
            records.append(record)

    if list(snapshots) != SNAPSHOT_ORDER:
        raise ValueError(
            f"{path}: snapshot order {list(snapshots)!r}, expected {SNAPSHOT_ORDER!r}"
        )
    required_nd = [
        "post_next_density",
        "restored_o0_density",
        "energy_h0",
        "energy_density",
    ]
    if list(nd_snapshots) != required_nd:
        raise ValueError(
            f"{path}: ND snapshot order {list(nd_snapshots)!r}, expected {required_nd!r}"
        )
    restore = [record for record in records if record["tag"] == "O8_DENSITY_RESTORE"]
    entropy = [
        record
        for record in records
        if record["tag"] == "O8_SCALAR" and record.get("label") == "entropy"
    ]
    if len(restore) != 1 or len(entropy) != 1:
        raise ValueError(f"{path}: expected one density restore and one entropy capture")
    return snapshots, nd_snapshots, {"restore": restore[0], "entropy": entropy[0]}


def finite(value: Any, label: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{label} is non-finite: {value!r}")
    return number


def build_fixture(case: str) -> dict[str, Any]:
    config = CASES[case]
    root = FIXTURE_ROOT / case
    owner_path = root / "one_electron.json"
    solve_path = root / "solve_fock.json"
    transcript_path = TRACE_ROOT / f"{case}.gdb.txt"
    owner = json.loads(owner_path.read_text(encoding="utf-8"))
    solve = json.loads(solve_path.read_text(encoding="utf-8"))
    snapshots, nd_snapshots, scalar_records = read_tagged_trace(transcript_path)

    accepted_hash = owner["accepted_density_sha256"]
    restore = scalar_records["restore"]
    if restore["accepted_density_sha256"] != accepted_hash:
        raise ValueError(f"{case}: restore does not bind the O0 accepted density")
    for label in ["restored_o0_density", "energy_density"]:
        if nd_snapshots[label]["sha256"] != accepted_hash:
            raise ValueError(f"{case}: {label} does not match O0 density")
    if owner["source_hashes_sha256"] != solve["source_hashes_sha256"]:
        raise ValueError(f"{case}: O0 owner and solve source hashes differ")

    entropy = finite(scalar_records["entropy"]["value"], f"{case} entropy")
    totals = {
        label: finite(record["total"], f"{case} {label}")
        for label, record in snapshots.items()
    }
    deltas = {
        "h0_acp": totals["post_trace_seed_and_h0"] - entropy,
        "tb1": totals["post_tb1"] - totals["post_trace_seed_and_h0"],
        "tb2": totals["post_tb2"] - totals["post_tb1"],
        "aes": totals["post_aes"] - totals["post_tb2"],
        "tb3": totals["post_tb3"] - totals["post_aes"],
        "tb4": totals["post_tb4"] - totals["post_tb3"],
        "dispersion": totals["post_dispersion"] - totals["post_tb4"],
        "released_exchange": totals["post_exchange"] - totals["post_dispersion"],
        "repulsion": totals["post_repulsion"] - totals["post_exchange"],
        "spin": totals["post_spin"] - totals["post_repulsion"],
        "interactions": totals["post_interactions"] - totals["post_spin"],
    }
    writer_metadata = {
        "h0_acp": ("tblite_scf_iterator_mp_get_electronic_energy_ + reduce", "0x1224ae9"),
        "tb1": ("tblite_coulomb_firstorder_mp_get_energy_", "0x12dd9d6"),
        "tb2": ("coulomb second-order virtual get_energy", "0x12dd9f7"),
        "tb3": ("coulomb third-order virtual get_energy", "0x12dda45"),
        "tb4": ("tblite_coulomb_fourthorder_mp_get_energy_", "0x12ddad4"),
        "aes": ("coulomb multipole virtual get_energy", "0x12dda1e"),
        "released_exchange": ("exchange overlap-aware virtual get_energy", "0x1224bdd"),
        "spin": ("tblite_spin_mp_get_energy_", "0x1224c97"),
    }
    components = []
    for label in OWNER_LABELS:
        writer, return_pc = writer_metadata[label]
        components.append(
            {
                "owner": label,
                "energy_hartree": deltas[label],
                "binary_writer": writer,
                "return_pc": return_pc,
            }
        )
    electronic_subtotal = sum(component["energy_hartree"] for component in components)
    full_recomposition = (
        electronic_subtotal
        + entropy
        + deltas["dispersion"]
        + deltas["repulsion"]
        + deltas["interactions"]
    )
    full_error = abs(full_recomposition - totals["post_interactions"])
    if full_error > 1.0e-12:
        raise ValueError(f"{case}: full writer recomposition error {full_error:.16e}")

    writer_trace = []
    previous = entropy
    for writer, label in zip(SNAPSHOT_WRITERS, SNAPSHOT_ORDER):
        total = totals[label]
        writer_trace.append(
            {
                "writer": writer,
                "return_pc": snapshots[label]["pc"],
                "cumulative_total_hartree": total,
                "delta_hartree": total - previous,
            }
        )
        previous = total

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
        "method": "g-xTB fixed-density electronic subtotal",
        "accepted_scf_call_index": owner["accepted_scf_call_index"],
        "accepted_density_sha256": accepted_hash,
        "invocation_state_sha256": owner["invocation_state_sha256"],
        "source_hashes_sha256": owner["source_hashes_sha256"],
        "x86_capture_provenance": {
            "binary": "ref/xtb-gxtb/gxtb_x64/bin/xtb",
            "binary_sha256": sha256_file(X86_BINARY),
            "gdb_script": "var/gxtb_recovery/o8_electronic_subtotal/capture.gdb",
            "gdb_script_sha256": sha256_file(GDB_SCRIPT),
            "transcript": f"var/gxtb_recovery/o8_electronic_subtotal/{case}.gdb.txt",
            "transcript_sha256": sha256_file(transcript_path),
            "invocation": invocation,
            "omp_num_threads": 1,
            "docker_flags": [
                "--privileged",
                "--cap-add=SYS_PTRACE",
                "--security-opt seccomp=unconfined",
                "--security-opt apparmor=unconfined",
                "--security-opt label=disable",
            ],
            "qemu": "qemu-x86_64 -g 1234",
            "gdb": "gdb-multiarch target remote :1234",
        },
        "density_replay": {
            "restore_pc": restore["pc"],
            "original_post_next_density_sha256": restore["original_sha256"],
            "accepted_density_sha256": accepted_hash,
            "restored_density_sha256": restore["restored_sha256"],
            "energy_density_sha256": nd_snapshots["energy_density"]["sha256"],
            "max_abs_restore_change": restore["max_abs_change"],
            "shape": restore["shape"],
            "strides_bytes": restore["strides"],
            "refresh_sequence": [
                "mulliken_shell_charges",
                "atomic_charges_from_shell_charges",
                "atomic_dipoles",
                "atomic_quadrupoles",
            ],
        },
        "owner_labels": OWNER_LABELS,
        "component_energies_hartree": components,
        "electronic_subtotal_hartree": electronic_subtotal,
        "excluded_interleaved_writers_hartree": {
            "entropy": entropy,
            "dispersion": deltas["dispersion"],
            "repulsion": deltas["repulsion"],
            "interactions": deltas["interactions"],
        },
        "binary_writer_trace": writer_trace,
        "post_interactions_total_hartree": totals["post_interactions"],
        "full_writer_recomposition_max_abs": full_error,
        "binary_boundary": {
            "function": "tblite_scf_iterator_mp_next_scf_.A",
            "function_entry_pc": "0x1223c30",
            "writer_call_order": [
                "h0_trace",
                "coulomb",
                "dispersion",
                "exchange",
                "repulsion",
                "spin",
                "interactions",
            ],
            "post_spin_pc": "0x1224c97",
            "next_writer": "interactions",
            "next_writer_call_pc": "0x1224d21",
            "subtotal_construction": (
                "electronic_writer_deltas_excluding_interleaved_dispersion_and_repulsion"
            ),
        },
    }


def serialized(fixture: dict[str, Any]) -> str:
    return json.dumps(fixture, indent=2, ensure_ascii=False) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--case", choices=sorted(CASES), action="append")
    args = parser.parse_args()
    cases = args.case or list(CASES)
    changed = []
    for case in cases:
        target = FIXTURE_ROOT / case / "electronic_subtotal.json"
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
