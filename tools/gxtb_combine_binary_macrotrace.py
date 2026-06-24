#!/usr/bin/env python3
"""Combine closed-binary g-xTB macrocycle hooks into one matrix trace.

This tool consumes two JSON files produced by tools/gxtb_binary_macrotrace.py:
  * tblite_scf_diag_mp_get_density_       (solve Fock/eigen/occupation/density)
  * get_mulliken_shell_charges_           (shell charge channel)

The resulting JSON or JSON.GZ stores full matrices in Intel Fortran descriptor
memory order, i.e. column-major for rank-2 matrices and spin-major blocks for
rank-3 density/Fock arrays with shape [nao, nao, nspin].
"""
from __future__ import annotations

import argparse
import gzip
import json
import re
from pathlib import Path
from typing import Any

def parse_scf_table(stdout_path: Path) -> list[dict[str, float | int]]:
    text = stdout_path.read_text(errors="ignore")
    start = text.find("  cycle        total energy")
    if start < 0:
        return []
    rows: list[dict[str, float | int]] = []
    in_rows = False
    for line in text[start:].splitlines():
        if re.match(r"-{10,}", line.strip()):
            if in_rows:
                break
            continue
        match = re.match(
            r"\s*(\d+)\s+([-+0-9.Ee]+)\s+([-+0-9.Ee]+)\s+([-+0-9.Ee]+)\s*$",
            line,
        )
        if match:
            in_rows = True
            rows.append(
                {
                    "cycle": int(match.group(1)),
                    "total_energy_hartree": float(match.group(2)),
                    "energy_error_hartree": float(match.group(3)),
                    "density_error_e": float(match.group(4)),
                }
            )
        elif in_rows and not line.strip():
            break
    return rows

def shell_to_atom_charges(shell_values: list[float], shell_blocks: list[int]) -> list[float]:
    atoms: list[float] = []
    offset = 0
    for count in shell_blocks:
        atoms.append(float(sum(shell_values[offset : offset + count])))
        offset += count
    if offset != len(shell_values):
        raise ValueError(
            f"shell block map consumes {offset} shells but trace contains {len(shell_values)}"
        )
    return atoms

def desc_payload(desc: dict[str, Any], include_values: bool = True) -> dict[str, Any]:
    payload = {"shape": desc.get("shape"), "summary": desc.get("summary")}
    if include_values:
        payload["values_colmajor"] = desc.get("values_colmajor")
    return payload

def load_trace(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())

def write_trace(path: Path, payload: dict[str, Any]) -> None:
    if str(path).endswith(".gz"):
        with gzip.open(path, "wt") as handle:
            json.dump(payload, handle)
    else:
        path.write_text(json.dumps(payload))

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", required=True)
    ap.add_argument("--get-density", required=True, type=Path)
    ap.add_argument("--mulliken", required=True, type=Path)
    ap.add_argument("--stdout", required=True, type=Path)
    ap.add_argument(
        "--shell-blocks",
        required=True,
        help="comma-separated number of shells per atom, e.g. water=2,1,1 or Fe3O4=3,3,3,2,2,2,2",
    )
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()

    get_trace = load_trace(args.get_density)
    mull_trace = load_trace(args.mulliken)
    get_entries = [event for event in get_trace["events"] if event["phase"] == "entry"]
    get_returns = [event for event in get_trace["events"] if event["phase"] == "return"]
    mull_returns = [event for event in mull_trace["events"] if event["phase"] == "return"]
    rows = parse_scf_table(args.stdout)
    if not (len(get_entries) == len(get_returns) == len(mull_returns) == len(rows)):
        raise SystemExit(
            "cycle mismatch: "
            f"get-entry={len(get_entries)} get-return={len(get_returns)} "
            f"mulliken-return={len(mull_returns)} scf-rows={len(rows)}"
        )
    shell_blocks = [int(item) for item in args.shell_blocks.split(",") if item.strip()]
    macrocycles = []
    for index, (entry, ret, mret, scalar) in enumerate(
        zip(get_entries, get_returns, mull_returns, rows), start=1
    ):
        fock = entry["args"]["rsi"]["descriptor"]
        overlap = ret["args"]["rdx"]["descriptor"]
        coeff = ret["args"]["rsi"]["descriptor"]
        eps = ret["args"]["rcx"]["descriptor"]
        occ = ret["args"]["r8"]["descriptor"]
        density = ret["args"]["r9"]["descriptor"]
        qsh = mret["args"]["r8"]["descriptor"]
        shell_values = qsh["values_colmajor"]
        macrocycles.append(
            {
                "cycle": index,
                "scalar": scalar,
                "solve_fock": desc_payload(fock),
                "overlap": desc_payload(overlap, include_values=(index == 1)),
                "coefficients": desc_payload(coeff),
                "orbital_energies": desc_payload(eps),
                "occupations": desc_payload(occ),
                "density": desc_payload(density),
                "shell_charges": desc_payload(qsh),
                "atomic_charges": {"values": shell_to_atom_charges(shell_values, shell_blocks)},
            }
        )

    write_trace(
        args.out,
        {
            "system": args.system,
            "cycles": len(macrocycles),
            "binary_hook": {
                "get_density_symbol": "tblite_scf_diag_mp_get_density_",
                "get_density_address": "0x1212da0",
                "mulliken_symbol": "tblite_wavefunction_mulliken_mp_get_mulliken_shell_charges_",
                "mulliken_address": "0x127bbe0",
                "matrix_order": "column-major / Intel Fortran descriptor memory order",
            },
            "macrocycles": macrocycles,
        },
    )
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
