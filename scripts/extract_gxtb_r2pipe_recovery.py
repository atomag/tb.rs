#!/usr/bin/env python3
"""Repeatable radare2/r2pipe extraction for closed g-xTB recovery.

The production Rust implementation stays theory-first.  This script exists to
make the binary evidence reproducible: it records the exact x64 symbol, string,
function, and block-data views used to resolve paper-vs-binary gates such as
SI Eq. 53 repulsion q^2, SI Eqs. 150-156 exchange source ownership, D4S-rev
activation, and ACP CN scaling.

Raw radare2 output is written under ``tmp/`` by default and must stay separate
from production Rust.  Use this script to create reviewable evidence, then port
only the source-backed or paper-backed semantics into the crate.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import struct
import subprocess
import sys
from pathlib import Path
from typing import Any


DEFAULT_BINARY = Path("ref/xtb-gxtb/gxtb_x64/bin/xtb")
DEFAULT_OUT_DIR = Path("tmp/gxtb_r2pipe_recovery/out")

TARGET_SYMBOL_PATTERNS = [
    # Dense MFX/OFX exchange, SI Eqs. 150-156.
    r"tblite_exchange_fock_mp_get_kfock_",
    r"tblite_exchange_fock_mp_get_gbocorr_",
    r"tblite_exchange_fock_mp_get_bocorr_kmatrix_",
    r"tblite_exchange_fock_mp_(atom|shell|onsite_ri|onsite_fx)_hadamard_add_",
    # g-xTB repulsion, SI Eq. 53 and derivative/potential paths.
    r"tblite_xtb_gxtb_mp_add_repulsion_",
    r"tblite_repulsion_gxtb",
    # D4S-rev, SI Eq. 161 runtime activation.
    r"tblite_xtb_gxtb_mp_add_dispersion_",
    r"tblite_disp_d4_mp_new_d4srev_dispersion_",
    r"dftd4_model_d4srev",
    # ACP, SI Sec. 1.8 / Eq. 80 style CN gate.
    r"tblite_xtb_gxtb_mp_add_acp_",
    r"tblite_acp_type_mp_(new_acp|get_acp|get_pv_overlap|get_acp_gradient)",
    # H0/q-vSZP and EEQBC pre-SCF feeders.
    r"tblite_xtb_gxtb_mp_(new_gxtb_h0spec|get_hscale)",
    r"multicharge_(param_mp_new_eeqbc2025_model|model_eeqbc)",
    r"q[-_]vszp",
]

STRING_PATTERNS = [
    r"rep_q2",
    r"kq2",
    r"rep_q",
    r"kqat2",
    r"q2shift",
    r"d4srev",
    r"d4s-rev",
    r"revision flag for dispersion",
    r"acp",
    r"k_acp",
    r"eeqbc",
    r"q-vSZP",
    r"q_vszp",
    r"get_kfock",
]

FUNCTION_EXPORTS = [
    # Keep get_kfock disassembly, but avoid huge pseudo-C in radare2; rz-ghidra
    # is still the better C-like view for this function.
    "tblite_exchange_fock_mp_get_kfock_.a",
    "tblite_exchange_fock_mp_get_kfock_.V",
    "tblite_repulsion_gxtb_mp_new_repulsion_gxtb_.a",
    "tblite_repulsion_gxtb_mp_update_.a",
    "tblite_repulsion_gxtb_mp_get_scaled_zeff_.a",
    "tblite_repulsion_gxtb_mp_get_scaled_alpha_.a",
    "tblite_repulsion_gxtb_mp_get_potential_.a",
    "tblite_repulsion_gxtb_mp_get_energy_.V",
    "tblite_xtb_gxtb_mp_add_repulsion_.a",
    "tblite_xtb_gxtb_mp_add_dispersion_.a",
    "tblite_disp_d4_mp_new_d4srev_dispersion_",
    "dftd4_model_d4srev_mp_new_d4srev_model_.a",
    "dftd4_model_d4srev_mp_update_.a",
    "tblite_xtb_gxtb_mp_add_acp_.a",
    "tblite_acp_type_mp_new_acp_.a",
    "tblite_acp_type_mp_get_acp_.a",
    "tblite_xtb_gxtb_mp_new_gxtb_h0spec_",
    "tblite_xtb_gxtb_mp_get_hscale_.a",
    "multicharge_param_mp_new_eeqbc2025_model_.a",
    "multicharge_model_eeqbc_mp_get_amat_0d_.a",
    "multicharge_model_eeqbc_mp_get_cmat_0d_.a",
    "multicharge_model_eeqbc_mp_get_xvec_.a",
]

# radare2's built-in pdc is useful on short helpers, but it can hang on some
# medium Fortran/OpenMP functions.  Keep pseudo-C to the small recovery targets
# and rely on linear/PDF disassembly plus rz-ghidra C for larger bodies.
MAX_PSEUDOC_SIZE = 6_500
MAX_DISASM_SIZE = 40_000
MAX_STRING_CAPTURE = 400


def sanitize(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.+-]+", "_", name)


def run_cmd(argv: list[str], timeout: int = 30) -> dict[str, Any]:
    try:
        proc = subprocess.run(
            argv,
            check=False,
            text=True,
            capture_output=True,
            timeout=timeout,
        )
        return {
            "argv": argv,
            "returncode": proc.returncode,
            "stdout": proc.stdout,
            "stderr": proc.stderr,
        }
    except subprocess.TimeoutExpired as exc:
        return {
            "argv": argv,
            "returncode": None,
            "stdout": exc.stdout or "",
            "stderr": exc.stderr or "",
            "timeout_seconds": timeout,
        }


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def get_r2_json(r2: Any, command: str, default: Any) -> Any:
    try:
        value = r2.cmdj(command)
        return default if value is None else value
    except Exception as exc:  # r2 JSON commands can fail on huge static ELFs.
        return {"error": repr(exc), "command": command}


def symbol_matches(symbols: list[dict[str, Any]]) -> list[dict[str, Any]]:
    compiled = [re.compile(pat, re.IGNORECASE) for pat in TARGET_SYMBOL_PATTERNS]
    out = []
    for sym in symbols:
        name = sym.get("name") or sym.get("realname") or ""
        if any(p.search(name) for p in compiled):
            out.append(sym)
    return out


def string_matches(strings: list[dict[str, Any]]) -> list[dict[str, Any]]:
    compiled = [re.compile(pat, re.IGNORECASE) for pat in STRING_PATTERNS]
    out = []
    for item in strings:
        text = str(item.get("string") or item.get("text") or "")
        if any(p.search(text) for p in compiled):
            out.append(item)
            if len(out) >= MAX_STRING_CAPTURE:
                break
    return out


def bytes_to_f64_values(raw: bytes) -> list[dict[str, Any]]:
    values = []
    for offset in range(0, len(raw) - 7, 8):
        value = struct.unpack_from("<d", raw, offset)[0]
        if math.isfinite(value):
            values.append({"byte_offset": offset, "f64": value})
        else:
            values.append({"byte_offset": offset, "f64": str(value)})
    return values


def bytes_to_i32_values(raw: bytes) -> list[dict[str, Any]]:
    values = []
    for offset in range(0, len(raw) - 3, 4):
        value = struct.unpack_from("<i", raw, offset)[0]
        values.append({"byte_offset": offset, "i32": value})
    return values


def dump_function(binary: Path, out_dir: Path, sym: dict[str, Any]) -> dict[str, Any]:
    name = sym["name"]
    vaddr = int(sym["vaddr"])
    size = int(sym.get("size") or 0)
    safe = sanitize(name)
    fn_dir = out_dir / "functions" / safe
    fn_dir.mkdir(parents=True, exist_ok=True)

    metadata = {
        "name": name,
        "flagname": sym.get("flagname"),
        "vaddr": vaddr,
        "paddr": sym.get("paddr"),
        "size": size,
        "bind": sym.get("bind"),
        "type": sym.get("type"),
    }
    write_json(fn_dir / "metadata.json", metadata)

    disasm_size = min(size, MAX_DISASM_SIZE) if size > 0 else 4096
    disasm_cmd = (
        "e scr.color=false; "
        f"s 0x{vaddr:x}; "
        f"af {name}; "
        "pdfj"
    )
    disasm_json = run_cmd(["radare2", "-q", "-2", "-c", disasm_cmd + "; q", str(binary)], timeout=45)
    write_json(fn_dir / "pdfj.command.json", disasm_json)

    linear_disasm_cmd = (
        "e scr.color=false; "
        f"s 0x{vaddr:x}; "
        f"pD {disasm_size}"
    )
    linear_disasm = run_cmd(
        ["radare2", "-q", "-2", "-c", linear_disasm_cmd + "; q", str(binary)],
        timeout=30,
    )
    write_text(fn_dir / "linear_disasm.txt", linear_disasm["stdout"])
    write_json(fn_dir / "linear_disasm.command.json", linear_disasm)

    if 0 < size <= MAX_PSEUDOC_SIZE:
        pdc_cmd = (
            "e scr.color=false; "
            f"s 0x{vaddr:x}; "
            f"af {name}; "
            "pdc"
        )
        pseudo = run_cmd(["radare2", "-q", "-2", "-c", pdc_cmd + "; q", str(binary)], timeout=45)
        write_text(fn_dir / "pdc.txt", pseudo["stdout"])
        write_json(fn_dir / "pdc.command.json", pseudo)
    else:
        write_text(
            fn_dir / "pdc.skipped.txt",
            f"Skipped radare2 pdc because symbol size {size} exceeds {MAX_PSEUDOC_SIZE}; "
            "use existing rz-ghidra C for this large function.\n",
        )

    return metadata


def dump_data_object(binary: Path, out_dir: Path, sym: dict[str, Any]) -> dict[str, Any]:
    name = sym["name"]
    vaddr = int(sym["vaddr"])
    size = int(sym.get("size") or 0)
    safe = sanitize(name)
    obj_dir = out_dir / "data_objects"
    obj_dir.mkdir(parents=True, exist_ok=True)

    # p8 returns a compact hex byte string and does not need analysis.
    hex_cmd = f"s 0x{vaddr:x}; p8 {size}"
    dumped = run_cmd(["radare2", "-q", "-2", "-c", hex_cmd + "; q", str(binary)], timeout=20)
    hex_text = "".join(dumped["stdout"].split())
    try:
        raw = bytes.fromhex(hex_text)
    except ValueError:
        raw = b""

    record = {
        "name": name,
        "vaddr": vaddr,
        "paddr": sym.get("paddr"),
        "size": size,
        "bind": sym.get("bind"),
        "type": sym.get("type"),
        "hex": hex_text,
        "f64_le": bytes_to_f64_values(raw),
        "i32_le": bytes_to_i32_values(raw),
        "dump_command": dumped,
    }
    write_json(obj_dir / f"{safe}.json", record)
    return {
        "name": name,
        "vaddr": vaddr,
        "size": size,
        "path": str(obj_dir / f"{safe}.json"),
    }


def build_summary(
    out_dir: Path,
    binary: Path,
    matched_symbols: list[dict[str, Any]],
    matched_strings: list[dict[str, Any]],
    dumped_functions: list[dict[str, Any]],
    dumped_data: list[dict[str, Any]],
) -> None:
    rep_q2_symbols = [
        s.get("name", "")
        for s in matched_symbols
        if re.search(r"rep_?q2|kq2", s.get("name", ""), re.IGNORECASE)
    ]
    rep_q2_strings = [
        str(s.get("string") or s.get("text") or "")
        for s in matched_strings
        if re.search(r"rep_?q2|kq2", str(s.get("string") or s.get("text") or ""), re.IGNORECASE)
    ]
    rep_q_strings = [
        str(s.get("string") or s.get("text") or "")
        for s in matched_strings
        if re.search(r"\brep_q\b", str(s.get("string") or s.get("text") or ""), re.IGNORECASE)
    ]

    lines = [
        "# Radare2/R2pipe g-xTB Recovery Notes",
        "",
        f"Binary: `{binary}`",
        "",
        "## What This Captures",
        "",
        "- x64 symbol-table matches for g-xTB recovery targets.",
        "- String matches for repulsion q/q2, D4S-rev, ACP, EEQBC, q-vSZP, and exchange.",
        "- Bounded radare2 function disassembly and pseudo-C where radare2 returns it quickly.",
        "- Raw block-data object bytes interpreted as little-endian f64/i32 candidates.",
        "",
        "## Immediate Evidence",
        "",
        f"- Matched symbols: {len(matched_symbols)}",
        f"- Matched strings: {len(matched_strings)}",
        f"- Dumped functions: {len(dumped_functions)}",
        f"- Dumped block-data objects: {len(dumped_data)}",
        f"- `rep_q` strings found: {len(rep_q_strings)}",
        f"- `rep_q2`/`kq2` symbol matches: {len(rep_q2_symbols)}",
        f"- `rep_q2`/`kq2` string matches: {len(rep_q2_strings)}",
        "",
        "Interpretation: if `rep_q` is present but `rep_q2`/`kq2` remains absent in both",
        "the symbol and clean string views, that supports the current binary-parity gate",
        "for SI Eq. 53's quadratic term. It does not by itself prove no anonymous field",
        "exists; inspect the dumped `tblite_repulsion_gxtb*blk.var*` objects and",
        "`new_repulsion_gxtb` constructor disassembly for final proof.",
        "",
        "## Key Output Paths",
        "",
        "- `r2_symbol_matches.json`",
        "- `r2_string_matches.json`",
        "- `functions/`",
        "- `data_objects/`",
        "",
        "## Dumped Function Names",
        "",
    ]
    lines.extend(f"- `{item['name']}` size={item['size']}" for item in dumped_functions)
    lines.extend(["", "## Dumped Data Objects", ""])
    lines.extend(f"- `{item['name']}` size={item['size']}" for item in dumped_data)
    lines.append("")
    write_text(out_dir / "RADARE2_R2PIPE_RECOVERY_NOTES.md", "\n".join(lines))


def main() -> int:
    try:
        import r2pipe
    except ModuleNotFoundError as exc:
        raise SystemExit(
            "missing Python package 'r2pipe'; install it in a venv, e.g. "
            "python3 -m venv tmp/gxtb_r2pipe_recovery/venv && "
            "tmp/gxtb_r2pipe_recovery/venv/bin/python -m pip install r2pipe"
        ) from exc

    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", type=Path, default=DEFAULT_BINARY)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()

    binary = args.binary
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    versions = {
        "python": sys.version,
        "radare2": run_cmd(["radare2", "-v"], timeout=10),
        "rabin2": run_cmd(["rabin2", "-v"], timeout=10),
    }
    write_json(out_dir / "tool_versions.json", versions)

    r2 = r2pipe.open(str(binary), flags=["-2"])
    try:
        r2.cmd("e scr.color=false")
        info = get_r2_json(r2, "ij", {})
        sections = get_r2_json(r2, "iSj", [])
        symbols = get_r2_json(r2, "isj", [])
        strings = get_r2_json(r2, "izj", [])
        if not isinstance(symbols, list):
            raise RuntimeError(f"unexpected isj result: {symbols!r}")
        if not isinstance(strings, list):
            strings = []
    finally:
        r2.quit()

    matched_symbols = symbol_matches(symbols)
    matched_strings = string_matches(strings)
    write_json(out_dir / "binary_info.json", info)
    write_json(out_dir / "sections.json", sections)
    write_json(out_dir / "r2_symbol_matches.json", matched_symbols)
    write_json(out_dir / "r2_string_matches.json", matched_strings)

    by_name = {sym.get("name"): sym for sym in symbols}
    dumped_functions = []
    for name in FUNCTION_EXPORTS:
        sym = by_name.get(name)
        if sym is None:
            continue
        dumped_functions.append(dump_function(binary, out_dir, sym))

    data_patterns = [
        re.compile(r"tblite_repulsion_gxtb.*\$blk\.var", re.IGNORECASE),
        re.compile(r"tblite_xtb_gxtb_mp_add_(repulsion|dispersion|acp).*\$blk\.var", re.IGNORECASE),
        re.compile(r"tblite_acp_type_mp_new_acp.*\$blk\.var", re.IGNORECASE),
        re.compile(r"tblite_disp_d4_mp_new_d4srev_dispersion.*\$blk\.var", re.IGNORECASE),
        re.compile(r"dftd4_model_d4srev_mp_new_d4srev_model.*\$blk\.var", re.IGNORECASE),
        re.compile(r"multicharge_(param_mp_new_eeqbc2025_model|model_eeqbc).*\$blk\.var", re.IGNORECASE),
    ]
    data_symbols = [
        sym
        for sym in symbols
        if sym.get("type") == "OBJ"
        and sym.get("size", 0)
        and any(p.search(sym.get("name", "")) for p in data_patterns)
    ]
    dumped_data = [dump_data_object(binary, out_dir, sym) for sym in data_symbols]

    build_summary(out_dir, binary, matched_symbols, matched_strings, dumped_functions, dumped_data)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
