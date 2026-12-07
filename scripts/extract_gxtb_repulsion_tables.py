#!/usr/bin/env python3
"""Extract g-xTB repulsion tables from the Linux x86_64 archive.

The element-wise repulsion tables live in ``src_tblite_xtb_gxtb.f90.o`` and the
pair vdW radii live in ``src_mctc_data_vdwrad.f90.o``.  Both symbols cover the
closed g-xTB supported range ``Z=1..103``.  The ARM64 dylib offsets are kept in
tests as a parity fixture, but production extraction uses x64 ELF symbols so we
do not have to revisit hard-coded Mach-O addresses for every table.

The element tables are written as packed Rust text.  The pair table is written
to ``gxtb_param_data/vdw_rad_pair.bin`` next to the Rust module as raw
little-endian f64 values and decoded at compile time.
"""

from __future__ import annotations

import argparse
import importlib.util
import pathlib
import struct
import sys


REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
DEFAULT_ARCHIVE = REPO_ROOT / "ref/xtb-gxtb/gxtb_x64/lib/libxtb.a"
DEFAULT_XTB_MEMBER = "src_tblite_xtb_gxtb.f90.o"
DEFAULT_VDW_MEMBER = "src_mctc_data_vdwrad.f90.o"
DEFAULT_OUTPUT = REPO_ROOT / "crates/tb-gxtb/src/data/gxtb_param_data.rs"

MAX_ELEM = 103
MAX_ELEM_PAIR = MAX_ELEM * (MAX_ELEM + 1) // 2

ELEMENT_TABLES = [
    ("REP_ZEFF", "tblite_xtb_gxtb_mp_pa_rep_zeff_"),
    ("REP_ROFFSET", "tblite_xtb_gxtb_mp_pa_rep_roffset_"),
    ("REP_Q", "tblite_xtb_gxtb_mp_pa_rep_q_"),
    ("REP_K1", "tblite_xtb_gxtb_mp_pa_rep_k1_"),
    ("REP_CN", "tblite_xtb_gxtb_mp_pa_rep_cn_"),
    ("REP_ALPHA", "tblite_xtb_gxtb_mp_pa_rep_alpha_"),
    ("REP_RVDW_SCALE", "tblite_xtb_gxtb_mp_pa_rvdw_scale_"),
]
VDW_RAD_PAIR_SYMBOL = "mctc_data_vdwrad_mp_vdwrad_"

# ARM64 fixture offsets used only by tests to guard x64 extraction parity.
ARM64_FIXTURE_TABLES = [
    ("REP_ZEFF", 0x00746048, MAX_ELEM),
    ("REP_ROFFSET", 0x00746380, MAX_ELEM),
    ("REP_Q", 0x007466B8, MAX_ELEM),
    ("REP_K1", 0x007469F0, MAX_ELEM),
    ("REP_CN", 0x00746D28, MAX_ELEM),
    ("REP_ALPHA", 0x00747060, MAX_ELEM),
    ("REP_RVDW_SCALE", 0x00745D10, MAX_ELEM),
    ("VDW_RAD_PAIR", 0x006A5120, MAX_ELEM_PAIR),
]


def load_sibling_module(name: str):
    path = pathlib.Path(__file__).resolve().with_name(f"{name}.py")
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"could not load sibling script {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


_xtb_tables = load_sibling_module("extract_gxtb_xtb_tables")

read_archive_member = _xtb_tables.read_archive_member
parse_elf_sections = _xtb_tables.parse_elf_sections
parse_elf_symbols = _xtb_tables.parse_elf_symbols
read_f64_array = _xtb_tables.read_f64_array
rustfmt_module = _xtb_tables.rustfmt_module
rust_float = _xtb_tables.rust_float
packed_lines = _xtb_tables.packed_lines
rust_packed_const = _xtb_tables.rust_packed_const

# VDW_RAD_PAIR is stored as raw little-endian f64 values in this file, relative
# to the generated module's directory, and decoded at compile time.
VDW_RAD_PAIR_BIN = "gxtb_param_data/vdw_rad_pair.bin"


def read_table(binary: pathlib.Path, offset: int, length: int) -> tuple[float, ...]:
    with binary.open("rb") as handle:
        handle.seek(offset)
        raw = handle.read(length * 8)
    if len(raw) != length * 8:
        raise ValueError(f"short read at 0x{offset:08x}: got {len(raw)} bytes")
    return struct.unpack(f"<{length}d", raw)


def table_length_name(name: str, values: tuple[float, ...]) -> str:
    expected = MAX_ELEM_PAIR if name == "VDW_RAD_PAIR" else MAX_ELEM
    if len(values) != expected:
        raise ValueError(f"{name} has {len(values)} values, expected {expected}")
    return "MAX_ELEM_PAIR" if expected == MAX_ELEM_PAIR else "MAX_ELEM"


def render_table(name: str, source: str, values: tuple[float, ...]) -> list[str]:
    len_name = table_length_name(name, values)
    if name == "VDW_RAD_PAIR":
        return [
            f"/// x86_64 archive symbol `{source}`, stored as raw little-endian f64 values",
            f"/// in `{VDW_RAD_PAIR_BIN}`.",
            f"pub const {name}: [Real; {len_name}] =",
            f'    mctc::table::vector(include_bytes!("{VDW_RAD_PAIR_BIN}"));',
        ]
    item = rust_packed_const(
        f"pub const {name}: [Real; {len_name}]",
        packed_lines([rust_float(value) for value in values]),
    )
    return [f"/// x86_64 archive symbol `{source}`.", *item.rstrip().splitlines()]


def table_bytes(values: tuple[float, ...]) -> bytes:
    """Little-endian f64 values; adding 0.0 writes negative zero as 0.0, like `rust_float`."""
    return struct.pack(f"<{len(values)}d", *(value + 0.0 for value in values))


def validate_x64_symbol_sizes(
    xtb_symbols: dict[str, object],
    vdw_symbols: dict[str, object],
) -> None:
    messages = []
    for _name, symbol_name in ELEMENT_TABLES:
        symbol = xtb_symbols.get(symbol_name)
        expected = MAX_ELEM * 8
        if symbol is None:
            messages.append(f"missing symbol {symbol_name}")
        elif symbol.size != expected:
            messages.append(f"{symbol_name} has {symbol.size} bytes, expected {expected}")
    vdw_symbol = vdw_symbols.get(VDW_RAD_PAIR_SYMBOL)
    expected_vdw = MAX_ELEM_PAIR * 8
    if vdw_symbol is None:
        messages.append(f"missing symbol {VDW_RAD_PAIR_SYMBOL}")
    elif vdw_symbol.size != expected_vdw:
        messages.append(
            f"{VDW_RAD_PAIR_SYMBOL} has {vdw_symbol.size} bytes, expected {expected_vdw}"
        )
    if messages:
        raise ValueError("; ".join(messages))


def extract_x64_tables(
    archive: pathlib.Path,
    xtb_member: str,
    vdw_member: str,
) -> dict[str, tuple[str, tuple[float, ...]]]:
    xtb_obj = read_archive_member(archive, xtb_member)
    xtb_sections = parse_elf_sections(xtb_obj)
    xtb_symbols = parse_elf_symbols(xtb_obj, xtb_sections)

    vdw_obj = read_archive_member(archive, vdw_member)
    vdw_sections = parse_elf_sections(vdw_obj)
    vdw_symbols = parse_elf_symbols(vdw_obj, vdw_sections)

    validate_x64_symbol_sizes(xtb_symbols, vdw_symbols)

    tables: dict[str, tuple[str, tuple[float, ...]]] = {}
    for const_name, symbol_name in ELEMENT_TABLES:
        values = tuple(
            read_f64_array(xtb_obj, xtb_sections, xtb_symbols, symbol_name, MAX_ELEM)
        )
        tables[const_name] = (symbol_name, values)

    values = tuple(
        read_f64_array(
            vdw_obj,
            vdw_sections,
            vdw_symbols,
            VDW_RAD_PAIR_SYMBOL,
            MAX_ELEM_PAIR,
        )
    )
    tables["VDW_RAD_PAIR"] = (VDW_RAD_PAIR_SYMBOL, values)
    return tables


def render(
    archive: pathlib.Path = DEFAULT_ARCHIVE,
    xtb_member: str = DEFAULT_XTB_MEMBER,
    vdw_member: str = DEFAULT_VDW_MEMBER,
) -> str:
    tables = extract_x64_tables(archive, xtb_member, vdw_member)
    lines = [
        "// This file is part of tb.rs.",
        "// SPDX-License-Identifier: LGPL-3.0-or-later",
        "",
        "//! g-xTB repulsion parameter data extracted from the Linux x86_64 archive.",
        "//!",
        f"//! Generated by `scripts/extract_gxtb_repulsion_tables.py` from `{archive.relative_to(REPO_ROOT)}`.",
        f"//! Element tables source member: `{xtb_member}`.",
        f"//! Pair vdW radii source member: `{vdw_member}`.",
        "",
        "use mctc::env::Real;",
        "",
        "pub const MAX_ELEM: usize = 103;",
        "pub const MAX_ELEM_PAIR: usize = MAX_ELEM * (MAX_ELEM + 1) / 2;",
        "",
    ]
    render_order = [name for name, _symbol in ELEMENT_TABLES] + ["VDW_RAD_PAIR"]
    for index, name in enumerate(render_order):
        if index > 0:
            lines.append("")
        source, values = tables[name]
        lines.extend(render_table(name, source, values))
    lines.append("")
    return rustfmt_module("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--archive",
        type=pathlib.Path,
        default=DEFAULT_ARCHIVE,
        help="Path to the g-xTB Linux x86_64 libxtb archive",
    )
    parser.add_argument(
        "--xtb-member",
        default=DEFAULT_XTB_MEMBER,
        help="Archive member containing tblite_xtb_gxtb parameter symbols",
    )
    parser.add_argument(
        "--vdw-member",
        default=DEFAULT_VDW_MEMBER,
        help="Archive member containing mctc vdW pair radii",
    )
    parser.add_argument(
        "--output",
        type=pathlib.Path,
        default=DEFAULT_OUTPUT,
        help="Rust source file to write",
    )
    args = parser.parse_args()

    output = args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    archive = args.archive.resolve()
    output.write_text(
        render(archive, args.xtb_member, args.vdw_member),
        encoding="utf-8",
    )
    _source, vdw_rad_pair = extract_x64_tables(archive, args.xtb_member, args.vdw_member)[
        "VDW_RAD_PAIR"
    ]
    binary = output.parent / VDW_RAD_PAIR_BIN
    binary.parent.mkdir(parents=True, exist_ok=True)
    binary.write_bytes(table_bytes(vdw_rad_pair))


if __name__ == "__main__":
    main()
