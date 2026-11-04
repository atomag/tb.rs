#!/usr/bin/env python3
"""Extract the g-xTB one-center exchange-integral table from the x64 archive."""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ARCHIVE = REPO_ROOT / "ref/xtb-gxtb/gxtb_x64/lib/libxtb.a"
DEFAULT_MEMBER = "src_tblite_data_onecxints.f90.o"
DEFAULT_OUTPUT = REPO_ROOT / "crates/tb-gxtb/src/data/gxtb_onecxints_data.rs"

MAX_ELEM = 103
N_CHANNELS = 10
MAX_ANGULAR = 4

ONECENTER_SYMBOL = "tblite_data_onecxints_mp_onecxints_"
LIDX_SYMBOL = "tblite_data_onecxints_mp_lidx_"


def load_sibling_module(name: str):
    path = Path(__file__).resolve().with_name(f"{name}.py")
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
read_i32_array = _xtb_tables.read_i32_array
read_f64_array = _xtb_tables.read_f64_array
rust_float = _xtb_tables.rust_float
rustfmt_module = _xtb_tables.rustfmt_module


def rust_usize_array(name: str, values: list[int]) -> str:
    formatted = ", ".join(str(value) for value in values)
    return f"pub const {name}: [usize; {len(values)}] = [{formatted}];\n"


def semantic_lidx(raw_lidx: list[int]) -> list[int]:
    expected = MAX_ANGULAR * MAX_ANGULAR
    if len(raw_lidx) != expected:
        raise ValueError(f"raw lidx has {len(raw_lidx)} values, expected {expected}")
    bad = [value for value in raw_lidx if not 1 <= value <= N_CHANNELS]
    if bad:
        raise ValueError(f"raw lidx contains channel outside 1..{N_CHANNELS}: {bad}")

    # The closed helper carries a one-based Fortran lidx table. Production Rust
    # indexes by zero-based angular momenta as `lower + 4 * upper`; this shifted
    # map preserves the binary-observed s/p/d/f channel selection where channel
    # 0 is the zero row and higher channels address the stored table directly.
    out = [0] * expected
    for upper in range(1, MAX_ANGULAR):
        for lower in range(MAX_ANGULAR):
            out[lower + MAX_ANGULAR * upper] = raw_lidx[
                lower + MAX_ANGULAR * (upper - 1)
            ]
    return out


def render_onecenter_table(values: list[float]) -> str:
    expected = MAX_ELEM * N_CHANNELS
    if len(values) != expected:
        raise ValueError(
            f"one-center exchange table has {len(values)} values, expected "
            f"{expected} ({MAX_ELEM} elements x {N_CHANNELS} channels)"
        )

    lines = [
        f"pub const ONECENTER_EXCHANGE_INTEGRALS: [[Real; N_CHANNELS]; MAX_ELEM] = ["
    ]
    for element in range(MAX_ELEM):
        lines.append("    [")
        start = element * N_CHANNELS
        for value in values[start : start + N_CHANNELS]:
            lines.append(f"        {rust_float(value)},")
        lines.append("    ],")
    lines.append("];")
    return "\n".join(lines) + "\n"


def validate_symbol_sizes(symbols: dict[str, object]) -> None:
    messages = []
    onecenter = symbols.get(ONECENTER_SYMBOL)
    lidx = symbols.get(LIDX_SYMBOL)
    if onecenter is None:
        messages.append(f"missing symbol {ONECENTER_SYMBOL}")
    elif onecenter.size != MAX_ELEM * N_CHANNELS * 8:
        messages.append(
            f"{ONECENTER_SYMBOL} has {onecenter.size} bytes, expected "
            f"{MAX_ELEM * N_CHANNELS * 8}"
        )
    if lidx is None:
        messages.append(f"missing symbol {LIDX_SYMBOL}")
    elif lidx.size != MAX_ANGULAR * MAX_ANGULAR * 4:
        messages.append(
            f"{LIDX_SYMBOL} has {lidx.size} bytes, expected "
            f"{MAX_ANGULAR * MAX_ANGULAR * 4}"
        )
    if messages:
        raise ValueError("; ".join(messages))


def generate(archive: Path, member: str) -> str:
    obj = read_archive_member(archive, member)
    sections = parse_elf_sections(obj)
    symbols = parse_elf_symbols(obj, sections)
    validate_symbol_sizes(symbols)

    raw_lidx = read_i32_array(obj, sections, symbols, LIDX_SYMBOL, MAX_ANGULAR * MAX_ANGULAR)
    onecenter = read_f64_array(obj, sections, symbols, ONECENTER_SYMBOL, MAX_ELEM * N_CHANNELS)

    out = [
        "// This file is part of tb.rs.",
        "// SPDX-License-Identifier: LGPL-3.0-or-later",
        "",
        "//! g-xTB one-center exchange-integral table recovered from `tblite_data_onecxints`.",
        "//!",
        f"//! Source object: `{archive.relative_to(REPO_ROOT)}` member `{member}`.",
        "//! The table is `onecxints(channel, Z)` in the closed x64 object, with 10",
        "//! shell-pair channels for elements Z=1..103. `LIDX` is the closed 4x4",
        "//! angular-pair channel map used by `get_onecxints_number`.",
        "",
        "use mctc::env::Real;",
        "",
        "pub const MAX_ELEM: usize = 103;",
        "pub const N_CHANNELS: usize = 10;",
        "pub const MAX_ANGULAR: usize = 4;",
        "",
        rust_usize_array("LIDX", semantic_lidx(raw_lidx)).rstrip(),
        "",
        render_onecenter_table(onecenter).rstrip(),
        "",
    ]
    return rustfmt_module("\n".join(out))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--member", default=DEFAULT_MEMBER)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    content = generate(args.archive.resolve(), args.member)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(content, encoding="utf-8")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
