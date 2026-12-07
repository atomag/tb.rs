#!/usr/bin/env python3
"""Extract g-xTB xTB-module parameter tables from the Linux x86_64 archive.

The g-xTB paper and SI define the theory, but the production element/shell
tables are compiled into ``src_tblite_xtb_gxtb.f90.o``.  This script reads the
ELF archive member directly and emits Rust constants.  Raw decompiler output and
archive objects stay under ``tmp/``; production Rust consumes only the generated
table module.
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import struct
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ARCHIVE = REPO_ROOT / "ref/xtb-gxtb/gxtb_x64/lib/libxtb.a"
DEFAULT_MEMBER = "src_tblite_xtb_gxtb.f90.o"
DEFAULT_OUTPUT = REPO_ROOT / "crates/tb-gxtb/src/data/gxtb_xtb_param_data.rs"

MAX_ELEM = 103
MAX_SHELL = 4

I32_TABLES = {
    "ACP_NCHANNELS": ("tblite_xtb_gxtb_mp_pa_nacp_", MAX_ELEM, "usize"),
    "ACP_ANGULAR": ("tblite_xtb_gxtb_mp_pa_l_acp_", MAX_ELEM * MAX_SHELL, "usize"),
    "NSHELL": ("tblite_xtb_gxtb_mp_pa_nshell_", MAX_ELEM, "usize"),
}

F64_SCALAR_TABLES = {
    "AES_DIPOLE_SCALE": ("tblite_xtb_gxtb_mp_pa_aes_dip_scale_", MAX_ELEM),
    "CN_AVERAGE": ("tblite_xtb_gxtb_mp_pa_cn_average_", MAX_ELEM),
    "CN_RCOV": ("tblite_xtb_gxtb_mp_pa_cn_rcov_", MAX_ELEM),
    "SHELL_INCREMENT": ("tblite_xtb_gxtb_mp_pa_increment_", MAX_ELEM),
    "H0_QVSZP_K0_SCALE": ("tblite_xtb_gxtb_mp_pa_h0_qvszp_k0_scal_", MAX_ELEM),
    "H0_QVSZP_K2_SCALE": ("tblite_xtb_gxtb_mp_pa_h0_qvszp_k2_scal_", MAX_ELEM),
    "H0_QVSZP_K3_SCALE": ("tblite_xtb_gxtb_mp_pa_h0_qvszp_k3_scal_", MAX_ELEM),
    "H0_SHPOLY2_ATOM": ("tblite_xtb_gxtb_mp_pa_h0_shpoly2_", MAX_ELEM),
    "H0_DIPOLE_SCALE": ("tblite_xtb_gxtb_mp_pa_h0_dip_scale_", MAX_ELEM),
    "HUBBARD_PARAMETER": ("tblite_xtb_gxtb_mp_pa_hubbard_parameter_", MAX_ELEM),
    "FOCK_COEFFICIENT_SCALE": ("tblite_xtb_gxtb_mp_pa_fock_cscale_", MAX_ELEM),
    "FOCK_COEFFICIENT_RADIUS": ("tblite_xtb_gxtb_mp_pa_fock_crad_", MAX_ELEM),
    "REP_ZEFF": ("tblite_xtb_gxtb_mp_pa_rep_zeff_", MAX_ELEM),
    "REP_ROFFSET": ("tblite_xtb_gxtb_mp_pa_rep_roffset_", MAX_ELEM),
    "REP_Q": ("tblite_xtb_gxtb_mp_pa_rep_q_", MAX_ELEM),
    "REP_K1": ("tblite_xtb_gxtb_mp_pa_rep_k1_", MAX_ELEM),
    "REP_CN": ("tblite_xtb_gxtb_mp_pa_rep_cn_", MAX_ELEM),
    "REP_ALPHA": ("tblite_xtb_gxtb_mp_pa_rep_alpha_", MAX_ELEM),
    "REP_RVDW_SCALE": ("tblite_xtb_gxtb_mp_pa_rvdw_scale_", MAX_ELEM),
    "TB1_IPEA_CN": ("tblite_xtb_gxtb_mp_pa_tb1_ipea_cn_", MAX_ELEM),
    "TB2_HUBBARD_CN": ("tblite_xtb_gxtb_mp_pa_tb2_hubbard_cn_", MAX_ELEM),
    "TB3_HUBBARD_DERIVS": ("tblite_xtb_gxtb_mp_pa_tb3_hubbard_derivs_", MAX_ELEM),
    "WLL_SCALE": ("tblite_xtb_gxtb_mp_pa_wll_scale_", MAX_ELEM),
}

F64_SHELL_TABLES = {
    "ACP_EXPONENT": ("tblite_xtb_gxtb_mp_ps_acp_exp_", MAX_ELEM * MAX_SHELL),
    "ACP_LEVEL": ("tblite_xtb_gxtb_mp_ps_acp_level_", MAX_ELEM * MAX_SHELL),
    "H0_SELFENERGY": ("tblite_xtb_gxtb_mp_ps_h0_selfenergy_", MAX_ELEM * MAX_SHELL),
    "H0_CN_SHIFT": ("tblite_xtb_gxtb_mp_ps_h0_selfenergy_cn_", MAX_ELEM * MAX_SHELL),
    "H0_REFERENCE_OCC": ("tblite_xtb_gxtb_mp_ps_reference_occ_", MAX_ELEM * MAX_SHELL),
    "H0_QVSZP_EXP_SCALE": ("tblite_xtb_gxtb_mp_ps_h0_qvszp_exp_scal_", MAX_ELEM * MAX_SHELL),
    "FOCK_AVERAGE_EXPONENT": ("tblite_xtb_gxtb_mp_ps_fock_avg_exp_", MAX_ELEM * MAX_SHELL),
    "FOCK_SHELL_HUBBARD": ("tblite_xtb_gxtb_mp_ps_fock_shell_hubbard_", MAX_ELEM * MAX_SHELL),
    "TB1_SHELL_IPEA": ("tblite_xtb_gxtb_mp_ps_tb1_ipea_", MAX_ELEM * MAX_SHELL),
    "TB1_ZEFFSH": ("tblite_xtb_gxtb_mp_ps_tb1_zeffsh_", MAX_ELEM * MAX_SHELL),
    "TB2_SHELL_HUBBARD": ("tblite_xtb_gxtb_mp_ps_tb2_shell_hubbard_", MAX_ELEM * MAX_SHELL),
}

F64_THREE_TABLES = {
    "H0_DIAT_SCALE": ("tblite_xtb_gxtb_mp_ps_h0_diat_scale_", MAX_ELEM * 3),
}

F64_GLOBAL_TABLES = {
    "H0_SHPOLY2_GLOBAL": ("tblite_xtb_gxtb_mp_pg_h0_shpoly2_", MAX_SHELL),
    "H0_KSHELL_GLOBAL": ("tblite_xtb_gxtb_mp_pg_h0_kshell_", MAX_SHELL),
    "FOCK_OFFDIAGONAL_ANGULAR_SCALE": (
        "tblite_xtb_gxtb_mp_pg_fock_offdiag_l_",
        MAX_SHELL,
    ),
    "FOCK_CHARGE_EXCHANGE_SCALE": ("tblite_xtb_gxtb_mp_pg_fock_kq_", MAX_SHELL),
    "TB3_KSHELL_GLOBAL": ("tblite_xtb_gxtb_mp_pg_tb3_kshell_", MAX_SHELL),
    "TB4_KSHELL_GLOBAL": ("tblite_xtb_gxtb_mp_pg_tb4_kshell_", MAX_SHELL),
}

REPULSION_LINEAR_CHARGE_SYMBOL = "tblite_xtb_gxtb_mp_pa_rep_q_"
REPULSION_QUADRATIC_CHARGE_SYMBOL_CANDIDATES = (
    "tblite_xtb_gxtb_mp_pa_rep_q2_",
    "tblite_xtb_gxtb_mp_pa_rep_kq2_",
    "tblite_xtb_gxtb_mp_pa_rep_q_2_",
    "tblite_xtb_gxtb_mp_pa_rep_kq_2_",
    "tblite_xtb_gxtb_mp_pa_rep_qsq_",
    "tblite_xtb_gxtb_mp_pa_rep_qquad_",
)


@dataclass(frozen=True)
class Section:
    name: str
    offset: int
    address: int
    size: int
    entry_size: int
    link: int


@dataclass(frozen=True)
class Symbol:
    name: str
    value: int
    size: int
    section_index: int


@dataclass(frozen=True)
class TableSpec:
    const_name: str
    symbol: str
    count: int
    value_type: str
    rust_type: str
    shape: str

    @property
    def expected_symbol_size(self) -> int:
        if self.value_type == "i32":
            return self.count * 4
        if self.value_type == "f64":
            return self.count * 8
        raise ValueError(f"unsupported table value type {self.value_type}")

    @property
    def element_extent(self) -> int | None:
        if self.shape in {"element", "element_shell", "element_three"}:
            return MAX_ELEM
        return None


def load_sibling_module(name: str):
    path = Path(__file__).resolve().with_name(f"{name}.py")
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"could not load sibling script {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def find_ar_tool() -> str:
    candidates = [
        os.environ.get("LLVM_AR"),
        "/opt/homebrew/opt/llvm/bin/llvm-ar",
        "/usr/local/opt/llvm/bin/llvm-ar",
        "llvm-ar",
        "ar",
    ]
    for candidate in candidates:
        if not candidate:
            continue
        path = Path(candidate)
        if path.is_absolute() and path.exists():
            return str(path)
        if not path.is_absolute():
            try:
                subprocess.run(
                    [candidate, "--version"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    check=False,
                )
                return candidate
            except OSError:
                continue
    raise FileNotFoundError("could not find ar or llvm-ar")


def read_archive_member(archive: Path, member: str) -> bytes:
    tool = find_ar_tool()
    result = subprocess.run(
        [tool, "p", archive, member],
        check=True,
        stdout=subprocess.PIPE,
    )
    return result.stdout


def c_string(data: bytes, offset: int) -> str:
    end = data.find(b"\0", offset)
    if end < 0:
        end = len(data)
    return data[offset:end].decode("utf-8")


def parse_elf_sections(obj: bytes) -> list[Section]:
    if obj[:4] != b"\x7fELF":
        raise ValueError("archive member is not an ELF object")
    if obj[4] != 2 or obj[5] != 1:
        raise ValueError("expected 64-bit little-endian ELF")

    (
        _e_type,
        _e_machine,
        _e_version,
        _e_entry,
        _e_phoff,
        e_shoff,
        _e_flags,
        _e_ehsize,
        _e_phentsize,
        _e_phnum,
        e_shentsize,
        e_shnum,
        e_shstrndx,
    ) = struct.unpack_from("<HHIQQQIHHHHHH", obj, 16)

    raw_headers = [
        struct.unpack_from("<IIQQQQIIQQ", obj, e_shoff + idx * e_shentsize)
        for idx in range(e_shnum)
    ]
    shstr = raw_headers[e_shstrndx]
    shstr_data = obj[shstr[4] : shstr[4] + shstr[5]]

    sections = []
    for header in raw_headers:
        name_offset, _stype, _flags, address, offset, size, link, _info, _align, entry_size = header
        sections.append(
            Section(
                name=c_string(shstr_data, name_offset),
                offset=offset,
                address=address,
                size=size,
                entry_size=entry_size,
                link=link,
            )
        )
    return sections


def parse_elf_symbols(obj: bytes, sections: list[Section]) -> dict[str, Symbol]:
    symbols: dict[str, Symbol] = {}
    for section_index, section in enumerate(sections):
        if section.name != ".symtab":
            continue
        if section.entry_size == 0:
            raise ValueError(".symtab entry size is zero")
        strtab = sections[section.link]
        strtab_data = obj[strtab.offset : strtab.offset + strtab.size]
        count = section.size // section.entry_size
        for idx in range(count):
            base = section.offset + idx * section.entry_size
            name_offset, _info, _other, shndx, value, size = struct.unpack_from(
                "<IBBHQQ", obj, base
            )
            if name_offset == 0:
                continue
            name = c_string(strtab_data, name_offset)
            symbols[name] = Symbol(name=name, value=value, size=size, section_index=shndx)
    return symbols


def symbol_bytes(obj: bytes, sections: list[Section], symbols: dict[str, Symbol], name: str) -> bytes:
    try:
        symbol = symbols[name]
    except KeyError as exc:
        raise KeyError(f"missing symbol {name}") from exc
    section = sections[symbol.section_index]
    rel = symbol.value - section.address
    start = section.offset + rel
    end = start + symbol.size
    if start < section.offset or end > section.offset + section.size:
        raise ValueError(f"symbol {name} is outside section {section.name}")
    return obj[start:end]


def read_i32_array(
    obj: bytes,
    sections: list[Section],
    symbols: dict[str, Symbol],
    name: str,
    count: int,
) -> list[int]:
    data = symbol_bytes(obj, sections, symbols, name)
    if len(data) < count * 4:
        raise ValueError(f"symbol {name} is shorter than {count} i32 values")
    return list(struct.unpack_from(f"<{count}i", data))


def read_f64_array(
    obj: bytes,
    sections: list[Section],
    symbols: dict[str, Symbol],
    name: str,
    count: int,
) -> list[float]:
    data = symbol_bytes(obj, sections, symbols, name)
    if len(data) < count * 8:
        raise ValueError(f"symbol {name} is shorter than {count} f64 values")
    return list(struct.unpack_from(f"<{count}d", data))


def rows(values: list[float] | list[int], width: int) -> list[list[float] | list[int]]:
    return [values[idx : idx + width] for idx in range(0, len(values), width)]


PACKED_WIDTH = 100


def rust_float(value: float) -> str:
    """Shortest round-trip Rust literal; negative zero is written as ``0.0``."""
    if value == 0.0:
        return "0.0"
    text = repr(float(value))
    if text in ("inf", "-inf", "nan"):
        raise ValueError(f"{text} has no Rust float literal")
    mantissa, _, exponent = text.partition("e")
    if "." not in mantissa:
        mantissa += ".0"
    return f"{mantissa}e{int(exponent)}" if exponent else mantissa


def rust_item(value: float | int) -> str:
    return rust_float(value) if isinstance(value, float) else str(value)


def packed_lines(items: list[str], indent: str = "    ") -> list[str]:
    """Comma-separated items, 10, 5, 4, 2 or 1 per line: the most that fit PACKED_WIDTH."""
    for per_line in (10, 5, 4, 2, 1):
        lines = [
            indent + ", ".join(items[start : start + per_line]) + ","
            for start in range(0, len(items), per_line)
        ]
        if all(len(line) <= PACKED_WIDTH for line in lines):
            break
    return lines


def packed_rows(table: list[list[str]], indent: str = "    ") -> list[str]:
    """One `[..],` row per line; a row too wide for one line is split with `packed_lines`."""
    lines = []
    for row in table:
        inline = indent + "[" + ", ".join(row) + "],"
        if len(inline) <= PACKED_WIDTH:
            lines.append(inline)
        else:
            lines += [indent + "[", *packed_lines(row, indent + "    "), indent + "],"]
    return lines


def rust_packed_const(declaration: str, lines: list[str]) -> str:
    """`#[rustfmt::skip]` const item, so rustfmt keeps the packed layout."""
    body = "\n".join(lines)
    return f"#[rustfmt::skip]\n{declaration} = [\n{body}\n];\n"


def rust_scalar_array(name: str, values: list[float] | list[int], ty: str) -> str:
    return rust_packed_const(
        f"pub const {name}: [{ty}; MAX_ELEM]",
        packed_lines([rust_item(v) for v in values]),
    )


def rust_shell_array(name: str, values: list[float] | list[int], ty: str) -> str:
    return rust_packed_const(
        f"pub const {name}: [[{ty}; MAX_SHELL]; MAX_ELEM]",
        packed_rows([[rust_item(v) for v in row] for row in rows(values, MAX_SHELL)]),
    )


def rust_three_array(name: str, values: list[float], ty: str = "Real") -> str:
    return rust_packed_const(
        f"pub const {name}: [[{ty}; 3]; MAX_ELEM]",
        packed_rows([[rust_float(v) for v in row] for row in rows(values, 3)]),
    )


def rust_global_array(name: str, values: list[float], ty: str = "Real") -> str:
    formatted = ", ".join(rust_float(v) for v in values)
    return f"pub const {name}: [{ty}; MAX_SHELL] = [{formatted}];\n"


def rust_symbol_manifest() -> str:
    symbols = sorted(expected_parameter_symbols())
    body = "\n".join(f'    "{symbol}",' for symbol in symbols)
    return (
        "/// Exact x86_64 `tblite_xtb_gxtb` parameter symbols covered by this module.\n"
        f"pub const EXTRACTED_XTB_PARAMETER_SYMBOLS: [&str; {len(symbols)}] = [\n"
        f"{body}\n"
        "];\n"
    )


def rustfmt_module(content: str) -> str:
    try:
        result = subprocess.run(
            ["rustfmt", "--edition", "2021"],
            input=content.encode("utf-8"),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
    except FileNotFoundError as exc:
        raise RuntimeError("rustfmt is required to generate g-xTB table data") from exc
    if result.returncode != 0:
        stderr = result.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"rustfmt failed while generating g-xTB table data: {stderr}")
    return result.stdout.decode("utf-8")


def expected_parameter_symbols() -> set[str]:
    return {spec.symbol for spec in parameter_table_specs()}


def parameter_table_specs() -> list[TableSpec]:
    specs: list[TableSpec] = []
    for const_name, (symbol, count, ty) in I32_TABLES.items():
        shape = "element" if count == MAX_ELEM else "element_shell"
        specs.append(
            TableSpec(
                const_name=const_name,
                symbol=symbol,
                count=count,
                value_type="i32",
                rust_type=ty,
                shape=shape,
            )
        )
    for const_name, (symbol, count) in F64_SCALAR_TABLES.items():
        specs.append(
            TableSpec(
                const_name=const_name,
                symbol=symbol,
                count=count,
                value_type="f64",
                rust_type="Real",
                shape="element",
            )
        )
    for const_name, (symbol, count) in F64_SHELL_TABLES.items():
        specs.append(
            TableSpec(
                const_name=const_name,
                symbol=symbol,
                count=count,
                value_type="f64",
                rust_type="Real",
                shape="element_shell",
            )
        )
    for const_name, (symbol, count) in F64_THREE_TABLES.items():
        specs.append(
            TableSpec(
                const_name=const_name,
                symbol=symbol,
                count=count,
                value_type="f64",
                rust_type="Real",
                shape="element_three",
            )
        )
    for const_name, (symbol, count) in F64_GLOBAL_TABLES.items():
        specs.append(
            TableSpec(
                const_name=const_name,
                symbol=symbol,
                count=count,
                value_type="f64",
                rust_type="Real",
                shape="global_shell",
            )
        )
    return specs


def discover_parameter_table_symbols(symbols: dict[str, Symbol]) -> set[str]:
    prefixes = (
        "tblite_xtb_gxtb_mp_pa_",
        "tblite_xtb_gxtb_mp_ps_",
        "tblite_xtb_gxtb_mp_pg_",
    )
    return {name for name in symbols if name.startswith(prefixes)}


def audit_repulsion_quadratic_charge_symbols(symbols: dict[str, Symbol]) -> dict[str, object]:
    """Return x64 symbol evidence for the SI Eq. 53 quadratic repulsion term.

    The g-xTB SI Eq. 53 prints ``Zeff0 * (1 - kq*q + kq,2*q^2)``.  The current
    x64 archive exposes the linear ``pa_rep_q`` table used by the decompiled
    ``get_scaled_zeff`` path, but no table-like ``pa_rep_q2``/``pa_rep_kq2``
    symbol.  This audit is intentionally explicit so future closed binaries
    that add a quadratic table fail the tests instead of being silently treated
    as the current linear parity path.
    """

    parameter_symbols = discover_parameter_table_symbols(symbols)
    checked_candidates = sorted(REPULSION_QUADRATIC_CHARGE_SYMBOL_CANDIDATES)
    exact_hits = [
        name for name in checked_candidates if name in parameter_symbols or name in symbols
    ]

    broad_hits = []
    for name in parameter_symbols:
        lowered = name.lower()
        if "rep" not in lowered:
            continue
        if any(token in lowered for token in ("q2", "kq2", "q_2", "kq_2", "qsq", "quad")):
            broad_hits.append(name)

    return {
        "expected_linear_symbol": REPULSION_LINEAR_CHARGE_SYMBOL,
        "linear_symbol_present": REPULSION_LINEAR_CHARGE_SYMBOL in symbols,
        "checked_candidates": checked_candidates,
        "quadratic_symbol_hits": sorted(set(exact_hits + broad_hits)),
    }


def verify_parameter_symbol_coverage(symbols: dict[str, Symbol]) -> None:
    discovered = discover_parameter_table_symbols(symbols)
    expected = expected_parameter_symbols()
    missing = sorted(discovered - expected)
    stale = sorted(expected - discovered)
    messages = []
    if missing:
        messages.append("unmapped parameter symbols: " + ", ".join(missing))
    if stale:
        messages.append("mapped symbols missing from archive: " + ", ".join(stale))
    if messages:
        raise ValueError("; ".join(messages))


def verify_parameter_symbol_sizes(symbols: dict[str, Symbol]) -> None:
    messages = []
    for spec in parameter_table_specs():
        symbol = symbols.get(spec.symbol)
        if symbol is None:
            continue
        if symbol.size != spec.expected_symbol_size:
            messages.append(
                f"{spec.symbol} has {symbol.size} bytes, expected {spec.expected_symbol_size}"
            )
        if spec.shape == "element" and spec.count != MAX_ELEM:
            messages.append(f"{spec.symbol} does not cover {MAX_ELEM} elements")
        if spec.shape == "element_shell" and spec.count != MAX_ELEM * MAX_SHELL:
            messages.append(
                f"{spec.symbol} does not cover {MAX_ELEM} elements x {MAX_SHELL} shells"
            )
        if spec.shape == "element_three" and spec.count != MAX_ELEM * 3:
            messages.append(f"{spec.symbol} does not cover {MAX_ELEM} elements x 3 channels")
    if messages:
        raise ValueError("; ".join(messages))


def generate(archive: Path, member: str) -> str:
    obj = read_archive_member(archive, member)
    sections = parse_elf_sections(obj)
    symbols = parse_elf_symbols(obj, sections)
    verify_parameter_symbol_coverage(symbols)
    verify_parameter_symbol_sizes(symbols)

    out: list[str] = [
        "// This file is part of tb.rs.",
        "// SPDX-License-Identifier: LGPL-3.0-or-later",
        "",
        "//! g-xTB xTB-module parameter data extracted from the Linux x86_64 archive.",
        "//!",
        f"//! Generated by `scripts/extract_gxtb_xtb_tables.py` from `{archive.relative_to(REPO_ROOT)}`",
        f"//! member `{member}`. Keep raw decompiler output separate from this module.",
        "",
        "use mctc::env::Real;",
        "",
        "pub const MAX_ELEM: usize = 103;",
        "pub const MAX_SHELL: usize = 4;",
        "",
        "/// Binary-observed ACP CN coefficient scale.",
        "///",
        "/// The g-xTB SI Eq. 80 defines an optional global CN scale `k_ACP,CN`,",
        "/// but the x86_64 `add_acp -> new_acp -> get_acp` slice passes only the",
        "/// element/channel level matrix into the ACP object. No CN-average argument",
        "/// or non-zero global scale appears on that path, so production parity uses",
        "/// the stored levels directly.",
        "pub const ACP_COEFFICIENT_CN_SCALE: Real = 0.0;",
        "",
        rust_symbol_manifest(),
        "",
    ]

    for const_name, (symbol, count, ty) in I32_TABLES.items():
        values = read_i32_array(obj, sections, symbols, symbol, count)
        if ty == "usize":
            usize_values = [int(value) for value in values]
            if count == MAX_ELEM:
                out.append(rust_scalar_array(const_name, usize_values, "usize"))
            else:
                out.append(rust_shell_array(const_name, usize_values, "usize"))
        else:
            raise AssertionError(ty)
        out.append("")

    for const_name, (symbol, count) in F64_SCALAR_TABLES.items():
        out.append(rust_scalar_array(const_name, read_f64_array(obj, sections, symbols, symbol, count), "Real"))
        out.append("")

    for const_name, (symbol, count) in F64_SHELL_TABLES.items():
        out.append(rust_shell_array(const_name, read_f64_array(obj, sections, symbols, symbol, count), "Real"))
        out.append("")

    for const_name, (symbol, count) in F64_THREE_TABLES.items():
        out.append(
            rust_three_array(
                const_name,
                read_f64_array(obj, sections, symbols, symbol, count),
            )
        )
        out.append("")

    for const_name, (symbol, count) in F64_GLOBAL_TABLES.items():
        out.append(
            rust_global_array(
                const_name,
                read_f64_array(obj, sections, symbols, symbol, count),
            )
        )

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
