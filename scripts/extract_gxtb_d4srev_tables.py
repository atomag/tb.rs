#!/usr/bin/env python3
"""Extract all-element D4S-rev tables used by closed g-xTB.

The g-xTB SI Sec. 1.17 defines self-consistent DFT-revD4 as a modified D4S
dispersion model.  The closed x86_64 archive carries distinct ``d4srev`` model
and reference objects, so table work must not silently reuse standard D4S data.
This host-side extractor validates the full object symbols and materializes the
g-xTB supported subset Z=1..103 for review/cache use.
"""

from __future__ import annotations

import importlib.util
import struct
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ARCHIVE = REPO_ROOT / "ref/xtb-gxtb/gxtb_x64/lib/libxtb.a"

SUPPORTED_MAX_ELEM = 103
DFTD4_MAX_ELEM = 118
MAX_REF = 7
N_FREQ = 23
N_SEC = 17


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


@dataclass(frozen=True)
class D4SRevTableSpec:
    name: str
    member: str
    symbol: str
    value_type: str
    shape: str
    full_count: int
    total_values: int
    elements: int | None = SUPPORTED_MAX_ELEM
    refs: int | None = None
    frequencies: int | None = None
    sections: int | None = None

    @property
    def expected_symbol_size(self) -> int:
        if self.value_type == "i32":
            return self.full_count * 4
        if self.value_type == "f64":
            return self.full_count * 8
        raise ValueError(f"unsupported value type {self.value_type}")


REFERENCE_MEMBER = "src_dftd4_model_reference_d4srev.f90.o"
TANH_MEMBER = "src_dftd4_data_tanh.f90.o"
COVRAD_MEMBER = "src_dftd4_data_covrad.f90.o"
R4R2_MEMBER = "src_dftd4_data_r4r2.f90.o"
WFPAIR_MEMBER = "src_dftd4_data_wfpair.f90.o"
HARDNESS_MEMBER = "src_dftd4_data_hardness.f90.o"
ZEFF_MEMBER = "src_dftd4_data_zeff.f90.o"
EN_MEMBER = "src_dftd4_data_en.f90.o"


def table_specs() -> list[D4SRevTableSpec]:
    ref_prefix = "dftd4_model_reference_d4srev_mp_"
    specs = [
        D4SRevTableSpec(
            "REFN",
            REFERENCE_MEMBER,
            ref_prefix + "refn_",
            "i32",
            "element",
            DFTD4_MAX_ELEM,
            SUPPORTED_MAX_ELEM,
        )
    ]
    for name in (
        "REFQ",
        "REFH",
        "CLSQ",
        "CLSH",
        "HCOUNT",
        "ASCALE",
        "REFCOVCN",
        "REFCN",
        "GXTBH",
        "GXTBQ",
    ):
        specs.append(
            D4SRevTableSpec(
                name,
                REFERENCE_MEMBER,
                ref_prefix + name.lower() + "_",
                "f64",
                "element_ref",
                DFTD4_MAX_ELEM * MAX_REF,
                SUPPORTED_MAX_ELEM,
                refs=MAX_REF,
            )
        )
    specs.append(
        D4SRevTableSpec(
            "REFSYS",
            REFERENCE_MEMBER,
            ref_prefix + "refsys_",
            "i32",
            "element_ref",
            DFTD4_MAX_ELEM * MAX_REF,
            SUPPORTED_MAX_ELEM,
            refs=MAX_REF,
        )
    )
    specs.append(
        D4SRevTableSpec(
            "ALPHAIW",
            REFERENCE_MEMBER,
            ref_prefix + "alphaiw_",
            "f64",
            "element_ref_freq",
            DFTD4_MAX_ELEM * MAX_REF * N_FREQ,
            SUPPORTED_MAX_ELEM,
            refs=MAX_REF,
            frequencies=N_FREQ,
        )
    )
    for name in ("SECQ", "SSCALE", "SECCN", "SECCND3"):
        specs.append(
            D4SRevTableSpec(
                name,
                REFERENCE_MEMBER,
                ref_prefix + name.lower() + "_",
                "f64",
                "section",
                N_SEC,
                N_SEC,
                elements=None,
                sections=N_SEC,
            )
        )
    specs.append(
        D4SRevTableSpec(
            "SECAIW",
            REFERENCE_MEMBER,
            ref_prefix + "secaiw_",
            "f64",
            "section_freq",
            N_SEC * N_FREQ,
            N_SEC,
            elements=None,
            frequencies=N_FREQ,
            sections=N_SEC,
        )
    )
    specs.extend(
        [
            D4SRevTableSpec(
                "TANH_PARAMS",
                TANH_MEMBER,
                "dftd4_data_tanh_mp_tanh_params_",
                "f64",
                "element_four",
                DFTD4_MAX_ELEM * 4,
                SUPPORTED_MAX_ELEM,
            ),
            D4SRevTableSpec(
                "COVALENT_RAD_2009",
                COVRAD_MEMBER,
                "dftd4_data_covrad_mp_covalent_rad_2009_",
                "f64",
                "element",
                DFTD4_MAX_ELEM,
                SUPPORTED_MAX_ELEM,
            ),
            D4SRevTableSpec(
                "COVALENT_RAD_D3",
                COVRAD_MEMBER,
                "dftd4_data_covrad_mp_covalent_rad_d3_",
                "f64",
                "element",
                DFTD4_MAX_ELEM,
                SUPPORTED_MAX_ELEM,
            ),
            D4SRevTableSpec(
                "R4_OVER_R2",
                R4R2_MEMBER,
                "dftd4_data_r4r2_mp_r4_over_r2_",
                "f64",
                "element",
                DFTD4_MAX_ELEM,
                SUPPORTED_MAX_ELEM,
            ),
            D4SRevTableSpec(
                "SQRT_Z_R4_OVER_R2",
                R4R2_MEMBER,
                "dftd4_data_r4r2_mp_sqrt_z_r4_over_r2_",
                "f64",
                "element",
                DFTD4_MAX_ELEM,
                SUPPORTED_MAX_ELEM,
            ),
            D4SRevTableSpec(
                "WEIGHT_FACTORS",
                WFPAIR_MEMBER,
                "dftd4_data_wfpair_mp_weight_factors_",
                "f64",
                "element_matrix",
                DFTD4_MAX_ELEM * DFTD4_MAX_ELEM,
                SUPPORTED_MAX_ELEM,
            ),
            D4SRevTableSpec(
                "CHEMICAL_HARDNESS",
                HARDNESS_MEMBER,
                "dftd4_data_hardness_mp_chemical_hardness_",
                "f64",
                "element",
                DFTD4_MAX_ELEM,
                SUPPORTED_MAX_ELEM,
            ),
            D4SRevTableSpec(
                "EFFECTIVE_NUCLEAR_CHARGE",
                ZEFF_MEMBER,
                "dftd4_data_zeff_mp_effective_nuclear_charge_",
                "f64",
                "element",
                DFTD4_MAX_ELEM,
                SUPPORTED_MAX_ELEM,
            ),
            D4SRevTableSpec(
                "PAULING_EN",
                EN_MEMBER,
                "dftd4_data_en_mp_pauling_en_",
                "f64",
                "element",
                DFTD4_MAX_ELEM,
                SUPPORTED_MAX_ELEM,
            ),
        ]
    )
    return specs


def read_member_symbols(archive: Path, member: str) -> tuple[bytes, Any, dict[str, Any]]:
    obj = read_archive_member(archive, member)
    sections = parse_elf_sections(obj)
    symbols = parse_elf_symbols(obj, sections)
    return obj, sections, symbols


def validate_symbol_sizes(archive: Path = DEFAULT_ARCHIVE) -> None:
    grouped: dict[str, list[D4SRevTableSpec]] = {}
    for spec in table_specs():
        grouped.setdefault(spec.member, []).append(spec)

    messages: list[str] = []
    for member, specs in grouped.items():
        _obj, _sections, symbols = read_member_symbols(archive, member)
        for spec in specs:
            symbol = symbols.get(spec.symbol)
            if symbol is None:
                messages.append(f"missing {spec.symbol} in {member}")
            elif symbol.size != spec.expected_symbol_size:
                messages.append(
                    f"{spec.symbol} in {member} has {symbol.size} bytes, "
                    f"expected {spec.expected_symbol_size}"
                )
    if messages:
        raise ValueError("; ".join(messages))


def shape_values(raw: list[int] | list[float], spec: D4SRevTableSpec) -> list[Any]:
    if len(raw) != spec.full_count:
        raise ValueError(f"{spec.name} has {len(raw)} values, expected {spec.full_count}")

    if spec.shape == "element":
        return list(raw[:SUPPORTED_MAX_ELEM])

    if spec.shape == "element_ref":
        return [
            [raw[element * MAX_REF + ref] for ref in range(MAX_REF)]
            for element in range(SUPPORTED_MAX_ELEM)
        ]

    if spec.shape == "element_ref_freq":
        return [
            [
                [
                    raw[(element * MAX_REF + ref) * N_FREQ + freq]
                    for freq in range(N_FREQ)
                ]
                for ref in range(MAX_REF)
            ]
            for element in range(SUPPORTED_MAX_ELEM)
        ]

    if spec.shape == "section":
        return list(raw[:N_SEC])

    if spec.shape == "section_freq":
        return [
            [raw[section * N_FREQ + freq] for freq in range(N_FREQ)]
            for section in range(N_SEC)
        ]

    if spec.shape == "element_four":
        return [
            [raw[element * 4 + channel] for channel in range(4)]
            for element in range(SUPPORTED_MAX_ELEM)
        ]

    if spec.shape == "element_matrix":
        return [
            [
                raw[column * DFTD4_MAX_ELEM + row]
                for column in range(SUPPORTED_MAX_ELEM)
            ]
            for row in range(SUPPORTED_MAX_ELEM)
        ]

    raise ValueError(f"unsupported D4S-rev table shape {spec.shape}")


def read_raw_values(
    archive: Path, spec: D4SRevTableSpec, cache: dict[str, tuple[bytes, Any, dict[str, Any]]]
) -> list[int] | list[float]:
    if spec.member not in cache:
        cache[spec.member] = read_member_symbols(archive, spec.member)
    obj, sections, symbols = cache[spec.member]
    if spec.value_type == "i32":
        return read_i32_array(obj, sections, symbols, spec.symbol, spec.full_count)
    if spec.value_type == "f64":
        return read_f64_array(obj, sections, symbols, spec.symbol, spec.full_count)
    raise ValueError(f"unsupported D4S-rev value type {spec.value_type}")


def table_record(spec: D4SRevTableSpec, values: list[Any] | None = None) -> dict[str, Any]:
    record: dict[str, Any] = {
        "name": spec.name,
        "shape": spec.shape,
        "symbol": spec.symbol,
        "source_member": spec.member,
        "total_values": spec.total_values,
        "full_symbol_values": spec.full_count,
        "value_type": spec.value_type,
    }
    if spec.elements is not None:
        record["elements"] = spec.elements
    if spec.refs is not None:
        record["refs"] = spec.refs
    if spec.frequencies is not None:
        record["frequencies"] = spec.frequencies
    if spec.sections is not None:
        record["sections"] = spec.sections
    if values is not None:
        record["values"] = values
    return record


def coverage_entry(archive: Path = DEFAULT_ARCHIVE) -> dict[str, Any]:
    validate_symbol_sizes(archive)
    specs = table_specs()
    return {
        "family": "d4s-rev",
        "source": f"{archive.relative_to(REPO_ROOT)}:dftd4 D4S-rev members",
        "supported_elements": SUPPORTED_MAX_ELEM,
        "dftd4_symbol_elements": DFTD4_MAX_ELEM,
        "table_count": len(specs),
        "tables": [table_record(spec) for spec in specs],
    }


def value_entry(archive: Path = DEFAULT_ARCHIVE) -> dict[str, Any]:
    validate_symbol_sizes(archive)
    cache: dict[str, tuple[bytes, Any, dict[str, Any]]] = {}
    table_records = []
    for spec in table_specs():
        raw = read_raw_values(archive, spec, cache)
        table_records.append(table_record(spec, shape_values(raw, spec)))
    return {
        "family": "d4s-rev",
        "source": f"{archive.relative_to(REPO_ROOT)}:dftd4 D4S-rev members",
        "supported_elements": SUPPORTED_MAX_ELEM,
        "dftd4_symbol_elements": DFTD4_MAX_ELEM,
        "table_count": len(table_records),
        "tables": table_records,
    }


RUST_OUTPUT = REPO_ROOT / "crates/dftd4/src/model/rev_data.rs"
# f64 tables of these shapes are written as raw little-endian f64 files (row-major)
# into a directory named after the module; integer and short section tables stay text.
BINARY_SHAPES = ("element", "element_ref", "element_four", "section_freq")


def generate_rust() -> tuple[str, dict[str, bytes]]:
    """Emit the model-specific tables. D4 supplies polarizabilities and pair weights.

    Returns the module source and the `.bin` files (by file name) it includes.
    """
    dimensions = {
        "element": ["SUPPORTED_MAX_ELEM"],
        "element_ref": ["SUPPORTED_MAX_ELEM", "MAX_REF"],
        "element_four": ["SUPPORTED_MAX_ELEM", "4"],
        "section": ["N_SEC"],
        "section_freq": ["N_SEC", "N_FREQ"],
    }
    names = (
        "REFN", "REFCOVCN", "REFCN", "GXTBQ", "GXTBH", "ASCALE", "HCOUNT", "REFSYS",
        "SSCALE", "SECAIW", "SECQ", "TANH_PARAMS",
        "COVALENT_RAD_2009", "PAULING_EN", "R4_OVER_R2",
    )
    specs = {spec.name: spec for spec in table_specs()}
    lines = ["""// This file is part of dftd4 (revD4 reference data).
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Closed g-xTB DFT-revD4 tables extracted from the x86_64 `libxtb.a`.
//! Generated by `scripts/extract_gxtb_d4srev_tables.py`.
//! The large f64 tables are stored as raw little-endian f64 files (row-major)
//! in `rev_data/` and decoded at compile time.

use crate::Real;
use mctc::table;
"""]
    for name, size in (("SUPPORTED_MAX_ELEM", SUPPORTED_MAX_ELEM), ("MAX_REF", MAX_REF),
                       ("N_FREQ", N_FREQ), ("N_SEC", N_SEC)):
        lines.append(f"pub const {name}: usize = {size};")

    def literal(value):
        if isinstance(value, list):
            return "[" + ", ".join(literal(item) for item in value) + "]"
        if isinstance(value, float):
            return repr(value)
        return str(value)

    cache = {}
    bins: dict[str, bytes] = {}
    for name in names:
        spec = specs[name]
        values = shape_values(read_raw_values(DEFAULT_ARCHIVE, spec, cache), spec)
        ty = "usize" if spec.value_type == "i32" else "Real"
        for dimension in reversed(dimensions[spec.shape]):
            ty = f"[{ty}; {dimension}]"
        if spec.value_type == "f64" and spec.shape in BINARY_SHAPES:
            file = f"{name.lower()}.bin"
            flat = values if len(dimensions[spec.shape]) == 1 else [v for row in values for v in row]
            bins[file] = struct.pack(f"<{len(flat)}d", *flat)
            decode = "vector" if len(dimensions[spec.shape]) == 1 else "matrix"
            init = f'table::{decode}(include_bytes!("{RUST_OUTPUT.stem}/{file}"))'
        else:
            init = literal(values)
        lines.append(f"\npub const {name}: {ty} = {init};")
    return _xtb_tables.rustfmt_module("\n".join(lines)), bins


if __name__ == "__main__":
    source, bins = generate_rust()
    RUST_OUTPUT.write_text(source)
    bin_dir = RUST_OUTPUT.with_suffix("")
    bin_dir.mkdir(exist_ok=True)
    for file, data in bins.items():
        (bin_dir / file).write_bytes(data)
