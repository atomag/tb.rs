#!/usr/bin/env python3
"""Report all-element coverage for g-xTB generated table families.

This is a host-side guard for extraction work.  Each entry delegates to the
specific extractor that owns the table format, then reports whether that family
covers the closed g-xTB supported range Z=1..103.  It intentionally does not
feed production Rust directly.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = REPO_ROOT / "scripts"
SUPPORTED_MAX_ELEM = 103
DEFAULT_VALUE_CACHE = REPO_ROOT / "tmp" / "gxtb_tables" / "all_element_tables.json"


def load_sibling_module(name: str):
    path = SCRIPT_DIR / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"could not load sibling script {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def relative(path: Path) -> str:
    return str(path.resolve().relative_to(REPO_ROOT))


def table_record(
    name: str,
    shape: str,
    total_values: int,
    *,
    symbol: str | None = None,
    elements: int | None = SUPPORTED_MAX_ELEM,
    **extra: Any,
) -> dict[str, Any]:
    record: dict[str, Any] = {
        "name": name,
        "shape": shape,
        "total_values": total_values,
    }
    if symbol is not None:
        record["symbol"] = symbol
    if elements is not None:
        record["elements"] = elements
    record.update(extra)
    return record


def chunked(values: list[Any] | tuple[Any, ...], width: int) -> list[list[Any]]:
    if len(values) % width != 0:
        raise ValueError(f"cannot reshape {len(values)} values into rows of {width}")
    return [list(values[start : start + width]) for start in range(0, len(values), width)]


def shaped_values(values: list[Any] | tuple[Any, ...], shape: str) -> list[Any]:
    if shape == "element_shell":
        return chunked(values, 4)
    if shape == "element_three":
        return chunked(values, 3)
    if shape in {"element", "global_shell", "element_pair_upper"}:
        return list(values)
    raise ValueError(f"unsupported table shape for value cache: {shape}")


def xtb_module_entry() -> dict[str, Any]:
    module = load_sibling_module("extract_gxtb_xtb_tables")
    obj = module.read_archive_member(module.DEFAULT_ARCHIVE, module.DEFAULT_MEMBER)
    sections = module.parse_elf_sections(obj)
    symbols = module.parse_elf_symbols(obj, sections)
    module.verify_parameter_symbol_coverage(symbols)
    module.verify_parameter_symbol_sizes(symbols)

    specs = module.parameter_table_specs()
    if module.MAX_ELEM != SUPPORTED_MAX_ELEM:
        raise ValueError(f"xTB-module MAX_ELEM is {module.MAX_ELEM}, expected {SUPPORTED_MAX_ELEM}")
    if any(spec.element_extent not in (None, SUPPORTED_MAX_ELEM) for spec in specs):
        raise ValueError("xTB-module contains an element table with the wrong extent")
    tables = [
        table_record(
            spec.const_name,
            spec.shape,
            spec.count,
            symbol=spec.symbol,
            elements=spec.element_extent,
            value_type=spec.value_type,
        )
        for spec in specs
    ]

    return {
        "family": "xtb-module",
        "source": f"{relative(module.DEFAULT_ARCHIVE)}:{module.DEFAULT_MEMBER}",
        "supported_elements": module.MAX_ELEM,
        "table_count": len(tables),
        "tables": tables,
        "repulsion_charge_law": module.audit_repulsion_quadratic_charge_symbols(symbols),
        "symbols": len(module.expected_parameter_symbols()),
    }


def xtb_module_value_entry() -> dict[str, Any]:
    module = load_sibling_module("extract_gxtb_xtb_tables")
    obj = module.read_archive_member(module.DEFAULT_ARCHIVE, module.DEFAULT_MEMBER)
    sections = module.parse_elf_sections(obj)
    symbols = module.parse_elf_symbols(obj, sections)
    module.verify_parameter_symbol_coverage(symbols)
    module.verify_parameter_symbol_sizes(symbols)

    table_records = []
    for spec in module.parameter_table_specs():
        if spec.value_type == "i32":
            raw_values = module.read_i32_array(obj, sections, symbols, spec.symbol, spec.count)
        elif spec.value_type == "f64":
            raw_values = module.read_f64_array(obj, sections, symbols, spec.symbol, spec.count)
        else:
            raise ValueError(f"unsupported xTB table value type {spec.value_type}")
        table_records.append(
            table_record(
                spec.const_name,
                spec.shape,
                spec.count,
                symbol=spec.symbol,
                elements=spec.element_extent,
                value_type=spec.value_type,
                values=shaped_values(raw_values, spec.shape),
            )
        )

    return {
        "family": "xtb-module",
        "source": f"{relative(module.DEFAULT_ARCHIVE)}:{module.DEFAULT_MEMBER}",
        "supported_elements": module.MAX_ELEM,
        "table_count": len(table_records),
        "tables": table_records,
        "repulsion_charge_law": module.audit_repulsion_quadratic_charge_symbols(symbols),
        "symbols": len(module.expected_parameter_symbols()),
    }


def repulsion_entry() -> dict[str, Any]:
    module = load_sibling_module("extract_gxtb_repulsion_tables")
    tables = module.extract_x64_tables(
        module.DEFAULT_ARCHIVE.resolve(),
        module.DEFAULT_XTB_MEMBER,
        module.DEFAULT_VDW_MEMBER,
    )
    if module.MAX_ELEM != SUPPORTED_MAX_ELEM:
        raise ValueError(f"repulsion MAX_ELEM is {module.MAX_ELEM}, expected {SUPPORTED_MAX_ELEM}")
    for name, _symbol in module.ELEMENT_TABLES:
        _source, values = tables[name]
        if len(values) != SUPPORTED_MAX_ELEM:
            raise ValueError(f"repulsion table {name} has {len(values)} values")
    _source, pair_values = tables["VDW_RAD_PAIR"]
    if len(pair_values) != module.MAX_ELEM_PAIR:
        raise ValueError(f"repulsion VDW_RAD_PAIR has {len(pair_values)} values")
    table_records = [
        table_record(name, "element", len(tables[name][1]), symbol=symbol)
        for name, symbol in module.ELEMENT_TABLES
    ]
    table_records.append(
        table_record(
            "VDW_RAD_PAIR",
            "element_pair_upper",
            len(pair_values),
            symbol=module.VDW_RAD_PAIR_SYMBOL,
        )
    )

    return {
        "family": "repulsion",
        "source": (
            f"{relative(module.DEFAULT_ARCHIVE)}:"
            f"{module.DEFAULT_XTB_MEMBER},{module.DEFAULT_VDW_MEMBER}"
        ),
        "supported_elements": module.MAX_ELEM,
        "table_count": len(table_records),
        "tables": table_records,
        "pair_table_values": module.MAX_ELEM_PAIR,
    }


def repulsion_value_entry() -> dict[str, Any]:
    module = load_sibling_module("extract_gxtb_repulsion_tables")
    tables = module.extract_x64_tables(
        module.DEFAULT_ARCHIVE.resolve(),
        module.DEFAULT_XTB_MEMBER,
        module.DEFAULT_VDW_MEMBER,
    )
    table_records = []
    for name, symbol in module.ELEMENT_TABLES:
        _source, values = tables[name]
        if len(values) != SUPPORTED_MAX_ELEM:
            raise ValueError(f"repulsion table {name} has {len(values)} values")
        table_records.append(
            table_record(
                name,
                "element",
                len(values),
                symbol=symbol,
                values=list(values),
            )
        )

    _source, pair_values = tables["VDW_RAD_PAIR"]
    if len(pair_values) != module.MAX_ELEM_PAIR:
        raise ValueError(f"repulsion VDW_RAD_PAIR has {len(pair_values)} values")
    table_records.append(
        table_record(
            "VDW_RAD_PAIR",
            "element_pair_upper",
            len(pair_values),
            symbol=module.VDW_RAD_PAIR_SYMBOL,
            elements=None,
            values=list(pair_values),
        )
    )

    return {
        "family": "repulsion",
        "source": (
            f"{relative(module.DEFAULT_ARCHIVE)}:"
            f"{module.DEFAULT_XTB_MEMBER},{module.DEFAULT_VDW_MEMBER}"
        ),
        "supported_elements": module.MAX_ELEM,
        "table_count": len(table_records),
        "tables": table_records,
        "pair_table_values": module.MAX_ELEM_PAIR,
    }


def closed_eeqbc2025_entry() -> dict[str, Any]:
    module = load_sibling_module("extract_gxtb_eeqbc_params")
    payload = json.loads(module.DEFAULT_JSON_OUT.read_text(encoding="utf-8"))
    module.validate_extracted_arrays(payload["arrays"], module.SUPPORTED_MAX_ELEM)
    if module.SUPPORTED_MAX_ELEM != SUPPORTED_MAX_ELEM:
        raise ValueError(
            f"closed EEQBC2025 max element is {module.SUPPORTED_MAX_ELEM}, "
            f"expected {SUPPORTED_MAX_ELEM}"
        )
    tables = [
        table_record(
            const_name,
            "element",
            len(payload["arrays"][array_name]),
            symbol=module.PARAM_SYMBOLS[array_name],
        )
        for const_name, array_name in module.RUST_ARRAYS
    ]

    return {
        "family": "closed-eeqbc2025",
        "source": f"{relative(module.DEFAULT_XTB)} helpers cached in {relative(module.DEFAULT_JSON_OUT)}",
        "supported_elements": module.SUPPORTED_MAX_ELEM,
        "table_count": len(tables),
        "tables": tables,
    }


def closed_eeqbc2025_value_entry() -> dict[str, Any]:
    module = load_sibling_module("extract_gxtb_eeqbc_params")
    payload = json.loads(module.DEFAULT_JSON_OUT.read_text(encoding="utf-8"))
    module.validate_extracted_arrays(payload["arrays"], module.SUPPORTED_MAX_ELEM)
    tables = [
        table_record(
            const_name,
            "element",
            len(payload["arrays"][array_name]),
            symbol=module.PARAM_SYMBOLS[array_name],
            values=list(payload["arrays"][array_name]),
        )
        for const_name, array_name in module.RUST_ARRAYS
    ]

    return {
        "family": "closed-eeqbc2025",
        "source": f"{relative(module.DEFAULT_XTB)} helpers cached in {relative(module.DEFAULT_JSON_OUT)}",
        "supported_elements": module.SUPPORTED_MAX_ELEM,
        "table_count": len(tables),
        "tables": tables,
    }


def d4s_rev_entry() -> dict[str, Any]:
    module = load_sibling_module("extract_gxtb_d4srev_tables")
    entry = module.coverage_entry()
    if entry["supported_elements"] != SUPPORTED_MAX_ELEM:
        raise ValueError(
            f"D4S-rev supported element count is {entry['supported_elements']}, "
            f"expected {SUPPORTED_MAX_ELEM}"
        )
    return entry


def d4s_rev_value_entry() -> dict[str, Any]:
    module = load_sibling_module("extract_gxtb_d4srev_tables")
    entry = module.value_entry()
    if entry["supported_elements"] != SUPPORTED_MAX_ELEM:
        raise ValueError(
            f"D4S-rev supported element count is {entry['supported_elements']}, "
            f"expected {SUPPORTED_MAX_ELEM}"
        )
    return entry


def open_eeqbc2025_entry() -> dict[str, Any]:
    module = load_sibling_module("extract_eeqbc2025_multicharge_params")
    text = module.EEQBC_SOURCE.read_text(encoding="utf-8")
    tables = []
    for rust_name, fortran_name in module.EEQBC_ARRAYS.items():
        values = module.parse_eeqbc_array(text, fortran_name)
        if len(values) != SUPPORTED_MAX_ELEM:
            raise ValueError(f"open EEQBC2025 table {rust_name} has {len(values)} values")
        tables.append(
            table_record(
                rust_name,
                "element",
                len(values),
                symbol=fortran_name,
            )
        )

    return {
        "family": "open-eeqbc2025",
        "source": relative(module.EEQBC_SOURCE),
        "supported_elements": SUPPORTED_MAX_ELEM,
        "table_count": len(tables),
        "tables": tables,
    }


def open_eeqbc2025_value_entry() -> dict[str, Any]:
    module = load_sibling_module("extract_eeqbc2025_multicharge_params")
    text = module.EEQBC_SOURCE.read_text(encoding="utf-8")
    tables = []
    for rust_name, fortran_name in module.EEQBC_ARRAYS.items():
        values = module.parse_eeqbc_array(text, fortran_name)
        if len(values) != SUPPORTED_MAX_ELEM:
            raise ValueError(f"open EEQBC2025 table {rust_name} has {len(values)} values")
        tables.append(
            table_record(
                rust_name,
                "element",
                len(values),
                symbol=fortran_name,
                values=list(values),
            )
        )

    return {
        "family": "open-eeqbc2025",
        "source": relative(module.EEQBC_SOURCE),
        "supported_elements": SUPPORTED_MAX_ELEM,
        "table_count": len(tables),
        "tables": tables,
    }


def qvszp_effective_charge_entry() -> dict[str, Any]:
    module = load_sibling_module("extract_qvszp_param_data")
    arrays = module.parse_basis_header_parameters(module.DEFAULT_BASIS)
    if module.MAX_ELEM != SUPPORTED_MAX_ELEM:
        raise ValueError(f"q-vSZP MAX_ELEM is {module.MAX_ELEM}, expected {SUPPORTED_MAX_ELEM}")
    for index, values in enumerate(arrays, start=1):
        if len(values) != SUPPORTED_MAX_ELEM:
            raise ValueError(f"q-vSZP header table {index} has {len(values)} values")
    tables = [
        table_record("QVSZP_K0", "element", SUPPORTED_MAX_ELEM, symbol="implicit unity"),
        *[
            table_record(name, "element", len(values), symbol="basisq_gxtb header")
            for name, values in zip(("QVSZP_K1", "QVSZP_K2", "QVSZP_K3"), arrays)
        ],
    ]

    return {
        "family": "q-vszp-effective-charge",
        "source": relative(module.DEFAULT_BASIS),
        "supported_elements": module.MAX_ELEM,
        "table_count": len(tables),
        "tables": tables,
    }


def qvszp_effective_charge_value_entry() -> dict[str, Any]:
    module = load_sibling_module("extract_qvszp_param_data")
    k1, k2, k3 = module.parse_basis_header_parameters(module.DEFAULT_BASIS)
    arrays = {
        "QVSZP_K0": [1.0] * SUPPORTED_MAX_ELEM,
        "QVSZP_K1": k1,
        "QVSZP_K2": k2,
        "QVSZP_K3": k3,
    }
    tables = [
        table_record(
            name,
            "element",
            len(values),
            symbol="implicit unity" if name == "QVSZP_K0" else "basisq_gxtb header",
            values=list(values),
        )
        for name, values in arrays.items()
    ]

    return {
        "family": "q-vszp-effective-charge",
        "source": relative(module.DEFAULT_BASIS),
        "supported_elements": module.MAX_ELEM,
        "table_count": len(tables),
        "tables": tables,
    }


def qvszp_basis_entry() -> dict[str, Any]:
    module = load_sibling_module("extract_qvszp_basis_data")
    table = module.parse_qvszp_basis(module.DEFAULT_BASIS)
    if module.MAX_ELEM != SUPPORTED_MAX_ELEM:
        raise ValueError(f"q-vSZP basis MAX_ELEM is {module.MAX_ELEM}, expected {SUPPORTED_MAX_ELEM}")
    if len(table) != SUPPORTED_MAX_ELEM:
        raise ValueError(f"q-vSZP basis table has {len(table)} elements")
    table_records = [
        table_record(
            "QVSZP_BASIS",
            "element_basis",
            len(table),
            symbol="basisq_gxtb",
            basis_shells=module.basis_shell_count(table),
            basis_primitives=module.basis_primitive_count(table),
        )
    ]

    return {
        "family": "q-vszp-basis",
        "source": relative(module.DEFAULT_BASIS),
        "supported_elements": module.MAX_ELEM,
        "table_count": len(table_records),
        "tables": table_records,
        "basis_shells": module.basis_shell_count(table),
        "basis_primitives": module.basis_primitive_count(table),
    }


def qvszp_basis_value_entry() -> dict[str, Any]:
    module = load_sibling_module("extract_qvszp_basis_data")
    table = module.parse_qvszp_basis(module.DEFAULT_BASIS)
    if len(table) != SUPPORTED_MAX_ELEM:
        raise ValueError(f"q-vSZP basis table has {len(table)} elements")
    table_records = [
        table_record(
            "QVSZP_BASIS",
            "element_basis",
            len(table),
            symbol="basisq_gxtb",
            basis_shells=module.basis_shell_count(table),
            basis_primitives=module.basis_primitive_count(table),
            values=table,
        )
    ]

    return {
        "family": "q-vszp-basis",
        "source": relative(module.DEFAULT_BASIS),
        "supported_elements": module.MAX_ELEM,
        "table_count": len(table_records),
        "tables": table_records,
        "basis_shells": module.basis_shell_count(table),
        "basis_primitives": module.basis_primitive_count(table),
    }


def one_center_exchange_entry() -> dict[str, Any]:
    module = load_sibling_module("extract_gxtb_onecxints_data")
    obj = module.read_archive_member(module.DEFAULT_ARCHIVE, module.DEFAULT_MEMBER)
    sections = module.parse_elf_sections(obj)
    symbols = module.parse_elf_symbols(obj, sections)
    module.validate_symbol_sizes(symbols)
    if module.MAX_ELEM != SUPPORTED_MAX_ELEM:
        raise ValueError(
            f"one-center exchange MAX_ELEM is {module.MAX_ELEM}, expected {SUPPORTED_MAX_ELEM}"
        )
    tables = [
        table_record(
            "ONECENTER_EXCHANGE_INTEGRALS",
            "element_channel",
            module.MAX_ELEM * module.N_CHANNELS,
            symbol=module.ONECENTER_SYMBOL,
            channels=module.N_CHANNELS,
        )
    ]

    return {
        "family": "one-center-exchange",
        "source": f"{relative(module.DEFAULT_ARCHIVE)}:{module.DEFAULT_MEMBER}",
        "supported_elements": module.MAX_ELEM,
        "table_count": len(tables),
        "tables": tables,
        "channels": module.N_CHANNELS,
    }


def one_center_exchange_value_entry() -> dict[str, Any]:
    module = load_sibling_module("extract_gxtb_onecxints_data")
    obj = module.read_archive_member(module.DEFAULT_ARCHIVE, module.DEFAULT_MEMBER)
    sections = module.parse_elf_sections(obj)
    symbols = module.parse_elf_symbols(obj, sections)
    module.validate_symbol_sizes(symbols)
    values = module.read_f64_array(
        obj,
        sections,
        symbols,
        module.ONECENTER_SYMBOL,
        module.MAX_ELEM * module.N_CHANNELS,
    )
    table_records = [
        table_record(
            "ONECENTER_EXCHANGE_INTEGRALS",
            "element_channel",
            len(values),
            symbol=module.ONECENTER_SYMBOL,
            channels=module.N_CHANNELS,
            values=chunked(values, module.N_CHANNELS),
        )
    ]

    return {
        "family": "one-center-exchange",
        "source": f"{relative(module.DEFAULT_ARCHIVE)}:{module.DEFAULT_MEMBER}",
        "supported_elements": module.MAX_ELEM,
        "table_count": len(table_records),
        "tables": table_records,
        "channels": module.N_CHANNELS,
    }


def spin_polarization_entry() -> dict[str, Any]:
    module = load_sibling_module("extract_gxtb_spin_data")
    obj = module.read_archive_member(module.DEFAULT_ARCHIVE, module.DEFAULT_MEMBER)
    sections = module.parse_elf_sections(obj)
    symbols = module.parse_elf_symbols(obj, sections)
    module.validate_symbol_sizes(symbols)
    if module.MAX_ELEM != SUPPORTED_MAX_ELEM:
        raise ValueError(
            f"spin-polarization MAX_ELEM is {module.MAX_ELEM}, expected {SUPPORTED_MAX_ELEM}"
        )
    tables = [
        table_record(
            "SPIN_CONSTANTS_WB97MV",
            "element_channel",
            module.MAX_ELEM * module.N_CHANNELS,
            symbol=module.SPIN_CONSTANTS_SYMBOL,
            channels=module.N_CHANNELS,
        )
    ]

    return {
        "family": "spin-polarization",
        "source": f"{relative(module.DEFAULT_ARCHIVE)}:{module.DEFAULT_MEMBER}",
        "supported_elements": module.MAX_ELEM,
        "table_count": len(tables),
        "tables": tables,
        "channels": module.N_CHANNELS,
    }


def spin_polarization_value_entry() -> dict[str, Any]:
    module = load_sibling_module("extract_gxtb_spin_data")
    obj = module.read_archive_member(module.DEFAULT_ARCHIVE, module.DEFAULT_MEMBER)
    sections = module.parse_elf_sections(obj)
    symbols = module.parse_elf_symbols(obj, sections)
    module.validate_symbol_sizes(symbols)
    values = module.read_f64_array(
        obj,
        sections,
        symbols,
        module.SPIN_CONSTANTS_SYMBOL,
        module.MAX_ELEM * module.N_CHANNELS,
    )
    table_records = [
        table_record(
            "SPIN_CONSTANTS_WB97MV",
            "element_channel",
            len(values),
            symbol=module.SPIN_CONSTANTS_SYMBOL,
            channels=module.N_CHANNELS,
            values=chunked(values, module.N_CHANNELS),
        )
    ]

    return {
        "family": "spin-polarization",
        "source": f"{relative(module.DEFAULT_ARCHIVE)}:{module.DEFAULT_MEMBER}",
        "supported_elements": module.MAX_ELEM,
        "table_count": len(table_records),
        "tables": table_records,
        "channels": module.N_CHANNELS,
    }


def coverage_manifest() -> list[dict[str, Any]]:
    entries = [
        closed_eeqbc2025_entry(),
        d4s_rev_entry(),
        one_center_exchange_entry(),
        open_eeqbc2025_entry(),
        qvszp_basis_entry(),
        qvszp_effective_charge_entry(),
        repulsion_entry(),
        spin_polarization_entry(),
        xtb_module_entry(),
    ]
    return sorted(entries, key=lambda entry: entry["family"])


def all_element_value_cache() -> dict[str, Any]:
    entries = [
        closed_eeqbc2025_value_entry(),
        d4s_rev_value_entry(),
        one_center_exchange_value_entry(),
        open_eeqbc2025_value_entry(),
        qvszp_basis_value_entry(),
        qvszp_effective_charge_value_entry(),
        repulsion_value_entry(),
        spin_polarization_value_entry(),
        xtb_module_value_entry(),
    ]
    return {
        "supported_elements": SUPPORTED_MAX_ELEM,
        "families": sorted(entries, key=lambda entry: entry["family"]),
    }


def write_all_element_value_cache(output: Path = DEFAULT_VALUE_CACHE) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(all_element_value_cache(), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--values-out",
        type=Path,
        help=(
            "Write a reusable JSON cache with the actual values for every "
            "currently recovered all-element g-xTB table."
        ),
    )
    args = parser.parse_args()

    print(json.dumps(coverage_manifest(), indent=2, sort_keys=True))
    if args.values_out is not None:
        write_all_element_value_cache(args.values_out)


if __name__ == "__main__":
    main()
