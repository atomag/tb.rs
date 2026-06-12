#!/usr/bin/env python3
"""Report all-element coverage for g-xTB generated table families.

This is a host-side guard for extraction work.  Each entry delegates to the
specific extractor that owns the table format, then reports whether that family
covers the closed g-xTB supported range Z=1..103.  It intentionally does not
feed production Rust directly.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = REPO_ROOT / "scripts"
SUPPORTED_MAX_ELEM = 103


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

    return {
        "family": "xtb-module",
        "source": f"{relative(module.DEFAULT_ARCHIVE)}:{module.DEFAULT_MEMBER}",
        "supported_elements": module.MAX_ELEM,
        "table_count": len(specs),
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

    return {
        "family": "repulsion",
        "source": (
            f"{relative(module.DEFAULT_ARCHIVE)}:"
            f"{module.DEFAULT_XTB_MEMBER},{module.DEFAULT_VDW_MEMBER}"
        ),
        "supported_elements": module.MAX_ELEM,
        "table_count": len(module.ELEMENT_TABLES) + 1,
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

    return {
        "family": "closed-eeqbc2025",
        "source": f"{relative(module.DEFAULT_XTB)} helpers cached in {relative(module.DEFAULT_JSON_OUT)}",
        "supported_elements": module.SUPPORTED_MAX_ELEM,
        "table_count": len(module.PARAM_SYMBOLS),
    }


def open_eeqbc2025_entry() -> dict[str, Any]:
    module = load_sibling_module("extract_eeqbc2025_multicharge_params")
    text = module.EEQBC_SOURCE.read_text(encoding="utf-8")
    for rust_name, fortran_name in module.EEQBC_ARRAYS.items():
        values = module.parse_eeqbc_array(text, fortran_name)
        if len(values) != SUPPORTED_MAX_ELEM:
            raise ValueError(f"open EEQBC2025 table {rust_name} has {len(values)} values")

    return {
        "family": "open-eeqbc2025",
        "source": relative(module.EEQBC_SOURCE),
        "supported_elements": SUPPORTED_MAX_ELEM,
        "table_count": len(module.EEQBC_ARRAYS),
    }


def qvszp_effective_charge_entry() -> dict[str, Any]:
    module = load_sibling_module("extract_qvszp_param_data")
    arrays = module.parse_basis_header_parameters(module.DEFAULT_BASIS)
    if module.MAX_ELEM != SUPPORTED_MAX_ELEM:
        raise ValueError(f"q-vSZP MAX_ELEM is {module.MAX_ELEM}, expected {SUPPORTED_MAX_ELEM}")
    for index, values in enumerate(arrays, start=1):
        if len(values) != SUPPORTED_MAX_ELEM:
            raise ValueError(f"q-vSZP header table {index} has {len(values)} values")

    return {
        "family": "q-vszp-effective-charge",
        "source": relative(module.DEFAULT_BASIS),
        "supported_elements": module.MAX_ELEM,
        "table_count": 4,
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

    return {
        "family": "one-center-exchange",
        "source": f"{relative(module.DEFAULT_ARCHIVE)}:{module.DEFAULT_MEMBER}",
        "supported_elements": module.MAX_ELEM,
        "table_count": 1,
        "channels": module.N_CHANNELS,
    }


def coverage_manifest() -> list[dict[str, Any]]:
    entries = [
        closed_eeqbc2025_entry(),
        one_center_exchange_entry(),
        open_eeqbc2025_entry(),
        qvszp_effective_charge_entry(),
        repulsion_entry(),
        xtb_module_entry(),
    ]
    return sorted(entries, key=lambda entry: entry["family"])


def main() -> None:
    print(json.dumps(coverage_manifest(), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
