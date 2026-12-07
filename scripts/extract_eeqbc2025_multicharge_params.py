#!/usr/bin/env python3
"""Generate Rust EEQBC2025 and pair-vdW tables from local Fortran references."""

from __future__ import annotations

import re
import struct
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
EEQBC_SOURCE = ROOT / "ref/multicharge/src/multicharge/param/eeqbc2025.f90"
VDW_SOURCE = ROOT / "ref/mctc-lib/src/mctc/data/vdwrad.f90"
EEQBC_TARGET = ROOT / "crates/tb/src/multicharge/eeqbc2025_param.rs"
VDW_TARGET = ROOT / "crates/mctc/src/data/vdw_pair.rs"
# The pair radii are stored as raw little-endian f64 values next to the module.
VDW_BIN = VDW_TARGET.with_suffix("") / "vdw_pair_radii.bin"


EEQBC_ARRAYS = {
    "CHI": "eeqbc_chi",
    "ETA": "eeqbc_eta",
    "RAD": "eeqbc_rad",
    "KCN_CHI": "eeqbc_kcnchi",
    "KQ_CHI": "eeqbc_kqchi",
    "KQ_ETA": "eeqbc_kqeta",
    "CAP": "eeqbc_cap",
    "COVALENT_RADII": "eeqbc_cov_radii",
    "AVG_CN": "eeqbc_avg_cn",
}


def parse_values(body: str) -> list[float]:
    return [
        float(match.group(0).replace("_wp", ""))
        for match in re.finditer(r"[-+]?\d+\.\d+(?:[Ee][-+]?\d+)?(?:_wp)?", body)
    ]


def parse_eeqbc_array(text: str, name: str) -> list[float]:
    pattern = rf"{name}\(max_elem\)\s*=\s*(?P<factor>0\.5_wp\s*\*)?\s*\[&(?P<body>.*?)\]\s*!"
    match = re.search(pattern, text, re.S)
    if not match:
        raise SystemExit(f"could not find {name} in {EEQBC_SOURCE}")
    factor = 0.5 if match.group("factor") else 1.0
    values = [factor * value for value in parse_values(match.group("body"))]
    if len(values) != 103:
        raise SystemExit(f"{name} has {len(values)} values, expected 103")
    return values


def parse_vdw_pair_values(text: str) -> list[float]:
    match = re.search(
        r"vdwrad\(max_elem\*\(1\+max_elem\)/2\)\s*=\s*aatoau\s*\*\s*\[\s*&(?P<body>.*?)\]",
        text,
        re.S,
    )
    if not match:
        raise SystemExit(f"could not find pair vdW table in {VDW_SOURCE}")
    values = parse_values(match.group("body"))
    expected = 103 * 104 // 2
    if len(values) != expected:
        raise SystemExit(f"vdW pair table has {len(values)} values, expected {expected}")
    return values


def rust_float(value: float) -> str:
    """Shortest decimal that parses back to the same f64, as a Rust float literal."""
    text = repr(float(value))
    if "e" in text:
        mantissa, exponent = text.split("e")
        if "." not in mantissa:
            mantissa += ".0"
        return f"{mantissa}e{int(exponent)}"
    return text if "." in text else text + ".0"


def rust_array(name: str, values: list[float], length_expr: str) -> str:
    lines = ["#[rustfmt::skip]", f"pub(crate) const {name}: [Real; {length_expr}] = ["]
    for start in range(0, len(values), 5):
        chunk = values[start : start + 5]
        lines.append("    " + ", ".join(rust_float(value) for value in chunk) + ",")
    lines.append("];")
    return "\n".join(lines)


def generate_eeqbc() -> str:
    text = EEQBC_SOURCE.read_text()
    arrays = {rust_name: parse_eeqbc_array(text, fortran_name) for rust_name, fortran_name in EEQBC_ARRAYS.items()}
    array_defs = "\n\n".join(rust_array(name, values, "MAX_ELEM") for name, values in arrays.items())
    return f"""// This file is generated from {EEQBC_SOURCE.relative_to(ROOT)}.
// Regenerate with `python3 scripts/extract_eeqbc2025_multicharge_params.py`.
// Shortest round-trip decimals, five elements per line (Z = 1-5, 6-10, ...).

use super::eeqbc2025::{{
    Eeqbc2025ElementParameters, Eeqbc2025GlobalParameters, Eeqbc2025Parameters,
}};
use mctc::env::Real;

pub(crate) const MAX_ELEM: usize = 103;

{array_defs}

pub(crate) fn multicharge_2025_parameters() -> Eeqbc2025Parameters {{
    let mut elements = Vec::with_capacity(MAX_ELEM);
    for index in 0..MAX_ELEM {{
        elements.push(Eeqbc2025ElementParameters {{
            hardness: ETA[index],
            hardness_charge: KQ_ETA[index],
            radius: RAD[index],
            average_coordination_number: AVG_CN[index],
            electronegativity: CHI[index],
            electronegativity_cn: KCN_CHI[index],
            electronegativity_charge: KQ_CHI[index],
            capacitance: CAP[index],
            covalent_radius: COVALENT_RADII[index],
            vdw_radius_scale: 1.0,
        }});
    }}

    Eeqbc2025Parameters {{
        elements,
        global: Eeqbc2025GlobalParameters {{
            radius_cn_scale: 0.14,
            bond_capacity_decay: 0.60,
            coordination_cutoff: 25.0,
            coordination_steepness: 2.0,
            coordination_norm_exp: 0.75,
        }},
    }}
}}
"""


def generate_vdw_pair() -> tuple[str, bytes]:
    """Return the module source and the `.bin` table it includes."""
    text = VDW_SOURCE.read_text()
    values = parse_vdw_pair_values(text)
    table = struct.pack(f"<{len(values)}d", *values)
    bin_path = VDW_BIN.relative_to(VDW_TARGET.parent).as_posix()
    return f"""// This file is generated from {VDW_SOURCE.relative_to(ROOT)}.
// Regenerate with `python3 scripts/extract_eeqbc2025_multicharge_params.py`.
//
// The Fortran source stores this table as `aatoau * [...]`; multicharge EEQBC
// immediately multiplies by `autoaa`, so the table holds the bracketed
// pair radii used by the bond-capacitor formula. They are stored as raw
// little-endian f64 values, packed lower triangle, in {bin_path}.

use crate::env::Real;

pub const VDW_PAIR_MAX_ELEM: usize = 103;

const VDW_PAIR_COUNT: usize = VDW_PAIR_MAX_ELEM * (VDW_PAIR_MAX_ELEM + 1) / 2;

pub const VDW_PAIR_RADII: &[Real] =
    &crate::table::vector::<VDW_PAIR_COUNT>(include_bytes!("{bin_path}"));

pub fn vdw_pair_radius(atomic_number_i: usize, atomic_number_j: usize) -> Option<Real> {{
    if atomic_number_i == 0
        || atomic_number_j == 0
        || atomic_number_i > VDW_PAIR_MAX_ELEM
        || atomic_number_j > VDW_PAIR_MAX_ELEM
    {{
        return None;
    }}
    let high = atomic_number_i.max(atomic_number_j);
    let low = atomic_number_i.min(atomic_number_j);
    let index = high * (high - 1) / 2 + low - 1;
    VDW_PAIR_RADII.get(index).copied()
}}
""", table


def main() -> None:
    EEQBC_TARGET.write_text(generate_eeqbc())
    source, table = generate_vdw_pair()
    VDW_TARGET.write_text(source)
    VDW_BIN.parent.mkdir(exist_ok=True)
    VDW_BIN.write_bytes(table)


if __name__ == "__main__":
    main()
