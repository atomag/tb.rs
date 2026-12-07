#!/usr/bin/env python3
"""Extract closed g-xTB EEQBC2025 scalar tables from the ARM64 binary.

The closed binary exposes scalar helper functions for the EEQBC2025 table but
does not ship source for that parametrization.  Calling those helpers directly
from LLDB at ``main`` avoids constructing artificial molecules and keeps the
generated Rust table tied to real binary return values.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_XTB = ROOT / "ref" / "xtb-gxtb" / "gxtb_arm64_parity_test" / "bin" / "xtb"
DEFAULT_XTB_SHARE = (
    ROOT / "ref" / "xtb-gxtb" / "gxtb_arm64_parity_test" / "share" / "xtb"
)
DEFAULT_JSON_OUT = ROOT / "tmp" / "gxtb_h0_dump" / "lldb" / "gxtb_eeqbc_direct_params.json"
DEFAULT_RUST_OUT = ROOT / "crates" / "tb" / "src" / "multicharge" / "eeqbc2025_gxtb_param.rs"
SUPPORTED_MAX_ELEM = 103

PARAM_SYMBOLS = {
    "avg_cn": "___multicharge_param_eeqbc2025_MOD_get_eeqbc_avg_cn_num",
    "cap": "___multicharge_param_eeqbc2025_MOD_get_eeqbc_cap_num",
    "chi": "___multicharge_param_eeqbc2025_MOD_get_eeqbc_chi_num",
    "cov_radii": "___multicharge_param_eeqbc2025_MOD_get_eeqbc_cov_radii_num",
    "eta": "___multicharge_param_eeqbc2025_MOD_get_eeqbc_eta_num",
    "kcnchi": "___multicharge_param_eeqbc2025_MOD_get_eeqbc_kcnchi_num",
    "kqchi": "___multicharge_param_eeqbc2025_MOD_get_eeqbc_kqchi_num",
    "rad": "___multicharge_param_eeqbc2025_MOD_get_eeqbc_rad_num",
    "rvdw_scale": "___multicharge_param_eeqbc2025_MOD_get_eeqbc_rvdw_scale_num",
}

RUST_ARRAYS = [
    ("CHI", "chi"),
    ("ETA", "eta"),
    ("RAD", "rad"),
    ("KCN_CHI", "kcnchi"),
    ("KQ_CHI", "kqchi"),
    ("CAP", "cap"),
    ("COVALENT_RADII", "cov_radii"),
    ("AVG_CN", "avg_cn"),
    ("RVDW_SCALE", "rvdw_scale"),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract closed g-xTB EEQBC2025 parameter tables with LLDB."
    )
    parser.add_argument("--xtb", type=Path, default=DEFAULT_XTB)
    parser.add_argument("--xtb-share", type=Path, default=DEFAULT_XTB_SHARE)
    parser.add_argument("--json-out", type=Path, default=DEFAULT_JSON_OUT)
    parser.add_argument("--rust-out", type=Path, default=DEFAULT_RUST_OUT)
    parser.add_argument("--lldb", default="lldb")
    parser.add_argument("--nm", default="nm")
    parser.add_argument("--max-elem", type=int, default=103)
    parser.add_argument("--timeout", type=float, default=180.0)
    return parser.parse_args()


def symbol_addresses(nm: str, xtb: Path) -> dict[str, int]:
    proc = subprocess.run(
        [nm, "-gU", str(xtb)],
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    addresses: dict[str, int] = {}
    for name, symbol in PARAM_SYMBOLS.items():
        pattern = r"^([0-9a-fA-F]+) T " + re.escape(symbol) + r"$"
        match = re.search(pattern, proc.stdout, re.MULTILINE)
        if match is None:
            raise RuntimeError(f"missing EEQBC2025 helper symbol {symbol}")
        addresses[name] = int(match.group(1), 16)
    return addresses


def build_lldb_commands(xtb_share: Path, addresses: dict[str, int], max_elem: int) -> str:
    validate_supported_max_elem(max_elem)
    lines = [
        "breakpoint set --name main",
        f"settings set target.env-vars XTBPATH={xtb_share}",
        "run --version",
    ]
    for atomic_number in range(1, max_elem + 1):
        lines.append(f"expression -l c -- int $z{atomic_number} = {atomic_number}")
        for name in PARAM_SYMBOLS:
            lines.append(
                "expression -l c -- "
                f"((double (*)(int *)){hex(addresses[name])})(&$z{atomic_number})"
            )
    lines.append("quit")
    return "\n".join(lines) + "\n"


def run_lldb(args: argparse.Namespace, addresses: dict[str, int]) -> str:
    with tempfile.TemporaryDirectory(prefix="gxtb-eeqbc-direct-") as tmp:
        command_path = Path(tmp) / "commands.lldb"
        command_path.write_text(
            build_lldb_commands(args.xtb_share.resolve(), addresses, args.max_elem),
            encoding="utf-8",
        )
        proc = subprocess.run(
            [args.lldb, "-b", "-s", str(command_path), str(args.xtb.resolve())],
            check=True,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=args.timeout,
        )
    return proc.stdout


def parse_lldb_values(stdout: str, max_elem: int) -> dict[str, list[float]]:
    validate_supported_max_elem(max_elem)
    raw_values = [
        float(value)
        for value in re.findall(r"\(double\) \$\d+ = ([^\n]+)", stdout)
    ]
    expected = max_elem * len(PARAM_SYMBOLS)
    if len(raw_values) != expected:
        raise RuntimeError(f"expected {expected} helper returns, got {len(raw_values)}")

    arrays = {name: [] for name in PARAM_SYMBOLS}
    iterator = iter(raw_values)
    for _ in range(max_elem):
        for name in PARAM_SYMBOLS:
            arrays[name].append(next(iterator))
    return arrays


def validate_supported_max_elem(max_elem: int) -> None:
    if max_elem != SUPPORTED_MAX_ELEM:
        raise ValueError(
            f"g-xTB EEQBC2025 extraction must cover all {SUPPORTED_MAX_ELEM} supported elements, "
            f"got --max-elem {max_elem}"
        )


def validate_extracted_arrays(arrays: dict[str, list[float]], max_elem: int) -> None:
    validate_supported_max_elem(max_elem)
    expected_names = set(PARAM_SYMBOLS)
    names = set(arrays)
    missing = sorted(expected_names - names)
    extra = sorted(names - expected_names)
    messages = []
    if missing:
        messages.append("missing table(s): " + ", ".join(missing))
    if extra:
        messages.append("unexpected table(s): " + ", ".join(extra))
    for name in sorted(expected_names & names):
        values = arrays[name]
        if len(values) != max_elem:
            messages.append(f"{name} has {len(values)} values, expected {max_elem}")
            continue
        bad = next(
            (index for index, value in enumerate(values, start=1) if not math.isfinite(value)),
            None,
        )
        if bad is not None:
            messages.append(f"{name} has non-finite value at atomic number {bad}")
    if messages:
        raise ValueError("; ".join(messages))


def rust_float(value: float) -> str:
    """Shortest decimal that parses back to the same f64, as a Rust float literal."""
    text = repr(float(value))
    if "e" in text:
        mantissa, exponent = text.split("e")
        if "." not in mantissa:
            mantissa += ".0"
        return f"{mantissa}e{int(exponent)}"
    return text if "." in text else text + ".0"


def rust_source(arrays: dict[str, list[float]], max_elem: int) -> str:
    validate_extracted_arrays(arrays, max_elem)
    lines = [
        "// Production g-xTB EEQBC2025 parameter table for this repo.",
        "//",
        "// Generated from the closed modern `xtb --gxtb` ARM64 binary EEQBC2025 scalar",
        "// helpers (not the older standalone `ref/g-xtb/parameters/.eeq` file).",
        "// Regenerate with `python3 scripts/extract_gxtb_eeqbc_params.py`.",
        "// Shortest round-trip decimals, five elements per line (Z = 1-5, 6-10, ...).",
        "//",
        "// Ownership (2026-07 G1):",
        "// - Production default: `Eeqbc2025Parameters::gxtb_2025()` → this table.",
        "// - Open multicharge / older .eeq: `Eeqbc2025Parameters::multicharge_2025()`.",
        "// Water binary LLDB q-vSZP charges O/H ≈ −0.3334 / +0.1667 come from this table.",
        "",
        "use super::eeqbc2025::{",
        "    Eeqbc2025ElementParameters, Eeqbc2025GlobalParameters, Eeqbc2025Parameters,",
        "};",
        "use mctc::env::Real;",
        "",
        f"pub(crate) const MAX_ELEM: usize = {max_elem};",
    ]
    for const_name, array_name in RUST_ARRAYS:
        values = arrays[array_name]
        lines.extend(["", "#[rustfmt::skip]", f"pub(crate) const {const_name}: [Real; MAX_ELEM] = ["])
        for offset in range(0, len(values), 5):
            chunk = values[offset : offset + 5]
            lines.append("    " + ", ".join(rust_float(value) for value in chunk) + ",")
        lines.append("];")

    lines.extend(
        [
            "",
            "pub(crate) fn gxtb_2025_parameters() -> Eeqbc2025Parameters {",
            "    let mut elements = Vec::with_capacity(MAX_ELEM);",
            "    for index in 0..MAX_ELEM {",
            "        elements.push(Eeqbc2025ElementParameters {",
            "            hardness: ETA[index],",
            "            hardness_charge: 0.0,",
            "            radius: RAD[index],",
            "            average_coordination_number: AVG_CN[index],",
            "            electronegativity: CHI[index],",
            "            electronegativity_cn: KCN_CHI[index],",
            "            electronegativity_charge: KQ_CHI[index],",
            "            capacitance: CAP[index],",
            "            covalent_radius: COVALENT_RADII[index],",
            "            vdw_radius_scale: RVDW_SCALE[index],",
            "        });",
            "    }",
            "",
            "    Eeqbc2025Parameters {",
            "        elements,",
            "        global: Eeqbc2025GlobalParameters {",
            "            radius_cn_scale: 0.30,",
            "            bond_capacity_decay: 0.75,",
            "            coordination_cutoff: 25.0,",
            "            coordination_steepness: 2.0,",
            "            coordination_norm_exp: 0.75,",
            "        },",
            "    }",
            "}",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    args = parse_args()
    validate_supported_max_elem(args.max_elem)
    addresses = symbol_addresses(args.nm, args.xtb.resolve())
    stdout = run_lldb(args, addresses)
    arrays = parse_lldb_values(stdout, args.max_elem)
    validate_extracted_arrays(arrays, args.max_elem)

    payload = {
        "symbols": PARAM_SYMBOLS,
        "addresses": {name: hex(address) for name, address in addresses.items()},
        "arrays": arrays,
    }
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    args.rust_out.parent.mkdir(parents=True, exist_ok=True)
    args.rust_out.write_text(rust_source(arrays, args.max_elem), encoding="utf-8")
    print(f"wrote {args.json_out}")
    print(f"wrote {args.rust_out}")


if __name__ == "__main__":
    main()
