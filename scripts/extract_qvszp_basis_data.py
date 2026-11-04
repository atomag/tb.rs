#!/usr/bin/env python3
"""Generate the all-element g-xTB q-vSZP basis table from ``basisq_gxtb``.

The q-vSZP basis source is open and lives in ``ref/qvSZP``.  Production Rust
should not rediscover individual element rows from tests or fixtures, so this
extractor parses the complete supported range Z=1..103 and emits a checked Rust
table constructor.
"""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BASIS = REPO_ROOT / "ref/qvSZP/q-vSZP_basis/basisq_gxtb"
DEFAULT_OUTPUT = REPO_ROOT / "crates/tb-gxtb/src/data/qvszp_basis_data.rs"

MAX_ELEM = 103
ANGULAR_LABELS = {
    "s": 0,
    "p": 1,
    "d": 2,
    "f": 3,
}


def rust_float(value: float) -> str:
    if value == 0.0:
        return "0.0"
    formatted = format(value, ".17g")
    if "." not in formatted and "e" not in formatted and "E" not in formatted:
        formatted += ".0"
    return formatted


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
        raise RuntimeError("rustfmt is required to generate q-vSZP basis data") from exc
    if result.returncode != 0:
        stderr = result.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"rustfmt failed while generating q-vSZP basis data: {stderr}")
    return result.stdout.decode("utf-8")


def parse_int(token: str, line_no: int, label: str) -> int:
    try:
        return int(token)
    except ValueError as exc:
        raise ValueError(f"q-vSZP basis line {line_no}: invalid {label} {token!r}") from exc


def parse_float(token: str, line_no: int, label: str) -> float:
    try:
        return float(token)
    except ValueError as exc:
        raise ValueError(f"q-vSZP basis line {line_no}: invalid {label} {token!r}") from exc


def parse_angular(token: str, line_no: int) -> int:
    angular = ANGULAR_LABELS.get(token.lower())
    if angular is None:
        raise ValueError(f"q-vSZP basis line {line_no}: unsupported angular label {token!r}")
    return angular


def parse_qvszp_basis(path: Path) -> list[dict[str, Any]]:
    lines = [
        (idx + 1, line.strip())
        for idx, line in enumerate(path.read_text(encoding="utf-8").splitlines())
    ]
    elements: list[dict[str, Any]] = []
    seen: set[int] = set()
    index = 0

    while index < len(lines):
        line_no, line = lines[index]
        index += 1
        if not line or "*" in line:
            continue

        fields = line.split()
        if len(fields) != 4:
            raise ValueError(
                f"q-vSZP basis line {line_no}: expected atomic number and three scaling parameters"
            )
        atomic_number = parse_int(fields[0], line_no, "atomic number")
        if not 1 <= atomic_number <= MAX_ELEM:
            raise ValueError(
                f"q-vSZP basis line {line_no}: atomic number {atomic_number} outside 1..{MAX_ELEM}"
            )
        if atomic_number in seen:
            raise ValueError(f"q-vSZP basis line {line_no}: duplicate atomic number {atomic_number}")
        seen.add(atomic_number)

        shells: list[dict[str, Any]] = []
        while index < len(lines):
            shell_line_no, shell_line = lines[index]
            index += 1
            if not shell_line:
                continue
            if "*" in shell_line:
                break

            shell_fields = shell_line.split()
            if len(shell_fields) != 2:
                raise ValueError(
                    f"q-vSZP basis line {shell_line_no}: expected primitive count and angular label"
                )
            primitive_count = parse_int(shell_fields[0], shell_line_no, "primitive count")
            if primitive_count <= 0:
                raise ValueError(
                    f"q-vSZP basis line {shell_line_no}: primitive count must be positive"
                )
            angular = parse_angular(shell_fields[1], shell_line_no)
            primitives: list[dict[str, float]] = []
            for primitive_index in range(primitive_count):
                if index >= len(lines):
                    raise ValueError(
                        f"q-vSZP basis line {shell_line_no}: shell ended early while reading primitive {primitive_index}"
                    )
                primitive_line_no, primitive_line = lines[index]
                index += 1
                if "*" in primitive_line:
                    raise ValueError(
                        f"q-vSZP basis line {primitive_line_no}: shell ended before all primitives were read"
                    )
                primitive_fields = primitive_line.split()
                if len(primitive_fields) not in (2, 3):
                    raise ValueError(
                        f"q-vSZP basis line {primitive_line_no}: expected exponent, coefficient, and optional charge coefficient"
                    )
                exponent = parse_float(primitive_fields[0], primitive_line_no, "exponent")
                coefficient = parse_float(primitive_fields[1], primitive_line_no, "coefficient")
                charge_coefficient = (
                    parse_float(
                        primitive_fields[2],
                        primitive_line_no,
                        "charge coefficient",
                    )
                    if len(primitive_fields) == 3
                    else 0.0
                )
                if exponent <= 0.0:
                    raise ValueError(
                        f"q-vSZP basis line {primitive_line_no}: exponent must be positive"
                    )
                primitives.append(
                    {
                        "exponent": exponent,
                        "coefficient": coefficient,
                        "charge_coefficient": charge_coefficient,
                    }
                )
            shells.append({"angular": angular, "primitives": primitives})

        if not shells:
            raise ValueError(f"q-vSZP basis for atomic number {atomic_number} has no shells")
        elements.append(
            {
                "atomic_number": atomic_number,
                "scaling": {
                    "sqrt_cn": parse_float(fields[1], line_no, "sqrt(CN) scaling parameter"),
                    "charge_squared": parse_float(fields[2], line_no, "q^2 scaling parameter"),
                    "cn_charge": parse_float(fields[3], line_no, "CN*q scaling parameter"),
                },
                "shells": shells,
            }
        )

    atomic_numbers = [element["atomic_number"] for element in elements]
    expected = list(range(1, MAX_ELEM + 1))
    if atomic_numbers != expected:
        missing = sorted(set(expected) - set(atomic_numbers))
        raise ValueError(
            "q-vSZP basis file does not cover the exact supported element range "
            f"1..{MAX_ELEM}; missing={missing}, observed={atomic_numbers}"
        )
    return elements


def basis_shell_count(table: list[dict[str, Any]]) -> int:
    return sum(len(element["shells"]) for element in table)


def basis_primitive_count(table: list[dict[str, Any]]) -> int:
    return sum(
        len(shell["primitives"])
        for element in table
        for shell in element["shells"]
    )


def render_basis(table: list[dict[str, Any]]) -> str:
    lines = [
        "/// Construct the canonical owned basis once per preparation; callers move this vector.",
        "pub fn basis_elements() -> Vec<QvszpElementBasis> {",
        "    vec![",
    ]
    for element in table:
        scaling = element["scaling"]
        lines.extend(
            [
                "            QvszpElementBasis {",
                f"                atomic_number: {element['atomic_number']},",
                "                scaling: QvszpStandaloneScalingParameters {",
                f"                    sqrt_cn: {rust_float(scaling['sqrt_cn'])},",
                f"                    charge_squared: {rust_float(scaling['charge_squared'])},",
                f"                    cn_charge: {rust_float(scaling['cn_charge'])},",
                "                },",
                "                shells: vec![",
            ]
        )
        for shell in element["shells"]:
            lines.extend(
                [
                    "                    QvszpShell {",
                    f"                        angular: {shell['angular']},",
                    "                        primitives: vec![",
                ]
            )
            for primitive in shell["primitives"]:
                lines.extend(
                    [
                        "                            QvszpPrimitive {",
                        f"                                exponent: {rust_float(primitive['exponent'])},",
                        f"                                coefficient: {rust_float(primitive['coefficient'])},",
                        f"                                charge_coefficient: {rust_float(primitive['charge_coefficient'])},",
                        "                            },",
                    ]
                )
            lines.extend(["                        ],", "                    },"])
        lines.extend(["                ],", "            },"])
    lines.extend(["    ]", "}"])
    return "\n".join(lines)


def generate(basis: Path) -> str:
    table = parse_qvszp_basis(basis)
    out = [
        "// This file is part of tb.rs.",
        "// SPDX-License-Identifier: LGPL-3.0-or-later",
        "",
        "//! g-xTB q-vSZP basis data extracted from the open q-vSZP basis source.",
        "//!",
        f"//! Generated by `scripts/extract_qvszp_basis_data.py` from `{basis.relative_to(REPO_ROOT)}`.",
        f"//! The table covers all supported g-xTB elements Z=1..{MAX_ELEM}.",
        "",
        "use crate::qvszp::{",
        "    QvszpElementBasis, QvszpPrimitive, QvszpShell, QvszpStandaloneScalingParameters,",
        "};",
        "",
        "pub const MAX_ELEM: usize = 103;",
        f"pub const BASIS_SHELLS: usize = {basis_shell_count(table)};",
        f"pub const BASIS_PRIMITIVES: usize = {basis_primitive_count(table)};",
        "",
        render_basis(table),
        "",
    ]
    return rustfmt_module("\n".join(out))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--basis", type=Path, default=DEFAULT_BASIS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    content = generate(args.basis.resolve())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(content, encoding="utf-8")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
