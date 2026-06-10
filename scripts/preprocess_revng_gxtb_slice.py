#!/usr/bin/env python3
"""Preprocess rev.ng/rizin g-xTB C into compact semantic slice reports.

The raw rev.ng C for x64 g-xTB helpers is intentionally kept under tmp/decomp.
This script extracts helper-wrapper operation traces and emits small reports that
are practical to review before manually porting formulas into safe Rust.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


HELPER_RE = re.compile(r"\bhelper_([A-Za-z0-9_]+)_wrapper\s*\(")
VAR_RE = re.compile(r"&((?:var|uStack|iStack|pcStack|piStack)_[0-9A-Za-z]+)")
SUFFIX_RE = re.compile(r"(?:sd|ss|pd|ps)$")


MNEMONIC_ALIASES = {
    "add": "add",
    "sub": "sub",
    "mul": "mul",
    "div": "div",
    "sqrt": "sqrt",
    "fma4": "fma",
    "fmadd": "fma",
    "fmsub": "fmsub",
    "fnmadd": "fnmadd",
    "fnmsub": "fnmsub",
    "mov": "mov",
    "and": "and",
    "or": "or",
    "xor": "xor",
    "min": "min",
    "max": "max",
    "cmpeq": "cmp_eq",
    "cmplt": "cmp_lt",
    "cmple": "cmp_le",
    "cmpneq": "cmp_ne",
    "cmpnlt": "cmp_nlt",
    "cmpnle": "cmp_nle",
}


@dataclass(frozen=True)
class HelperOp:
    line_no: int
    helper: str
    mnemonic: str
    variables: tuple[str, ...]
    raw: str

    def to_json(self) -> dict[str, object]:
        return {
            "line": self.line_no,
            "helper": self.helper,
            "mnemonic": self.mnemonic,
            "variables": list(self.variables),
            "raw": compact_line(self.raw, max_len=320),
        }


@dataclass(frozen=True)
class SliceReport:
    name: str
    ops: tuple[HelperOp, ...]
    recognized_formulas: dict[str, str]
    helper_histogram: dict[str, int]
    windows: tuple[tuple[HelperOp, ...], ...]

    def to_json(self) -> dict[str, object]:
        return {
            "name": self.name,
            "helper_count": len(self.ops),
            "helper_histogram": self.helper_histogram,
            "recognized_formulas": self.recognized_formulas,
            "windows": [
                {
                    "start_line": window[0].line_no,
                    "end_line": window[-1].line_no,
                    "mnemonics": [op.mnemonic for op in window],
                }
                for window in self.windows
            ],
            "ops": [op.to_json() for op in self.ops],
        }

    def to_markdown(self) -> str:
        lines = [
            f"# g-xTB Decompile Slice: {self.name}",
            "",
            "## Summary",
            "",
            f"- helper calls: {len(self.ops)}",
            "- raw C stays outside production Rust; this report is the reviewable preprocessing output.",
            "",
            "## Helper Histogram",
            "",
        ]
        if self.helper_histogram:
            for mnemonic, count in sorted(
                self.helper_histogram.items(), key=lambda item: (-item[1], item[0])
            ):
                lines.append(f"- `{mnemonic}`: {count}")
        else:
            lines.append("- no helper wrappers found")

        lines.extend(["", "## Recognized Formulas", ""])
        if self.recognized_formulas:
            for key, formula in self.recognized_formulas.items():
                lines.extend([f"### {key}", "", "```rust", formula, "```", ""])
        else:
            lines.append("- none")

        lines.extend(["", "## Helper Windows", ""])
        if self.windows:
            for idx, window in enumerate(self.windows[:24], start=1):
                mnemonics = " -> ".join(op.mnemonic for op in window)
                lines.append(
                    f"{idx}. lines {window[0].line_no}-{window[-1].line_no}: `{mnemonics}`"
                )
        else:
            lines.append("- none")

        lines.extend(["", "## First Helper Ops", ""])
        for op in self.ops[:40]:
            vars_text = ", ".join(op.variables[:6])
            if len(op.variables) > 6:
                vars_text += ", ..."
            lines.append(f"- line {op.line_no}: `{op.mnemonic}` via `{op.helper}` ({vars_text})")
        if len(self.ops) > 40:
            lines.append(f"- ... {len(self.ops) - 40} more helper calls omitted from Markdown")

        lines.append("")
        return "\n".join(lines)


@dataclass(frozen=True)
class PreprocessResult:
    report: SliceReport
    markdown_path: Path
    json_path: Path


def compact_line(line: str, max_len: int = 160) -> str:
    line = " ".join(line.strip().split())
    if len(line) <= max_len:
        return line
    return line[: max_len - 3] + "..."


def normalize_helper_name(helper: str) -> str:
    for suffix in ("_xmm", "_ymm", "_zmm"):
        if helper.endswith(suffix):
            helper = helper[: -len(suffix)]
            break
    base = SUFFIX_RE.sub("", helper)
    while base and base[-1].isdigit():
        # Keep fma4 as a distinct alias, but drop vector-width style suffixes.
        if base == "fma4":
            break
        base = base[:-1]
    return MNEMONIC_ALIASES.get(base, base)


def extract_helper_ops(source: str) -> list[HelperOp]:
    ops: list[HelperOp] = []
    for line_no, line in enumerate(source.splitlines(), start=1):
        match = HELPER_RE.search(line)
        if match is None:
            continue
        helper = match.group(1)
        variables = tuple(dict.fromkeys(VAR_RE.findall(line)))
        ops.append(
            HelperOp(
                line_no=line_no,
                helper=helper,
                mnemonic=normalize_helper_name(helper),
                variables=variables,
                raw=line,
            )
        )
    return ops


def contains_subsequence(values: Iterable[str], pattern: Iterable[str]) -> bool:
    pattern_values = tuple(pattern)
    if not pattern_values:
        return True
    index = 0
    for value in values:
        if value == pattern_values[index]:
            index += 1
            if index == len(pattern_values):
                return True
    return False


def group_windows(ops: list[HelperOp], max_line_gap: int = 2) -> tuple[tuple[HelperOp, ...], ...]:
    if not ops:
        return ()
    windows: list[list[HelperOp]] = [[ops[0]]]
    for op in ops[1:]:
        if op.line_no - windows[-1][-1].line_no <= max_line_gap:
            windows[-1].append(op)
        else:
            windows.append([op])
    return tuple(tuple(window) for window in windows)


def recognize_formulas(name: str, ops: list[HelperOp]) -> dict[str, str]:
    mnemonics = [op.mnemonic for op in ops]
    formulas: dict[str, str] = {}
    name_lower = name.lower()

    if "qeff" in name_lower:
        formulas[
            "qvszp_effective_charge"
        ] = "q_eff[i] = k0[z_i] * (q[i] + k1[z_i] * q[i] * q[i]) + k2[z_i] * cn[i].sqrt() + k3[z_i] * eeqbc_charge[i];"
        return formulas

    if "qvszp" in name_lower and "get_coeffs" in name_lower:
        formulas[
            "qvszp_normalized_contraction_coefficients"
        ] = "coeff[i] = normalization * (base_coeff[i] + qeff * qcoeff[i]);"
        return formulas

    if "zeff" in name_lower:
        if contains_subsequence(mnemonics, ["fma", "mul"]):
            formulas[
                "scaled_effective_charges"
            ] = "scaled_zeff[i] = rep_zeff[z_i] * (1.0 - rep_q[z_i] * eeqbc_charge[i]);"

    alpha_prefix = ["add", "sqrt", "sub", "add", "mul"]
    alpha_pair = ["mul", "mul", "div"]
    if "alpha" in name_lower or contains_subsequence(mnemonics, alpha_prefix):
        if contains_subsequence(mnemonics, alpha_prefix):
            formulas[
                "coordination_dependent_alpha"
            ] = "atomic_alpha[i] = rep_alpha[z_i] * (1.0 + rep_cn[z_i] * ((cn[i] + 1.0e-12).sqrt() - 1.0e-6));"
        if contains_subsequence(mnemonics, alpha_pair):
            formulas["reduced_pair_alpha"] = "pair_alpha = alpha_i * alpha_j / (alpha_i + alpha_j);"

    return formulas


def build_report(name: str, source: str) -> SliceReport:
    ops = extract_helper_ops(source)
    histogram = dict(Counter(op.mnemonic for op in ops))
    return SliceReport(
        name=name,
        ops=tuple(ops),
        recognized_formulas=recognize_formulas(name, ops),
        helper_histogram=histogram,
        windows=group_windows(ops),
    )


def output_stem(input_path: Path, name: str | None) -> str:
    if name:
        return name
    stem = input_path.name
    for suffix in (".revng.c", ".rz-ghidra.c", ".c", ".ptml"):
        if stem.endswith(suffix):
            stem = stem[: -len(suffix)]
            break
    return re.sub(r"[^0-9A-Za-z_.-]+", "_", stem)


def run_preprocess(input_path: Path, name: str | None, out_dir: Path) -> PreprocessResult:
    source = input_path.read_text(encoding="utf-8", errors="replace")
    stem = output_stem(input_path, name)
    report = build_report(stem, source)
    out_dir.mkdir(parents=True, exist_ok=True)
    markdown_path = out_dir / f"{stem}.slice.md"
    json_path = out_dir / f"{stem}.slice.json"
    markdown_path.write_text(report.to_markdown(), encoding="utf-8")
    json_path.write_text(json.dumps(report.to_json(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return PreprocessResult(report=report, markdown_path=markdown_path, json_path=json_path)


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path, help="rev.ng/rizin C files")
    parser.add_argument("--name", help="report name; only valid with one input")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("tmp/decomp/revng/repulsion/per_function/slices"),
        help="directory for .slice.md and .slice.json reports",
    )
    return parser.parse_args(argv)


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    if args.name and len(args.inputs) != 1:
        raise SystemExit("--name can only be used with one input")
    for input_path in args.inputs:
        result = run_preprocess(
            input_path=input_path,
            name=args.name,
            out_dir=args.out_dir,
        )
        print(result.markdown_path)
        print(result.json_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
