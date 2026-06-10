#!/usr/bin/env python3
"""Generate Rust review artifacts from g-xTB decompile slice reports.

Generated files stay under tmp/decomp/rust by default. They are reference
artifacts for manual, safe production ports into crates/tblite using the
project's established data structures and tests.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SLICE_DIR = REPO_ROOT / "tmp/decomp/revng/prescf/slices"
DEFAULT_SOURCE_DIR = REPO_ROOT / "tmp/decomp/revng/prescf/per_function"
DEFAULT_OUT_DIR = REPO_ROOT / "tmp/decomp/rust/gxtb_prescf"


def repo_relative(path: Path | None) -> str:
    if path is None:
        return "not available"
    resolved = path.resolve()
    try:
        return resolved.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return resolved.as_posix()


def safe_ident(value: str) -> str:
    ident = re.sub(r"[^0-9A-Za-z_]+", "_", value).strip("_").lower()
    if not ident:
        return "slice"
    if ident[0].isdigit():
        return f"slice_{ident}"
    return ident


def slice_stem(path: Path, report: dict[str, Any]) -> str:
    name = str(report.get("name") or path.name)
    for suffix in (".slice.json", ".json"):
        if name.endswith(suffix):
            name = name[: -len(suffix)]
            break
    return safe_ident(name)


def load_report(path: Path) -> dict[str, Any]:
    report = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(report, dict):
        raise ValueError(f"{path}: expected a JSON object")
    formulas = report.get("recognized_formulas", {})
    if not isinstance(formulas, dict):
        raise ValueError(f"{path}: recognized_formulas must be an object")
    return report


def find_source_path(json_path: Path, source_dir: Path | None) -> Path | None:
    if source_dir is None:
        return None
    stem = json_path.name
    if stem.endswith(".slice.json"):
        stem = stem[: -len(".slice.json")]
    candidates = [
        source_dir / f"{stem}.revng.c",
        source_dir / f"{stem}.rz-ghidra.c",
        source_dir / f"{stem}.c",
    ]
    for artifact in ("emit-c", "decompile"):
        candidates.extend(sorted((source_dir / f"{stem}.{artifact}").glob("*.revng.c")))
        candidates.extend(sorted((source_dir / f"{stem}.{artifact}").glob("*.rz-ghidra.c")))
        candidates.extend(sorted((source_dir / f"{stem}.{artifact}").glob("*.c")))
    candidates.extend(sorted(source_dir.rglob(f"{stem}.revng.c")))
    candidates.extend(sorted(source_dir.rglob(f"{stem}.rz-ghidra.c")))
    candidates.extend(sorted(source_dir.rglob(f"{stem}.c")))
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def header(report: dict[str, Any], json_path: Path, source_path: Path | None) -> list[str]:
    name = str(report.get("name", json_path.name))
    helper_count = report.get("helper_count", "unknown")
    return [
        "// Generated review artifact for g-xTB decompile slices.",
        "// Keep generated references under tmp/decomp/rust; production ports belong in crates/tblite.",
        f"// Slice name: {name}",
        f"// Helper calls: {helper_count}",
        f"// Source slice JSON: {repo_relative(json_path)}",
        f"// Source C: {repo_relative(source_path)}",
        "",
    ]


def scaled_effective_charges_function() -> str:
    return """#[allow(dead_code)]
pub fn scaled_effective_charges(
    atomic_numbers: &[usize],
    eeqbc_charge: &[f64],
    rep_zeff: &[f64],
    rep_q: &[f64],
) -> Vec<f64> {
    assert_eq!(atomic_numbers.len(), eeqbc_charge.len());
    atomic_numbers
        .iter()
        .zip(eeqbc_charge.iter())
        .map(|(&z_i, &charge_i)| {
            let zeff = *rep_zeff.get(z_i).expect("missing rep_zeff parameter");
            let q_scale = *rep_q.get(z_i).expect("missing rep_q parameter");
            zeff * (1.0 - q_scale * charge_i)
        })
        .collect()
}
"""


def coordination_dependent_alpha_function() -> str:
    return """#[allow(dead_code)]
pub fn coordination_dependent_alpha(
    atomic_numbers: &[usize],
    coordination_numbers: &[f64],
    rep_alpha: &[f64],
    rep_cn: &[f64],
) -> Vec<f64> {
    assert_eq!(atomic_numbers.len(), coordination_numbers.len());
    atomic_numbers
        .iter()
        .zip(coordination_numbers.iter())
        .map(|(&z_i, &cn_i)| {
            let alpha = *rep_alpha.get(z_i).expect("missing rep_alpha parameter");
            let cn_scale = *rep_cn.get(z_i).expect("missing rep_cn parameter");
            alpha * (1.0 + cn_scale * ((cn_i + 1.0e-12).sqrt() - 1.0e-6))
        })
        .collect()
}
"""


def reduced_pair_alpha_function() -> str:
    return """#[allow(dead_code)]
pub fn reduced_pair_alpha(alpha_i: f64, alpha_j: f64) -> f64 {
    alpha_i * alpha_j / (alpha_i + alpha_j)
}
"""


def qvszp_effective_charge_function() -> str:
    return """#[allow(dead_code)]
pub fn qvszp_effective_charge(
    charge: f64,
    coordination_number: f64,
    eeqbc_charge: f64,
    qvszp_k0: f64,
    qvszp_k1: f64,
    qvszp_k2: f64,
    qvszp_k3: f64,
) -> f64 {
    qvszp_k0 * (charge + qvszp_k1 * charge * charge)
        + qvszp_k2 * coordination_number.sqrt()
        + qvszp_k3 * eeqbc_charge
}
"""


def qvszp_normalized_contraction_coefficients_function() -> str:
    return """#[allow(dead_code)]
pub fn qvszp_normalized_contraction_coefficients(
    base_coefficients: &[f64],
    charge_coefficients: &[f64],
    qeff: f64,
    normalization: f64,
) -> Vec<f64> {
    assert_eq!(base_coefficients.len(), charge_coefficients.len());
    base_coefficients
        .iter()
        .zip(charge_coefficients.iter())
        .map(|(&base_coeff, &qcoeff)| normalization * (base_coeff + qeff * qcoeff))
        .collect()
}
"""


FORMULA_FUNCTIONS = {
    "scaled_effective_charges": scaled_effective_charges_function,
    "coordination_dependent_alpha": coordination_dependent_alpha_function,
    "reduced_pair_alpha": reduced_pair_alpha_function,
    "qvszp_effective_charge": qvszp_effective_charge_function,
    "qvszp_normalized_contraction_coefficients": qvszp_normalized_contraction_coefficients_function,
}


def render_formula_comment(key: str, formula: object) -> list[str]:
    text = str(formula).replace("\n", " ")
    return [
        f"// Recognized formula: {key}",
        f"// Decompiler summary: {text}",
    ]


def render_report(report: dict[str, Any], json_path: Path, source_path: Path | None) -> str:
    formulas = report.get("recognized_formulas", {})
    assert isinstance(formulas, dict)
    lines = header(report, json_path, source_path)
    emitted = 0

    for key in sorted(formulas):
        formula_fn = FORMULA_FUNCTIONS.get(key)
        if formula_fn is None:
            lines.extend(render_formula_comment(key, formulas[key]))
            lines.append("// No generator rule exists for this formula key yet.")
            lines.append("")
            continue
        lines.extend(render_formula_comment(key, formulas[key]))
        lines.append(formula_fn().rstrip())
        lines.append("")
        emitted += 1

    if emitted == 0:
        lines.extend(
            [
                "#[allow(dead_code)]",
                "pub fn unresolved_slice() -> ! {",
                '    unimplemented!("g-xTB decompile slice has no recognized formulas yet")',
                "}",
                "",
            ]
        )

    return "\n".join(lines)


def generate_one(json_path: Path, out_dir: Path, source_path: Path | None = None) -> Path:
    report = load_report(json_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{slice_stem(json_path, report)}.rs"
    out_path.write_text(render_report(report, json_path, source_path), encoding="utf-8")
    return out_path


def generate_many(
    json_paths: list[Path],
    out_dir: Path,
    source_dir: Path | None,
) -> list[Path]:
    written: list[Path] = []
    for json_path in sorted(json_paths):
        source_path = find_source_path(json_path, source_dir)
        written.append(generate_one(json_path, out_dir, source_path=source_path))
    return written


def collect_inputs(inputs: list[Path], slice_dir: Path) -> list[Path]:
    if inputs:
        paths = inputs
    else:
        paths = sorted(slice_dir.glob("*.slice.json"))
    missing = [path for path in paths if not path.exists()]
    if missing:
        raise FileNotFoundError("missing slice JSON input(s): " + ", ".join(str(p) for p in missing))
    return paths


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="*", type=Path, help="slice JSON reports")
    parser.add_argument("--slice-dir", type=Path, default=DEFAULT_SLICE_DIR)
    parser.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    return parser.parse_args(argv)


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    inputs = collect_inputs(args.inputs, args.slice_dir)
    written = generate_many(inputs, args.out_dir, args.source_dir)
    for path in written:
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
