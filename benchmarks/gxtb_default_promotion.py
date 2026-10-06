#!/usr/bin/env python3
"""Screen matched CPU g-xTB probe records before a solver-default promotion.

This reads evidence; it does not run SCF or select a solver. A passing screen
still needs held-out coverage, matched derivative tests and paired speed tests.
Input records use the native robust_fock_probe JSON fields, augmented with
producer_sha256 and input_sha256 recorded at execution time.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import median
from typing import Any

IDENTITY_FIELDS = (
    "case", "input_sha256", "natoms", "nao", "nspin",
    "nominal_electrons", "temperature_hartree",
)
POLICY = re.compile(r"gxtb_periodic_pulay: (?:None|Some\(ScfGxtbPeriodicPulay \{[^{}]*\}\)),")
SHA256 = re.compile(r"[0-9a-f]{64}")


def finite(value: Any) -> bool:
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


def positive_integer(value: Any) -> bool:
    return type(value) is int and value > 0


def solver_converged(record: dict) -> bool:
    samples = record.get("measurements")
    return bool(isinstance(samples, list) and samples and all(
        isinstance(sample, dict) and sample.get("converged") is True
        and finite(sample.get("energy")) and positive_integer(sample.get("cycles"))
        for sample in samples
    ))


def physical_issues(record: dict, bound: float, energy_bound: float) -> list[str]:
    issues = []
    if not solver_converged(record):
        return ["solver_nonconvergence_or_invalid_measurement"]
    spin_count = record.get("nspin")
    targets = record.get("nominal_electrons")
    physical = record.get("physical")
    if (not positive_integer(spin_count) or spin_count not in (1, 2)
            or not isinstance(targets, list) or len(targets) != 2
            or not all(finite(v) and v >= 0 for v in targets)
            or not isinstance(physical, list) or len(physical) != spin_count
            or any(not isinstance(row, dict) for row in physical)):
        return ["missing_or_invalid_physical_spin_checks"]
    # Native state.nel stores raw alpha/beta counts even for one logical
    # restricted density channel. Compare that density with their sum.
    targets = [sum(targets)] if spin_count == 1 else targets
    seen = set()
    for row in physical:
        spin = row.get("spin")
        if type(spin) is not int or spin < 0 or spin >= spin_count or spin in seen:
            issues.append("invalid_or_duplicate_spin_channel")
            continue
        seen.add(spin)
        for field in ("commutator_max", "projector_frobenius"):
            value = row.get(field)
            if not finite(value) or value < 0 or value >= bound:
                issues.append(f"spin_{spin}_{field}")
        electrons = row.get("electrons")
        if not finite(electrons) or abs(electrons - targets[spin]) > 1e-8:
            issues.append(f"spin_{spin}_electron_count")
    energies = [sample["energy"] for sample in record["measurements"]]
    if max(energies) - min(energies) > energy_bound:
        issues.append("cold_repeat_branch_disagreement")
    restart = record.get("restart")
    if not isinstance(restart, dict) or restart.get("converged") is not True:
        issues.append("restart_missing_or_nonconverged")
    elif (not positive_integer(restart.get("cycles"))
          or not finite(restart.get("energy"))
          or abs(restart["energy"] - energies[-1]) > energy_bound
          or not finite(restart.get("energy_difference"))
          or abs(restart["energy_difference"]) > energy_bound):
        issues.append("restart_energy_or_record_invalid")
    return issues


def compare(baseline: dict, candidate: dict, *, energy_bound: float = 1e-8,
            physical_bound: float = 1e-8) -> dict:
    """Return necessary screening checks; higher qualified roots always fail."""
    if any(not finite(v) or v <= 0 for v in (energy_bound, physical_bound)):
        raise ValueError("screening bounds must be finite and positive")
    mismatches = []
    for field in IDENTITY_FIELDS:
        if field not in baseline or field not in candidate or baseline[field] != candidate[field]:
            mismatches.append(field)
    for label, record in (("baseline", baseline), ("candidate", candidate)):
        for field in ("producer_sha256", "input_sha256"):
            value = record.get(field)
            if not isinstance(value, str) or SHA256.fullmatch(value) is None:
                mismatches.append(f"{label}_{field}")
        options = record.get("options", "")
        if not isinstance(options, str) or len(POLICY.findall(options)) != 1:
            mismatches.append(f"{label}_options")
        if (not isinstance(options, str) or "one_electron: CpuF64" not in options
                or "scf: CpuF64" not in options):
            mismatches.append(f"{label}_requires_cpu_f64")
        for field in ("natoms", "nao", "nspin"):
            if not positive_integer(record.get(field)):
                mismatches.append(f"{label}_{field}")
        if not isinstance(record.get("case"), str) or not record["case"]:
            mismatches.append(f"{label}_case")
        temperature = record.get("temperature_hartree")
        if not finite(temperature) or temperature != 0.0:
            mismatches.append(f"{label}_requires_zero_temperature")
    left_options = POLICY.sub("gxtb_periodic_pulay: <solver>,", str(baseline.get("options", "")))
    right_options = POLICY.sub("gxtb_periodic_pulay: <solver>,", str(candidate.get("options", "")))
    if left_options != right_options:
        mismatches.append("physical_or_accuracy_options")
    old_issues = physical_issues(baseline, physical_bound, energy_bound)
    new_issues = physical_issues(candidate, physical_bound, energy_bound)
    reasons = []
    if mismatches:
        reasons.append("unmatched_or_unproven_controls")
    if solver_converged(baseline) and not solver_converged(candidate):
        reasons.append("lost_solver_convergence")
    if new_issues:
        reasons.append("candidate_root_unqualified")
    delta = None
    if not mismatches and not old_issues and not new_issues:
        delta = max(s["energy"] for s in candidate["measurements"]) - min(
            s["energy"] for s in baseline["measurements"])
        if delta > energy_bound:
            reasons.append("higher_qualified_root")
    if not old_issues and new_issues:
        reasons.append("lost_physical_qualification")
    timing = {}
    for label, record in (("baseline", baseline), ("candidate", candidate)):
        samples = record.get("measurements")
        values = [s.get("seconds") for s in samples if isinstance(s, dict)] if isinstance(samples, list) else []
        if values and all(finite(v) and v > 0 for v in values):
            timing[label + "_median_seconds"] = median(values)
            timing[label + "_sample_count"] = len(values)
    return {
        "schema": "gxtb-default-screen/v1", "case": candidate.get("case"),
        "screen_passed": not reasons, "reasons": reasons,
        "identity_mismatches": mismatches, "baseline_physical_issues": old_issues,
        "candidate_physical_issues": new_issues, "energy_increase_ha": delta,
        "energy_bound_ha": energy_bound, "physical_bound": physical_bound,
        "timing_descriptive_only": timing,
        "additional_required_gates": ["physics_and_provenance_review", "held_out_geometry_and_spin_panel",
            "same_branch_force_and_stress_derivatives", "paired_speed_and_peak_rss",
            "restart_cache_and_public_api", "finite_temperature_scope"],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    try:
        raw = [path.read_bytes() for path in (args.baseline, args.candidate)]
        records = [json.loads(value) for value in raw]
        if any(not isinstance(value, dict) for value in records):
            raise ValueError("probe records must be JSON objects")
        report = compare(*records)
        report["record_sha256"] = [hashlib.sha256(value).hexdigest() for value in raw]
        print(json.dumps(report, indent=2, allow_nan=False))
        return 0 if report["screen_passed"] else 1
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(json.dumps({"screen_passed": False, "error": str(error)}, allow_nan=False))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
