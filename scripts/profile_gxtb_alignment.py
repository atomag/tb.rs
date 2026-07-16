#!/usr/bin/env python3
"""Measure Rust and released g-xTB on one provenance-pinned native x86 host."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import statistics
import subprocess
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
RELEASED_SHA256 = "1b4e30b68ed4e88b4075f60d97f4756ee440fe92d3294cc20826d53f8121cd26"
DEFAULT_BASE_IMAGE = (
    "ubuntu@sha256:4fbb8e6a8395de5a7550b33509421a2bafbc0aab6c06ba2cef9ebffbc7092d90"
)
DEFAULT_TOOLCHAIN = "nightly-2026-06-08"
RUSTC_COMMIT = "f20a92ec01483dc5c58e90e246f266bdad822d86"
THREAD_ENV = {
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "TB_THREADS": "1",
}


@dataclass(frozen=True)
class ParsedResult:
    cycles: int
    energy_ha: float
    converged: bool


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def median_mad(values: list[float]) -> tuple[float, float]:
    if not values:
        raise ValueError("cannot summarize an empty measurement set")
    median = statistics.median(values)
    return median, statistics.median(abs(value - median) for value in values)


def parse_rust_result(text: str) -> ParsedResult:
    cycles = re.search(r"^Iterations:\s*(\d+)\s*$", text, re.MULTILINE)
    energy = re.search(
        r"^Total Energy:\s*([-+0-9.eEdD]+)\s+Ha\s*$", text, re.MULTILINE
    )
    converged = re.search(r"^Converged:\s*(true|false)\s*$", text, re.MULTILINE)
    if cycles is None or energy is None or converged is None:
        raise ValueError("Rust output is missing Iterations, Total Energy, or Converged")
    return ParsedResult(
        cycles=int(cycles.group(1)),
        energy_ha=float(energy.group(1).replace("D", "E").replace("d", "e")),
        converged=converged.group(1) == "true",
    )


def parse_released_result(text: str) -> ParsedResult:
    energy_matches = re.findall(
        r"^total energy\s+([-+0-9.eEdD]+)\s+Eh\s*$",
        text,
        re.MULTILINE | re.IGNORECASE,
    )
    cycle_matches = re.findall(
        r"^\s+(\d+)\s+[-+0-9.]+\s+[-+0-9.eEdD]+\s+[-+0-9.eEdD]+\s*$",
        text,
        re.MULTILINE,
    )
    if not energy_matches or not cycle_matches:
        raise ValueError("released output is missing the SCF cycle table or total energy")
    failed = bool(re.search(r"FAILED TO CONVERGE|SCC is not converged", text, re.IGNORECASE))
    return ParsedResult(
        cycles=max(int(value) for value in cycle_matches),
        energy_ha=float(energy_matches[-1].replace("D", "E").replace("d", "e")),
        converged=not failed,
    )


def validate_provenance(provenance: dict[str, object]) -> None:
    required = [
        "architecture",
        "cpu_identity",
        "threads",
        "base_image",
        "builder_image_id",
        "rustc",
        "cargo",
        "rust_toolchain",
        "cargo_lock_sha256",
        "rust_binary_sha256",
        "released_binary_sha256",
        "rust_elf_machine",
        "released_elf_machine",
    ]
    missing = [key for key in required if not provenance.get(key)]
    if missing:
        raise ValueError(f"missing performance provenance: {', '.join(missing)}")
    if provenance["architecture"] not in {"x86_64", "amd64"}:
        raise ValueError(f"performance host is not native x86_64: {provenance['architecture']}")
    if int(provenance["threads"]) != 1:
        raise ValueError("alignment profile must use exactly one thread")
    base_image = str(provenance["base_image"])
    if not re.fullmatch(r"[^@\s]+@sha256:[0-9a-f]{64}", base_image):
        raise ValueError(f"base builder image is not digest-pinned: {base_image}")
    if not re.fullmatch(r"sha256:[0-9a-f]{64}", str(provenance["builder_image_id"])):
        raise ValueError("builder image ID is missing or mutable")
    if not re.fullmatch(r"nightly-\d{4}-\d{2}-\d{2}", str(provenance["rust_toolchain"])):
        raise ValueError("Rust toolchain must be date-pinned")
    if RUSTC_COMMIT not in str(provenance["rustc"]):
        raise ValueError("rustc provenance does not match the pinned compiler commit")
    for key in ("cargo_lock_sha256", "rust_binary_sha256", "released_binary_sha256"):
        if not re.fullmatch(r"[0-9a-f]{64}", str(provenance[key])):
            raise ValueError(f"invalid {key}")
    if provenance["released_binary_sha256"] != RELEASED_SHA256:
        raise ValueError("released binary hash does not match the recovery oracle")
    for key in ("rust_elf_machine", "released_elf_machine"):
        if "X86-64" not in str(provenance[key]) and "x86-64" not in str(provenance[key]):
            raise ValueError(f"{key} is not x86-64: {provenance[key]}")


def command_output(command: list[str]) -> str:
    return subprocess.run(
        command, cwd=ROOT, check=True, text=True, stdout=subprocess.PIPE
    ).stdout.strip()


def elf_machine(path: Path) -> str:
    output = command_output(["readelf", "-h", str(path)])
    match = re.search(r"^\s*Machine:\s*(.+?)\s*$", output, re.MULTILINE)
    if match is None:
        raise ValueError(f"cannot parse ELF machine for {path}")
    return match.group(1)


def cpu_identity() -> str:
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        match = re.search(r"^model name\s*:\s*(.+)$", cpuinfo.read_text(), re.MULTILINE)
        if match:
            return match.group(1).strip()
    return platform.processor() or "unknown"


def parse_max_rss_mib(path: Path) -> float:
    match = re.search(
        r"^\s*Maximum resident set size \(kbytes\):\s*(\d+)\s*$",
        path.read_text(),
        re.MULTILINE,
    )
    if match is None:
        raise ValueError(f"cannot parse GNU time RSS from {path}")
    return int(match.group(1)) / 1024.0


def run_measured(
    command: list[str],
    *,
    run_dir: Path,
    label: str,
    parser: Any,
    environment: dict[str, str],
) -> dict[str, object]:
    run_dir.mkdir(parents=True, exist_ok=True)
    output_path = run_dir / f"{label}.stdout.txt"
    time_path = run_dir / f"{label}.time.txt"
    started = time.perf_counter()
    with output_path.open("w") as output:
        completed = subprocess.run(
            ["/usr/bin/time", "-v", "-o", str(time_path), *command],
            cwd=run_dir,
            env=environment,
            text=True,
            stdout=output,
            stderr=subprocess.STDOUT,
            check=False,
        )
    elapsed_s = time.perf_counter() - started
    text = output_path.read_text()
    if completed.returncode != 0:
        raise RuntimeError(
            f"command failed with {completed.returncode}: {' '.join(command)}\n{text[-2000:]}"
        )
    result = parser(text)
    return {
        "command": command,
        "elapsed_s": elapsed_s,
        "max_rss_mib": parse_max_rss_mib(time_path),
        **asdict(result),
    }


def summarize_runs(runs: list[dict[str, object]]) -> dict[str, object]:
    elapsed_median, elapsed_mad = median_mad([float(run["elapsed_s"]) for run in runs])
    rss_median, rss_mad = median_mad([float(run["max_rss_mib"]) for run in runs])
    return {
        "elapsed_s_median": elapsed_median,
        "elapsed_s_mad": elapsed_mad,
        "max_rss_mib_median": rss_median,
        "max_rss_mib_mad": rss_mad,
        "cycles": sorted({int(run["cycles"]) for run in runs}),
        "energies_ha": [float(run["energy_ha"]) for run in runs],
        "all_converged": all(bool(run["converged"]) for run in runs),
    }


def classify_runtime_comparison(
    rust_summary: dict[str, object],
    released_summary: dict[str, object],
    basin_tolerance_ha: float,
) -> dict[str, object]:
    energy_delta = abs(
        statistics.median(rust_summary["energies_ha"])
        - statistics.median(released_summary["energies_ha"])
    )
    rust_cycles = [int(value) for value in rust_summary["cycles"]]
    released_cycles = [int(value) for value in released_summary["cycles"]]
    stable_cycles = len(rust_cycles) == 1 and len(released_cycles) == 1
    cycles_match = stable_cycles and rust_cycles == released_cycles
    basin_match = energy_delta <= basin_tolerance_ha
    ratio_valid = bool(
        stable_cycles
        and basin_match
        and rust_summary["all_converged"]
        and released_summary["all_converged"]
    )
    rust_cycle_count = rust_cycles[0] if stable_cycles else None
    released_cycle_count = released_cycles[0] if stable_cycles else None
    return {
        "energy_abs_delta_ha": energy_delta,
        "cycles_match": cycles_match,
        "basin_match": basin_match,
        "total_runtime_ratio_valid": ratio_valid,
        "rust_over_released_time_ratio": (
            float(rust_summary["elapsed_s_median"])
            / float(released_summary["elapsed_s_median"])
            if ratio_valid
            else None
        ),
        "rust_cycle_delta": (
            rust_cycle_count - released_cycle_count if stable_cycles else None
        ),
        "rust_over_released_cycle_ratio": (
            rust_cycle_count / released_cycle_count if stable_cycles else None
        ),
        "rust_seconds_per_cycle": (
            float(rust_summary["elapsed_s_median"]) / rust_cycle_count
            if stable_cycles and rust_cycle_count
            else None
        ),
        "released_seconds_per_cycle": (
            float(released_summary["elapsed_s_median"]) / released_cycle_count
            if stable_cycles and released_cycle_count
            else None
        ),
    }


def write_report(result: dict[str, object], report_path: Path) -> None:
    provenance = result["provenance"]
    records = result["cases"]
    warmups = records[0]["warmups"] if records else 0
    repetitions = records[0]["repetitions"] if records else 0
    lines = [
        "# g-xTB Runtime Alignment",
        "",
        f"- Host: `{provenance['cpu_identity']}` (`{provenance['architecture']}`)",
        f"- Rust toolchain: `{provenance['rust_toolchain']}`; binary `{provenance['rust_binary_sha256']}`",
        f"- Released binary: `{provenance['released_binary_sha256']}`",
        f"- Builder: `{provenance['base_image']}` -> `{provenance['builder_image_id']}`",
        f"- Threads: `1`; warmups: `{warmups}`; measured repetitions: `{repetitions}`",
        "",
        "| Case | Rust median ± MAD (s) | Released median ± MAD (s) | Cycles R/F | |ΔE| (Ha) | Ratio R/F | Status |",
        "| --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for record in records:
        rust = record["rust"]
        released = record["released"]
        ratio = record["rust_over_released_time_ratio"]
        cycle_delta = record["rust_cycle_delta"]
        if not record["total_runtime_ratio_valid"]:
            status = "invalid: convergence/value mismatch"
        elif cycle_delta < 0:
            status = f"valid; Rust uses {-cycle_delta} fewer cycles"
        elif cycle_delta > 0:
            status = f"valid; Rust uses {cycle_delta} more cycles"
        else:
            status = "valid; equal cycles"
        ratio_text = f"{ratio:.3f}" if ratio is not None else "n/a"
        lines.append(
            f"| {record['case']} | {rust['elapsed_s_median']:.6f} ± {rust['elapsed_s_mad']:.6f} "
            f"| {released['elapsed_s_median']:.6f} ± {released['elapsed_s_mad']:.6f} "
            f"| {rust['cycles']}/{released['cycles']} | {record['energy_abs_delta_ha']:.3e} "
            f"| {ratio_text} | {status} |"
        )
    lines.extend(
        [
            "",
            "A total-runtime ratio is valid when both programs converge reproducibly to the same energy basin. Cycle count is reported separately as an efficiency metric; fewer cycles is better.",
            "",
        ]
    )
    selection = result.get("selected_continuation")
    if selection:
        released = selection["released"]
        rust = selection["rust"]
        normalized = selection["normalized_to_rust_cycles"]
        lines.extend(
            [
                "## Selected continuation",
                "",
                f"The named remaining mismatch is `{selection['selected_owner']}`. Released MnO2 uses {released['kfock_calls']} KFOCK calls for {released['cycles']} cycles (`cycles + 1`), while Rust uses {rust['combined_default_exchange_calls']} calls for {rust['cycles']} cycles (`2 × cycles`).",
                "",
                f"At the Rust cycle count, released topology needs {normalized['released_topology_kfock_calls']} calls. Rust therefore performs {normalized['redundant_rust_kfock_calls']} redundant KFOCK evaluations. The next alignment step is to pin cache identity between an energy call and the following potential call before changing production reuse behavior.",
                "",
            ]
        )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines))


def reclassify_existing_profile(profile_path: Path, report_path: Path) -> None:
    result = json.loads(profile_path.read_text())
    manifest = json.loads((ROOT / result["manifest"]).read_text())
    tolerances = {
        case["case"]: float(case["basin_tolerance_ha"]) for case in manifest["cases"]
    }
    for record in result["cases"]:
        record.update(
            classify_runtime_comparison(
                record["rust"], record["released"], tolerances[record["case"]]
            )
        )
    selection_path = (
        ROOT
        / "var/gxtb_recovery/o13_alignment/mno2_exchange_call_count_comparison.json"
    )
    if selection_path.is_file():
        result["selected_continuation"] = json.loads(selection_path.read_text())
    profile_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    write_report(result, report_path)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rust-bin", type=Path)
    parser.add_argument("--released-bin", type=Path)
    parser.add_argument("--manifest", type=Path, default=ROOT / "scripts/gxtb_alignment_cases.json")
    parser.add_argument("--artifact-dir", type=Path)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--reclassify-existing", type=Path)
    parser.add_argument("--repeats", type=int, default=9)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--base-image", default=DEFAULT_BASE_IMAGE)
    parser.add_argument("--builder-image-id")
    parser.add_argument("--rust-toolchain", default=DEFAULT_TOOLCHAIN)
    parser.add_argument("--cases", nargs="*", default=[])
    args = parser.parse_args()

    if args.reclassify_existing is not None:
        reclassify_existing_profile(args.reclassify_existing.resolve(), args.report.resolve())
        print(args.report.resolve())
        return 0
    if (
        args.rust_bin is None
        or args.released_bin is None
        or args.artifact_dir is None
        or args.builder_image_id is None
    ):
        parser.error(
            "--rust-bin, --released-bin, --artifact-dir, and --builder-image-id are required for measurement"
        )

    rust_bin = args.rust_bin.resolve()
    released_bin = args.released_bin.resolve()
    manifest_path = args.manifest.resolve()
    artifact_dir = args.artifact_dir.resolve()
    report_path = args.report.resolve()
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("schema") != "gxtb-runtime-alignment-cases-v1":
        raise ValueError("unknown alignment case manifest schema")
    if int(manifest.get("threads", 0)) != 1:
        raise ValueError("case manifest must pin one thread")
    if args.repeats < 1 or args.warmups < 0:
        raise ValueError("repeats must be positive and warmups non-negative")

    provenance: dict[str, object] = {
        "architecture": platform.machine(),
        "cpu_identity": cpu_identity(),
        "threads": 1,
        "base_image": args.base_image,
        "builder_image_id": args.builder_image_id,
        "rustc": command_output(["rustc", f"+{args.rust_toolchain}", "-Vv"]),
        "cargo": command_output(["cargo", f"+{args.rust_toolchain}", "-V"]),
        "rust_toolchain": args.rust_toolchain,
        "cargo_lock_sha256": sha256_file(ROOT / "Cargo.lock"),
        "rust_binary_sha256": sha256_file(rust_bin),
        "released_binary_sha256": sha256_file(released_bin),
        "rust_elf_machine": elf_machine(rust_bin),
        "released_elf_machine": elf_machine(released_bin),
        "kernel": platform.release(),
    }
    validate_provenance(provenance)

    selected = set(args.cases)
    cases = [case for case in manifest["cases"] if not selected or case["case"] in selected]
    if selected != {case["case"] for case in cases} and selected:
        missing = sorted(selected - {case["case"] for case in cases})
        raise ValueError(f"unknown selected cases: {', '.join(missing)}")

    artifact_dir.mkdir(parents=True, exist_ok=True)
    environment = os.environ.copy()
    environment.update(THREAD_ENV)
    environment["XTBPATH"] = str((ROOT / "ref/xtb-gxtb/gxtb_x64/share/xtb").resolve())
    records: list[dict[str, object]] = []
    for case in cases:
        case_name = str(case["case"])
        input_path = (ROOT / str(case["input"])).resolve()
        case_dir = artifact_dir / case_name
        shutil.rmtree(case_dir, ignore_errors=True)
        case_dir.mkdir(parents=True)
        rust_command = [
            str(rust_bin),
            "run",
            str(input_path),
            "--method",
            "gxtb",
            "--guess",
            "sad",
            "--iterations",
            "250",
            *[str(value) for value in case["rust_args"]],
        ]
        released_command = [
            str(released_bin),
            "--gxtb",
            "--sp",
            "--norestart",
            *[str(value) for value in case["released_args"]],
            str(input_path),
        ]

        for warmup in range(args.warmups):
            run_measured(
                rust_command,
                run_dir=case_dir / f"warmup-{warmup}" / "rust",
                label="rust",
                parser=parse_rust_result,
                environment=environment,
            )
            run_measured(
                released_command,
                run_dir=case_dir / f"warmup-{warmup}" / "released",
                label="released",
                parser=parse_released_result,
                environment=environment,
            )

        rust_runs: list[dict[str, object]] = []
        released_runs: list[dict[str, object]] = []
        for repetition in range(args.repeats):
            # Alternate order to avoid assigning monotonic host drift to one side.
            order = ("rust", "released") if repetition % 2 == 0 else ("released", "rust")
            for side in order:
                if side == "rust":
                    rust_runs.append(
                        run_measured(
                            rust_command,
                            run_dir=case_dir / f"rep-{repetition}" / "rust",
                            label="rust",
                            parser=parse_rust_result,
                            environment=environment,
                        )
                    )
                else:
                    released_runs.append(
                        run_measured(
                            released_command,
                            run_dir=case_dir / f"rep-{repetition}" / "released",
                            label="released",
                            parser=parse_released_result,
                            environment=environment,
                        )
                    )

        rust_summary = summarize_runs(rust_runs)
        released_summary = summarize_runs(released_runs)
        comparison = classify_runtime_comparison(
            rust_summary, released_summary, float(case["basin_tolerance_ha"])
        )
        record = {
            "case": case_name,
            "input": str(case["input"]),
            "input_sha256": sha256_file(input_path),
            "requested_work": "single-point energy/SCF",
            "warmups": args.warmups,
            "repetitions": args.repeats,
            "rust_runs": rust_runs,
            "released_runs": released_runs,
            "rust": rust_summary,
            "released": released_summary,
            **comparison,
        }
        records.append(record)
        (case_dir / "result.json").write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")

    result = {
        "schema": "gxtb-runtime-alignment-profile-v1",
        "provenance": provenance,
        "manifest": str(manifest_path.relative_to(ROOT)),
        "cases": records,
    }
    (artifact_dir / "profile.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    write_report(result, report_path)
    print(report_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
