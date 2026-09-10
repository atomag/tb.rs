#!/usr/bin/env python3
"""Recompute final2 evidence integrity; retain failed canonical/performance gates."""
import difflib
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import zipfile

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
RAW = ROOT / "benchmarks/gpu-native-memory"


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path: Path) -> dict:
    return json.loads(path.read_text())


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def main() -> None:
    builds = {k: read(RAW / f"{v}.json") for k, v in {
        "baseline": "final", "compact": "terminal-compact0", "final2": "terminal-final2"
    }.items()}
    for build in builds.values():
        require(build["execution_pass"] is True and build["source_unchanged"] is True, "Invalid build")
        require(digest(ROOT / build["binary"]) == build["binary_sha256"], "Binary hash mismatch")
        require(digest(ROOT / build["source_archive"]) == build["source_archive_sha256"], "Archive hash mismatch")
    final = builds["final2"]
    current_differences = []
    missing = []
    archived = 0
    production = 0
    patch = []
    changed_production = []
    test_repair_path = "crates/tb/tests/gxtb_one_electron.rs"
    test_repair = None
    audit_tool_path = "app/examples/recovery/gxtb_parity_probe.rs"
    audit_tool_repair = None
    with zipfile.ZipFile(ROOT / final["source_archive"]) as archive:
        names = {info.filename for info in archive.infolist() if not info.is_dir()}
        for name in sorted(names):
            path = ROOT / name
            archived += 1
            is_production = name.startswith(("crates/", "app/", "tools/", ".cargo/")) or name in ("Cargo.toml", "Cargo.lock", "rust-toolchain.toml")
            production += int(is_production)
            if not path.is_file():
                missing.append(name)
                continue
            expected = hashlib.sha256(archive.read(name)).hexdigest()
            if digest(path) != expected:
                current_differences.append(name)
                if name == test_repair_path:
                    old = archive.read(name)
                    old_line = b"        let mut paper_vat = Array1::zeros(structure.natoms);\n"
                    new_line = b"        let mut paper_vat = Array1::<f64>::zeros(structure.natoms);\n"
                    require(old_line in old and path.read_bytes() == old.replace(old_line, new_line, 1),
                            "Unrecognized post-freeze test change")
                    repair_patch = "".join(difflib.unified_diff(old.decode().splitlines(keepends=True),
                        path.read_text().splitlines(keepends=True), fromfile="a/" + name, tofile="b/" + name))
                    repair_file = HERE / "test-compile-fix.patch"
                    repair_file.write_text(repair_patch)
                    subprocess.run(["git", "apply", "--reverse", "--check", str(repair_file)],
                                   cwd=ROOT, capture_output=True, text=True, check=True, timeout=10)
                    test_repair = {"path": name, "archived_sha256": expected,
                                   "current_sha256": digest(path), "patch_sha256": digest(repair_file)}
                elif name == audit_tool_path:
                    old = archive.read(name)
                    old_call = b"D4Dispersion::from_released_gxtb(structure)"
                    new_call = b"D4Dispersion::from_inactive_released_binary_audit(structure)"
                    require(old.count(old_call) == 1 and path.read_bytes() == old.replace(old_call, new_call, 1),
                            "Unrecognized post-freeze audit-tool change")
                    repair_file = HERE / "audit-tool-compile-fix.patch"
                    repair_file.write_text("".join(difflib.unified_diff(old.decode().splitlines(keepends=True),
                        path.read_text().splitlines(keepends=True), fromfile="a/" + name, tofile="b/" + name)))
                    subprocess.run(["git", "apply", "--reverse", "--check", str(repair_file)],
                                   cwd=ROOT, capture_output=True, text=True, check=True, timeout=10)
                    audit_tool_repair = {"path": name, "archived_sha256": expected,
                                         "current_sha256": digest(path), "patch_sha256": digest(repair_file)}
                else:
                    require(not is_production, f"Production changed since freeze: {name}")
        with zipfile.ZipFile(ROOT / builds["baseline"]["source_archive"]) as baseline:
            previous = set(baseline.namelist())
            for name in sorted(names | previous):
                if not name.startswith("crates/tb/") or name.endswith("/"):
                    continue
                old = baseline.read(name) if name in previous else b""
                new = archive.read(name) if name in names else b""
                if old != new:
                    changed_production.append(name)
                    for line in difflib.unified_diff(old.decode().splitlines(keepends=True),
                            new.decode().splitlines(keepends=True),
                            fromfile="a/" + name if name in previous else "/dev/null",
                            tofile="b/" + name if name in names else "/dev/null"):
                        patch.append(line)
                        if not line.endswith("\n"):
                            patch.append("\n\\ No newline at end of file\n")
    require(not missing, f"Archived files missing: {missing[:8]}")
    require(set(current_differences) <= {"plans/gxtb-resident-gpu-tracklist-2026-09-07.md", test_repair_path, audit_tool_path},
            f"Unexpected archived-file changes: {current_differences}")
    patch_path = HERE / "changes.patch"
    patch_path.write_text("".join(patch))
    subprocess.run(["git", "apply", "--reverse", "--check", "--whitespace=nowarn",
                    str(patch_path)], cwd=ROOT, capture_output=True, text=True, check=True, timeout=20)

    physical = read(HERE / "final2-physical0-summary.json")
    expected_cases = {(n, m) for n in (792, 1024) for m in
                      ("runtime-fresh", "runtime-restart", "device-restart", "geometry-update")}
    require({(r["n"], r["mode"]) for r in physical["rows"]} == expected_cases, "Incomplete physical matrix")
    require(len(physical["rows"]) == 8 and physical["all_passed"] is True, "Physical acceptance failed")
    observations = []
    canonical_failures = []
    evidence = {}
    for row in physical["rows"]:
        path = HERE / f"final2-physical0-{row['n']}-{row['mode']}.json"
        require(digest(path) == row["source_sha256"], "Changed physical record")
        record = read(path)
        require(record["binary_sha256"] == final["binary_sha256"], "Wrong physical binary")
        require(record["script_sha256"] == digest(HERE / "stationarity.py"), "Changed physical harness")
        require(record["exit_code"] == 0 and row["passed"] is True, "Failed physical execution")
        require(len(row["observations"]) == row["expected_observations"] > 0, "Physical observation count")
        evidence[str(path.relative_to(ROOT))] = digest(path)
        for index, observation in enumerate(row["observations"]):
            require(all(v is True for v in observation["gates"].values()), "False physical gate")
            c, s, m = observation["certificate"], observation["stationarity"], observation["metrics"]
            require(0 <= c["final_stationarity"] <= 1.9e-5 and 0 <= s["ov_max"] <= 2e-5, "Stationarity bound")
            require(abs(c["final_stationarity"] - s["ov_max"]) <= 1e-6, "Certificate disagreement")
            require(0 <= m["metric_full"] <= 2e-6 and 0 <= m["projector_max"] <= 2e-6, "Metric/projector bound")
            require(abs(m["electrons"] - m["expected"]) <= 5e-5, "Electron bound")
            require(abs(m["cpu_total"] - m["device_total"]) <= 2e-5, "Same-density energy bound")
            require(all(math.isfinite(v) for d in (c, s, m) for v in d.values()), "Nonfinite physical state")
            observations.append(observation)
            if m["residual_full"] > 2e-5:
                canonical_failures.append({"n": row["n"], "mode": row["mode"], "index": index,
                                           "residual_full": m["residual_full"]})
    require(len(observations) == 40, "Unexpected total physical observations")

    campaign_rows = []
    for label, count in (("final2-matrix0", 10), ("final2-small0", 4)):
        summary = read(HERE / f"{label}-summary.json")
        require(len(summary["rows"]) == count and summary["all_numerical_pass"] is True, "Incomplete numerical campaign")
        for row in summary["rows"]:
            require(row["numerical_pass"] is True and all(row["order_identity"].values())
                    and row["warm_residency_pass"] is True, "Campaign gate failed")
            for key, expected in row["evidence"].items():
                path = RAW / f"{label}-{row['n']}-{row['mode']}-{key}.json"
                require(digest(path) == expected, "Changed campaign record")
            campaign_rows.append(row)
    extended = read(HERE / "final2-geometry6-summary.json")
    require(len(extended["rows"]) == 2 and extended["all_passed"] is True, "Six-update gate incomplete or failed")
    require(extended["script_sha256"] == digest(HERE / "extended_geometry.py"), "Changed six-update harness")
    for row in extended["rows"]:
        require(digest(ROOT / row["cpu_evidence"]) == row["cpu_sha256"], "Changed six-update CPU record")
        require(set(row["variants"]) == set(builds), "Missing six-update variant")
        for variant in row["variants"].values():
            require(variant["passed"] is True and variant["max_cpu_error"] <= 5e-5, "Six-update numerical failure")
            require(set(variant["orders"]) == {"bcf", "fcb"}, "Missing reverse order")
            for record in variant["orders"].values():
                require(digest(ROOT / record["evidence_path"]) == record["evidence_sha256"], "Changed six-update record")

    process_count = observation_count = warm_count = 0
    for pattern in ("final2-matrix0-*.json", "final2-small0-*.json", "final2-geometry6-*.json"):
        for path in sorted(RAW.glob(pattern)):
            record = read(path)
            require(record["execution_pass"] is True and record["exit_code"] == 0, "Failed measurement")
            require(record["binary_sha256"] in {b["binary_sha256"] for b in builds.values()}, "Unpinned measurement binary")
            require(record["fixture_sha256"] == digest(ROOT / record["fixture"]), "Changed fixture")
            require(record["runner_sha256"] == digest(ROOT / "benchmarks/gpu-native-memory.py"), "Changed timing runner")
            process_count += 1
            observation_count += len(record["observations"])
            for o in record["observations"]:
                require(o["converged"] is True and o["iterations"] > 0 and o["wall_ms"] > 0, "Invalid measurement")
                require(math.isfinite(o["energy_hartree"]) and math.isfinite(o["wall_ms"]), "Nonfinite measurement")
            if record["binary_sha256"] == final["binary_sha256"] and record["policy"] == "resident" and record["mode"] != "fresh-session":
                for o in record["observations"][1:]:
                    require(all(o["gpu"][k] == 0 for k in ("buffer_allocations", "pipeline_compilations", "device_requests")), "Warm allocation")
                    warm_count += 1
            evidence[str(path.relative_to(ROOT))] = digest(path)
    require(process_count == 78 and observation_count == 342, "Unexpected timing coverage")

    regression = read(HERE / "maintained-final2.json")
    require(regression["passed"] is True, "Maintained regression failed")
    repair_runs = read(HERE / "final2-test-compile-repair-v2.json")
    require(test_repair is not None and repair_runs["test_sha256"] == test_repair["current_sha256"], "Missing verified test overlay")
    require(len(repair_runs["runs"]) >= 1 and repair_runs["runs"][0]["exit_code"] == 0, "Test repair verification failed")
    require("1 passed; 0 failed" in repair_runs["runs"][0]["stdout"], "Repaired test did not run")
    gates = read(HERE / "final2-consumers-verified.json")
    require(audit_tool_repair is not None and gates["audit_cli_sha256"] == audit_tool_repair["current_sha256"], "Unverified audit-tool overlay")
    require(len(gates["runs"]) == 3 and {r["name"] for r in gates["runs"]} ==
            {"tb-doctests", "stda-all-features", "all-target-consumers"}, "Incomplete consumer coverage")
    require(all(r["exit_code"] == 0 and not r["timed_out"] for r in gates["runs"]), "Consumer gate failed")
    for filename in ("maintained-final2.json", "final2-consumers.json", "final2-consumers-verified.json",
                     "final2-test-compile-repair.json", "final2-test-compile-repair-v2.json",
                     "final2-test-annotation-provenance.json", "final2-all-target-v3.json", "final2-physical0-summary.json",
                     "final2-matrix0-summary.json", "final2-small0-summary.json", "final2-geometry6-summary.json"):
        evidence[str((HERE / filename).relative_to(ROOT))] = digest(HERE / filename)
    test_counts = [tuple(map(int, m)) for r in gates["runs"] for m in
                   re.findall(r"test result: ok\. (\d+) passed; (\d+) failed; (\d+) ignored", r["stdout"])]
    audit = {
        "candidate_binary": final["binary"], "binary_sha256": final["binary_sha256"],
        "source_archive": final["source_archive"], "source_archive_sha256": final["source_archive_sha256"],
        "archived_files_checked": archived, "production_files_checked": production,
        "archived_files_missing": missing, "current_archived_file_differences": current_differences,
        "benchmarked_runtime_source_unchanged": True, "test_only_post_freeze_repair": test_repair,
        "recovery_only_audit_tool_post_freeze_repair": audit_tool_repair,
        "changed_tb_paths_from_baseline": changed_production, "patch_sha256": digest(patch_path),
        "head_at_audit": subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                                         text=True, check=True, timeout=10).stdout.strip(),
        "physical_observations": len(observations), "physical_stationarity_passed": True,
        "max_host_stationarity": max(o["stationarity"]["ov_max"] for o in observations),
        "max_certificate_discrepancy": max(abs(o["certificate"]["final_stationarity"] - o["stationarity"]["ov_max"]) for o in observations),
        "max_all_column_residual": max(o["metrics"]["residual_full"] for o in observations),
        "strict_all_column_gate_passed": not canonical_failures, "canonical_failures": canonical_failures,
        "timing_processes": process_count, "timing_observations": observation_count,
        "final2_warm_observations_without_allocations": warm_count,
        "cpu_energy_gates_passed": True, "six_update_gates_passed": True,
        "uniform_speedup": all(r["delta_percent"] <= 0 for r in campaign_rows),
        "five_mode_large_case_peak_rss_reduced": all(r["rss_bytes"]["candidate"] < r["rss_bytes"]["baseline"] for r in campaign_rows if r["n"] > 528),
        "all_large_case_peak_rss_reduced": all(r["rss_bytes"]["candidate"] < r["rss_bytes"]["baseline"] for r in campaign_rows if r["n"] > 528)
            and all(r["variants"]["final2"]["max_rss_bytes"] < r["variants"]["baseline"]["max_rss_bytes"] for r in extended["rows"]),
        "six_update_sequence_delta_percent": {str(r["n"]): {
            order: 100 * (r["variants"]["final2"]["orders"][order]["sequence_ms"] /
                          r["variants"]["baseline"]["orders"][order]["sequence_ms"] - 1)
            for order in ("bcf", "fcb")} for r in extended["rows"]},
        "maintained_test_counts": {"listed": regression["listed_tests"],
            "serial": regression["serial_event_counts"], "cpu": regression["cpu_event_counts"]},
        "consumer_test_result_counts": test_counts,
        "optional_openblas_link_validated": False,
        "optional_backend_failure_record": "final2-test-compile-repair.json",
        "maintained_regression_passed": True, "integrity_passed": True,
        "qualification": "Diagnostic physical audits materialize host state; timed energy-only trajectories are separate. Internal trigger changed 1.8e-5 to 1.9e-5; the independent 2e-5 stationarity gate is unchanged. Canonical-orbital residual acceptance remains open.",
        "evidence_sha256": evidence,
    }
    (HERE / "final-audit.json").write_text(json.dumps(audit, indent=2, allow_nan=False) + "\n")
    print(json.dumps({k: v for k, v in audit.items() if k != "evidence_sha256"}, indent=2))


if __name__ == "__main__":
    main()
