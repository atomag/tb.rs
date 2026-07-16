#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import math
import os
import re
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
VALIDATION_DIR = ROOT_DIR / "ref" / "tblite" / "test" / "validation"
CLI_DIR = ROOT_DIR / "ref" / "tblite" / "test" / "cli"
FORTRAN_SOURCE_DIR = ROOT_DIR / "ref" / "tblite"
DEFAULT_FORTRAN_BUILD_DIR = FORTRAN_SOURCE_DIR / "build"
FORTRAN_BIN = DEFAULT_FORTRAN_BUILD_DIR / "app" / "tblite"
RUST_BIN = ROOT_DIR / "target" / "release" / "examples" / "parity_properties"
TIME_BIN = Path("/usr/bin/time")
REPORT_DIR = ROOT_DIR / "reports"
DEFAULT_JSON = REPORT_DIR / "tblite_fixture_parity.json"
DEFAULT_MARKDOWN = REPORT_DIR / "tblite_fixture_parity.md"
DEFAULT_REPEATS = 1
DEFAULT_FAIL_TOL_PER_ATOM = 1.0e-8
DEFAULT_ACCURACY = 1.0e-3


VALIDATION_ORDER = [
    "01_h3+",
    "02_heada",
    "03_etlicl-",
    "04_nebeo",
    "05_b3o3me3",
    "06_bic221",
    "07_bipyrrol",
    "08_ketene",
    "09_fccf",
    "10_nenacl",
    "11_crown6+",
    "12_mgcl2h2o2",
    "13_al3n3h6",
    "14_sif5-",
    "15_ylid",
    "16_fshsf2",
    "17_c6cl6",
    "18_nebz",
    "19_knapht+",
    "20_cacp2",
]


CLI_CASES = [
    {
        "label": "cli/01b-gfn2xtb",
        "input": CLI_DIR / "01-ala-xab.xyz",
        "input_format": "auto",
        "input_unit": "angstrom",
        "charge": 0,
        "unpaired": 0,
        "spin_polarized": False,
        "etemp": None,
        "max_iterations": None,
        "notes": "tblite CLI XYZ input",
    },
    {
        "label": "cli/02b-gfn2xtb",
        "input": CLI_DIR / "02-trp-xao.mol",
        "input_format": "sdf",
        "input_unit": "angstrom",
        "charge": 0,
        "unpaired": 0,
        "spin_polarized": False,
        "etemp": 200.0,
        "max_iterations": None,
        "guess": "sad",
        "notes": "tblite CLI MOL input; normalized to SAD guess",
    },
    {
        "label": "cli/02b-gfn2xtb-ceh-guess",
        "input": CLI_DIR / "02-trp-xao.mol",
        "input_format": "sdf",
        "input_unit": "angstrom",
        "charge": 0,
        "unpaired": 0,
        "spin_polarized": False,
        "etemp": 200.0,
        "max_iterations": None,
        "guess": "ceh",
        "notes": "tblite CLI MOL input with CEH initial guess",
    },
    {
        "label": "cli/03b-gfn2xtb",
        "input": CLI_DIR / "03-ser-xar.sdf",
        "input_format": "sdf",
        "input_unit": "angstrom",
        "charge": 0,
        "unpaired": 0,
        "spin_polarized": False,
        "etemp": None,
        "max_iterations": 110,
        "notes": "tblite CLI SDF input",
    },
    {
        "label": "cli/04b-gfn2xtb-spin",
        "input": CLI_DIR / "03-ser-xar.sdf",
        "input_format": "sdf",
        "input_unit": "angstrom",
        "charge": 0,
        "unpaired": 0,
        "spin_polarized": True,
        "etemp": 400.0,
        "max_iterations": None,
        "notes": "tblite CLI spin-polarized SDF input",
    },
    {
        "label": "cli/06a-ammonia-tmol",
        "input": CLI_DIR / "06-ammonia.tmol",
        "input_format": "coord",
        "input_unit": "bohr",
        "charge": 0,
        "unpaired": 0,
        "spin_polarized": False,
        "etemp": None,
        "max_iterations": None,
        "notes": "tblite CLI Turbomole input, exercised with GFN2",
    },
]


UNSUPPORTED_CLI_CASES = [
    {
        "label": "cli/04a-gfn1xtb-gen",
        "reason": "Rust mctc reader does not currently support DFTB+ GEN input",
        "input": str(CLI_DIR / "04-val-xaj.gen"),
    },
    {
        "label": "cli/05b-gfn2xtb-qchem",
        "reason": "Rust mctc reader does not currently support the qchem fixture format",
        "input": str(CLI_DIR / "05-met-xbf.qchem"),
    },
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Rust-vs-Fortran parity on tblite-provided validation and CLI fixtures."
    )
    parser.add_argument("--repeats", type=int, default=DEFAULT_REPEATS)
    parser.add_argument("--json-output", default=str(DEFAULT_JSON))
    parser.add_argument("--markdown-output", default=str(DEFAULT_MARKDOWN))
    parser.add_argument("--cases", nargs="*", default=[])
    parser.add_argument(
        "--suite",
        choices=["all", "validation", "cli"],
        default="all",
        help="Fixture suite to run (default: all).",
    )
    parser.add_argument(
        "--fail-tol-per-atom",
        type=float,
        default=DEFAULT_FAIL_TOL_PER_ATOM,
    )
    parser.add_argument(
        "--accuracy",
        type=float,
        default=DEFAULT_ACCURACY,
        help=f"tblite accuracy factor passed to Rust --accuracy and Fortran --acc (default: {DEFAULT_ACCURACY:g}).",
    )
    parser.add_argument(
        "--skip-rust-build",
        action="store_true",
        help="Use existing target/release/examples/parity_properties.",
    )
    parser.add_argument(
        "--fortran-build-dir",
        default=str(DEFAULT_FORTRAN_BUILD_DIR),
    )
    parser.add_argument("--rebuild-fortran", action="store_true")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be >= 1")
    if args.accuracy <= 0.0:
        parser.error("--accuracy must be > 0")
    return args


def ensure_fortran_binary(build_dir: Path, rebuild: bool) -> Path:
    fortran_bin = build_dir / "app" / "tblite"
    if fortran_bin.is_file() and not rebuild:
        return fortran_bin
    if not (build_dir / "CMakeCache.txt").is_file():
        subprocess.run(
            ["cmake", "-S", str(FORTRAN_SOURCE_DIR), "-B", str(build_dir), "-G", "Ninja"],
            cwd=ROOT_DIR,
            check=True,
        )
    subprocess.run(
        ["cmake", "--build", str(build_dir), "--target", "tblite"],
        cwd=ROOT_DIR,
        check=True,
    )
    if not fortran_bin.is_file():
        raise RuntimeError(f"Fortran tblite binary not found after build: {fortran_bin}")
    return fortran_bin


def ensure_rust_binary(skip_build: bool) -> None:
    if skip_build and RUST_BIN.is_file():
        return
    env = os.environ.copy()
    env["RUSTFLAGS"] = "-Awarnings"
    subprocess.run(
        [
            "cargo",
            "build",
            "-q",
            "-p",
            "tb-cli",
            "--release",
            "--features",
            "parity-tools",
            "--example",
            "parity_properties",
        ],
        cwd=ROOT_DIR,
        env=env,
        check=True,
    )
    if not RUST_BIN.is_file():
        raise RuntimeError(f"Rust parity binary not found: {RUST_BIN}")


def detect_time_flags() -> list[str] | None:
    if not TIME_BIN.is_file():
        return None
    for flags in (["-l"], ["-v"]):
        probe = subprocess.run(
            [str(TIME_BIN), *flags, "/usr/bin/true"],
            cwd=ROOT_DIR,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            check=False,
        )
        if probe.returncode == 0:
            return flags
    return None


def parse_max_rss_mib(stderr_text: str) -> float:
    bsd_match = re.search(
        r"^\s*(\d+)\s+maximum resident set size\s*$",
        stderr_text,
        flags=re.IGNORECASE | re.MULTILINE,
    )
    if bsd_match:
        return float(bsd_match.group(1)) / (1024.0 * 1024.0)

    gnu_match = re.search(
        r"^Maximum resident set size \(kbytes\):\s*(\d+)\s*$",
        stderr_text,
        flags=re.MULTILINE,
    )
    if gnu_match:
        return float(gnu_match.group(1)) / 1024.0

    raise RuntimeError(f"failed to parse max RSS from time output:\n{stderr_text}")


def ru_maxrss_to_mib(ru_maxrss: float) -> float:
    if sys.platform == "darwin":
        return ru_maxrss / (1024.0 * 1024.0)
    return ru_maxrss / 1024.0


def run_measured(
    cmd: list[str],
    *,
    env: dict[str, str],
    output_path: Path,
    time_flags: list[str] | None,
) -> tuple[int, float, float]:
    if time_flags is None:
        started = time.perf_counter()
        pid = os.fork()
        if pid == 0:
            with output_path.open("w") as stdout_handle:
                os.dup2(stdout_handle.fileno(), 1)
                os.dup2(stdout_handle.fileno(), 2)
                os.execvpe(cmd[0], cmd, env)
            os._exit(127)
        _, status, rusage = os.wait4(pid, 0)
        return (
            os.waitstatus_to_exitcode(status),
            time.perf_counter() - started,
            ru_maxrss_to_mib(float(rusage.ru_maxrss)),
        )

    started = time.perf_counter()
    with output_path.open("w") as stdout_handle:
        completed = subprocess.run(
            [str(TIME_BIN), *time_flags, *cmd],
            cwd=ROOT_DIR,
            env=env,
            stdout=stdout_handle,
            stderr=subprocess.PIPE,
            text=True,
            check=False,
        )
    elapsed_s = time.perf_counter() - started
    stderr_text = completed.stderr or ""
    if stderr_text:
        with output_path.open("a") as stdout_handle:
            stdout_handle.write("\n")
            stdout_handle.write(stderr_text)
    return completed.returncode, elapsed_s, parse_max_rss_mib(stderr_text)


def validation_charge(label: str) -> int:
    if label.endswith("+"):
        return 1
    if label.endswith("-"):
        return -1
    return 0


def validation_cases() -> list[dict[str, object]]:
    cases: list[dict[str, object]] = []
    for label in VALIDATION_ORDER:
        cases.append(
            {
                "label": f"validation/{label}",
                "input": VALIDATION_DIR / label / "coord",
                "input_format": "coord",
                "input_unit": "bohr",
                "charge": validation_charge(label),
                "unpaired": 0,
                "spin_polarized": False,
                "etemp": None,
                "max_iterations": None,
                "notes": "tblite validation coord fixture",
            }
        )
    return cases


def select_cases(args: argparse.Namespace) -> tuple[list[dict[str, object]], list[dict[str, str]]]:
    cases: list[dict[str, object]] = []
    unsupported: list[dict[str, str]] = []
    if args.suite in {"all", "validation"}:
        cases.extend(validation_cases())
    if args.suite in {"all", "cli"}:
        cases.extend(CLI_CASES)
        unsupported.extend(UNSUPPORTED_CLI_CASES)
    if args.cases:
        selected = set(args.cases)
        cases = [case for case in cases if str(case["label"]) in selected]
        unsupported = [case for case in unsupported if case["label"] in selected]
    return cases, unsupported


def rust_args_for(case: dict[str, object], accuracy: float) -> list[str]:
    guess = str(case.get("guess", "sad"))
    args = [
        str(RUST_BIN),
        str(case["input"]),
        "--method",
        "gfn2",
        "--guess",
        guess,
        "--input-format",
        str(case["input_format"]),
        "--input-unit",
        str(case["input_unit"]),
    ]
    charge = int(case["charge"])
    unpaired = int(case["unpaired"])
    if charge != 0:
        args.append(f"--charge={charge}")
    if unpaired != 0:
        args.extend(["--unpaired", str(unpaired)])
    if bool(case["spin_polarized"]):
        args.append("--spin-polarized")
    if case["etemp"] is not None:
        args.extend(["--etemp", str(float(case["etemp"]))])
    if case["max_iterations"] is not None:
        args.extend(["--iterations", str(int(case["max_iterations"]))])
    args.extend(["--accuracy", f"{accuracy:g}"])
    return args


def fortran_args_for(
    case: dict[str, object],
    json_path: Path,
    grad_path: Path,
    accuracy: float,
) -> list[str]:
    guess = str(case.get("guess", "sad"))
    args = [
        str(FORTRAN_BIN),
        "run",
        str(case["input"]),
        "--method",
        "gfn2",
        "--guess",
        guess,
        "--json",
        str(json_path),
        "--grad",
        str(grad_path),
        "--no-restart",
        "-s",
    ]
    charge = int(case["charge"])
    unpaired = int(case["unpaired"])
    if charge != 0:
        args.extend(["--charge", str(charge)])
    if unpaired != 0:
        args.extend(["--spin", str(unpaired)])
    if bool(case["spin_polarized"]):
        args.append("--spin-polarized")
    if case["etemp"] is not None:
        args.extend(["--etemp", str(float(case["etemp"]))])
    if case["max_iterations"] is not None:
        args.extend(["--iterations", str(int(case["max_iterations"]))])
    args.extend(["--acc", f"{accuracy:g}"])
    return args


def parse_rust_output(path: Path) -> dict[str, object]:
    values: dict[str, str] = {}
    for line in path.read_text(errors="replace").splitlines():
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip()

    def parse_csv(name: str) -> list[float]:
        raw = values.get(name, "")
        return [float(item) for item in raw.split(",") if item]

    return {
        "energy": float(values["total_energy_ha"]),
        "converged": str(values.get("converged", "")).lower() == "true",
        "iterations": int(values.get("iterations", "0") or 0),
        "gradient": parse_csv("gradient_data"),
        "virial": parse_csv("stress_data"),
    }


def summarize_failure(path: Path) -> str:
    lines = [line.strip() for line in path.read_text(errors="replace").splitlines() if line.strip()]
    if not lines:
        return "no diagnostic output"
    for line in reversed(lines):
        if "Error:" in line or "Fatal" in line or "ERROR STOP" in line or "not compatible" in line:
            return line
    return lines[-1]


def max_abs_delta(lhs: list[float], rhs: list[float]) -> float:
    if len(lhs) != len(rhs):
        return math.nan
    return max((abs(a - b) for a, b in zip(lhs, rhs)), default=0.0)


def fmt_sci(value: float | None) -> str:
    if value is None or math.isnan(value):
        return "n/a"
    return f"{value:.12e}"


def fmt_float(value: float | None, digits: int = 4) -> str:
    if value is None or math.isnan(value):
        return "n/a"
    return f"{value:.{digits}f}"


def median(values: list[float]) -> float:
    return statistics.median(values) if values else math.nan


def performance_summary(times: list[float], rss_values: list[float]) -> dict[str, float]:
    return {
        "elapsed_s_median": median(times),
        "max_rss_mib_median": median(rss_values),
    }


def run_case(
    case: dict[str, object],
    *,
    tmp_dir: Path,
    build_dir: Path,
    repeats: int,
    time_flags: list[str] | None,
    fail_tol_per_atom: float,
    accuracy: float,
) -> dict[str, object]:
    label = str(case["label"])
    safe_label = re.sub(r"[^A-Za-z0-9_.-]+", "_", label)

    rust_outputs: list[dict[str, object]] = []
    rust_times: list[float] = []
    rust_rss: list[float] = []
    for rep in range(repeats):
        out = tmp_dir / f"{safe_label}.rust.{rep}.txt"
        env = os.environ.copy()
        env["OMP_NUM_THREADS"] = "1"
        rc, elapsed_s, max_rss_mib = run_measured(
            rust_args_for(case, accuracy),
            env=env,
            output_path=out,
            time_flags=time_flags,
        )
        rust_times.append(elapsed_s)
        rust_rss.append(max_rss_mib)
        if rc != 0:
            return {
                "label": label,
                "source": label.split("/", 1)[0],
                "status": "fail",
                "failure": {"side": "rust", "message": summarize_failure(out)},
                "rust": performance_summary(rust_times, rust_rss),
                "case": serializable_case(case),
            }
        rust_outputs.append(parse_rust_output(out))

    fortran_outputs: list[dict[str, object]] = []
    fortran_times: list[float] = []
    fortran_rss: list[float] = []
    for rep in range(repeats):
        json_path = tmp_dir / f"{safe_label}.fortran.{rep}.json"
        grad_path = tmp_dir / f"{safe_label}.fortran.{rep}.grad"
        out = tmp_dir / f"{safe_label}.fortran.{rep}.log"
        env = os.environ.copy()
        env["OMP_NUM_THREADS"] = "1"
        env["DYLD_LIBRARY_PATH"] = str(build_dir)
        rc, elapsed_s, max_rss_mib = run_measured(
            fortran_args_for(case, json_path, grad_path, accuracy),
            env=env,
            output_path=out,
            time_flags=time_flags,
        )
        fortran_times.append(elapsed_s)
        fortran_rss.append(max_rss_mib)
        if rc != 0:
            return {
                "label": label,
                "source": label.split("/", 1)[0],
                "status": "fail",
                "failure": {"side": "fortran", "message": summarize_failure(out)},
                "rust": {
                    "energy": float(rust_outputs[-1]["energy"]),
                    "converged": bool(rust_outputs[-1]["converged"]),
                    "iterations": int(rust_outputs[-1]["iterations"]),
                    **performance_summary(rust_times, rust_rss),
                },
                "fortran": performance_summary(fortran_times, fortran_rss),
                "case": serializable_case(case),
            }
        fortran_outputs.append(json.loads(json_path.read_text()))

    rust = rust_outputs[-1]
    fortran = fortran_outputs[-1]
    rust_gradient = [float(x) for x in rust["gradient"]]
    rust_virial = [float(x) for x in rust["virial"]]
    fortran_gradient = [float(x) for x in fortran.get("gradient", [])]
    fortran_virial = [float(x) for x in fortran.get("virial", [])]
    energy_delta = float(rust["energy"]) - float(fortran["energy"])
    force_delta = max_abs_delta(rust_gradient, fortran_gradient)
    virial_delta = max_abs_delta(rust_virial, fortran_virial)
    nat = max(1, len(fortran_gradient) // 3) if fortran_gradient else 1

    energy_per_atom = abs(energy_delta) / float(nat)
    force_per_atom = force_delta / float(nat) if not math.isnan(force_delta) else math.nan
    virial_per_atom = virial_delta / float(nat) if not math.isnan(virial_delta) else math.nan
    parity_fail = (
        math.isnan(force_per_atom)
        or math.isnan(virial_per_atom)
        or energy_per_atom > fail_tol_per_atom
        or force_per_atom > fail_tol_per_atom
        or virial_per_atom > fail_tol_per_atom
    )
    converged = bool(rust["converged"])
    status = "pass" if converged and not parity_fail else "fail"

    rust_perf = performance_summary(rust_times, rust_rss)
    fortran_perf = performance_summary(fortran_times, fortran_rss)
    fortran_time = float(fortran_perf["elapsed_s_median"])
    fortran_rss_value = float(fortran_perf["max_rss_mib_median"])

    return {
        "label": label,
        "source": label.split("/", 1)[0],
        "status": status,
        "case": serializable_case(case),
        "rust": {
            "energy": float(rust["energy"]),
            "converged": converged,
            "iterations": int(rust["iterations"]),
            **rust_perf,
        },
        "fortran": {
            "energy": float(fortran["energy"]),
            **fortran_perf,
        },
        "deltas": {
            "energy_ha": energy_delta,
            "max_force": force_delta,
            "max_virial": virial_delta,
            "energy_ha_per_atom_abs": energy_per_atom,
            "max_force_per_atom": force_per_atom,
            "max_virial_per_atom": virial_per_atom,
        },
        "performance": {
            "time_ratio_rust_over_fortran": (
                rust_perf["elapsed_s_median"] / fortran_time if fortran_time > 0 else math.nan
            ),
            "rss_ratio_rust_over_fortran": (
                rust_perf["max_rss_mib_median"] / fortran_rss_value
                if fortran_rss_value > 0
                else math.nan
            ),
        },
    }


def serializable_case(case: dict[str, object]) -> dict[str, object]:
    result = dict(case)
    result["input"] = str(Path(str(result["input"])).relative_to(ROOT_DIR))
    return result


def display_path(path: Path) -> str:
    resolved = path.resolve()
    try:
        return str(resolved.relative_to(ROOT_DIR))
    except ValueError:
        return str(resolved)


def write_markdown(
    path: Path,
    *,
    json_path: Path,
    rows: list[dict[str, object]],
    unsupported: list[dict[str, str]],
    args: argparse.Namespace,
    time_flags: list[str] | None,
) -> None:
    lines = [
        "# tblite Fixture Parity + Performance",
        "",
        f"- JSON data: `{display_path(json_path)}`",
        f"- Rust binary: `{display_path(RUST_BIN)}`",
        f"- Fortran binary: `{display_path(FORTRAN_BIN)} run`",
        f"- Repeats per case: `{args.repeats}`",
        f"- Accuracy factor: `{args.accuracy:g}`",
        f"- Per-atom fail tolerance: `{args.fail_tol_per_atom:.1e}`",
        f"- Time tool: `{('/usr/bin/time ' + ' '.join(time_flags)) if time_flags else 'wait4 ru_maxrss fallback'}`",
        "- Threads: `OMP_NUM_THREADS=1` on both sides",
        "- Scope: GFN2, case-specific initial guess, gradients/virials enabled",
        "",
        "| Fixture | Status | dE (Ha) | max|dF| | max|dV| | Rust iter | Rust time s | Fortran time s | Time R/F | Rust RSS MiB | Fortran RSS MiB | RSS R/F |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        if row["status"] == "fail" and "deltas" not in row:
            failure = row.get("failure", {})
            rust = row.get("rust", {})
            fortran = row.get("fortran", {})
            rust_time = rust.get("elapsed_s_median")
            fortran_time = fortran.get("elapsed_s_median")
            rust_rss = rust.get("max_rss_mib_median")
            fortran_rss = fortran.get("max_rss_mib_median")
            time_ratio = (
                rust_time / fortran_time
                if isinstance(rust_time, float)
                and isinstance(fortran_time, float)
                and fortran_time > 0.0
                else math.nan
            )
            rss_ratio = (
                rust_rss / fortran_rss
                if isinstance(rust_rss, float)
                and isinstance(fortran_rss, float)
                and fortran_rss > 0.0
                else math.nan
            )
            lines.append(
                "| {label} | fail ({side}) | n/a | n/a | n/a | {iter} | {rt} | {ft} | {tr} | {rrss} | {frss} | {rssr} |".format(
                    label=row["label"],
                    side=failure.get("side", "unknown"),
                    iter=rust.get("iterations", "n/a"),
                    rt=fmt_float(rust_time),
                    ft=fmt_float(fortran_time),
                    tr=fmt_float(time_ratio, 3),
                    rrss=fmt_float(rust_rss, 2),
                    frss=fmt_float(fortran_rss, 2),
                    rssr=fmt_float(rss_ratio, 3),
                )
            )
            continue
        rust = row["rust"]
        fortran = row["fortran"]
        deltas = row["deltas"]
        perf = row["performance"]
        lines.append(
            "| {label} | {status} | {de} | {df} | {dv} | {iter} | {rt} | {ft} | {tr} | {rrss} | {frss} | {rssr} |".format(
                label=row["label"],
                status=row["status"],
                de=fmt_sci(deltas["energy_ha"]),
                df=fmt_sci(deltas["max_force"]),
                dv=fmt_sci(deltas["max_virial"]),
                iter=rust["iterations"],
                rt=fmt_float(rust["elapsed_s_median"]),
                ft=fmt_float(fortran["elapsed_s_median"]),
                tr=fmt_float(perf["time_ratio_rust_over_fortran"], 3),
                rrss=fmt_float(rust["max_rss_mib_median"], 2),
                frss=fmt_float(fortran["max_rss_mib_median"], 2),
                rssr=fmt_float(perf["rss_ratio_rust_over_fortran"], 3),
            )
        )

    if unsupported:
        lines.extend(["", "Unsupported tblite CLI fixtures:", ""])
        for case in unsupported:
            lines.append(f"- `{case['label']}`: {case['reason']} (`{case['input']}`)")

    noted_rows = [
        row
        for row in rows
        if row.get("case", {}).get("notes")
        and row["case"]["notes"] != "tblite validation coord fixture"
    ]
    if noted_rows:
        lines.extend(["", "Case notes:", ""])
        for row in noted_rows:
            lines.append(f"- `{row['label']}`: {row['case']['notes']}")

    failures = [row for row in rows if row["status"] != "pass"]
    if failures:
        lines.extend(["", "Failures:", ""])
        for row in failures:
            if "failure" in row:
                failure = row["failure"]
                lines.append(f"- `{row['label']}` {failure['side']} failed: `{failure['message']}`")
            else:
                deltas = row["deltas"]
                rust = row["rust"]
                lines.append(
                    f"- `{row['label']}` failed gate: |dE|/atom={deltas['energy_ha_per_atom_abs']:.3e}, "
                    f"max|dF|/atom={deltas['max_force_per_atom']:.3e}, "
                    f"max|dV|/atom={deltas['max_virial_per_atom']:.3e}, converged={rust['converged']}"
                )

    path.write_text("\n".join(lines) + "\n")


def main() -> int:
    args = parse_args()
    json_path = Path(args.json_output)
    markdown_path = Path(args.markdown_output)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.parent.mkdir(parents=True, exist_ok=True)

    build_dir = Path(args.fortran_build_dir)
    global FORTRAN_BIN
    FORTRAN_BIN = ensure_fortran_binary(build_dir, args.rebuild_fortran)
    ensure_rust_binary(args.skip_rust_build)
    time_flags = detect_time_flags()
    cases, unsupported = select_cases(args)

    rows: list[dict[str, object]] = []
    with tempfile.TemporaryDirectory(prefix="tblite-fixture-parity-") as tmp:
        tmp_dir = Path(tmp)
        for case in cases:
            print(f"RUN {case['label']}", flush=True)
            rows.append(
                run_case(
                    case,
                    tmp_dir=tmp_dir,
                    build_dir=build_dir,
                    repeats=args.repeats,
                    time_flags=time_flags,
                    fail_tol_per_atom=args.fail_tol_per_atom,
                    accuracy=args.accuracy,
                )
            )

    payload = {
        "metadata": {
            "rust_binary": display_path(RUST_BIN),
            "fortran_binary": display_path(FORTRAN_BIN),
            "repeats": args.repeats,
            "accuracy": args.accuracy,
            "fail_tol_per_atom": args.fail_tol_per_atom,
            "threads": "OMP_NUM_THREADS=1",
            "time_tool": "/usr/bin/time " + " ".join(time_flags) if time_flags else "wait4",
        },
        "cases": rows,
        "unsupported": unsupported,
    }
    json_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    write_markdown(
        markdown_path,
        json_path=json_path,
        rows=rows,
        unsupported=unsupported,
        args=args,
        time_flags=time_flags,
    )

    print(f"Wrote JSON fixture data: {json_path}")
    print(f"Wrote Markdown report: {markdown_path}")
    return 1 if any(row["status"] != "pass" for row in rows) else 0


if __name__ == "__main__":
    raise SystemExit(main())
