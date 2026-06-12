#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
from dataclasses import dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ARM64 = ROOT / "ref" / "xtb-gxtb" / "gxtb_arm64_parity_test"
DEFAULT_XTB = DEFAULT_ARM64 / "bin" / "xtb"
DEFAULT_XTB_SHARE = DEFAULT_ARM64 / "share" / "xtb"
DEFAULT_XTB_LIB = DEFAULT_ARM64 / "lib"
DEFAULT_OUT = ROOT / "crates" / "tblite" / "tests" / "fixtures" / "gxtb"

WATER_XYZ = """3
water reference for xtb-gxtb
O  0.0000000000  0.0000000000  0.0000000000
H  0.7586020000  0.0000000000  0.5042840000
H -0.7586020000  0.0000000000  0.5042840000
"""

METHANE_XYZ = """5
methane shell-TB parity fixture
C  0.0000000000  0.0000000000  0.0000000000
H  0.6291180000  0.6291180000  0.6291180000
H -0.6291180000 -0.6291180000  0.6291180000
H -0.6291180000  0.6291180000 -0.6291180000
H  0.6291180000 -0.6291180000 -0.6291180000
"""

HYDROXYL_XYZ = """2
hydroxyl radical neutral open-shell g-xTB fixture
O  0.0000000000  0.0000000000  0.0000000000
H  0.0000000000  0.0000000000  0.9696600000
"""


@dataclass(frozen=True)
class ReferenceRun:
    name: str
    args: tuple[str, ...]
    expected_failure: bool = False


@dataclass(frozen=True)
class MoleculeFixture:
    name: str
    xyz_file: str
    xyz_text: str
    runs: tuple[ReferenceRun, ...]
    notes: tuple[str, ...]
    charge: int = 0
    unpaired: int = 0


WATER_RUNS = (
    ReferenceRun("reference", ("--gxtb", "--sp", "--json", "--pop", "--wbo")),
    ReferenceRun("molden_threshold_export", ("--gxtb", "--sp", "--molden", "0.0")),
    ReferenceRun("molden_default_export", ("--gxtb", "--sp", "--molden"), True),
)

METHANE_RUNS = (
    ReferenceRun("reference", ("--gxtb", "--sp", "--json", "--pop", "--wbo")),
)

WATER_CATION_RUNS = (
    ReferenceRun(
        "reference",
        ("--gxtb", "--sp", "--json", "--pop", "--wbo", "--chrg", "1", "--uhf", "1"),
    ),
)

HYDROXYL_RADICAL_RUNS = (
    ReferenceRun(
        "reference",
        ("--gxtb", "--sp", "--json", "--pop", "--wbo", "--chrg", "0", "--uhf", "1"),
    ),
)

MOLECULES = {
    "water": MoleculeFixture(
        name="water",
        xyz_file="water.xyz",
        xyz_text=WATER_XYZ,
        runs=WATER_RUNS,
        notes=(
            "`--json` is accepted by this g-xTB binary but did not emit xtbout.json for the water singlepoint.",
            "Bare `--molden` crashes with SIGSEGV; `--molden 0.0` emits molden.input and terminates normally.",
        ),
    ),
    "methane": MoleculeFixture(
        name="methane",
        xyz_file="methane.xyz",
        xyz_text=METHANE_XYZ,
        runs=METHANE_RUNS,
        notes=(
            "Methane final-WFN population fixture complements the LLDB shell-TB potential fixtures, which were captured at a slightly different SCF point.",
        ),
    ),
    "water_cation": MoleculeFixture(
        name="water_cation",
        xyz_file="water.xyz",
        xyz_text=WATER_XYZ,
        runs=WATER_CATION_RUNS,
        notes=(
            "Open-shell water cation final-WFN population fixture uses `--chrg 1 --uhf 1` to exercise charged/spin shell populations.",
        ),
        charge=1,
        unpaired=1,
    ),
    "hydroxyl_radical": MoleculeFixture(
        name="hydroxyl_radical",
        xyz_file="hydroxyl.xyz",
        xyz_text=HYDROXYL_XYZ,
        runs=HYDROXYL_RADICAL_RUNS,
        notes=(
            "Neutral open-shell hydroxyl radical fixture uses `--chrg 0 --uhf 1` to broaden spin-polarized final-WFN population and magnetization coverage beyond water cation.",
        ),
        charge=0,
        unpaired=1,
    ),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate checked g-xTB binary reference fixtures."
    )
    parser.add_argument(
        "--molecule",
        choices=sorted(MOLECULES),
        default="water",
        help="Named fixture molecule to generate.",
    )
    parser.add_argument("--xtb", type=Path, default=DEFAULT_XTB)
    parser.add_argument("--xtb-share", type=Path, default=DEFAULT_XTB_SHARE)
    parser.add_argument("--xtb-lib", type=Path, default=DEFAULT_XTB_LIB)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--timeout", type=float, default=90.0)
    return parser.parse_args()


def require_path(path: Path, label: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"missing {label}: {path}")


def parse_float(value: str) -> float:
    return float(value.replace("D", "E"))


def search_float(pattern: str, text: str) -> float | None:
    match = re.search(pattern, text, re.MULTILINE)
    return parse_float(match.group(1)) if match else None


def parse_scf_cycles(stdout: str) -> int | None:
    cycles = []
    pattern = re.compile(
        r"^\s*(\d+)\s+[-+]?\d+\.\d+\s+[-+]?\d+\.\d+E[-+]\d+\s+[-+]?\d+\.\d+E[-+]\d+",
        re.MULTILINE,
    )
    for match in pattern.finditer(stdout):
        cycles.append(int(match.group(1)))
    return max(cycles) if cycles else None


def parse_charges(path: Path) -> list[float]:
    if not path.exists():
        return []
    charges = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        stripped = line.strip()
        if stripped:
            charges.append(parse_float(stripped.split()[0]))
    return charges


def parse_wbo(path: Path) -> list[dict[str, float | int]]:
    if not path.exists():
        return []
    entries: list[dict[str, float | int]] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        parts = line.split()
        if len(parts) == 3:
            entries.append(
                {
                    "atom_i": int(parts[0]),
                    "atom_j": int(parts[1]),
                    "value": parse_float(parts[2]),
                }
            )
    return entries


def parse_atom_shell_table(
    stdout: str,
    marker: str,
    total_key: str,
    shell_key: str,
) -> list[dict[str, object]]:
    start = stdout.find(marker)
    if start < 0:
        return []

    entries: list[dict[str, object]] = []
    row_pattern = re.compile(
        r"^\s*(\d+)\s+(\d+)\s+([A-Za-z]{1,3})\s+"
        r"([-+]?\d+\.\d+(?:[ED][-+]?\d+)?)\s+(.+?)\s*$"
    )
    for line in stdout[start:].splitlines()[1:]:
        stripped = line.strip()
        if not stripped or stripped.startswith("-") or stripped.startswith("#"):
            if entries and stripped.startswith("-"):
                break
            continue
        match = row_pattern.match(line)
        if match is None:
            if entries:
                break
            continue

        populations = [parse_float(value) for value in match.group(5).split()]
        entries.append(
            {
                "atom": int(match.group(1)),
                "atomic_number": int(match.group(2)),
                "symbol": match.group(3),
                total_key: parse_float(match.group(4)),
                shell_key: populations,
            }
        )
    return entries


def parse_shell_populations(stdout: str) -> list[dict[str, object]]:
    """Parse g-xTB's per-atom shell population table from stdout.

    The binary prints one row per atom after the SCF orbital block.  The number
    of shell-population columns is element dependent, so rows are parsed by
    fixed leading fields followed by a variable list of floats.
    """

    return parse_atom_shell_table(
        stdout,
        "Atomic charges and shell populations",
        "charge",
        "shell_populations",
    )


def parse_shell_magnetizations(stdout: str) -> list[dict[str, object]]:
    return parse_atom_shell_table(
        stdout,
        "Atomic and shell magnetization",
        "magnetization",
        "shell_magnetizations",
    )


def parse_version(stdout: str) -> str | None:
    match = re.search(r"\* xtb version ([^ ]+ \([^)]+\))", stdout)
    return match.group(1) if match else None


def parse_output(run_dir: Path, stdout: str) -> dict[str, object]:
    return {
        "total_energy_hartree": search_float(
            r"^total energy\s+([-+]?\d+\.\d+(?:[ED][-+]?\d+)?)\s+Eh", stdout
        ),
        "electronic_energy_hartree": search_float(
            r"^electronic energy\s+([-+]?\d+\.\d+(?:[ED][-+]?\d+)?)\s+Eh", stdout
        ),
        "core_increment_energy_hartree": search_float(
            r"^core increment energy\s+([-+]?\d+\.\d+(?:[ED][-+]?\d+)?)\s+Eh", stdout
        ),
        "dispersion_energy_hartree": search_float(
            r"^dispersion energy\s+([-+]?\d+\.\d+(?:[ED][-+]?\d+)?)\s+Eh", stdout
        ),
        "gradient_norm_hartree_per_bohr": search_float(
            r":: gradient norm\s+([-+]?\d+\.\d+(?:[ED][-+]?\d+)?)\s+Eh/a0", stdout
        ),
        "homo_lumo_gap_ev": search_float(
            r":: HOMO-LUMO gap\s+([-+]?\d+\.\d+(?:[ED][-+]?\d+)?)\s+eV", stdout
        ),
        "scf_cycles": parse_scf_cycles(stdout),
        "mulliken_charges": parse_charges(run_dir / "charges"),
        "shell_populations": parse_shell_populations(stdout),
        "shell_magnetizations": parse_shell_magnetizations(stdout),
        "wbo": parse_wbo(run_dir / "wbo"),
    }


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def artifact_records(fixture_root: Path, run_dir: Path) -> list[dict[str, object]]:
    records = []
    for path in sorted(run_dir.iterdir()):
        if path.is_file():
            records.append(
                {
                    "path": str(path.relative_to(fixture_root)),
                    "sha256": sha256(path),
                    "bytes": path.stat().st_size,
                }
            )
    return records


def signal_name(return_code: int) -> str | None:
    if return_code >= 0:
        return None
    try:
        return signal.Signals(-return_code).name
    except ValueError:
        return f"signal_{-return_code}"


def run_xtb(
    xtb: Path,
    run: ReferenceRun,
    fixture_root: Path,
    xyz_file: str,
    env: dict[str, str],
    timeout: float,
) -> dict[str, object]:
    run_dir = fixture_root / run.name
    if run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True)

    command = [str(xtb), *run.args, f"../{xyz_file}"]
    proc = subprocess.run(
        command,
        cwd=run_dir,
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=timeout,
    )
    stdout_path = run_dir / "stdout.txt"
    stderr_path = run_dir / "stderr.txt"
    stdout_path.write_text(proc.stdout, encoding="utf-8", errors="replace")
    stderr_path.write_text(proc.stderr, encoding="utf-8", errors="replace")

    return {
        "name": run.name,
        "arguments": [*run.args, f"../{xyz_file}"],
        "return_code": proc.returncode,
        "expected_failure": run.expected_failure,
        "signal": signal_name(proc.returncode),
        "parsed": parse_output(run_dir, proc.stdout),
        "artifacts": artifact_records(fixture_root, run_dir),
    }


def main() -> None:
    args = parse_args()
    xtb = args.xtb.resolve()
    xtb_share = args.xtb_share.resolve()
    xtb_lib = args.xtb_lib.resolve()
    out_root = args.out.resolve()
    molecule = MOLECULES[args.molecule]

    require_path(xtb, "xtb-gxtb binary")
    require_path(xtb_share, "xtb-gxtb shared data directory")
    require_path(xtb_lib, "xtb-gxtb library directory")

    fixture_root = out_root / molecule.name
    fixture_root.mkdir(parents=True, exist_ok=True)
    (fixture_root / molecule.xyz_file).write_text(molecule.xyz_text, encoding="utf-8")

    env = os.environ.copy()
    env["XTBPATH"] = str(xtb_share)
    dyld_entries = [str(xtb_lib)]
    if env.get("DYLD_LIBRARY_PATH"):
        dyld_entries.append(env["DYLD_LIBRARY_PATH"])
    env["DYLD_LIBRARY_PATH"] = os.pathsep.join(dyld_entries)

    runs = [
        run_xtb(xtb, run, fixture_root, molecule.xyz_file, env, args.timeout)
        for run in molecule.runs
    ]
    version = next(
        (
            parse_version((fixture_root / run["name"] / "stdout.txt").read_text())
            for run in runs
            if run["return_code"] == 0
        ),
        None,
    )

    fixture = {
        "schema_version": 1,
        "name": molecule.name,
        "method": "gxtb",
        "binary": {
            "path": str(xtb.relative_to(ROOT)) if xtb.is_relative_to(ROOT) else str(xtb),
            "version": version,
        },
        "input": {
            "charge": molecule.charge,
            "unpaired": molecule.unpaired,
            "coordinate_unit": "angstrom",
            "xyz_file": molecule.xyz_file,
            "sha256": sha256(fixture_root / molecule.xyz_file),
        },
        "notes": list(molecule.notes),
        "runs": runs,
    }
    (fixture_root / "fixture.json").write_text(
        json.dumps(fixture, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
