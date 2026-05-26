#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TBLITE = ROOT / "ref" / "tblite" / "build" / "app" / "tblite"
DEFAULT_OUT = ROOT / "crates" / "tblite" / "tests" / "fixtures" / "solvation"
DEFAULT_ACCURACY = 1.0e-3


@dataclass(frozen=True)
class FixtureCase:
    name: str
    input_path: str
    method: str
    charge: int
    unpaired: int
    solvation_kind: str
    born_kernel: str | None
    solvent: str
    solution_state: str
    include_cds: bool
    include_shift: bool
    include_cm5: bool


CASES = [
    FixtureCase(
        name="01e-gfn2xtb-solv",
        input_path="ref/tblite/test/cli/01-ala-xab.xyz",
        method="gfn2",
        charge=0,
        unpaired=0,
        solvation_kind="alpb",
        born_kernel="still",
        solvent="21.3",
        solution_state="gsolv",
        include_cds=False,
        include_shift=False,
        include_cm5=False,
    ),
    FixtureCase(
        name="02e-gfn2xtb-solv",
        input_path="ref/tblite/test/cli/02-trp-xao.mol",
        method="gfn2",
        charge=0,
        unpaired=0,
        solvation_kind="gbsa",
        born_kernel="p16",
        solvent="acetone",
        solution_state="bar1mol",
        include_cds=True,
        include_shift=True,
        include_cm5=True,
    ),
    FixtureCase(
        name="03e-gfn2xtb-solv",
        input_path="ref/tblite/test/cli/03-ser-xar.sdf",
        method="gfn2",
        charge=0,
        unpaired=0,
        solvation_kind="cpcm",
        born_kernel=None,
        solvent="inf",
        solution_state="gsolv",
        include_cds=False,
        include_shift=False,
        include_cm5=False,
    ),
    FixtureCase(
        name="04e-gfn2xtb-solv",
        input_path="ref/tblite/test/cli/03-ser-xar.sdf",
        method="gfn2",
        charge=0,
        unpaired=0,
        solvation_kind="gbsa",
        born_kernel="p16",
        solvent="thf",
        solution_state="gsolv",
        include_cds=True,
        include_shift=True,
        include_cm5=True,
    ),
    FixtureCase(
        name="05e-gfn2xtb-solv",
        input_path="ref/tblite/test/cli/05-met-xbf.qchem",
        method="gfn2",
        charge=0,
        unpaired=0,
        solvation_kind="gbsa",
        born_kernel="p16",
        solvent="thf",
        solution_state="gsolv",
        include_cds=False,
        include_shift=False,
        include_cm5=False,
    ),
    FixtureCase(
        name="nh4_plus_gfn2_alpb_water_reference",
        input_path="tests/parity_systems/NH4_plus.xyz",
        method="gfn2",
        charge=1,
        unpaired=0,
        solvation_kind="alpb",
        born_kernel="still",
        solvent="water",
        solution_state="reference",
        include_cds=True,
        include_shift=True,
        include_cm5=True,
    ),
    FixtureCase(
        name="no3_minus_gfn2_gbsa_water_reference",
        input_path="tests/parity_systems/NO3_minus.xyz",
        method="gfn2",
        charge=-1,
        unpaired=0,
        solvation_kind="gbsa",
        born_kernel="p16",
        solvent="water",
        solution_state="reference",
        include_cds=True,
        include_shift=True,
        include_cm5=True,
    ),
    FixtureCase(
        name="bf3_gfn2_cpcm_water",
        input_path="tests/parity_systems/BF3.xyz",
        method="gfn2",
        charge=0,
        unpaired=0,
        solvation_kind="cpcm",
        born_kernel=None,
        solvent="water",
        solution_state="gsolv",
        include_cds=False,
        include_shift=False,
        include_cm5=False,
    ),
    FixtureCase(
        name="nh4_plus_gfn2_cpcm_water",
        input_path="tests/parity_systems/NH4_plus.xyz",
        method="gfn2",
        charge=1,
        unpaired=0,
        solvation_kind="cpcm",
        born_kernel=None,
        solvent="water",
        solution_state="gsolv",
        include_cds=False,
        include_shift=False,
        include_cm5=False,
    ),
    FixtureCase(
        name="no3_minus_gfn2_cpcm_water",
        input_path="tests/parity_systems/NO3_minus.xyz",
        method="gfn2",
        charge=-1,
        unpaired=0,
        solvation_kind="cpcm",
        born_kernel=None,
        solvent="water",
        solution_state="gsolv",
        include_cds=False,
        include_shift=False,
        include_cm5=False,
    ),
    FixtureCase(
        name="h2o_plus_gfn2_cpcm_water",
        input_path="tests/parity_systems/H2O_plus.xyz",
        method="gfn2",
        charge=1,
        unpaired=1,
        solvation_kind="cpcm",
        born_kernel=None,
        solvent="water",
        solution_state="gsolv",
        include_cds=False,
        include_shift=False,
        include_cm5=False,
    ),
    FixtureCase(
        name="i2_gfn2_gbsa_water_reference",
        input_path="tests/parity_systems/I2.xyz",
        method="gfn2",
        charge=0,
        unpaired=0,
        solvation_kind="gbsa",
        born_kernel="p16",
        solvent="water",
        solution_state="reference",
        include_cds=True,
        include_shift=True,
        include_cm5=True,
    ),
    FixtureCase(
        name="lacl3_gfn2_cpcm_water",
        input_path="tests/parity_systems/LaCl3.xyz",
        method="gfn2",
        charge=0,
        unpaired=0,
        solvation_kind="cpcm",
        born_kernel=None,
        solvent="water",
        solution_state="gsolv",
        include_cds=False,
        include_shift=False,
        include_cm5=False,
    ),
    FixtureCase(
        name="luf3_gfn2_cpcm_water",
        input_path="tests/parity_systems/LuF3.xyz",
        method="gfn2",
        charge=0,
        unpaired=0,
        solvation_kind="cpcm",
        born_kernel=None,
        solvent="water",
        solution_state="gsolv",
        include_cds=False,
        include_shift=False,
        include_cm5=False,
    ),
    FixtureCase(
        name="xef2_gfn2_cpcm_water",
        input_path="tests/parity_systems/XeF2.xyz",
        method="gfn2",
        charge=0,
        unpaired=0,
        solvation_kind="cpcm",
        born_kernel=None,
        solvent="water",
        solution_state="gsolv",
        include_cds=False,
        include_shift=False,
        include_cm5=False,
    ),
    FixtureCase(
        name="kmno4_gfn2_gbsa_water_reference",
        input_path="tests/parity_systems/KMnO4.xyz",
        method="gfn2",
        charge=0,
        unpaired=0,
        solvation_kind="gbsa",
        born_kernel="p16",
        solvent="water",
        solution_state="reference",
        include_cds=True,
        include_shift=True,
        include_cm5=True,
    ),
    FixtureCase(
        name="h4_square_gfn2_alpb_water_reference",
        input_path="tests/parity_systems/H4_square.xyz",
        method="gfn2",
        charge=0,
        unpaired=0,
        solvation_kind="alpb",
        born_kernel="still",
        solvent="water",
        solution_state="reference",
        include_cds=True,
        include_shift=True,
        include_cm5=True,
    ),
]


def run_tblite(tblite_bin: Path, input_path: Path, args: list[str], accuracy: float) -> dict:
    with tempfile.TemporaryDirectory(prefix="solv-fixture-") as tmpdir:
        tmpdir = Path(tmpdir)
        json_path = tmpdir / "result.json"
        grad_path = tmpdir / "result.txt"
        cmd = [
            str(tblite_bin),
            "run",
            str(input_path),
            "--method",
            args[0],
            "--charge",
            str(args[1]),
            "--spin",
            str(args[2]),
            "--acc",
            f"{accuracy:g}",
            *args[3:],
            "--json",
            str(json_path),
            "--grad",
            str(grad_path),
            "-s",
        ]
        try:
            subprocess.run(cmd, check=True, cwd=ROOT, capture_output=True, text=True)
        except subprocess.CalledProcessError as exc:
            command = " ".join(shlex.quote(arg) for arg in exc.cmd)
            raise RuntimeError(
                "tblite fixture command failed\n"
                f"command: {command}\n"
                f"exit: {exc.returncode}\n"
                f"stdout:\n{exc.stdout}\n"
                f"stderr:\n{exc.stderr}"
            ) from exc
        with json_path.open() as handle:
            return json.load(handle)


def run_case(tblite_bin: Path, case: FixtureCase, accuracy: float) -> dict:
    input_path = ROOT / case.input_path
    vacuum = run_tblite(
        tblite_bin,
        input_path,
        [case.method, str(case.charge), str(case.unpaired)],
        accuracy,
    )
    parametrized_solvation = case.include_cds or case.include_shift or case.include_cm5

    electrostatic_only = None
    if case.solvation_kind == "alpb":
        electrostatic_only = run_tblite(
            tblite_bin,
            input_path,
            [
                case.method,
                str(case.charge),
                str(case.unpaired),
                "--gbe",
                case.solvent,
            ],
            accuracy,
        )
        if parametrized_solvation:
            full = run_tblite(
                tblite_bin,
                input_path,
                [
                    case.method,
                    str(case.charge),
                    str(case.unpaired),
                    "--alpb",
                    case.solvent,
                    "--solv-state",
                    case.solution_state,
                ],
                accuracy,
            )
        else:
            full = electrostatic_only
    elif case.solvation_kind == "gbsa":
        electrostatic_only = run_tblite(
            tblite_bin,
            input_path,
            [
                case.method,
                str(case.charge),
                str(case.unpaired),
                "--gb",
                case.solvent,
            ],
            accuracy,
        )
        if parametrized_solvation:
            full = run_tblite(
                tblite_bin,
                input_path,
                [
                    case.method,
                    str(case.charge),
                    str(case.unpaired),
                    "--gbsa",
                    case.solvent,
                    "--solv-state",
                    case.solution_state,
                ],
                accuracy,
            )
        else:
            full = electrostatic_only
    elif case.solvation_kind == "cpcm":
        full = run_tblite(
            tblite_bin,
            input_path,
            [
                case.method,
                str(case.charge),
                str(case.unpaired),
                "--cpcm",
                case.solvent,
            ],
            accuracy,
        )
    else:
        raise ValueError(f"unsupported solvation kind: {case.solvation_kind}")

    return {
        "name": case.name,
        "input_path": case.input_path,
        "method": case.method,
        "charge": case.charge,
        "unpaired": case.unpaired,
        "accuracy": accuracy,
        "solvation_kind": case.solvation_kind,
        "born_kernel": case.born_kernel,
        "solvent": case.solvent,
        "solution_state": case.solution_state,
        "include_cds": case.include_cds,
        "include_shift": case.include_shift,
        "include_cm5": case.include_cm5,
        "vacuum": vacuum,
        "electrostatic_only": electrostatic_only,
        "full": full,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tblite-bin", type=Path, default=DEFAULT_TBLITE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--accuracy", type=float, default=DEFAULT_ACCURACY)
    parser.add_argument(
        "--case",
        action="append",
        dest="case_names",
        default=[],
        help="fixture case name to generate; may be repeated",
    )
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    selected_cases = CASES
    if args.case_names:
        selected = set(args.case_names)
        selected_cases = [case for case in CASES if case.name in selected]
        missing = sorted(selected.difference(case.name for case in selected_cases))
        if missing:
            raise SystemExit(f"unknown case name(s): {', '.join(missing)}")

    for case in selected_cases:
        payload = run_case(args.tblite_bin, case, args.accuracy)
        out_path = args.output_dir / f"{case.name}.json"
        with out_path.open("w") as handle:
            json.dump(payload, handle, indent=2)
            handle.write("\n")
        print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
