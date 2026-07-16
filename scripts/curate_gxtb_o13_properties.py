#!/usr/bin/env python3
"""Curate released-binary O13 public-property captures into one test oracle.

The raw captures are produced by the native and mechanically derived QEMU
forms of ``capture_final_properties.gdb``.  This curator does not calculate or
alter any property value; it only drops private SCF matrices that are outside
the O13 public contract and attaches the Rust input/spin metadata needed to
replay the same calculation.  The O12 portability study already selected the
QEMU/OMP1 Fe3O4 and QEMU/OMP4 TiO2 basins as their canonical live oracles;
those selections are not made from an O13 Rust residual.
"""

from __future__ import annotations

import hashlib
import json
import math
import struct
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RAW_ROOT = ROOT / "var/gxtb_recovery/o13_properties"
OUTPUT = (
    ROOT
    / "crates/tb/tests/fixtures/gxtb/o13_properties"
    / "released_public_properties.json"
)


CASES = (
    # name, raw capture, panel, charge, unpaired electrons, force UHF(0)
    ("owner_water", "water", "finite_owner", 0.0, 0, False),
    ("owner_methane", "owner_methane", "finite_owner", 0.0, 0, False),
    (
        "owner_water_cation",
        "owner_water_cation",
        "finite_owner",
        1.0,
        1,
        False,
    ),
    (
        "owner_hydroxyl_radical",
        "owner_hydroxyl_radical",
        "finite_owner",
        0.0,
        1,
        False,
    ),
    ("owner_so2", "owner_so2", "finite_owner", 0.0, 0, True),
    ("owner_sf6", "owner_sf6", "finite_owner", 0.0, 0, True),
    (
        "final_water_normal",
        "final_water_normal",
        "finite_final_scf",
        0.0,
        0,
        False,
    ),
    (
        "final_co2_linear",
        "final_co2_linear",
        "finite_final_scf",
        0.0,
        0,
        False,
    ),
    (
        "final_nacl_236",
        "final_nacl_236",
        "finite_final_scf",
        0.0,
        0,
        False,
    ),
    (
        "final_h2s_bent",
        "final_h2s_bent",
        "finite_final_scf",
        0.0,
        0,
        False,
    ),
    (
        "final_so2_bent",
        "final_so2_bent",
        "finite_final_scf",
        0.0,
        0,
        False,
    ),
    (
        "final_sf6_octa",
        "final_sf6_octa",
        "finite_final_scf",
        0.0,
        0,
        False,
    ),
    (
        "pbc_nacl_rocksalt",
        "pbc_nacl_rocksalt",
        "periodic_o12",
        0.0,
        0,
        False,
    ),
    (
        "pbc_diamond_si",
        "pbc_diamond_si",
        "periodic_o12",
        0.0,
        0,
        False,
    ),
    (
        "pbc_fe3o4",
        "qemu_pbc_fe3o4_omp1",
        "periodic_o12",
        0.0,
        4,
        False,
    ),
    (
        "pbc_nacoo2_layered",
        "pbc_nacoo2_layered",
        "periodic_o12",
        0.0,
        0,
        False,
    ),
    (
        "pbc_tio2_rutile",
        "qemu_pbc_tio2_rutile_omp4",
        "periodic_o12",
        0.0,
        0,
        False,
    ),
    (
        "pbc_mno2_pyrolusite",
        "pbc_mno2_pyrolusite",
        "periodic_o12",
        0.0,
        6,
        False,
    ),
    (
        "pbc_ce2o3_a_type",
        "pbc_ce2o3_a_type",
        "periodic_o12",
        0.0,
        2,
        False,
    ),
    (
        "heavy_uo2cl2",
        "uo2cl2_final/released_public_properties.raw",
        "heavy_f_final",
        0.0,
        0,
        False,
    ),
)

MN_O2_OUTCOME = (
    ROOT
    / "crates/tb/tests/fixtures/gxtb/pbc_o12/mno2_pyrolusite"
    / "released.json"
)
UO2CL2_ENGRAD = RAW_ROOT / "uo2cl2_final/uo2cl2.engrad"

# O12 established Fe3O4 as a CPU/OMP-sensitive SCF basin: the named released
# binary's terminal atomic quadrupoles differ well beyond the otherwise frozen
# O13 tolerance across these independently captured variants.  Preserve the
# raw alternatives so the test can derive a released-only portability diameter
# instead of relaxing a threshold from the Rust residual.
PORTABILITY_ENVELOPES = {
    "pbc_fe3o4": {
        "atomic_dipoles_and_spin": (
            ("native_v_omp1", "pbc_fe3o4"),
            ("qemu_a_omp4", "qemu_pbc_fe3o4_omp4"),
        ),
        "atomic_quadrupoles_and_spin": (
            ("native_v_omp1", "pbc_fe3o4"),
            ("qemu_a_omp4", "qemu_pbc_fe3o4_omp4"),
        )
    }
}

PROPERTY_PATHS = {
    "atomic_dipoles_and_spin": ("final_state", "dpat"),
    "atomic_quadrupoles_and_spin": ("final_state", "qpat"),
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def descriptor(shape: list[int], values: list[float]) -> dict[str, object]:
    if len(values) != math.prod(shape):
        raise RuntimeError(f"descriptor extent {len(values)} != shape {shape}")
    payload = struct.pack(f"<{len(values)}d", *values)
    return {
        "shape": shape,
        "sha256": hashlib.sha256(payload).hexdigest(),
        "values": values,
    }


def parse_engrad(path: Path) -> tuple[float, list[float]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    energy_marker = lines.index("# The current total energy in Eh")
    gradient_marker = lines.index("# The current gradient in Eh/bohr")
    coordinate_marker = lines.index("# The atomic numbers and current coordinates in Bohr")
    energy = float(lines[energy_marker + 2])
    gradient = [
        float(line)
        for line in lines[gradient_marker + 2 : coordinate_marker - 1]
        if line.strip() and not line.startswith("#")
    ]
    return energy, gradient


def final_outcome(name: str, natoms: int) -> dict[str, object] | None:
    if name == "pbc_mno2_pyrolusite":
        source = json.loads(MN_O2_OUTCOME.read_text(encoding="utf-8"))
        released = source["released"]
        return {
            "total_energy_hartree": released["total_energy_hartree"],
            "atomic_gradient_hartree_per_bohr": descriptor(
                [natoms, 3], released["atomic_gradient_hartree_per_bohr"]
            ),
            "lattice_gradient_hartree_per_bohr": descriptor(
                [3, 3], released["raw_lattice_gradient_hartree_per_bohr"]
            ),
            "source": {
                "path": str(MN_O2_OUTCOME.relative_to(ROOT)),
                "sha256": sha256(MN_O2_OUTCOME),
            },
        }
    if name == "heavy_uo2cl2":
        energy, gradient = parse_engrad(UO2CL2_ENGRAD)
        return {
            "total_energy_hartree": energy,
            "atomic_gradient_hartree_per_bohr": descriptor(
                [natoms, 3], gradient
            ),
            "source": {
                "path": str(UO2CL2_ENGRAD.relative_to(ROOT)),
                "sha256": sha256(UO2CL2_ENGRAD),
            },
        }
    return None


def main() -> None:
    cases = []
    binary = None
    captures = []

    for name, raw_name, panel, charge, unpaired, force_unrestricted in CASES:
        raw_path = RAW_ROOT / f"{raw_name}.json"
        raw = json.loads(raw_path.read_text(encoding="utf-8"))
        if not raw.get("complete"):
            raise RuntimeError(f"incomplete O13 capture: {raw_path}")

        if binary is None:
            binary = raw["binary"]
        elif raw["binary"] != binary:
            raise RuntimeError(f"binary provenance differs in {raw_path}")

        capture_identity = {
            "script": raw["capture"]["script"],
            "script_sha256": raw["capture"]["script_sha256"],
            "omp_num_threads": raw["capture"]["omp_num_threads"],
            "selected_runtime_variant": raw["capture"]["selected_runtime_variant"],
        }
        if capture_identity not in captures:
            captures.append(capture_identity)

        expected_nspin = raw["final_state"]["qat"]["shape"][1]
        portability_envelopes = {}
        for property_name, variants in PORTABILITY_ENVELOPES.get(name, {}).items():
            property_path = PROPERTY_PATHS[property_name]
            curated_variants = []
            for label, variant_raw_name in variants:
                variant_path = RAW_ROOT / f"{variant_raw_name}.json"
                variant = json.loads(variant_path.read_text(encoding="utf-8"))
                if not variant.get("complete"):
                    raise RuntimeError(
                        f"incomplete O13 portability capture: {variant_path}"
                    )
                if variant["binary"] != binary:
                    raise RuntimeError(
                        f"portability binary provenance differs in {variant_path}"
                    )
                if variant["input"] != raw["input"]:
                    raise RuntimeError(
                        f"portability input provenance differs in {variant_path}"
                    )
                variant_capture = {
                    "script": variant["capture"]["script"],
                    "script_sha256": variant["capture"]["script_sha256"],
                    "omp_num_threads": variant["capture"]["omp_num_threads"],
                    "selected_runtime_variant": variant["capture"][
                        "selected_runtime_variant"
                    ],
                }
                if variant_capture not in captures:
                    captures.append(variant_capture)
                descriptor = variant
                for key in property_path:
                    descriptor = descriptor[key]
                curated_variants.append(
                    {
                        "label": label,
                        "capture": variant_capture,
                        "released_iterations": variant["final_state"]["cycle"],
                        "descriptor": descriptor,
                        "boundary": {
                            "accepted_state_pc": variant["final_state"]["pc"],
                            "raw_capture": str(variant_path.relative_to(ROOT)),
                            "raw_capture_sha256": sha256(variant_path),
                        },
                    }
                )
            portability_envelopes[property_name] = curated_variants

        cases.append(
            {
                "name": name,
                "panel": panel,
                "periodic": panel == "periodic_o12",
                "input": raw["input"],
                "charge": charge,
                "unpaired_electrons": unpaired,
                "force_unrestricted": force_unrestricted,
                "expected_nspin": expected_nspin,
                # Iterations are retained as a basin diagnostic.  O12 proved
                # they are CPU/OMP sensitive even when the released public
                # observables satisfy their frozen parity criteria.
                "released_iterations": raw["final_state"]["cycle"],
                "capture": capture_identity,
                "portability_envelopes": portability_envelopes,
                "final_outcome": final_outcome(
                    name, raw["final_state"]["qat"]["shape"][0]
                ),
                "properties": {
                    # qsh is the shell-population displacement used by tblite;
                    # together with the source-owned reference occupation it
                    # uniquely fixes the printed shell populations.
                    "atomic_charges_and_spin": raw["final_state"]["qat"],
                    "shell_population_displacements_and_spin": raw["final_state"][
                        "qsh"
                    ],
                    "atomic_dipoles_and_spin": raw["final_state"]["dpat"],
                    "atomic_quadrupoles_and_spin": raw["final_state"]["qpat"],
                    "orbital_energies": raw["orbitals"]["emo"],
                    "occupations_alpha_beta": raw["orbitals"]["focc"],
                    "mayer_bond_orders_and_spin": raw["mayer_bond_orders"]["output"],
                },
                "boundary": {
                    "accepted_state_pc": raw["final_state"]["pc"],
                    "wdensity_entry_pc": raw["orbitals"]["pc_entry"],
                    "mayer_entry_pc": raw["mayer_bond_orders"]["pc_entry"],
                    "mayer_return_pc": raw["mayer_bond_orders"]["pc_return"],
                    "raw_capture": str(raw_path.relative_to(ROOT)),
                    "raw_capture_sha256": sha256(raw_path),
                },
            }
        )

    payload = {
        "schema": "gxtb-o13-released-public-property-oracle-v2",
        "source_policy": (
            "Named released-binary dynamic boundaries only; no values are "
            "derived from Rust residuals."
        ),
        "binary": binary,
        "captures": captures,
        "curator": {
            "path": str(Path(__file__).resolve().relative_to(ROOT)),
            "sha256": sha256(Path(__file__).resolve()),
        },
        # Final-product portability gate. The relative and absolute criteria
        # are alternatives: satisfying either one is a pass.
        "tolerances": {
            "atomic_charges_and_spin": {
                "relative_l2": 5.0e-3,
                "max_absolute": 5.0e-5,
            },
            "shell_population_displacements_and_spin": {
                "relative_l2": 5.0e-3,
                "max_absolute": 5.0e-5,
            },
            "atomic_dipoles_and_spin": {
                "relative_l2": 5.0e-3,
                "max_absolute": 5.0e-5,
            },
            "atomic_quadrupoles_and_spin": {
                "relative_l2": 5.0e-3,
                "max_absolute": 5.0e-5,
            },
            "orbital_energies": {
                "relative_l2": 5.0e-3,
                "max_absolute": 5.0e-5,
            },
            "occupations_alpha_beta": {
                "relative_l2": 5.0e-3,
                "max_absolute": 5.0e-5,
            },
            "mayer_bond_orders_and_spin": {
                "relative_l2": 5.0e-3,
                "max_absolute": 5.0e-5,
            },
            "total_energy_hartree": {
                "relative_l2": 5.0e-3,
                "max_absolute": 5.0e-5,
            },
            "atomic_gradient_hartree_per_bohr": {
                "relative_l2": 5.0e-3,
                "max_absolute": 5.0e-5,
            },
            "lattice_gradient_hartree_per_bohr": {
                "relative_l2": 5.0e-3,
                "max_absolute": 5.0e-5,
            },
        },
        "cases": cases,
    }

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {len(cases)} O13 cases to {OUTPUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
