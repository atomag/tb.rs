#!/usr/bin/env python3
"""Dump g-xTB H0 state from the ARM64 reference binary with LLDB.

The closed g-xTB binary has the H0 implementation statically linked into the
CLI, so DYLD interposition does not see the internal Fortran call.  This helper
uses the same evidence path as the manual fixture: stop at
``___tblite_xtb_h0_MOD_get_hamiltonian``, preserve the real register/stack
arguments, step out, and dump raw descriptor headers plus candidate buffers.

The script intentionally keeps raw descriptor data in ``tmp/``.  Production Rust
should only consume curated fixtures after the descriptor meaning is understood.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shlex
import shutil
import struct
import subprocess
import tempfile
import textwrap
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ARM64 = ROOT / "ref" / "xtb-gxtb" / "gxtb_arm64_parity_test"
DEFAULT_XTB = DEFAULT_ARM64 / "bin" / "xtb"
DEFAULT_XTB_SHARE = DEFAULT_ARM64 / "share" / "xtb"
DEFAULT_XYZ = ROOT / "crates" / "tblite" / "tests" / "fixtures" / "gxtb" / "water" / "water.xyz"
DEFAULT_MOLDEN = (
    ROOT
    / "crates"
    / "tblite"
    / "tests"
    / "fixtures"
    / "gxtb"
    / "water"
    / "molden_threshold_export"
    / "molden.input"
)
DEFAULT_OUT = ROOT / "tmp" / "gxtb_h0_dump" / "lldb" / "water_h0_state.json"
ELEMENT_SYMBOLS_Z1_TO_Z103 = (
    "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne",
    "Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar", "K", "Ca",
    "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn",
    "Ga", "Ge", "As", "Se", "Br", "Kr", "Rb", "Sr", "Y", "Zr",
    "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn",
    "Sb", "Te", "I", "Xe", "Cs", "Ba", "La", "Ce", "Pr", "Nd",
    "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb",
    "Lu", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg",
    "Tl", "Pb", "Bi", "Po", "At", "Rn", "Fr", "Ra", "Ac", "Th",
    "Pa", "U", "Np", "Pu", "Am", "Cm", "Bk", "Cf", "Es", "Fm",
    "Md", "No", "Lr",
)
ATOMIC_NUMBER_BY_SYMBOL = {
    symbol.casefold(): atomic_number
    for atomic_number, symbol in enumerate(ELEMENT_SYMBOLS_Z1_TO_Z103, start=1)
}
H0_SYMBOL = "___tblite_xtb_h0_MOD_get_hamiltonian"
DIAT_TRAFO_SYMBOL = "___tblite_integral_diat_trafo_MOD_diat_trafo"
OVERLAP_CGTO_SYMBOL = "___tblite_integral_overlap_MOD_overlap_cgto"
MULTIPOLE_CGTO_SYMBOL = "___tblite_integral_multipole_MOD_multipole_cgto"
QVSZP_GET_COEFFS_SYMBOL = "___tblite_basis_qvszp_MOD_get_coeffs"
QVSZP_GET_QEFF_SYMBOL = "___tblite_basis_qvszp_MOD_get_qeff"
QVSZP_CGTO_UPDATE_SYMBOL = "___tblite_basis_qvszp_MOD_cgto_update"
MCTC_NCOORD_GET_COORDINATION_NUMBER_SYMBOL = (
    "___mctc_ncoord_type_MOD_get_coordination_number"
)
MULTICHARGE_GET_CHARGES_SYMBOL = "___multicharge_charge_MOD_get_charges"
MULTICHARGE_GET_EEQBC_CHARGES_SYMBOL = "___multicharge_charge_MOD_get_eeqbc_charges"
MULTICHARGE_PARAM_EEQBC2025_SYMBOLS = {
    "avg_cn": "___multicharge_param_eeqbc2025_MOD_get_eeqbc_avg_cn_num",
    "cap": "___multicharge_param_eeqbc2025_MOD_get_eeqbc_cap_num",
    "chi": "___multicharge_param_eeqbc2025_MOD_get_eeqbc_chi_num",
    "cov_radii": "___multicharge_param_eeqbc2025_MOD_get_eeqbc_cov_radii_num",
    "eta": "___multicharge_param_eeqbc2025_MOD_get_eeqbc_eta_num",
    "kcnchi": "___multicharge_param_eeqbc2025_MOD_get_eeqbc_kcnchi_num",
    "kqchi": "___multicharge_param_eeqbc2025_MOD_get_eeqbc_kqchi_num",
    "rad": "___multicharge_param_eeqbc2025_MOD_get_eeqbc_rad_num",
    "rvdw_scale": "___multicharge_param_eeqbc2025_MOD_get_eeqbc_rvdw_scale_num",
}
DIAT_SCALE_SYMBOL = "___tblite_xtb_gxtb_MOD_get_diat_scale"
HSCALE_SYMBOL = "___tblite_xtb_gxtb_MOD_get_hscale"
REPULSION_GET_ENERGY_SYMBOL = "___tblite_repulsion_gxtb_MOD_get_energy"
REPULSION_GET_POTENTIAL_SYMBOL = "___tblite_repulsion_gxtb_MOD_get_potential"
THIRDORDER_TWOBODY_GET_POTENTIAL_SYMBOL = (
    "___tblite_coulomb_thirdorder_twobody_MOD_get_potential"
)
ACP_GET_ACP_SYMBOL = "___tblite_acp_type_MOD_get_acp"
MFX_GET_KFOCK_SYMBOL = "___tblite_exchange_fock_MOD_get_kfock"
MFX_GET_BOCORR_KMATRIX_SYMBOL = "___tblite_exchange_fock_MOD_get_bocorr_kmatrix"
SCF_GET_DENSITY_SYMBOL = "___tblite_scf_diag_MOD_get_density"
ADD_POT_TO_H1_SYMBOL = "___tblite_scf_potential_MOD_add_pot_to_h1"
AES_NEW_MULTIPOLE_SYMBOL = "___tblite_coulomb_multipole_gxtb_MOD_new_gxtb_multipole"
SCALAR_WRITER_SYMBOLS = {
    "tb1_firstorder": "___tblite_coulomb_firstorder_MOD_get_potential",
    "tb2_charge_type": "___tblite_coulomb_charge_type_MOD_get_potential",
    "aes_multipole": "___tblite_coulomb_multipole_type_MOD_get_potential",
    "tb3_twobody": "___tblite_coulomb_thirdorder_twobody_MOD_get_potential",
    "tb3_onsite": "___tblite_coulomb_thirdorder_onsite_MOD_get_potential",
    "tb4_fourthorder": "___tblite_coulomb_fourthorder_MOD_get_potential",
    "d4s_rev": "___tblite_disp_d4_MOD_get_potential",
    "interaction_list": "___tblite_container_list_MOD_get_potential",
    "spin_polarization": "___tblite_spin_MOD_get_potential",
    "add_pot_to_h1": ADD_POT_TO_H1_SYMBOL,
}
SCALAR_POST_D4_VIRTUAL_CALLS = (
    {
        "name": "post_d4_with_overlap",
        "call_address": 0x10014E9FC,
        "return_address": 0x10014EA04,
        "target_register": "x6",
        "potential_register": "x5",
    },
    {
        "name": "post_d4_plain",
        "call_address": 0x10014EA3C,
        "return_address": 0x10014EA40,
        "target_register": "x5",
        "potential_register": "x4",
    },
)
MFX_GET_KFOCK_WORKING_AO_FOCK_DELTA_DESCRIPTOR = "cache_ao_fock_0x3b0"
MFX_GET_KFOCK_CURRENT_SOURCE_CANDIDATE_DESCRIPTOR = "cache_plus_0x140"
MFX_GET_KFOCK_CURRENT_SOURCE_CANDIDATE_ALIASES = (
    "cache_plus_0x130",
    "cache_plus_0x140",
    "cache_plus_0x158",
    "cache_plus_0x180",
)
MFX_GET_KFOCK_POST_CLUSTER3_LOOP_SNAPSHOT_ADDRESSES = {
    "0x1000cbfa8",
    "0x1000cc020",
    "0x1000cc0ac",
    "0x1000cc0b0",
    "0x1000cc0e8",
    "0x1000cc108",
}
MFX_GET_KFOCK_POST_CLUSTER3_DAXPY_CALLSITE_ADDRESS = "0x1000cc0ac"
MFX_GET_KFOCK_POST_CLUSTER3_DAXPY_AFTER_ADDRESS = "0x1000cc0b0"
MFX_GET_KFOCK_POST_CLUSTER3_SCATTER_CALLSITE_ADDRESS = "0x1000cc0e8"
MFX_GET_KFOCK_POST_CLUSTER3_SCATTER_AFTER_ADDRESSES = {"0x1000cc020", "0x1000cc108"}
MFX_GET_KFOCK_SOURCE_SETUP_CALLSITES = (
    {
        "source_line": 1582,
        "kind": "onsite_fx_symv",
        "callsite_address_hex": "0x1000cb4dc",
        "after_snapshot_address_hex": "0x1000cb4e0",
        "source_stack_name": "iStack_860",
        "target_stack_name": "iStack_580",
    },
    {
        "source_line": 2505,
        "kind": "onsite_fx_symv",
        "callsite_address_hex": "0x1000cb728",
        "after_snapshot_address_hex": "0x1000cb72c",
        "source_stack_name": "iStack_8c0",
        "target_stack_name": "iStack_5e0",
    },
)
MFX_GET_KFOCK_STABLE_PREFIX_MAX_ABS = 1.0e6
MFX_GET_KFOCK_SHELL_SCALE_CLUSTERS = {"cluster1", "cluster2", "cluster3"}


def _xyz_atomic_numbers(path: Path) -> list[int]:
    lines = path.read_text(encoding="utf-8").splitlines()
    if len(lines) < 2:
        raise ValueError(f"XYZ {path} is missing atom-count/comment lines")
    try:
        natoms = int(lines[0].strip())
    except ValueError as err:
        raise ValueError(f"XYZ {path} has invalid atom count {lines[0]!r}") from err
    if natoms <= 0 or len(lines) < natoms + 2:
        raise ValueError(
            f"XYZ {path} declares {natoms} atoms but has only {max(len(lines) - 2, 0)} rows"
        )
    atomic_numbers = []
    for atom_index, line in enumerate(lines[2 : natoms + 2], start=1):
        fields = line.split()
        if len(fields) < 4:
            raise ValueError(f"XYZ {path} atom row {atom_index} is incomplete: {line!r}")
        symbol = fields[0].casefold()
        atomic_number = ATOMIC_NUMBER_BY_SYMBOL.get(symbol)
        if atomic_number is None:
            raise ValueError(f"XYZ {path} atom row {atom_index} has unsupported element {fields[0]!r}")
        atomic_numbers.append(atomic_number)
    return atomic_numbers
MFX_GET_KFOCK_ATOM_HADAMARD_CLUSTERS = {"cluster1"}
MFX_GET_KFOCK_ONSITE_HADAMARD_CLUSTERS = {"cluster1", "cluster2", "cluster3"}
MFX_GET_KFOCK_ONSITE_HADAMARD_HELPERS = {"onsite_fx", "onsite_ri"}
MFX_GET_KFOCK_BO_SCALE_PRODUCER_LABELS = {
    ("cluster1", "atom_x6"): "AtomBondOrderCorrectionScaleDescriptor",
}
H0_ARM64_WRITEBACK_ADDRESS = 0x1001A4050
H0_ARM64_REVERSE_WRITEBACK_ADDRESS = 0x1001A4088
H0_ARM64_OVERLAP_CGTO_MATERIALIZED_ADDRESS = 0x1000DC1D8
SHELL_AO_COUNT = {"s": 1, "p": 3, "d": 5, "f": 7, "g": 9, "h": 11}
MAX_CGTO_PRIMITIVES = 12
H0_ARM64_OBJECT_SLOTS = {
    "selfenergy": 0x000,
    "hscale": 0x1B8,
    "rad": 0x348,
}
H0_X64_GHIDRA_OBJECT_SLOTS = {
    "selfenergy": 0x000,
    "cnshift": 0x060,
    "q1shift": 0x0C0,
    "q2shift": 0x120,
    "shpoly_legacy": 0x180,
    "hscale": 0x1E0,
    "shpoly": 0x270,
    "shpoly2": 0x2D0,
    "shpoly4": 0x330,
    "rad": 0x390,
}
H0_OBJECT_SLOTS_BY_LAYOUT = {
    "arm64-runtime": H0_ARM64_OBJECT_SLOTS,
    "x64-ghidra": H0_X64_GHIDRA_OBJECT_SLOTS,
}


def _signed_i64_from_u64(value: int) -> int:
    value = int(value)
    if value >= 1 << 63:
        return value - (1 << 64)
    return value


def _mfx_get_kfock_descriptor_layout_from_header_words(
    header_words: list[Any],
) -> dict[str, Any] | None:
    if len(header_words) < 4:
        return None
    try:
        words = [int(word) for word in header_words]
    except (TypeError, ValueError):
        return None

    dtype_word = words[3]
    rank = (dtype_word >> 32) & 0xFF
    type_code = (dtype_word >> 40) & 0xFF
    raw_dim_words = words[4:]
    triplet_word_count = min(len(raw_dim_words) // 3, rank) * 3
    dimension_triplets = [
        raw_dim_words[index : index + 3]
        for index in range(0, triplet_word_count, 3)
    ]

    return {
        "base_address_hex": f"0x{words[0]:x}",
        "signed_offset": _signed_i64_from_u64(words[1]),
        "element_length": words[2],
        "dtype_word": dtype_word,
        "rank": rank,
        "type_code": type_code,
        "dimension_triplets": dimension_triplets,
        "trailing_words": raw_dim_words[triplet_word_count:],
    }


def _mfx_get_kfock_is_sane_numeric_descriptor_layout(
    layout: dict[str, Any] | None,
) -> bool:
    if layout is None:
        return False
    return (
        layout.get("element_length") in {8, 40}
        and isinstance(layout.get("rank"), int)
        and 1 <= int(layout["rank"]) <= 4
        and layout.get("type_code") in {3, 5}
    )


MFX_GET_KFOCK_CALLSITE_DESCRIPTOR_KEYS = (
    "shell_scale_arg4_descriptor",
    "source_arg5_descriptor",
    "source_descriptor",
    "scale_descriptor",
    "secondary_descriptor",
    "target_stack_descriptor",
)


def _mfx_get_kfock_descriptor_with_layout(
    descriptor: Any,
) -> Any:
    if not isinstance(descriptor, dict):
        return descriptor
    if "layout" in descriptor:
        return descriptor
    header_words = descriptor.get("header_words")
    if not isinstance(header_words, list):
        return descriptor
    layout = _mfx_get_kfock_descriptor_layout_from_header_words(header_words)
    if layout is None:
        return descriptor
    enriched = dict(descriptor)
    enriched["layout"] = layout
    return enriched


def _mfx_get_kfock_callsite_snapshots_with_descriptor_layouts(
    snapshots: Any,
) -> list[Any]:
    if not isinstance(snapshots, list):
        return []
    enriched_snapshots: list[Any] = []
    for snapshot in snapshots:
        if not isinstance(snapshot, dict):
            enriched_snapshots.append(snapshot)
            continue
        enriched = dict(snapshot)
        for key in MFX_GET_KFOCK_CALLSITE_DESCRIPTOR_KEYS:
            if key in enriched:
                enriched[key] = _mfx_get_kfock_descriptor_with_layout(enriched[key])
        enriched_snapshots.append(enriched)
    return enriched_snapshots


def probe_symbol_name(probe: str) -> str:
    if probe in {"h0-wrapper", "h0-entry-return"}:
        return H0_SYMBOL
    if probe == "diat-scale":
        return DIAT_SCALE_SYMBOL
    if probe == "hscale":
        return HSCALE_SYMBOL
    if probe == "repulsion-get-energy":
        return REPULSION_GET_ENERGY_SYMBOL
    if probe == "repulsion-get-potential":
        return REPULSION_GET_POTENTIAL_SYMBOL
    if probe == "thirdorder-twobody-get-potential":
        return THIRDORDER_TWOBODY_GET_POTENTIAL_SYMBOL
    if probe == "acp-get-acp":
        return ACP_GET_ACP_SYMBOL
    if probe == "mfx-get-kfock":
        return MFX_GET_KFOCK_SYMBOL
    if probe == "mfx-get-bocorr-kmatrix":
        return MFX_GET_BOCORR_KMATRIX_SYMBOL
    if probe == "scf-get-density":
        return SCF_GET_DENSITY_SYMBOL
    if probe == "add-pot-to-h1-ranks":
        return ADD_POT_TO_H1_SYMBOL
    if probe == "scalar-writer-chain":
        return ADD_POT_TO_H1_SYMBOL
    if probe == "aes-dip-scale-use":
        return AES_NEW_MULTIPOLE_SYMBOL
    if probe == "qvszp-get-qeff":
        return QVSZP_GET_QEFF_SYMBOL
    if probe == "qvszp-cgto-update":
        return QVSZP_CGTO_UPDATE_SYMBOL
    if probe == "mctc-ncoord-get-coordination-number":
        return MCTC_NCOORD_GET_COORDINATION_NUMBER_SYMBOL
    if probe == "multicharge-get-charges":
        return MULTICHARGE_GET_CHARGES_SYMBOL
    if probe == "multicharge-get-eeqbc-charges":
        return MULTICHARGE_GET_EEQBC_CHARGES_SYMBOL
    if probe == "eeqbc-param-functions":
        return MULTICHARGE_PARAM_EEQBC2025_SYMBOLS["chi"]
    if probe in {
        "h0-object",
        "h0-object-scan",
        "h0-diat-trafo",
        "h0-overlap-cgto",
        "h0-overlap-materialized",
        "qvszp-get-coeffs",
        "h0-multipole-cgto",
        "h0-writeback",
    }:
        return H0_SYMBOL
    raise ValueError(f"unsupported g-xTB H0 LLDB probe: {probe}")


def parse_mfx_get_kfock_shell_scale_callsite(value: str) -> dict[str, Any]:
    """Parse a named get_kfock shell-scale call-site breakpoint."""
    if "=" not in value:
        raise ValueError(
            f"mfx get_kfock shell-scale callsite must be cluster=address, got {value!r}"
        )
    cluster, raw_address = value.split("=", 1)
    cluster = cluster.strip()
    if cluster not in MFX_GET_KFOCK_SHELL_SCALE_CLUSTERS:
        known = ", ".join(sorted(MFX_GET_KFOCK_SHELL_SCALE_CLUSTERS))
        raise ValueError(
            f"unsupported get_kfock shell-scale cluster {cluster!r}; known clusters: {known}"
        )
    try:
        address = int(raw_address.strip(), 0)
    except ValueError as exc:
        raise ValueError(
            f"mfx get_kfock shell-scale callsite address must be an integer, got {raw_address!r}"
        ) from exc
    if address <= 0:
        raise ValueError(
            f"mfx get_kfock shell-scale callsite address must be positive, got {raw_address!r}"
        )
    return {"cluster": cluster, "address": address}


def parse_mfx_get_kfock_atom_hadamard_callsite(value: str) -> dict[str, Any]:
    """Parse a named get_kfock atom Hadamard call-site breakpoint."""
    if "=" not in value:
        raise ValueError(
            f"mfx get_kfock atom Hadamard callsite must be cluster=address, got {value!r}"
        )
    cluster, raw_address = value.split("=", 1)
    cluster = cluster.strip()
    if cluster not in MFX_GET_KFOCK_ATOM_HADAMARD_CLUSTERS:
        known = ", ".join(sorted(MFX_GET_KFOCK_ATOM_HADAMARD_CLUSTERS))
        raise ValueError(
            f"unsupported get_kfock atom cluster {cluster!r}; known clusters: {known}"
        )
    raw_callsite_address = raw_address.strip()
    raw_after_address = None
    if ",after=" in raw_callsite_address:
        raw_callsite_address, raw_after_address = raw_callsite_address.split(
            ",after=", 1
        )
        raw_callsite_address = raw_callsite_address.strip()
        raw_after_address = raw_after_address.strip()
    try:
        address = int(raw_callsite_address, 0)
    except ValueError as exc:
        raise ValueError(
            f"mfx get_kfock atom Hadamard callsite address must be an integer, got {raw_callsite_address!r}"
        ) from exc
    if address <= 0:
        raise ValueError(
            f"mfx get_kfock atom Hadamard callsite address must be positive, got {raw_callsite_address!r}"
        )
    result = {"cluster": cluster, "address": address}
    if raw_after_address is not None:
        try:
            after_address = int(raw_after_address, 0)
        except ValueError as exc:
            raise ValueError(
                "mfx get_kfock atom Hadamard after-callsite address "
                f"must be an integer, got {raw_after_address!r}"
            ) from exc
        if after_address <= 0:
            raise ValueError(
                "mfx get_kfock atom Hadamard after-callsite address "
                f"must be positive, got {raw_after_address!r}"
            )
        result["after_address"] = after_address
    return result


def parse_mfx_get_kfock_bo_scale_producer_snapshot(value: str) -> dict[str, Any]:
    """Parse a named get_kfock BO scale producer snapshot breakpoint."""
    if ":" not in value or "=" not in value:
        raise ValueError(
            "mfx get_kfock BO scale producer snapshot must be "
            f"cluster:label=address, got {value!r}"
        )
    raw_cluster, raw_label_address = value.split(":", 1)
    raw_label, raw_address = raw_label_address.split("=", 1)
    cluster = raw_cluster.strip()
    label = raw_label.strip()
    object_slot = MFX_GET_KFOCK_BO_SCALE_PRODUCER_LABELS.get((cluster, label))
    if object_slot is None:
        known = ", ".join(
            f"{known_cluster}:{known_label}"
            for known_cluster, known_label in sorted(
                MFX_GET_KFOCK_BO_SCALE_PRODUCER_LABELS
            )
        )
        raise ValueError(
            f"unsupported get_kfock BO scale producer {cluster}:{label}; known producers: {known}"
        )
    try:
        address = int(raw_address.strip(), 0)
    except ValueError as exc:
        raise ValueError(
            "mfx get_kfock BO scale producer snapshot address "
            f"must be an integer, got {raw_address!r}"
        ) from exc
    if address <= 0:
        raise ValueError(
            "mfx get_kfock BO scale producer snapshot address "
            f"must be positive, got {raw_address!r}"
        )
    return {
        "cluster": cluster,
        "label": label,
        "object_slot": object_slot,
        "address": address,
    }


def parse_mfx_get_kfock_onsite_hadamard_callsite(value: str) -> dict[str, Any]:
    """Parse a named get_kfock onsite Hadamard call-site breakpoint."""
    if "=" not in value or ":" not in value.split("=", 1)[0]:
        raise ValueError(
            f"mfx get_kfock onsite Hadamard callsite must be cluster:helper=address, got {value!r}"
        )
    raw_label, raw_address = value.split("=", 1)
    cluster, helper = (part.strip() for part in raw_label.split(":", 1))
    if cluster not in MFX_GET_KFOCK_ONSITE_HADAMARD_CLUSTERS:
        known = ", ".join(sorted(MFX_GET_KFOCK_ONSITE_HADAMARD_CLUSTERS))
        raise ValueError(
            f"unsupported get_kfock onsite cluster {cluster!r}; known clusters: {known}"
        )
    if helper not in MFX_GET_KFOCK_ONSITE_HADAMARD_HELPERS:
        known = ", ".join(sorted(MFX_GET_KFOCK_ONSITE_HADAMARD_HELPERS))
        raise ValueError(
            f"unsupported get_kfock onsite helper {helper!r}; known helpers: {known}"
        )
    raw_callsite_address = raw_address.strip()
    raw_after_address = None
    if ",after=" in raw_callsite_address:
        raw_callsite_address, raw_after_address = raw_callsite_address.split(
            ",after=", 1
        )
        raw_callsite_address = raw_callsite_address.strip()
        raw_after_address = raw_after_address.strip()
    try:
        address = int(raw_callsite_address, 0)
    except ValueError as exc:
        raise ValueError(
            f"mfx get_kfock onsite Hadamard callsite address must be an integer, got {raw_callsite_address!r}"
        ) from exc
    if address <= 0:
        raise ValueError(
            f"mfx get_kfock onsite Hadamard callsite address must be positive, got {raw_callsite_address!r}"
        )
    result = {"cluster": cluster, "helper": helper, "address": address}
    if raw_after_address is not None:
        try:
            after_address = int(raw_after_address, 0)
        except ValueError as exc:
            raise ValueError(
                "mfx get_kfock onsite Hadamard after-callsite address "
                f"must be an integer, got {raw_after_address!r}"
            ) from exc
        if after_address <= 0:
            raise ValueError(
                "mfx get_kfock onsite Hadamard after-callsite address "
                f"must be positive, got {raw_after_address!r}"
            )
        result["after_address"] = after_address
    return result


def _mfx_get_kfock_shell_scale_callsites_literal(
    callsites: list[dict[str, Any]],
) -> str:
    entries = []
    for callsite in callsites:
        cluster = str(callsite["cluster"])
        address = int(callsite["address"])
        entries.append(f"{{'cluster': {cluster!r}, 'address': {hex(address)}}}")
    return "[" + ", ".join(entries) + "]"


def _mfx_get_kfock_atom_hadamard_callsites_literal(
    callsites: list[dict[str, Any]],
) -> str:
    entries = []
    for callsite in callsites:
        cluster = str(callsite["cluster"])
        address = int(callsite["address"])
        fields = [
            f"'cluster': {cluster!r}",
            f"'address': {hex(address)}",
        ]
        if callsite.get("after_address") is not None:
            fields.append(f"'after_address': {hex(int(callsite['after_address']))}")
        entries.append("{" + ", ".join(fields) + "}")
    return "[" + ", ".join(entries) + "]"


def _mfx_get_kfock_bo_scale_producer_snapshots_literal(
    snapshots: list[dict[str, Any]],
) -> str:
    entries = []
    for snapshot in snapshots:
        cluster = str(snapshot["cluster"])
        label = str(snapshot["label"])
        object_slot = str(
            snapshot.get("object_slot")
            or MFX_GET_KFOCK_BO_SCALE_PRODUCER_LABELS[(cluster, label)]
        )
        address = int(snapshot["address"])
        entries.append(
            "{"
            + ", ".join(
                [
                    f"'cluster': {cluster!r}",
                    f"'label': {label!r}",
                    f"'object_slot': {object_slot!r}",
                    f"'address': {hex(address)}",
                ]
            )
            + "}"
        )
    return "[" + ", ".join(entries) + "]"


def _mfx_get_kfock_onsite_hadamard_callsites_literal(
    callsites: list[dict[str, Any]],
) -> str:
    entries = []
    for callsite in callsites:
        cluster = str(callsite["cluster"])
        helper = str(callsite["helper"])
        address = int(callsite["address"])
        fields = [
            f"'cluster': {cluster!r}",
            f"'helper': {helper!r}",
            f"'address': {hex(address)}",
        ]
        if callsite.get("after_address") is not None:
            fields.append(f"'after_address': {hex(int(callsite['after_address']))}")
        entries.append("{" + ", ".join(fields) + "}")
    return "[" + ", ".join(entries) + "]"


def select_h0_object_slots(
    layout: str, requested_slots: list[str] | None = None
) -> dict[str, int]:
    """Return the object descriptor offsets for a known H0 object layout."""
    try:
        slots = H0_OBJECT_SLOTS_BY_LAYOUT[layout]
    except KeyError as exc:
        known = ", ".join(sorted(H0_OBJECT_SLOTS_BY_LAYOUT))
        raise ValueError(f"unsupported H0 object layout {layout!r}; known layouts: {known}") from exc
    if requested_slots is None:
        return dict(slots)

    missing = [name for name in requested_slots if name not in slots]
    if missing:
        known = ", ".join(sorted(slots))
        raise ValueError(
            f"unsupported H0 object slot(s) for {layout}: {', '.join(missing)}; "
            f"known slots: {known}"
        )
    return {name: slots[name] for name in requested_slots}


def parse_text_symbol_address(nm_output: str, symbol: str) -> int:
    """Return the exact global text address for a requested symbol."""
    for line in nm_output.splitlines():
        parts = line.split()
        if len(parts) == 3 and parts[1] == "T" and parts[2] == symbol:
            return int(parts[0], 16)
    raise ValueError(f"could not find global text symbol {symbol}")


def parse_h0_symbol_address(nm_output: str) -> int:
    """Return the exact global text address for the public H0 symbol."""
    return parse_text_symbol_address(nm_output, H0_SYMBOL)



def square_matrix_rows(values: list[float], nao: int) -> list[list[float]]:
    if nao <= 0:
        raise ValueError(f"nao must be positive, got {nao}")
    needed = nao * nao
    if len(values) < needed:
        raise ValueError(f"need at least {needed} doubles for a {nao}x{nao} matrix")
    return [values[row * nao : (row + 1) * nao] for row in range(nao)]


def _repo_relative_path_string(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    try:
        return str(Path(value).resolve().relative_to(ROOT))
    except (OSError, ValueError):
        return value


def _finite_matrix_values_from_descriptor(
    descriptor: dict[str, Any], nao: int, label: str
) -> list[float]:
    return _finite_values_from_descriptor(descriptor, nao * nao, label)


def _finite_values_from_descriptor(
    descriptor: dict[str, Any], count: int, label: str
) -> list[float]:
    values = descriptor.get("first_doubles")
    if not isinstance(values, list):
        raise ValueError(f"{label} descriptor is missing first_doubles")
    if len(values) < count:
        raise ValueError(
            f"{label} descriptor needs at least {count} doubles, got {len(values)}"
        )
    matrix_values: list[float] = []
    for idx, value in enumerate(values[:count]):
        if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            raise ValueError(f"{label} descriptor value {idx} is not finite: {value!r}")
        matrix_values.append(float(value))
    return matrix_values


def _finite_values_from_sequence(values: Any, count: int, label: str) -> list[float]:
    if not isinstance(values, list) or len(values) < count:
        actual = len(values) if isinstance(values, list) else type(values).__name__
        raise ValueError(f"{label} needs at least {count} doubles, got {actual}")
    finite_values: list[float] = []
    for idx, value in enumerate(values[:count]):
        if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            raise ValueError(f"{label} value {idx} is not finite: {value!r}")
        finite_values.append(float(value))
    return finite_values


def _finite_matrix_rows_from_descriptor(
    descriptor: dict[str, Any], nao: int, label: str
) -> list[list[float]]:
    matrix_values = _finite_matrix_values_from_descriptor(descriptor, nao, label)
    return square_matrix_rows(matrix_values, nao)


def _cache_descriptor_offset_sort_key(name: str, descriptor: Any) -> tuple[int, str]:
    offset_hex = descriptor.get("offset_hex") if isinstance(descriptor, dict) else None
    if isinstance(offset_hex, str):
        try:
            return (int(offset_hex, 0), name)
        except ValueError:
            pass
    prefix = "cache_plus_"
    if name.startswith(prefix):
        try:
            return (int(name.removeprefix(prefix), 0), name)
        except ValueError:
            pass
    return (2**63 - 1, name)


def _mfx_get_kfock_ao_cache_aliases(
    cache_descriptors: dict[str, Any],
    ao_cache_values: list[float],
    nao: int,
) -> list[str]:
    aliases: list[str] = []
    for name, descriptor in sorted(
        cache_descriptors.items(),
        key=lambda item: _cache_descriptor_offset_sort_key(item[0], item[1]),
    ):
        if not isinstance(descriptor, dict):
            continue
        try:
            values = _finite_matrix_values_from_descriptor(
                descriptor, nao, f"{name} cache-scan alias"
            )
        except ValueError:
            continue
        if values == ao_cache_values:
            aliases.append(name)
    return aliases


def _mfx_get_kfock_cache_alias_base_addresses(
    cache_descriptors: dict[str, Any],
    aliases: list[str],
) -> list[str]:
    base_addresses: list[str] = []
    for name in aliases:
        descriptor = cache_descriptors.get(name)
        if not isinstance(descriptor, dict):
            continue
        base_address = descriptor.get("base_address_hex")
        if isinstance(base_address, str) and base_address not in base_addresses:
            base_addresses.append(base_address)
    return base_addresses


def _mfx_get_kfock_cache_aliases_for_base(
    cache_descriptors: Any,
    base_address_hex: str,
) -> list[str]:
    if not isinstance(cache_descriptors, dict):
        return []
    aliases: list[str] = []
    for name, descriptor in sorted(
        cache_descriptors.items(),
        key=lambda item: _cache_descriptor_offset_sort_key(item[0], item[1]),
    ):
        if not isinstance(descriptor, dict):
            continue
        if descriptor.get("base_address_hex") == base_address_hex:
            aliases.append(name)
    return aliases


def _mfx_get_kfock_descriptor_trailing_address_hex(
    descriptor: Any,
) -> str | None:
    descriptor = _mfx_get_kfock_descriptor_with_layout(descriptor)
    if not isinstance(descriptor, dict):
        return None
    layout = descriptor.get("layout")
    if not isinstance(layout, dict):
        return None
    trailing_words = layout.get("trailing_words")
    if not isinstance(trailing_words, list):
        return None
    for word in reversed(trailing_words):
        if not isinstance(word, int) or isinstance(word, bool):
            continue
        if word > 0x1000:
            return f"0x{word:x}"
    return None


def _mfx_get_kfock_canonical_cache_alias(
    preferred_alias: str,
    entry_aliases: list[str],
    return_aliases: list[str],
) -> str | None:
    if preferred_alias in return_aliases or preferred_alias in entry_aliases:
        return preferred_alias
    if return_aliases:
        return return_aliases[0]
    if entry_aliases:
        return entry_aliases[0]
    return None


def _mfx_get_kfock_descriptor_matrix_rows_if_available(
    cache_descriptors: Any,
    descriptor_name: str | None,
    nao: int,
    label: str,
) -> list[list[float]] | None:
    if descriptor_name is None or not isinstance(cache_descriptors, dict):
        return None
    descriptor = cache_descriptors.get(descriptor_name)
    if not isinstance(descriptor, dict):
        return None
    try:
        return _finite_matrix_rows_from_descriptor(descriptor, nao, label)
    except ValueError:
        return None


def _mfx_get_kfock_atom_callsite_snapshots_with_scale_trailing_cache_aliases(
    selected: dict[str, Any],
    nao: int,
    cache_descriptor_name: str,
) -> list[Any]:
    snapshots = _mfx_get_kfock_callsite_snapshots_with_descriptor_layouts(
        selected.get("atom_hadamard_callsite_snapshots")
    )
    cache_entry_descriptors = selected.get("cache_scan_descriptors_entry")
    cache_return_descriptors = selected.get("cache_scan_descriptors_return")

    enriched_snapshots: list[Any] = []
    for snapshot in snapshots:
        if not isinstance(snapshot, dict):
            enriched_snapshots.append(snapshot)
            continue
        base_address_hex = _mfx_get_kfock_descriptor_trailing_address_hex(
            snapshot.get("scale_descriptor")
        )
        if base_address_hex is None:
            enriched_snapshots.append(snapshot)
            continue

        entry_aliases = _mfx_get_kfock_cache_aliases_for_base(
            cache_entry_descriptors,
            base_address_hex,
        )
        return_aliases = _mfx_get_kfock_cache_aliases_for_base(
            cache_return_descriptors,
            base_address_hex,
        )
        if not entry_aliases and not return_aliases:
            enriched_snapshots.append(snapshot)
            continue

        canonical_alias = _mfx_get_kfock_canonical_cache_alias(
            cache_descriptor_name,
            entry_aliases,
            return_aliases,
        )
        enriched = dict(snapshot)
        enriched["scale_trailing_cache_base_address_hex"] = base_address_hex
        enriched["scale_trailing_cache_entry_aliases"] = entry_aliases
        enriched["scale_trailing_cache_return_aliases"] = return_aliases
        if canonical_alias is not None:
            enriched["scale_trailing_cache_descriptor_name"] = canonical_alias
        entry_prefix = _mfx_get_kfock_descriptor_matrix_rows_if_available(
            cache_entry_descriptors,
            canonical_alias,
            nao,
            f"{canonical_alias} atom scale trailing entry alias",
        )
        if entry_prefix is not None:
            enriched["scale_trailing_cache_entry_prefix"] = entry_prefix
        return_prefix = _mfx_get_kfock_descriptor_matrix_rows_if_available(
            cache_return_descriptors,
            canonical_alias,
            nao,
            f"{canonical_alias} atom scale trailing return alias",
        )
        if return_prefix is not None:
            enriched["scale_trailing_cache_return_prefix"] = return_prefix
        enriched_snapshots.append(enriched)

    return enriched_snapshots


def _mfx_get_kfock_register_descriptors_with_layouts(
    descriptors: Any,
) -> dict[str, Any]:
    if not isinstance(descriptors, dict):
        return {}
    return {
        str(name): _mfx_get_kfock_descriptor_with_layout(descriptor)
        for name, descriptor in descriptors.items()
    }


def _mfx_get_kfock_bo_scale_producer_snapshots(selected: dict[str, Any]) -> list[Any]:
    snapshots = selected.get("bo_scale_producer_snapshots")
    if not isinstance(snapshots, list):
        return []

    atom_snapshots = _mfx_get_kfock_callsite_snapshots_with_descriptor_layouts(
        selected.get("atom_hadamard_callsite_snapshots")
    )
    atom_before_by_cluster = {}
    for atom in atom_snapshots:
        if not isinstance(atom, dict):
            continue
        phase = atom.get("phase", "before")
        if phase != "before":
            continue
        cluster = atom.get("cluster")
        if isinstance(cluster, str):
            atom_before_by_cluster.setdefault(cluster, atom)

    enriched_snapshots: list[Any] = []
    for snapshot in snapshots:
        if not isinstance(snapshot, dict):
            enriched_snapshots.append(snapshot)
            continue

        enriched: dict[str, Any] = {}
        for key in ("cluster", "label", "object_slot", "snapshot_address_hex"):
            if key in snapshot:
                enriched[key] = snapshot[key]

        register_addresses_hex = snapshot.get("register_addresses_hex")
        if isinstance(register_addresses_hex, dict):
            enriched["register_addresses_hex"] = {
                name: register_addresses_hex[name]
                for name in ("x0", "x28")
                if isinstance(register_addresses_hex.get(name), str)
            }

        register_descriptors = {
            name: descriptor
            for name, descriptor in _mfx_get_kfock_register_descriptors_with_layouts(
                snapshot.get("register_descriptors")
            ).items()
            if name in {"x0"}
        }
        if register_descriptors:
            enriched["register_descriptors"] = register_descriptors

        cluster = snapshot.get("cluster")
        label = snapshot.get("label")
        atom = atom_before_by_cluster.get(cluster) if label == "atom_x6" else None
        if isinstance(atom, dict):
            if isinstance(atom.get("snapshot_address_hex"), str):
                enriched["callsite_snapshot_address_hex"] = atom["snapshot_address_hex"]
            if isinstance(atom.get("callsite_address_hex"), str):
                enriched["callsite_address_hex"] = atom["callsite_address_hex"]
            scale_register = atom.get("scale_register")
            if isinstance(scale_register, str):
                enriched["callsite_scale_register"] = scale_register
                atom_register_addresses = atom.get("register_addresses_hex")
                if isinstance(atom_register_addresses, dict) and isinstance(
                    atom_register_addresses.get(scale_register), str
                ):
                    enriched["callsite_scale_address_hex"] = atom_register_addresses[
                        scale_register
                    ]
            if "scale_descriptor" in atom:
                enriched["callsite_scale_descriptor"] = (
                    _mfx_get_kfock_descriptor_with_layout(atom["scale_descriptor"])
                )

        enriched_snapshots.append(enriched)

    return enriched_snapshots


def _mfx_get_kfock_cache_scan_delta_values(
    selected: dict[str, Any],
    cache_descriptor_name: str,
    nao: int,
) -> list[float]:
    deltas = selected.get("cache_scan_descriptor_deltas")
    if not isinstance(deltas, dict):
        raise ValueError("mfx get_kfock call is missing cache_scan_descriptor_deltas")
    values = deltas.get(cache_descriptor_name)
    if not isinstance(values, list):
        raise ValueError(
            f"mfx get_kfock call is missing {cache_descriptor_name} cache-scan delta"
        )

    needed = nao * nao
    if len(values) < needed:
        raise ValueError(
            f"{cache_descriptor_name} cache-scan delta needs at least {needed} doubles, got {len(values)}"
        )
    matrix_values: list[float] = []
    for idx, value in enumerate(values[:needed]):
        if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            raise ValueError(
                f"{cache_descriptor_name} cache-scan delta value {idx} is not finite: {value!r}"
            )
        matrix_values.append(float(value))
    return matrix_values


def _mfx_get_kfock_require_zero_cache_scan_delta(
    selected: dict[str, Any],
    cache_descriptor_name: str,
    nao: int,
) -> None:
    delta_values = _mfx_get_kfock_cache_scan_delta_values(
        selected,
        cache_descriptor_name,
        nao,
    )
    for idx, value in enumerate(delta_values):
        if value != 0.0:
            raise ValueError(
                f"{cache_descriptor_name} cache-scan delta value {idx} "
                f"must be zero for an unchanged source candidate, got {value!r}"
            )


def _mfx_get_kfock_has_zero_cache_scan_delta(
    selected: dict[str, Any],
    cache_descriptor_name: str,
    nao: int,
) -> bool:
    try:
        delta_values = _mfx_get_kfock_cache_scan_delta_values(
            selected,
            cache_descriptor_name,
            nao,
        )
    except ValueError:
        return False
    return all(value == 0.0 for value in delta_values)


def _mfx_get_kfock_square_prefix_dimension_from_descriptor(
    descriptor: dict[str, Any],
    nao: int,
) -> int | None:
    values = descriptor.get("first_doubles")
    if not isinstance(values, list):
        return None
    extent_candidates = descriptor.get("extent_candidates")
    if not isinstance(extent_candidates, list):
        return None

    dimensions = sorted(
        {
            int(value)
            for value in extent_candidates
            if isinstance(value, int) and 1 < int(value) < nao
        },
        reverse=True,
    )
    for dimension in dimensions:
        needed = dimension * dimension
        if len(values) < needed:
            continue
        prefix = values[:needed]
        if not all(
            isinstance(value, (int, float)) and math.isfinite(float(value))
            for value in prefix
        ):
            continue
        max_abs = max((abs(float(value)) for value in prefix), default=0.0)
        if max_abs == 0.0 or max_abs > MFX_GET_KFOCK_STABLE_PREFIX_MAX_ABS:
            continue
        return dimension
    return None


def _mfx_get_kfock_has_zero_square_prefix_delta(
    selected: dict[str, Any],
    cache_descriptor_name: str,
    needed: int,
) -> bool:
    deltas = selected.get("cache_scan_descriptor_deltas")
    if not isinstance(deltas, dict):
        return False
    values = deltas.get(cache_descriptor_name)
    if not isinstance(values, list) or len(values) < needed:
        return False
    for value in values[:needed]:
        if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            return False
        if float(value) != 0.0:
            return False
    return True


def _mfx_get_kfock_square_prefix_values_from_descriptor(
    descriptor: dict[str, Any],
    dimension: int,
    label: str,
) -> list[float]:
    values = descriptor.get("first_doubles")
    if not isinstance(values, list):
        raise ValueError(f"{label} descriptor is missing first_doubles")
    needed = dimension * dimension
    if len(values) < needed:
        raise ValueError(
            f"{label} descriptor needs at least {needed} doubles for a {dimension}x{dimension} prefix"
        )
    prefix: list[float] = []
    for idx, value in enumerate(values[:needed]):
        if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            raise ValueError(f"{label} prefix value {idx} is not finite: {value!r}")
        prefix.append(float(value))
    return prefix


def _mfx_get_kfock_unchanged_nonzero_base_groups(
    selected: dict[str, Any],
    cache_descriptors: dict[str, Any],
    cache_entry_descriptors: dict[str, Any],
    nao: int,
) -> list[dict[str, Any]]:
    needed = nao * nao
    groups: list[dict[str, Any]] = []
    group_values_by_base: dict[str, list[float]] = {}

    def descriptor_start_metadata(descriptor: dict[str, Any]) -> dict[str, Any]:
        if descriptor.get("base_word_index") != 0:
            return {
                "descriptor_start_alias": None,
                "descriptor_start_header_words": None,
                "descriptor_start_extent_candidates": None,
                "descriptor_start_layout": None,
            }
        header_words = (
            descriptor.get("header_words")
            if isinstance(descriptor.get("header_words"), list)
            else None
        )
        return {
            "descriptor_start_header_words": header_words,
            "descriptor_start_extent_candidates": (
                descriptor.get("extent_candidates")
                if isinstance(descriptor.get("extent_candidates"), list)
                else None
            ),
            "descriptor_start_layout": (
                _mfx_get_kfock_descriptor_layout_from_header_words(header_words)
                if header_words is not None
                else None
            ),
        }

    for name, descriptor in sorted(
        cache_descriptors.items(),
        key=lambda item: _cache_descriptor_offset_sort_key(item[0], item[1]),
    ):
        if not isinstance(descriptor, dict):
            continue
        base_address = descriptor.get("base_address_hex")
        if not isinstance(base_address, str):
            continue
        try:
            values = _finite_matrix_values_from_descriptor(
                descriptor,
                nao,
                f"{name} unchanged cache-scan base group candidate",
            )
        except ValueError:
            continue
        max_abs = max((abs(value) for value in values[:needed]), default=0.0)
        if max_abs == 0.0 or max_abs > MFX_GET_KFOCK_STABLE_PREFIX_MAX_ABS:
            continue

        entry_descriptor = cache_entry_descriptors.get(name)
        if not isinstance(entry_descriptor, dict):
            continue
        try:
            entry_values = _finite_matrix_values_from_descriptor(
                entry_descriptor,
                nao,
                f"entry {name} unchanged cache-scan base group candidate",
            )
        except ValueError:
            continue
        if entry_values != values:
            continue
        if not _mfx_get_kfock_has_zero_cache_scan_delta(selected, name, nao):
            continue

        if base_address not in group_values_by_base:
            group_values_by_base[base_address] = values
            start_metadata = descriptor_start_metadata(descriptor)
            if descriptor.get("base_word_index") == 0:
                start_metadata["descriptor_start_alias"] = name
            groups.append(
                {
                    "base_address": base_address,
                    "aliases": [name],
                    "base_prefix": square_matrix_rows(values, nao),
                    **start_metadata,
                    "max_abs": max_abs,
                }
            )
            continue

        if group_values_by_base[base_address] != values:
            continue
        for group in groups:
            if group["base_address"] == base_address:
                group["aliases"].append(name)
                if descriptor.get("base_word_index") == 0:
                    group["descriptor_start_alias"] = name
                    start_metadata = descriptor_start_metadata(descriptor)
                    group["descriptor_start_header_words"] = start_metadata[
                        "descriptor_start_header_words"
                    ]
                    group["descriptor_start_extent_candidates"] = start_metadata[
                        "descriptor_start_extent_candidates"
                    ]
                    group["descriptor_start_layout"] = start_metadata[
                        "descriptor_start_layout"
                    ]
                group["max_abs"] = max(float(group["max_abs"]), max_abs)
                break

    return [group for group in groups if len(group["aliases"]) >= 2]


def _mfx_get_kfock_unchanged_nonzero_square_prefix_base_groups(
    selected: dict[str, Any],
    cache_descriptors: dict[str, Any],
    cache_entry_descriptors: dict[str, Any],
    nao: int,
    *,
    excluded_base_addresses: set[str],
) -> list[dict[str, Any]]:
    groups: list[dict[str, Any]] = []
    prefix_by_base: dict[str, tuple[int, list[float]]] = {}

    for name, descriptor in sorted(
        cache_descriptors.items(),
        key=lambda item: _cache_descriptor_offset_sort_key(item[0], item[1]),
    ):
        if not isinstance(descriptor, dict):
            continue
        if descriptor.get("base_word_index") != 0:
            continue
        base_address = descriptor.get("base_address_hex")
        if not isinstance(base_address, str) or base_address in excluded_base_addresses:
            continue
        header_words = (
            descriptor.get("header_words")
            if isinstance(descriptor.get("header_words"), list)
            else None
        )
        descriptor_start_layout = (
            _mfx_get_kfock_descriptor_layout_from_header_words(header_words)
            if header_words is not None
            else None
        )
        if not _mfx_get_kfock_is_sane_numeric_descriptor_layout(
            descriptor_start_layout
        ):
            continue
        dimension = _mfx_get_kfock_square_prefix_dimension_from_descriptor(
            descriptor,
            nao,
        )
        if dimension is None:
            continue
        needed = dimension * dimension
        if not _mfx_get_kfock_has_zero_square_prefix_delta(selected, name, needed):
            continue

        entry_descriptor = cache_entry_descriptors.get(name)
        if not isinstance(entry_descriptor, dict):
            continue
        try:
            values = _mfx_get_kfock_square_prefix_values_from_descriptor(
                descriptor,
                dimension,
                f"{name} unchanged square-prefix source",
            )
            entry_values = _mfx_get_kfock_square_prefix_values_from_descriptor(
                entry_descriptor,
                dimension,
                f"entry {name} unchanged square-prefix source",
            )
        except ValueError:
            continue
        if entry_values != values:
            continue

        group = {
            "base_address": base_address,
            "aliases": [],
            "descriptor_start_alias": name,
            "descriptor_start_header_words": header_words,
            "descriptor_start_extent_candidates": (
                descriptor.get("extent_candidates")
                if isinstance(descriptor.get("extent_candidates"), list)
                else None
            ),
            "descriptor_start_layout": descriptor_start_layout,
            "square_dimension": dimension,
            "square_prefix": square_matrix_rows(values, dimension),
            "max_abs": max((abs(value) for value in values), default=0.0),
        }
        groups.append(group)
        prefix_by_base[base_address] = (dimension, values)

    for group in groups:
        base_address = group["base_address"]
        dimension, values = prefix_by_base[base_address]
        needed = dimension * dimension
        for name, descriptor in sorted(
            cache_descriptors.items(),
            key=lambda item: _cache_descriptor_offset_sort_key(item[0], item[1]),
        ):
            if not isinstance(descriptor, dict):
                continue
            if descriptor.get("base_address_hex") != base_address:
                continue
            if not _mfx_get_kfock_has_zero_square_prefix_delta(selected, name, needed):
                continue
            entry_descriptor = cache_entry_descriptors.get(name)
            if not isinstance(entry_descriptor, dict):
                continue
            try:
                alias_values = _mfx_get_kfock_square_prefix_values_from_descriptor(
                    descriptor,
                    dimension,
                    f"{name} unchanged square-prefix alias",
                )
                entry_values = _mfx_get_kfock_square_prefix_values_from_descriptor(
                    entry_descriptor,
                    dimension,
                    f"entry {name} unchanged square-prefix alias",
                )
            except ValueError:
                continue
            if alias_values == values and entry_values == values:
                group["aliases"].append(name)

    return [group for group in groups if len(group["aliases"]) >= 2]


def _mfx_get_kfock_current_source_candidate_values(
    selected: dict[str, Any],
    cache_descriptors: dict[str, Any],
    cache_entry_descriptors: dict[str, Any],
    nao: int,
) -> list[float]:
    descriptor_name = MFX_GET_KFOCK_CURRENT_SOURCE_CANDIDATE_DESCRIPTOR
    descriptor = cache_descriptors.get(descriptor_name)
    if not isinstance(descriptor, dict):
        raise ValueError(
            f"mfx get_kfock call is missing {descriptor_name} current-source candidate"
        )
    entry_descriptor = cache_entry_descriptors.get(descriptor_name)
    if not isinstance(entry_descriptor, dict):
        raise ValueError(
            f"mfx get_kfock call is missing entry {descriptor_name} current-source candidate"
        )

    values = _finite_matrix_values_from_descriptor(
        descriptor,
        nao,
        f"{descriptor_name} current-source candidate",
    )
    entry_values = _finite_matrix_values_from_descriptor(
        entry_descriptor,
        nao,
        f"entry {descriptor_name} current-source candidate",
    )
    if entry_values != values:
        raise ValueError(
            f"{descriptor_name} current-source candidate changed between get_kfock entry and return"
        )
    if max((abs(value) for value in values), default=0.0) == 0.0:
        raise ValueError(f"{descriptor_name} current-source candidate must be nonzero")
    _mfx_get_kfock_require_zero_cache_scan_delta(selected, descriptor_name, nao)
    return values


def _mfx_get_kfock_current_source_candidate_aliases(
    selected: dict[str, Any],
    cache_descriptors: dict[str, Any],
    cache_entry_descriptors: dict[str, Any],
    candidate_values: list[float],
    nao: int,
) -> list[str]:
    aliases: list[str] = []
    for name in MFX_GET_KFOCK_CURRENT_SOURCE_CANDIDATE_ALIASES:
        descriptor = cache_descriptors.get(name)
        if not isinstance(descriptor, dict):
            raise ValueError(f"mfx get_kfock call is missing {name} current-source alias")
        values = _finite_matrix_values_from_descriptor(
            descriptor,
            nao,
            f"{name} current-source candidate alias",
        )
        if values != candidate_values:
            raise ValueError(
                f"{name} current-source alias does not match "
                f"{MFX_GET_KFOCK_CURRENT_SOURCE_CANDIDATE_DESCRIPTOR}"
            )

        entry_descriptor = cache_entry_descriptors.get(name)
        if not isinstance(entry_descriptor, dict):
            raise ValueError(f"mfx get_kfock call is missing entry {name} current-source alias")
        entry_values = _finite_matrix_values_from_descriptor(
            entry_descriptor,
            nao,
            f"entry {name} current-source candidate alias",
        )
        if entry_values != candidate_values:
            raise ValueError(f"entry {name} current-source alias does not match return state")
        _mfx_get_kfock_require_zero_cache_scan_delta(selected, name, nao)
        aliases.append(name)
    return aliases


def _mfx_get_kfock_working_ao_fock_delta_stack_descriptor(
    selected: dict[str, Any],
    working_values: list[float],
) -> dict[str, Any] | None:
    stack_descriptors = selected.get("stack_descriptors_return")
    if not isinstance(stack_descriptors, dict):
        return None
    if not working_values:
        return None
    needed = len(working_values)
    for name, descriptor in sorted(stack_descriptors.items()):
        if not isinstance(descriptor, dict):
            continue
        values = descriptor.get("first_doubles")
        if not isinstance(values, list) or len(values) < needed:
            continue
        for offset in range(0, len(values) - needed + 1):
            if values[offset : offset + needed] == working_values:
                result: dict[str, Any] = {
                    "name": name,
                    "value_offset": offset,
                }
                base_address = descriptor.get("base_address_hex")
                if isinstance(base_address, str):
                    result["base_address_hex"] = base_address
                header_words = descriptor.get("header_words")
                if isinstance(header_words, list):
                    result["header_words"] = header_words
                    result["layout"] = _mfx_get_kfock_descriptor_layout_from_header_words(
                        header_words
                    )
                extent_candidates = descriptor.get("extent_candidates")
                if isinstance(extent_candidates, list):
                    result["extent_candidates"] = extent_candidates
                return result
    return None


def _mfx_get_kfock_working_ao_fock_delta_stack_window_delta_values(
    selected: dict[str, Any],
    stack_descriptor: dict[str, Any] | None,
    nao: int,
) -> list[float]:
    if stack_descriptor is None:
        raise ValueError("working AO-Fock delta is missing an owning stack descriptor")
    name = stack_descriptor.get("name")
    if not isinstance(name, str):
        raise ValueError("working AO-Fock stack descriptor is missing a string name")
    value_offset = stack_descriptor.get("value_offset")
    if not isinstance(value_offset, int) or value_offset < 0:
        raise ValueError(
            "working AO-Fock stack descriptor is missing a non-negative value_offset"
        )

    stack_descriptor_deltas = selected.get("stack_descriptor_deltas")
    if not isinstance(stack_descriptor_deltas, dict):
        raise ValueError("mfx get_kfock call is missing stack_descriptor_deltas")
    values = stack_descriptor_deltas.get(name)
    if not isinstance(values, list):
        raise ValueError(f"mfx get_kfock call is missing {name} stack descriptor delta")

    needed = nao * nao
    if value_offset + needed > len(values):
        raise ValueError(
            f"{name} stack descriptor delta needs {needed} doubles from offset "
            f"{value_offset}, got {len(values)} total"
        )

    window_values: list[float] = []
    for idx, value in enumerate(values[value_offset : value_offset + needed]):
        if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            raise ValueError(
                f"{name} stack descriptor delta value {value_offset + idx} "
                f"is not finite: {value!r}"
            )
        window_values.append(float(value))
    return window_values


def _mfx_get_kfock_nonzero_delta_descriptors(
    selected: dict[str, Any],
    cache_descriptors: dict[str, Any],
    nao: int,
) -> list[str]:
    deltas = selected.get("cache_scan_descriptor_deltas")
    if not isinstance(deltas, dict):
        return []
    needed = nao * nao
    names: list[str] = []
    for name, values in sorted(
        deltas.items(),
        key=lambda item: _cache_descriptor_offset_sort_key(
            item[0], cache_descriptors.get(item[0])
        ),
    ):
        if not isinstance(values, list) or len(values) < needed:
            continue
        max_abs = 0.0
        valid = True
        for value in values[:needed]:
            if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                valid = False
                break
            max_abs = max(max_abs, abs(float(value)))
        if valid and max_abs > 0.0:
            names.append(name)
    return names


def _mfx_get_kfock_exact_matrix_matches(
    selected: dict[str, Any],
    target_values: list[float],
    section_names: list[str],
) -> list[dict[str, Any]]:
    if not target_values:
        return []
    needed = len(target_values)
    matches: list[dict[str, Any]] = []

    for section in section_names:
        records = selected.get(section)
        if not isinstance(records, dict):
            continue
        for name, record in sorted(
            records.items(),
            key=lambda item: _cache_descriptor_offset_sort_key(
                item[0], item[1] if isinstance(item[1], dict) else None
            ),
        ):
            if isinstance(record, dict):
                values = record.get("first_doubles")
            else:
                values = record
            if not isinstance(values, list) or len(values) < needed:
                continue
            for offset in range(0, len(values) - needed + 1):
                if values[offset : offset + needed] == target_values:
                    matches.append(
                        {
                            "section": section,
                            "name": name,
                            "value_offset": offset,
                        }
                    )
    return matches


def _mfx_get_kfock_internal_cache_snapshot_delta_values(
    snapshot: dict[str, Any],
    cache_descriptor_name: str,
    nao: int,
) -> list[float] | None:
    deltas = snapshot.get("cache_scan_descriptor_deltas_from_entry")
    if not isinstance(deltas, dict):
        return None
    values = deltas.get(cache_descriptor_name)
    if not isinstance(values, list):
        return None
    needed = nao * nao
    if len(values) < needed:
        return None
    matrix_values: list[float] = []
    for value in values[:needed]:
        if not isinstance(value, (int, float)) or not math.isfinite(value):
            return None
        matrix_values.append(float(value))
    return matrix_values


def _mfx_get_kfock_internal_snapshot_metadata(
    snapshot: dict[str, Any],
    snapshot_index: int,
    cache_descriptor_name: str,
) -> dict[str, Any]:
    return {
        "snapshot_index": snapshot_index,
        "snapshot_address_hex": snapshot.get("snapshot_address_hex"),
        "cache_descriptor_name": cache_descriptor_name,
        "section": "cache_scan_descriptor_deltas_from_entry",
    }


def _mfx_get_kfock_final_symmetrization_snapshots(
    selected: dict[str, Any],
    cache_descriptor_name: str,
    final_cache_values: list[float],
    nao: int,
) -> dict[str, Any] | None:
    snapshots = selected.get("internal_snapshots")
    if not isinstance(snapshots, list):
        return None

    usable: list[tuple[int, dict[str, Any], list[float]]] = []
    for snapshot_index, snapshot in enumerate(snapshots):
        if not isinstance(snapshot, dict):
            continue
        values = _mfx_get_kfock_internal_cache_snapshot_delta_values(
            snapshot,
            cache_descriptor_name,
            nao,
        )
        if values is None:
            continue
        usable.append((snapshot_index, snapshot, values))

    post_position = None
    for position, (_, _, values) in enumerate(usable):
        if values == final_cache_values:
            post_position = position
            break
    if post_position is None or post_position == 0:
        return None

    pre_index, pre_snapshot, pre_values = usable[post_position - 1]
    post_index, post_snapshot, post_values = usable[post_position]
    return {
        "pre_values": pre_values,
        "post_values": post_values,
        "pre_snapshot": _mfx_get_kfock_internal_snapshot_metadata(
            pre_snapshot,
            pre_index,
            cache_descriptor_name,
        ),
        "post_snapshot": _mfx_get_kfock_internal_snapshot_metadata(
            post_snapshot,
            post_index,
            cache_descriptor_name,
        ),
    }


def _mfx_get_kfock_post_cluster3_loop_snapshots(
    selected: dict[str, Any],
    cache_descriptor_name: str,
    nao: int,
) -> list[dict[str, Any]]:
    snapshots = selected.get("internal_snapshots")
    if not isinstance(snapshots, list):
        return []

    records: list[dict[str, Any]] = []
    for snapshot_index, snapshot in enumerate(snapshots):
        if not isinstance(snapshot, dict):
            continue
        snapshot_address = snapshot.get("snapshot_address_hex")
        if not isinstance(snapshot_address, str):
            continue
        if snapshot_address.lower() not in MFX_GET_KFOCK_POST_CLUSTER3_LOOP_SNAPSHOT_ADDRESSES:
            continue
        values = _mfx_get_kfock_internal_cache_snapshot_delta_values(
            snapshot,
            cache_descriptor_name,
            nao,
        )
        if values is None:
            continue
        record = _mfx_get_kfock_internal_snapshot_metadata(
            snapshot,
            snapshot_index,
            cache_descriptor_name,
        )
        record["ao_fock_cache_delta"] = square_matrix_rows(values, nao)
        records.append(record)
    return records


def _float_from_u64_word(word: Any, label: str) -> float:
    if not isinstance(word, int) or word < 0 or word > 0xFFFF_FFFF_FFFF_FFFF:
        raise ValueError(f"{label} must be a u64 word, got {word!r}")
    value = struct.unpack("<d", word.to_bytes(8, "little", signed=False))[0]
    if not math.isfinite(value):
        raise ValueError(f"{label} decoded to non-finite float {value!r}")
    return float(value)


def _finite_values_from_header_words(
    header_words: Any,
    count: int,
    label: str,
) -> list[float]:
    if not isinstance(header_words, list) or len(header_words) < count:
        actual = len(header_words) if isinstance(header_words, list) else type(header_words).__name__
        raise ValueError(f"{label} needs at least {count} header words, got {actual}")
    return [
        _float_from_u64_word(word, f"{label} word {index}")
        for index, word in enumerate(header_words[:count])
    ]


def _mfx_get_kfock_stack_slot_value(
    snapshot: dict[str, Any],
    slot_name: str,
    label: str,
) -> tuple[int, str]:
    stack_values = snapshot.get("stack_values")
    if not isinstance(stack_values, dict):
        raise ValueError(f"{label} snapshot is missing stack_values")
    slot = stack_values.get(slot_name)
    if not isinstance(slot, dict):
        raise ValueError(f"{label} snapshot is missing stack slot {slot_name}")
    value = slot.get("value")
    if not isinstance(value, int) or value < 0:
        raise ValueError(f"{label} stack slot {slot_name} value is invalid: {value!r}")
    value_hex = slot.get("value_hex")
    if not isinstance(value_hex, str):
        value_hex = hex(value)
    return value, value_hex


def _mfx_get_kfock_stack_slot_header_words(
    snapshot: dict[str, Any],
    slot_name: str,
    label: str,
) -> list[Any]:
    stack_descriptors = snapshot.get("stack_descriptors")
    if not isinstance(stack_descriptors, dict):
        raise ValueError(f"{label} snapshot is missing stack_descriptors")
    slot_descriptor = stack_descriptors.get(slot_name)
    if not isinstance(slot_descriptor, dict):
        raise ValueError(f"{label} snapshot is missing stack descriptor {slot_name}")
    header_words = slot_descriptor.get("header_words")
    if not isinstance(header_words, list):
        raise ValueError(f"{label} stack descriptor {slot_name} is missing header_words")
    return header_words


def _mfx_get_kfock_frame_stack_slot_name(
    snapshot: dict[str, Any],
    frame_offset: int,
    label: str,
) -> str | None:
    register_values = snapshot.get("register_values")
    if not isinstance(register_values, dict):
        return None
    fp_record = register_values.get("fp")
    sp_record = register_values.get("sp")
    if not isinstance(fp_record, dict) or not isinstance(sp_record, dict):
        return None
    fp = fp_record.get("value")
    sp = sp_record.get("value")
    if not isinstance(fp, int) or not isinstance(sp, int) or fp < sp:
        raise ValueError(f"{label} has invalid fp/sp register values")
    stack_offset = frame_offset + (fp - sp)
    if stack_offset < 0 or stack_offset % 8 != 0:
        raise ValueError(
            f"{label} frame offset {frame_offset:#x} maps to invalid stack offset {stack_offset:#x}"
        )
    return f"sp_plus_{stack_offset:#x}"


def _mfx_get_kfock_frame_slot_value(
    snapshot: dict[str, Any],
    frame_offset: int,
    label: str,
) -> tuple[int, str, str] | None:
    slot_name = _mfx_get_kfock_frame_stack_slot_name(snapshot, frame_offset, label)
    if slot_name is None:
        return None
    value, value_hex = _mfx_get_kfock_stack_slot_value(snapshot, slot_name, label)
    return value, value_hex, slot_name


def _mfx_get_kfock_frame_slot_raw_matrix(
    snapshot: dict[str, Any],
    frame_offset: int,
    nao: int,
    label: str,
) -> tuple[str, list[float]] | None:
    slot_name = _mfx_get_kfock_frame_stack_slot_name(snapshot, frame_offset, label)
    if slot_name is None:
        return None
    header_words = _mfx_get_kfock_stack_slot_header_words(snapshot, slot_name, label)
    return (
        slot_name,
        _finite_values_from_header_words(header_words, nao * nao, label),
    )


def _mfx_get_kfock_line1582_source_setup_producer(
    snapshot: dict[str, Any],
    source_vector: list[float],
    nao: int,
    label: str,
) -> dict[str, Any] | None:
    source_base = _mfx_get_kfock_frame_slot_value(snapshot, 0x360, label)
    source_offset = _mfx_get_kfock_frame_slot_value(snapshot, 0x368, label)
    source_stride = _mfx_get_kfock_frame_slot_value(snapshot, 0x3A0, label)
    target_base = _mfx_get_kfock_frame_slot_value(snapshot, 0x2E0, label)
    target_offset = _mfx_get_kfock_frame_slot_value(snapshot, 0x2E8, label)
    raw_matrix = _mfx_get_kfock_frame_slot_raw_matrix(snapshot, 0x360, nao, label)
    if (
        source_base is None
        or source_offset is None
        or source_stride is None
        or target_base is None
        or target_offset is None
        or raw_matrix is None
    ):
        return None

    source_stride_value = source_stride[0]
    if source_stride_value <= 0:
        raise ValueError(f"{label} source stride must be positive, got {source_stride_value}")
    start = _signed_i64_from_u64(source_offset[0]) + int(source_stride_value) + 1
    step = int(source_stride_value) + 1
    matrix_values = raw_matrix[1]
    selected_offsets = [start + index * step for index in range(nao)]
    if any(offset < 0 or offset >= len(matrix_values) for offset in selected_offsets):
        raise ValueError(
            f"{label} producer offsets {selected_offsets!r} exceed matrix payload length "
            f"{len(matrix_values)}"
        )
    selected = [matrix_values[int(offset)] for offset in selected_offsets]
    for index, (actual, expected) in enumerate(zip(selected, source_vector)):
        if actual != expected:
            raise ValueError(
                f"{label} producer-selected source slot {index}={actual!r} "
                f"does not match x7 source {expected!r}"
            )

    return {
        "producer_kind": "raw_matrix_diagonal_copy",
        "producer_source_frame_slot": "fp_plus_0x360",
        "producer_source_stack_slot": raw_matrix[0],
        "producer_source_base_address_hex": source_base[1],
        "producer_source_offset": _signed_i64_from_u64(source_offset[0]),
        "producer_source_stride": source_stride_value,
        "producer_target_frame_slot": "fp_plus_0x2e0",
        "producer_target_stack_slot": target_base[2],
        "producer_target_base_address_hex": target_base[1],
        "producer_target_offset": _signed_i64_from_u64(target_offset[0]),
        "producer_selected_offsets": selected_offsets,
        "producer_matrix": square_matrix_rows(matrix_values, nao),
        "source_vector_from_producer": selected,
    }


def _mfx_get_kfock_line2505_source_setup_producer(
    snapshot: dict[str, Any],
    source_vector: list[float],
    nao: int,
    label: str,
) -> dict[str, Any] | None:
    source_base = _mfx_get_kfock_frame_slot_value(snapshot, 0xC0, label)
    target_base = _mfx_get_kfock_frame_slot_value(snapshot, 0x320, label)
    raw_matrix = _mfx_get_kfock_frame_slot_raw_matrix(snapshot, 0xC0, nao, label)
    if source_base is None or target_base is None or raw_matrix is None:
        return None

    matrix_values = raw_matrix[1]
    column_sums = [
        sum(matrix_values[row * nao + column] for row in range(nao))
        for column in range(nao)
    ]
    for index, (actual, expected) in enumerate(zip(column_sums, source_vector)):
        if not math.isclose(actual, expected, rel_tol=1.0e-14, abs_tol=1.0e-14):
            raise ValueError(
                f"{label} producer column sum {index}={actual!r} "
                f"does not match x7 source {expected!r}"
            )

    return {
        "producer_kind": "raw_matrix_column_sum",
        "producer_source_frame_slot": "fp_plus_0xc0",
        "producer_source_stack_slot": raw_matrix[0],
        "producer_source_base_address_hex": source_base[1],
        "producer_target_frame_slot": "fp_plus_0x320",
        "producer_target_stack_slot": target_base[2],
        "producer_target_base_address_hex": target_base[1],
        "producer_matrix": square_matrix_rows(matrix_values, nao),
        "source_vector_from_producer": column_sums,
    }


def _mfx_get_kfock_source_setup_producer(
    snapshot: dict[str, Any],
    source_line: int,
    source_vector: list[float],
    nao: int,
    label: str,
) -> dict[str, Any] | None:
    if source_line == 1582:
        return _mfx_get_kfock_line1582_source_setup_producer(
            snapshot,
            source_vector,
            nao,
            label,
        )
    if source_line == 2505:
        return _mfx_get_kfock_line2505_source_setup_producer(
            snapshot,
            source_vector,
            nao,
            label,
        )
    return None


def _mfx_get_kfock_source_setup_callsite_snapshots(
    selected: dict[str, Any],
    nao: int,
) -> list[dict[str, Any]]:
    snapshots = selected.get("internal_snapshots")
    if not isinstance(snapshots, list):
        return []

    records: list[dict[str, Any]] = []
    target_stack_slot = "sp_plus_0x0"
    target_count_slot = "sp_plus_0x8"
    for snapshot_index, snapshot in enumerate(snapshots[:-1]):
        if not isinstance(snapshot, dict):
            continue
        snapshot_address = str(snapshot.get("snapshot_address_hex")).lower()
        callsite = next(
            (
                item
                for item in MFX_GET_KFOCK_SOURCE_SETUP_CALLSITES
                if item["callsite_address_hex"] == snapshot_address
            ),
            None,
        )
        if callsite is None:
            continue
        after_snapshot = snapshots[snapshot_index + 1]
        if not isinstance(after_snapshot, dict):
            continue
        after_address = str(after_snapshot.get("snapshot_address_hex")).lower()
        expected_after_address = str(callsite["after_snapshot_address_hex"])
        if after_address != expected_after_address:
            continue

        label = (
            f"get_kfock line {callsite['source_line']} "
            f"{callsite['source_stack_name']} -> {callsite['target_stack_name']}"
        )
        register_descriptors = snapshot.get("register_descriptors")
        if not isinstance(register_descriptors, dict):
            raise ValueError(f"{label} snapshot is missing register_descriptors")
        source_descriptor = register_descriptors.get("x7")
        if not isinstance(source_descriptor, dict):
            raise ValueError(f"{label} snapshot is missing x7 source descriptor")
        source_base_address_hex = source_descriptor.get("base_address_hex")
        if not isinstance(source_base_address_hex, str):
            raise ValueError(f"{label} x7 source descriptor is missing base_address_hex")
        source_vector = _finite_values_from_descriptor(
            source_descriptor,
            nao,
            f"{label} x7 source",
        )

        target_pointer, target_base_address_hex = _mfx_get_kfock_stack_slot_value(
            snapshot,
            target_stack_slot,
            label,
        )
        after_target_pointer, after_target_base_address_hex = (
            _mfx_get_kfock_stack_slot_value(
                after_snapshot,
                target_stack_slot,
                f"{label} after",
            )
        )
        if after_target_pointer != target_pointer:
            raise ValueError(
                f"{label} target pointer changed from {target_base_address_hex} "
                f"to {after_target_base_address_hex}"
            )
        target_value_count, _target_value_count_hex = _mfx_get_kfock_stack_slot_value(
            snapshot,
            target_count_slot,
            label,
        )
        after_target_value_count, _after_target_value_count_hex = (
            _mfx_get_kfock_stack_slot_value(
                after_snapshot,
                target_count_slot,
                f"{label} after",
            )
        )
        if after_target_value_count != target_value_count:
            raise ValueError(
                f"{label} target count changed from {target_value_count} "
                f"to {after_target_value_count}"
            )
        if target_value_count < nao:
            raise ValueError(
                f"{label} target count {target_value_count} is smaller than nao={nao}"
            )

        target_before_vector = _finite_values_from_header_words(
            _mfx_get_kfock_stack_slot_header_words(
                snapshot,
                target_stack_slot,
                label,
            ),
            nao,
            f"{label} target before",
        )
        target_after_vector = _finite_values_from_header_words(
            _mfx_get_kfock_stack_slot_header_words(
                after_snapshot,
                target_stack_slot,
                f"{label} after",
            ),
            nao,
            f"{label} target after",
        )
        record = {
            "before_snapshot_index": snapshot_index,
            "after_snapshot_index": snapshot_index + 1,
            "source_line": callsite["source_line"],
            "kind": callsite["kind"],
            "callsite_address_hex": snapshot.get("snapshot_address_hex"),
            "after_snapshot_address_hex": after_snapshot.get("snapshot_address_hex"),
            "source_stack_name": callsite["source_stack_name"],
            "target_stack_name": callsite["target_stack_name"],
            "source_register": "x7",
            "source_base_address_hex": source_base_address_hex,
            "source_vector": source_vector,
            "target_stack_slot": target_stack_slot,
            "target_base_address_hex": target_base_address_hex,
            "target_value_count": target_value_count,
            "target_before_vector": target_before_vector,
            "target_after_vector": target_after_vector,
            "target_delta_vector": [
                after - before
                for before, after in zip(target_before_vector, target_after_vector)
            ],
        }
        producer = _mfx_get_kfock_source_setup_producer(
            snapshot,
            int(callsite["source_line"]),
            source_vector,
            nao,
            label,
        )
        if producer is not None:
            record.update(producer)
        records.append(record)
    return records


def _mfx_get_kfock_cache_values_at_base(
    snapshot: dict[str, Any],
    cache_descriptor_name: str,
    target_base_address_hex: str,
    count: int,
    label: str,
) -> tuple[int, list[float]]:
    cache_descriptors = snapshot.get("cache_scan_descriptors")
    if not isinstance(cache_descriptors, dict):
        raise ValueError(f"{label} snapshot is missing cache_scan_descriptors")
    cache_descriptor = cache_descriptors.get(cache_descriptor_name)
    if not isinstance(cache_descriptor, dict):
        raise ValueError(f"{label} snapshot is missing {cache_descriptor_name}")
    cache_base_address_hex = cache_descriptor.get("base_address_hex")
    if not isinstance(cache_base_address_hex, str):
        raise ValueError(f"{label} {cache_descriptor_name} is missing base_address_hex")
    try:
        cache_base = int(cache_base_address_hex, 0)
        target_base = int(target_base_address_hex, 0)
    except ValueError as exc:
        raise ValueError(f"{label} has invalid cache/target base address") from exc
    byte_delta = target_base - cache_base
    if byte_delta < 0 or byte_delta % 8 != 0:
        raise ValueError(
            f"{label} target base {target_base_address_hex} is not an aligned slice of "
            f"{cache_descriptor_name} base {cache_base_address_hex}"
        )
    value_offset = byte_delta // 8
    values = cache_descriptor.get("first_doubles")
    if not isinstance(values, list):
        raise ValueError(f"{label} {cache_descriptor_name} is missing first_doubles")
    end = value_offset + count
    if len(values) < end:
        raise ValueError(
            f"{label} needs {count} doubles at offset {value_offset} from "
            f"{cache_descriptor_name}, got {len(values)}"
        )
    return value_offset, _finite_values_from_sequence(
        values[value_offset:end],
        count,
        label,
    )


def _mfx_get_kfock_post_cluster3_daxpy_callsite_snapshots(
    selected: dict[str, Any],
    cache_descriptor_name: str,
    nao: int,
) -> list[dict[str, Any]]:
    snapshots = selected.get("internal_snapshots")
    if not isinstance(snapshots, list):
        return []

    records: list[dict[str, Any]] = []
    for snapshot_index, snapshot in enumerate(snapshots[:-1]):
        if not isinstance(snapshot, dict):
            continue
        if (
            str(snapshot.get("snapshot_address_hex")).lower()
            != MFX_GET_KFOCK_POST_CLUSTER3_DAXPY_CALLSITE_ADDRESS
        ):
            continue
        after_snapshot = snapshots[snapshot_index + 1]
        if not isinstance(after_snapshot, dict):
            continue
        if (
            str(after_snapshot.get("snapshot_address_hex")).lower()
            != MFX_GET_KFOCK_POST_CLUSTER3_DAXPY_AFTER_ADDRESS
        ):
            continue

        register_descriptors = snapshot.get("register_descriptors")
        if not isinstance(register_descriptors, dict):
            raise ValueError("post-cluster3 DAXPY snapshot is missing register_descriptors")
        source_descriptor = register_descriptors.get("x0")
        target_descriptor = register_descriptors.get("x1")
        scale_descriptor = register_descriptors.get("x2")
        if not isinstance(source_descriptor, dict) or not isinstance(target_descriptor, dict):
            raise ValueError("post-cluster3 DAXPY snapshot is missing x0/x1 descriptors")
        if not isinstance(scale_descriptor, dict):
            raise ValueError("post-cluster3 DAXPY snapshot is missing x2 scale descriptor")
        source_base_address_hex = source_descriptor.get("base_address_hex")
        target_base_address_hex = target_descriptor.get("base_address_hex")
        if not isinstance(source_base_address_hex, str) or not isinstance(
            target_base_address_hex, str
        ):
            raise ValueError("post-cluster3 DAXPY x0/x1 descriptors need base addresses")
        header_words = scale_descriptor.get("header_words")
        if not isinstance(header_words, list) or not header_words:
            raise ValueError("post-cluster3 DAXPY x2 scale descriptor is missing header_words")

        source_vector = _finite_values_from_descriptor(
            source_descriptor,
            nao,
            "post-cluster3 DAXPY x0 source",
        )
        target_before_vector = _finite_values_from_descriptor(
            target_descriptor,
            nao,
            "post-cluster3 DAXPY x1 target before",
        )
        target_value_offset, target_after_vector = _mfx_get_kfock_cache_values_at_base(
            after_snapshot,
            cache_descriptor_name,
            target_base_address_hex,
            nao,
            "post-cluster3 DAXPY x1 target after",
        )
        target_delta_vector = [
            after - before
            for before, after in zip(target_before_vector, target_after_vector)
        ]
        records.append(
            {
                "before_snapshot_index": snapshot_index,
                "after_snapshot_index": snapshot_index + 1,
                "callsite_address_hex": snapshot.get("snapshot_address_hex"),
                "after_snapshot_address_hex": after_snapshot.get("snapshot_address_hex"),
                "source_register": "x0",
                "target_register": "x1",
                "scale_descriptor_register": "x2",
                "source_base_address_hex": source_base_address_hex,
                "target_base_address_hex": target_base_address_hex,
                "target_value_offset": target_value_offset,
                "scale": _float_from_u64_word(
                    header_words[0],
                    "post-cluster3 DAXPY x2 scale",
                ),
                "source_vector": source_vector,
                "target_before_vector": target_before_vector,
                "target_after_vector": target_after_vector,
                "target_delta_vector": target_delta_vector,
            }
        )
    return records


def _mfx_get_kfock_cache_scalar_at_offset(
    snapshot: dict[str, Any],
    cache_descriptor_name: str,
    value_offset: int,
    label: str,
) -> float:
    cache_descriptors = snapshot.get("cache_scan_descriptors")
    if not isinstance(cache_descriptors, dict):
        raise ValueError(f"{label} snapshot is missing cache_scan_descriptors")
    cache_descriptor = cache_descriptors.get(cache_descriptor_name)
    if not isinstance(cache_descriptor, dict):
        raise ValueError(f"{label} snapshot is missing {cache_descriptor_name}")
    values = cache_descriptor.get("first_doubles")
    if not isinstance(values, list) or value_offset >= len(values):
        actual = len(values) if isinstance(values, list) else type(values).__name__
        raise ValueError(
            f"{label} needs cache value at offset {value_offset}, got {actual}"
        )
    value = values[value_offset]
    if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise ValueError(f"{label} cache value {value_offset} is not finite: {value!r}")
    return float(value)


def _mfx_get_kfock_post_cluster3_scatter_snapshots(
    selected: dict[str, Any],
    cache_descriptor_name: str,
    nao: int,
) -> list[dict[str, Any]]:
    snapshots = selected.get("internal_snapshots")
    if not isinstance(snapshots, list):
        return []

    records: list[dict[str, Any]] = []
    diagonal_stride = nao + 1
    for snapshot_index, snapshot in enumerate(snapshots[:-1]):
        if not isinstance(snapshot, dict):
            continue
        if (
            str(snapshot.get("snapshot_address_hex")).lower()
            != MFX_GET_KFOCK_POST_CLUSTER3_SCATTER_CALLSITE_ADDRESS
        ):
            continue
        after_snapshot = snapshots[snapshot_index + 1]
        if not isinstance(after_snapshot, dict):
            continue
        after_address = str(after_snapshot.get("snapshot_address_hex")).lower()
        if after_address not in MFX_GET_KFOCK_POST_CLUSTER3_SCATTER_AFTER_ADDRESSES:
            continue

        register_descriptors = snapshot.get("register_descriptors")
        register_values = snapshot.get("register_values")
        register_addresses_hex = snapshot.get("register_addresses_hex")
        if not isinstance(register_descriptors, dict) or not isinstance(
            register_values, dict
        ):
            raise ValueError("post-cluster3 scatter snapshot is missing register state")
        source_descriptor = register_descriptors.get("x0")
        target_index = (register_values.get("x2") or {}).get("value")
        if not isinstance(source_descriptor, dict):
            raise ValueError("post-cluster3 scatter snapshot is missing x0 source descriptor")
        if not isinstance(target_index, int) or target_index < 0:
            raise ValueError(
                f"post-cluster3 scatter x2 target index must be nonnegative, got {target_index!r}"
            )
        if diagonal_stride <= 1 or target_index % diagonal_stride != 0:
            raise ValueError(
                f"post-cluster3 scatter target index {target_index} is not a diagonal offset for nao={nao}"
            )
        source_value_offset = target_index // diagonal_stride + 1
        header_words = source_descriptor.get("header_words")
        if not isinstance(header_words, list) or len(header_words) <= source_value_offset:
            actual = len(header_words) if isinstance(header_words, list) else type(header_words).__name__
            raise ValueError(
                f"post-cluster3 scatter x0 source needs word {source_value_offset}, got {actual}"
            )
        source_base_address_hex = None
        if isinstance(register_addresses_hex, dict):
            source_base_address_hex = register_addresses_hex.get("x0")
        if not isinstance(source_base_address_hex, str):
            source_base_address_hex = source_descriptor.get("descriptor_address_hex")
        if not isinstance(source_base_address_hex, str):
            raise ValueError("post-cluster3 scatter x0 source base address is unavailable")

        target_before = _mfx_get_kfock_cache_scalar_at_offset(
            snapshot,
            cache_descriptor_name,
            target_index,
            "post-cluster3 scatter target before",
        )
        target_after = _mfx_get_kfock_cache_scalar_at_offset(
            after_snapshot,
            cache_descriptor_name,
            target_index,
            "post-cluster3 scatter target after",
        )
        records.append(
            {
                "before_snapshot_index": snapshot_index,
                "after_snapshot_index": snapshot_index + 1,
                "callsite_address_hex": snapshot.get("snapshot_address_hex"),
                "after_snapshot_address_hex": after_snapshot.get("snapshot_address_hex"),
                "source_register": "x0",
                "target_index_register": "x2",
                "source_base_address_hex": source_base_address_hex,
                "source_value_offset": source_value_offset,
                "target_value_offset": target_index,
                "source_value": _float_from_u64_word(
                    header_words[source_value_offset],
                    "post-cluster3 scatter x0 source scalar",
                ),
                "target_before": target_before,
                "target_after": target_after,
                "target_delta": target_after - target_before,
            }
        )
    return records


def _finite_fixture_matrix_values(
    matrix: Any,
    nao: int,
    label: str,
) -> list[float]:
    if not isinstance(matrix, list) or len(matrix) != nao:
        raise ValueError(f"{label} must be a {nao}x{nao} matrix")
    values: list[float] = []
    for row_index, row in enumerate(matrix):
        if not isinstance(row, list) or len(row) != nao:
            raise ValueError(f"{label} row {row_index} must contain {nao} values")
        for column_index, value in enumerate(row):
            if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                raise ValueError(
                    f"{label}[{row_index}][{column_index}] is not finite: {value!r}"
                )
            values.append(float(value))
    return values


def augment_mfx_get_kfock_fixture_with_internal_snapshots(
    fixture: dict[str, Any],
    capture: dict[str, Any],
    *,
    call_index: int | None = None,
    cache_descriptor_name: str | None = None,
) -> dict[str, Any]:
    """Add final-symmetrization internal snapshots to an existing get_kfock fixture."""
    nao = fixture.get("nao")
    if not isinstance(nao, int) or nao <= 0:
        raise ValueError(f"mfx get_kfock fixture needs a positive integer nao, got {nao!r}")
    source = fixture.get("source")
    if not isinstance(source, dict):
        source = {}
    if call_index is None:
        source_call_index = source.get("call_index")
        if not isinstance(source_call_index, int):
            raise ValueError("mfx get_kfock fixture source is missing call_index")
        call_index = source_call_index
    if cache_descriptor_name is None:
        source_cache_descriptor_name = source.get("cache_descriptor_name")
        if not isinstance(source_cache_descriptor_name, str):
            raise ValueError("mfx get_kfock fixture source is missing cache_descriptor_name")
        cache_descriptor_name = source_cache_descriptor_name

    descriptors = capture.get("descriptors")
    if not isinstance(descriptors, list):
        raise ValueError("mfx get_kfock capture needs a descriptor list")
    selected = None
    for descriptor in descriptors:
        if isinstance(descriptor, dict) and descriptor.get("call_index") == call_index:
            selected = descriptor
            break
    if selected is None:
        raise ValueError(f"mfx get_kfock capture does not contain call_index {call_index}")

    final_cache_values = _finite_fixture_matrix_values(
        fixture.get("ao_fock_cache_delta"),
        nao,
        "ao_fock_cache_delta",
    )
    final_symmetrization_snapshots = _mfx_get_kfock_final_symmetrization_snapshots(
        selected,
        cache_descriptor_name,
        final_cache_values,
        nao,
    )
    if final_symmetrization_snapshots is None:
        raise ValueError(
            "mfx get_kfock capture does not contain adjacent internal snapshots "
            f"ending at the final {cache_descriptor_name} AO-cache delta"
        )

    cache_scan = fixture.get("cache_scan")
    if not isinstance(cache_scan, dict):
        raise ValueError("mfx get_kfock fixture is missing cache_scan")
    fixture["ao_fock_cache_before_final_symmetrization"] = square_matrix_rows(
        final_symmetrization_snapshots["pre_values"],
        nao,
    )
    fixture["ao_fock_cache_after_final_symmetrization"] = square_matrix_rows(
        final_symmetrization_snapshots["post_values"],
        nao,
    )
    cache_scan["final_symmetrization_pre_snapshot"] = (
        final_symmetrization_snapshots["pre_snapshot"]
    )
    cache_scan["final_symmetrization_post_snapshot"] = (
        final_symmetrization_snapshots["post_snapshot"]
    )
    cache_scan["post_cluster3_loop_snapshots"] = (
        _mfx_get_kfock_post_cluster3_loop_snapshots(
            selected,
            cache_descriptor_name,
            nao,
        )
    )
    return fixture


def augment_mfx_get_kfock_fixture_with_post_cluster3_loop_snapshots(
    fixture: dict[str, Any],
    capture: dict[str, Any],
    *,
    call_index: int | None = None,
    cache_descriptor_name: str | None = None,
) -> dict[str, Any]:
    """Add compact post-cluster3 DAXPY/scatter loop snapshots to a fixture."""
    nao = fixture.get("nao")
    if not isinstance(nao, int) or nao <= 0:
        raise ValueError(f"mfx get_kfock fixture needs a positive integer nao, got {nao!r}")
    source = fixture.get("source")
    if not isinstance(source, dict):
        source = {}
    if call_index is None:
        source_call_index = source.get("call_index")
        if not isinstance(source_call_index, int):
            raise ValueError("mfx get_kfock fixture source is missing call_index")
        call_index = source_call_index
    if cache_descriptor_name is None:
        source_cache_descriptor_name = source.get("cache_descriptor_name")
        if not isinstance(source_cache_descriptor_name, str):
            raise ValueError("mfx get_kfock fixture source is missing cache_descriptor_name")
        cache_descriptor_name = source_cache_descriptor_name

    descriptors = capture.get("descriptors")
    if not isinstance(descriptors, list):
        raise ValueError("mfx get_kfock capture needs a descriptor list")
    selected = None
    for descriptor in descriptors:
        if isinstance(descriptor, dict) and descriptor.get("call_index") == call_index:
            selected = descriptor
            break
    if selected is None:
        raise ValueError(f"mfx get_kfock capture does not contain call_index {call_index}")

    post_cluster3_loop_snapshots = _mfx_get_kfock_post_cluster3_loop_snapshots(
        selected,
        cache_descriptor_name,
        nao,
    )
    if not post_cluster3_loop_snapshots:
        raise ValueError(
            "mfx get_kfock capture does not contain post-cluster3 loop snapshots "
            f"for {cache_descriptor_name}"
        )

    cache_scan = fixture.get("cache_scan")
    if not isinstance(cache_scan, dict):
        raise ValueError("mfx get_kfock fixture is missing cache_scan")
    cache_scan["post_cluster3_loop_snapshots"] = post_cluster3_loop_snapshots
    return fixture


def augment_mfx_get_kfock_fixture_with_post_cluster3_loop_operands(
    fixture: dict[str, Any],
    capture: dict[str, Any],
    *,
    call_index: int | None = None,
    cache_descriptor_name: str | None = None,
) -> dict[str, Any]:
    """Add compact post-cluster3 DAXPY/scatter operand records to a fixture."""
    nao = fixture.get("nao")
    if not isinstance(nao, int) or nao <= 0:
        raise ValueError(f"mfx get_kfock fixture needs a positive integer nao, got {nao!r}")
    source = fixture.get("source")
    if not isinstance(source, dict):
        source = {}
    if call_index is None:
        source_call_index = source.get("call_index")
        if not isinstance(source_call_index, int):
            raise ValueError("mfx get_kfock fixture source is missing call_index")
        call_index = source_call_index
    if cache_descriptor_name is None:
        source_cache_descriptor_name = source.get("cache_descriptor_name")
        if not isinstance(source_cache_descriptor_name, str):
            raise ValueError("mfx get_kfock fixture source is missing cache_descriptor_name")
        cache_descriptor_name = source_cache_descriptor_name

    descriptors = capture.get("descriptors")
    if not isinstance(descriptors, list):
        raise ValueError("mfx get_kfock capture needs a descriptor list")
    selected = None
    for descriptor in descriptors:
        if isinstance(descriptor, dict) and descriptor.get("call_index") == call_index:
            selected = descriptor
            break
    if selected is None:
        raise ValueError(f"mfx get_kfock capture does not contain call_index {call_index}")

    daxpy_snapshots = _mfx_get_kfock_post_cluster3_daxpy_callsite_snapshots(
        selected,
        cache_descriptor_name,
        nao,
    )
    scatter_snapshots = _mfx_get_kfock_post_cluster3_scatter_snapshots(
        selected,
        cache_descriptor_name,
        nao,
    )
    if not daxpy_snapshots:
        raise ValueError(
            "mfx get_kfock capture does not contain post-cluster3 DAXPY operands "
            f"for {cache_descriptor_name}"
        )
    if not scatter_snapshots:
        raise ValueError(
            "mfx get_kfock capture does not contain post-cluster3 scatter operands "
            f"for {cache_descriptor_name}"
        )

    cache_scan = fixture.get("cache_scan")
    if not isinstance(cache_scan, dict):
        raise ValueError("mfx get_kfock fixture is missing cache_scan")
    cache_scan["post_cluster3_daxpy_callsite_snapshots"] = daxpy_snapshots
    cache_scan["post_cluster3_scatter_snapshots"] = scatter_snapshots
    return fixture


def augment_mfx_get_kfock_fixture_with_source_setup_callsite_snapshots(
    fixture: dict[str, Any],
    capture: dict[str, Any],
    *,
    call_index: int | None = None,
) -> dict[str, Any]:
    """Add compact get_kfock source-setup onsite_fx_symv producer records."""
    nao = fixture.get("nao")
    if not isinstance(nao, int) or nao <= 0:
        raise ValueError(f"mfx get_kfock fixture needs a positive integer nao, got {nao!r}")
    source = fixture.get("source")
    if not isinstance(source, dict):
        source = {}
    if call_index is None:
        source_call_index = source.get("call_index")
        if not isinstance(source_call_index, int):
            raise ValueError("mfx get_kfock fixture source is missing call_index")
        call_index = source_call_index

    descriptors = capture.get("descriptors")
    if not isinstance(descriptors, list):
        raise ValueError("mfx get_kfock capture needs a descriptor list")
    selected = None
    for descriptor in descriptors:
        if isinstance(descriptor, dict) and descriptor.get("call_index") == call_index:
            selected = descriptor
            break
    if selected is None:
        raise ValueError(f"mfx get_kfock capture does not contain call_index {call_index}")

    source_setup_snapshots = _mfx_get_kfock_source_setup_callsite_snapshots(
        selected,
        nao,
    )
    if not source_setup_snapshots:
        raise ValueError(
            "mfx get_kfock capture does not contain source-setup onsite_fx_symv "
            f"producer records for call_index {call_index}"
        )

    cache_scan = fixture.get("cache_scan")
    if not isinstance(cache_scan, dict):
        raise ValueError("mfx get_kfock fixture is missing cache_scan")
    cache_scan["source_setup_callsite_snapshots"] = source_setup_snapshots
    return fixture


def _mfx_get_kfock_working_ao_fock_delta_aliases(
    selected: dict[str, Any],
    cache_descriptors: dict[str, Any],
    ao_cache_values: list[float],
    nao: int,
) -> list[str]:
    working_values = _mfx_get_kfock_working_ao_fock_delta_values(selected, nao)
    if working_values is None:
        return []
    if working_values == ao_cache_values:
        return []
    if max((abs(value) for value in working_values), default=0.0) == 0.0:
        return []

    aliases: list[str] = []
    for name, descriptor in sorted(
        cache_descriptors.items(),
        key=lambda item: _cache_descriptor_offset_sort_key(item[0], item[1]),
    ):
        if not isinstance(descriptor, dict):
            continue
        try:
            values = _finite_matrix_values_from_descriptor(
                descriptor, nao, f"{name} working AO-Fock cache-scan alias"
            )
        except ValueError:
            continue
        if values == working_values:
            aliases.append(name)
    return aliases


def _mfx_get_kfock_working_ao_fock_delta_values(
    selected: dict[str, Any],
    nao: int,
) -> list[float] | None:
    cache_return_descriptors = selected.get("cache_descriptors_return")
    if not isinstance(cache_return_descriptors, dict):
        return None
    working_descriptor = cache_return_descriptors.get(
        MFX_GET_KFOCK_WORKING_AO_FOCK_DELTA_DESCRIPTOR
    )
    if not isinstance(working_descriptor, dict):
        return None
    try:
        return _finite_matrix_values_from_descriptor(
            working_descriptor,
            nao,
            f"{MFX_GET_KFOCK_WORKING_AO_FOCK_DELTA_DESCRIPTOR} working AO-Fock descriptor",
        )
    except ValueError:
        return None


def minimal_kfock_fixture_from_lldb_capture(
    capture: dict[str, Any],
    *,
    call_index: int,
    spin_index: int = 0,
    fixture_name: str | None = None,
    cache_descriptor_name: str = "cache_plus_0x368",
) -> dict[str, Any]:
    """Curate only the density-matched KFOCK AO-cache delta needed by O1."""
    nao = capture.get("nao")
    if not isinstance(nao, int) or nao <= 0:
        raise ValueError(f"mfx get_kfock capture needs a positive integer nao, got {nao!r}")
    descriptors = capture.get("descriptors")
    if not isinstance(descriptors, list):
        raise ValueError("mfx get_kfock capture needs a descriptor list")
    selected = next(
        (
            descriptor
            for descriptor in descriptors
            if isinstance(descriptor, dict) and descriptor.get("call_index") == call_index
        ),
        None,
    )
    if selected is None:
        raise ValueError(f"mfx get_kfock capture does not contain call_index {call_index}")
    register_descriptors = selected.get("register_descriptors_entry")
    if not isinstance(register_descriptors, dict):
        raise ValueError(f"mfx get_kfock call {call_index} is missing entry descriptors")
    density_descriptor = register_descriptors.get("x3")
    overlap_descriptor = register_descriptors.get("x4")
    if not isinstance(density_descriptor, dict) or not isinstance(overlap_descriptor, dict):
        raise ValueError(
            f"mfx get_kfock call {call_index} needs x3 density and x4 overlap descriptors"
        )
    cache_return = selected.get("cache_scan_descriptors_return")
    cache_entry = selected.get("cache_scan_descriptors_entry")
    if not isinstance(cache_return, dict) or not isinstance(cache_entry, dict):
        raise ValueError(
            f"mfx get_kfock call {call_index} needs entry and return cache scans"
        )
    return_descriptor = cache_return.get(cache_descriptor_name)
    entry_descriptor = cache_entry.get(cache_descriptor_name)
    if not isinstance(return_descriptor, dict) or not isinstance(entry_descriptor, dict):
        raise ValueError(
            f"mfx get_kfock call {call_index} is missing {cache_descriptor_name} entry/return"
        )
    cache_shape = return_descriptor.get("shape")
    if not isinstance(cache_shape, list) or not cache_shape:
        cache_shape = _gfortran_real_descriptor_shape(
            return_descriptor,
            label=f"return {cache_descriptor_name}",
        )
    if len(cache_shape) != 3 or cache_shape[0] != nao or cache_shape[1] != nao:
        raise ValueError(
            f"return {cache_descriptor_name} shape must be [{nao}, {nao}, nspin], got {cache_shape}"
        )
    capture_nspin = cache_shape[2]
    if capture_nspin not in (1, 2):
        raise ValueError(
            f"return {cache_descriptor_name} nspin must be 1 or 2, got {capture_nspin}"
        )
    if not isinstance(spin_index, int) or not 0 <= spin_index < capture_nspin:
        raise ValueError(f"spin_index {spin_index!r} is outside captured nspin={capture_nspin}")
    entry_shape = entry_descriptor.get("shape")
    if not isinstance(entry_shape, list) or not entry_shape:
        entry_shape = _gfortran_real_descriptor_shape(
            entry_descriptor,
            label=f"entry {cache_descriptor_name}",
        )
    if entry_shape != cache_shape:
        raise ValueError(
            f"{cache_descriptor_name} entry shape {entry_shape} does not match return {cache_shape}"
        )
    density_shape = density_descriptor.get("shape")
    if not isinstance(density_shape, list) or not density_shape:
        density_shape = _gfortran_real_descriptor_shape(
            density_descriptor,
            label="x3 density",
        )
    if density_shape != cache_shape:
        raise ValueError(
            f"x3 density shape {density_shape} does not match KFOCK cache shape {cache_shape}"
        )
    overlap_shape = overlap_descriptor.get("shape")
    if not isinstance(overlap_shape, list) or not overlap_shape:
        overlap_shape = _gfortran_real_descriptor_shape(
            overlap_descriptor,
            label="x4 overlap",
        )
    if overlap_shape != [nao, nao]:
        raise ValueError(f"x4 overlap shape must be [{nao}, {nao}], got {overlap_shape}")

    block = nao * nao
    total = block * capture_nspin
    return_values_all = _finite_descriptor_prefix(
        return_descriptor,
        total,
        label=f"return {cache_descriptor_name}",
    )
    entry_values_all = _finite_descriptor_prefix(
        entry_descriptor,
        total,
        label=f"entry {cache_descriptor_name}",
    )
    density_values_all = _finite_descriptor_prefix(
        density_descriptor,
        total,
        label="x3 density",
    )
    deltas = selected.get("cache_scan_descriptor_deltas")
    delta_values_all = (
        deltas.get(cache_descriptor_name) if isinstance(deltas, dict) else None
    )
    if not isinstance(delta_values_all, list) or len(delta_values_all) < total:
        raise ValueError(
            f"{cache_descriptor_name} cache-scan delta needs {total} values"
        )
    delta_values_all = [
        float(value)
        for value in delta_values_all[:total]
        if isinstance(value, (int, float)) and math.isfinite(float(value))
    ]
    if len(delta_values_all) != total:
        raise ValueError(f"{cache_descriptor_name} cache-scan delta contains non-finite values")
    for index, (returned, entered, delta) in enumerate(
        zip(return_values_all, entry_values_all, delta_values_all)
    ):
        if abs((returned - entered) - delta) > 1.0e-12:
            raise ValueError(
                f"{cache_descriptor_name} delta mismatch at {index}: "
                f"return-entry={returned - entered}, captured={delta}"
            )
    start = spin_index * block
    stop = start + block
    return_values = return_values_all[start:stop]
    entry_values = entry_values_all[start:stop]
    delta_values = delta_values_all[start:stop]
    density_values = density_values_all[start:stop]
    source = capture.get("source") if isinstance(capture.get("source"), dict) else {}
    return {
        "schema_version": 1,
        "name": fixture_name or f"matched get_kfock call {call_index}",
        "method": "g-xTB",
        "nao": nao,
        "source": {
            "raw_dump": _repo_relative_path_string(source.get("raw_dump")),
            "probe": source.get("probe"),
            "call_index": call_index,
            "spin_index": spin_index,
            "symbol": source.get("symbol"),
            "cache_descriptor_name": cache_descriptor_name,
            "cache_descriptor_offset": return_descriptor.get("offset_hex"),
            "binary": _repo_relative_path_string(source.get("binary")),
        },
        "capture_nspin": capture_nspin,
        "density": square_matrix_rows(density_values, nao),
        "overlap": _finite_matrix_rows_from_descriptor(
            overlap_descriptor,
            nao,
            "x4 overlap",
        ),
        "ao_fock_cache_entry": square_matrix_rows(entry_values, nao),
        "ao_fock_cache": square_matrix_rows(return_values, nao),
        "ao_fock_cache_delta": square_matrix_rows(delta_values, nao),
    }


def mfx_get_kfock_fixture_from_lldb_capture(
    capture: dict[str, Any],
    *,
    call_index: int,
    fixture_name: str | None = None,
    cache_descriptor_name: str = "cache_plus_0x368",
) -> dict[str, Any]:
    """Curate a get_kfock call fixture from a parsed LLDB capture payload.

    The ARM64 get_kfock entry probe pins register roles: x3 is the density
    descriptor and x4 is the overlap descriptor. The reviewed AO-cache boundary
    is the cache descriptor at offset 0x368, captured from the return-state
    cache scan.
    """
    nao = capture.get("nao")
    if not isinstance(nao, int) or nao <= 0:
        raise ValueError(f"mfx get_kfock capture needs a positive integer nao, got {nao!r}")
    descriptors = capture.get("descriptors")
    if not isinstance(descriptors, list):
        raise ValueError("mfx get_kfock capture needs a descriptor list")

    selected = None
    for descriptor in descriptors:
        if isinstance(descriptor, dict) and descriptor.get("call_index") == call_index:
            selected = descriptor
            break
    if selected is None:
        raise ValueError(f"mfx get_kfock capture does not contain call_index {call_index}")

    register_descriptors = selected.get("register_descriptors_entry")
    if not isinstance(register_descriptors, dict):
        raise ValueError(f"mfx get_kfock call {call_index} is missing entry descriptors")
    try:
        density_descriptor = register_descriptors["x3"]
        overlap_descriptor = register_descriptors["x4"]
    except KeyError as exc:
        raise ValueError(
            f"mfx get_kfock call {call_index} must include x3 density and x4 overlap descriptors"
        ) from exc
    if not isinstance(density_descriptor, dict) or not isinstance(overlap_descriptor, dict):
        raise ValueError(
            f"mfx get_kfock call {call_index} x3/x4 descriptors must be JSON objects"
        )

    cache_descriptors = selected.get("cache_scan_descriptors_return")
    if not isinstance(cache_descriptors, dict):
        raise ValueError(f"mfx get_kfock call {call_index} is missing return cache scan")
    cache_descriptor = cache_descriptors.get(cache_descriptor_name)
    if not isinstance(cache_descriptor, dict):
        raise ValueError(
            f"mfx get_kfock call {call_index} is missing {cache_descriptor_name}"
        )
    cache_entry_descriptors = selected.get("cache_scan_descriptors_entry")
    if not isinstance(cache_entry_descriptors, dict):
        raise ValueError(f"mfx get_kfock call {call_index} is missing entry cache scan")
    cache_entry_descriptor = cache_entry_descriptors.get(cache_descriptor_name)
    if not isinstance(cache_entry_descriptor, dict):
        raise ValueError(
            f"mfx get_kfock call {call_index} is missing entry {cache_descriptor_name}"
        )

    ao_cache_values = _finite_matrix_values_from_descriptor(
        cache_descriptor, nao, cache_descriptor_name
    )
    ao_cache_entry_values = _finite_matrix_values_from_descriptor(
        cache_entry_descriptor,
        nao,
        f"entry {cache_descriptor_name}",
    )
    ao_cache_delta_values = _mfx_get_kfock_cache_scan_delta_values(
        selected,
        cache_descriptor_name,
        nao,
    )
    source = capture.get("source") if isinstance(capture.get("source"), dict) else {}
    cache_descriptor_offset = cache_descriptor.get("offset_hex")
    if not isinstance(cache_descriptor_offset, str):
        cache_descriptor_offset = cache_descriptor_name.removeprefix("cache_plus_")

    working_ao_fock_delta_values = _mfx_get_kfock_working_ao_fock_delta_values(
        selected, nao
    )
    if working_ao_fock_delta_values is None:
        raise ValueError(
            f"mfx get_kfock call {call_index} is missing cache_ao_fock_0x3b0 working AO-Fock descriptor"
        )
    ao_fock_cache_aliases = _mfx_get_kfock_ao_cache_aliases(
        cache_descriptors,
        ao_cache_values,
        nao,
    )
    working_ao_fock_delta_aliases = _mfx_get_kfock_working_ao_fock_delta_aliases(
        selected,
        cache_descriptors,
        ao_cache_values,
        nao,
    )
    working_ao_fock_delta_stack_descriptor = (
        _mfx_get_kfock_working_ao_fock_delta_stack_descriptor(
            selected,
            working_ao_fock_delta_values,
        )
    )
    working_ao_fock_delta_stack_window_delta_values = (
        _mfx_get_kfock_working_ao_fock_delta_stack_window_delta_values(
            selected,
            working_ao_fock_delta_stack_descriptor,
            nao,
        )
    )
    current_source_candidate_values = _mfx_get_kfock_current_source_candidate_values(
        selected,
        cache_descriptors,
        cache_entry_descriptors,
        nao,
    )
    current_source_candidate_aliases = _mfx_get_kfock_current_source_candidate_aliases(
        selected,
        cache_descriptors,
        cache_entry_descriptors,
        current_source_candidate_values,
        nao,
    )
    unchanged_nonzero_base_groups = _mfx_get_kfock_unchanged_nonzero_base_groups(
        selected,
        cache_descriptors,
        cache_entry_descriptors,
        nao,
    )
    unchanged_square_prefix_base_groups = (
        _mfx_get_kfock_unchanged_nonzero_square_prefix_base_groups(
            selected,
            cache_descriptors,
            cache_entry_descriptors,
            nao,
            excluded_base_addresses={
                group["base_address"]
                for group in unchanged_nonzero_base_groups
                if isinstance(group.get("base_address"), str)
            },
        )
    )
    exact_return_sections = [
        "cache_descriptors_return",
        "cache_scan_descriptors_return",
        "stack_descriptors_return",
        "register_descriptors_return",
        "indirect_descriptors_return",
    ]
    exact_delta_sections = [
        "cache_descriptor_deltas",
        "cache_scan_descriptor_deltas",
        "stack_descriptor_deltas",
        "register_descriptor_deltas",
        "indirect_descriptor_deltas",
        "fock_descriptor_deltas",
    ]
    final_symmetrization_snapshots = _mfx_get_kfock_final_symmetrization_snapshots(
        selected,
        cache_descriptor_name,
        ao_cache_delta_values,
        nao,
    )

    name = fixture_name or f"mfx get_kfock call {call_index} {cache_descriptor_name}"
    fixture = {
        "schema_version": 1,
        "name": name,
        "method": "g-xTB",
        "nao": nao,
        "source": {
            "raw_dump": _repo_relative_path_string(source.get("raw_dump")),
            "probe": source.get("probe"),
            "call_index": call_index,
            "symbol": source.get("symbol"),
            "cache_descriptor_offset": cache_descriptor_offset,
            "cache_descriptor_name": cache_descriptor_name,
            "binary": _repo_relative_path_string(source.get("binary")),
            "note": (
                "Captured at get_kfock return from ARM64 g-xTB. x3 is density, "
                "x4 is overlap, cache+0x368 is the AO Fock cache view that "
                "get_potential_w_overlap later copies into potential."
            ),
        },
        "density": _finite_matrix_rows_from_descriptor(
            density_descriptor, nao, "x3 density"
        ),
        "overlap": _finite_matrix_rows_from_descriptor(
            overlap_descriptor, nao, "x4 overlap"
        ),
        "ao_fock_cache": square_matrix_rows(ao_cache_values, nao),
        "ao_fock_cache_entry": square_matrix_rows(ao_cache_entry_values, nao),
        "ao_fock_cache_delta": square_matrix_rows(ao_cache_delta_values, nao),
        "current_source_candidate_base_prefix": square_matrix_rows(
            current_source_candidate_values,
            nao,
        ),
        "working_ao_fock_delta": square_matrix_rows(working_ao_fock_delta_values, nao),
        "working_ao_fock_delta_stack_window_delta": square_matrix_rows(
            working_ao_fock_delta_stack_window_delta_values,
            nao,
        ),
        "cache_scan": {
            "ao_fock_cache_aliases": ao_fock_cache_aliases,
            "ao_fock_cache_base_addresses": _mfx_get_kfock_cache_alias_base_addresses(
                cache_descriptors,
                ao_fock_cache_aliases,
            ),
            "ao_fock_cache_exact_return_matches": (
                _mfx_get_kfock_exact_matrix_matches(
                    selected,
                    ao_cache_values,
                    exact_return_sections,
                )
            ),
            "ao_fock_cache_exact_delta_matches": (
                _mfx_get_kfock_exact_matrix_matches(
                    selected,
                    ao_cache_delta_values,
                    exact_delta_sections,
                )
            ),
            "current_source_candidate_descriptor": (
                MFX_GET_KFOCK_CURRENT_SOURCE_CANDIDATE_DESCRIPTOR
            ),
            "current_source_candidate_aliases": current_source_candidate_aliases,
            "current_source_candidate_base_addresses": (
                _mfx_get_kfock_cache_alias_base_addresses(
                    cache_descriptors,
                    current_source_candidate_aliases,
                )
            ),
            "unchanged_nonzero_base_groups": unchanged_nonzero_base_groups,
            "unchanged_square_prefix_base_groups": unchanged_square_prefix_base_groups,
            "working_ao_fock_delta_aliases": working_ao_fock_delta_aliases,
            "working_ao_fock_delta_base_addresses": (
                _mfx_get_kfock_cache_alias_base_addresses(
                    cache_descriptors,
                    working_ao_fock_delta_aliases,
                )
            ),
            "working_ao_fock_delta_exact_return_matches": (
                _mfx_get_kfock_exact_matrix_matches(
                    selected,
                    working_ao_fock_delta_values,
                    exact_return_sections,
                )
            ),
            "working_ao_fock_delta_exact_delta_matches": (
                _mfx_get_kfock_exact_matrix_matches(
                    selected,
                    working_ao_fock_delta_stack_window_delta_values,
                    exact_delta_sections,
                )
            ),
            "working_ao_fock_delta_source_descriptor": (
                MFX_GET_KFOCK_WORKING_AO_FOCK_DELTA_DESCRIPTOR
            ),
            "working_ao_fock_delta_stack_descriptor": (
                working_ao_fock_delta_stack_descriptor
            ),
            "shell_scale_callsite_snapshots": (
                _mfx_get_kfock_callsite_snapshots_with_descriptor_layouts(
                    selected.get("shell_scale_callsite_snapshots")
                )
            ),
            "atom_hadamard_callsite_snapshots": (
                _mfx_get_kfock_atom_callsite_snapshots_with_scale_trailing_cache_aliases(
                    selected,
                    nao,
                    cache_descriptor_name,
                )
            ),
            "bo_scale_producer_snapshots": _mfx_get_kfock_bo_scale_producer_snapshots(
                selected
            ),
            "onsite_hadamard_callsite_snapshots": (
                _mfx_get_kfock_callsite_snapshots_with_descriptor_layouts(
                    selected.get("onsite_hadamard_callsite_snapshots")
                )
            ),
            "source_setup_callsite_snapshots": (
                _mfx_get_kfock_source_setup_callsite_snapshots(
                    selected,
                    nao,
                )
            ),
            "post_cluster3_loop_snapshots": _mfx_get_kfock_post_cluster3_loop_snapshots(
                selected,
                cache_descriptor_name,
                nao,
            ),
            "post_cluster3_daxpy_callsite_snapshots": (
                _mfx_get_kfock_post_cluster3_daxpy_callsite_snapshots(
                    selected,
                    cache_descriptor_name,
                    nao,
                )
            ),
            "post_cluster3_scatter_snapshots": (
                _mfx_get_kfock_post_cluster3_scatter_snapshots(
                    selected,
                    cache_descriptor_name,
                    nao,
                )
            ),
            "nonzero_delta_descriptors": _mfx_get_kfock_nonzero_delta_descriptors(
                selected,
                cache_descriptors,
                nao,
            ),
        },
    }
    if final_symmetrization_snapshots is not None:
        fixture["ao_fock_cache_before_final_symmetrization"] = square_matrix_rows(
            final_symmetrization_snapshots["pre_values"],
            nao,
        )
        fixture["ao_fock_cache_after_final_symmetrization"] = square_matrix_rows(
            final_symmetrization_snapshots["post_values"],
            nao,
        )
        fixture["cache_scan"]["final_symmetrization_pre_snapshot"] = (
            final_symmetrization_snapshots["pre_snapshot"]
        )
        fixture["cache_scan"]["final_symmetrization_post_snapshot"] = (
            final_symmetrization_snapshots["post_snapshot"]
        )
    return fixture


def parse_lldb_descriptor_dump(transcript: str) -> list[dict[str, Any]]:
    """Parse tagged ``memory read`` sections emitted by ``build_lldb_commands``."""
    records: dict[str, dict[str, Any]] = {}
    current_name: str | None = None
    current_section: str | None = None
    for raw_line in transcript.splitlines():
        line = raw_line.strip()
        if line.startswith("GXTB_H0_DUMP_DESC "):
            parts = line.split()
            if len(parts) == 3 and parts[2] in {"HEADER", "DOUBLES"}:
                current_name = parts[1]
                current_section = parts[2]
                records.setdefault(current_name, {"name": current_name})
            continue
        if current_name is None or current_section is None or ":" not in line:
            continue
        payload = line.split(":", 1)[1].strip()
        if not payload:
            continue
        record = records[current_name]
        if current_section == "HEADER":
            words = record.setdefault("header_words", [])
            words.extend(int(token, 16) for token in payload.split() if token.startswith("0x"))
            if words:
                record["base_address"] = words[0]
                record["header_words_hex"] = [hex(word) for word in words]
        elif current_section == "DOUBLES":
            values = record.setdefault("first_doubles", [])
            for token in payload.split():
                try:
                    values.append(float(token))
                except ValueError:
                    pass

    return list(records.values())


def parse_lldb_object_scan_dump(transcript: str) -> list[dict[str, Any]]:
    """Parse JSON records emitted by the H0 object descriptor scanner."""
    records: list[dict[str, Any]] = []
    prefix = "GXTB_H0_OBJECT_SCAN "
    for raw_line in transcript.splitlines():
        line = raw_line.strip()
        if not line.startswith(prefix):
            continue
        payload = line[len(prefix) :]
        records.append(json.loads(payload))
    return records


def parse_lldb_diat_trafo_dump(transcript: str) -> list[dict[str, Any]]:
    """Parse JSON records emitted by the H0 diatomic-transform probe."""
    records: list[dict[str, Any]] = []
    prefix = "GXTB_H0_DIAT_TRAFO "
    for raw_line in transcript.splitlines():
        line = raw_line.strip()
        if not line.startswith(prefix):
            continue
        payload = line[len(prefix) :]
        records.append(json.loads(payload))
    return records


def parse_lldb_multipole_cgto_dump(transcript: str) -> list[dict[str, Any]]:
    """Parse JSON records emitted by the H0 multipole-CGTO probe."""
    records: list[dict[str, Any]] = []
    prefix = "GXTB_H0_MULTIPOLE_CGTO "
    for raw_line in transcript.splitlines():
        line = raw_line.strip()
        if not line.startswith(prefix):
            continue
        payload = line[len(prefix) :]
        records.append(json.loads(payload))
    return records


def parse_lldb_overlap_cgto_dump(transcript: str) -> list[dict[str, Any]]:
    """Parse JSON records emitted by the H0 overlap-CGTO probe."""
    records: list[dict[str, Any]] = []
    prefix = "GXTB_H0_OVERLAP_CGTO "
    for raw_line in transcript.splitlines():
        line = raw_line.strip()
        if not line.startswith(prefix):
            continue
        payload = line[len(prefix) :]
        records.append(json.loads(payload))
    return records


def parse_lldb_overlap_materialized_dump(transcript: str) -> list[dict[str, Any]]:
    """Parse JSON records emitted by the H0 materialized-overlap probe."""
    records: list[dict[str, Any]] = []
    prefix = "GXTB_H0_OVERLAP_MATERIALIZED "
    for raw_line in transcript.splitlines():
        line = raw_line.strip()
        if not line.startswith(prefix):
            continue
        payload = line[len(prefix) :]
        records.append(json.loads(payload))
    return records


def parse_lldb_qvszp_get_coeffs_dump(transcript: str) -> list[dict[str, Any]]:
    """Parse JSON records emitted by the q-vSZP get_coeffs probe."""
    records: list[dict[str, Any]] = []
    prefix = "GXTB_QVSZP_GET_COEFFS "
    for raw_line in transcript.splitlines():
        line = raw_line.strip()
        if not line.startswith(prefix):
            continue
        payload = line[len(prefix) :]
        records.append(json.loads(payload))
    return records


def parse_lldb_qvszp_get_qeff_dump(transcript: str) -> list[dict[str, Any]]:
    """Parse JSON records emitted by the q-vSZP get_qeff callback probe."""
    records: list[dict[str, Any]] = []
    prefix = "GXTB_QVSZP_GET_QEFF "
    for raw_line in transcript.splitlines():
        line = raw_line.strip()
        if not line.startswith(prefix):
            continue
        payload = line[len(prefix) :]
        records.append(json.loads(payload))
    return records


def parse_lldb_qvszp_cgto_update_dump(transcript: str) -> list[dict[str, Any]]:
    """Parse JSON records emitted by the q-vSZP cgto_update router probe."""
    records: list[dict[str, Any]] = []
    prefix = "GXTB_QVSZP_CGTO_UPDATE "
    for raw_line in transcript.splitlines():
        line = raw_line.strip()
        if not line.startswith(prefix):
            continue
        payload = line[len(prefix) :]
        records.append(json.loads(payload))
    return records


def parse_lldb_multicharge_charge_dump(transcript: str) -> list[dict[str, Any]]:
    """Parse JSON records emitted by a multicharge charge-output probe."""
    records: list[dict[str, Any]] = []
    prefixes = (
        "GXTB_MULTICHARGE_CHARGES ",
        "GXTB_MULTICHARGE_EEQBC_CHARGES ",
        "GXTB_MCTC_NCOORD ",
    )
    for raw_line in transcript.splitlines():
        line = raw_line.strip()
        for prefix in prefixes:
            if line.startswith(prefix):
                payload = line[len(prefix) :]
                records.append(json.loads(payload))
                break
    return records


def parse_lldb_eeqbc_param_dump(transcript: str) -> list[dict[str, Any]]:
    """Parse JSON records emitted by the EEQBC2025 scalar-parameter probe."""
    records: list[dict[str, Any]] = []
    prefix = "GXTB_EEQBC_PARAM "
    for raw_line in transcript.splitlines():
        line = raw_line.strip()
        if not line.startswith(prefix):
            continue
        payload = line[len(prefix) :]
        records.append(json.loads(payload))
    return records


def parse_lldb_h0_writeback_dump(transcript: str) -> list[dict[str, Any]]:
    """Parse JSON records emitted by the H0 matrix writeback probe."""
    records: list[dict[str, Any]] = []
    prefix = "GXTB_H0_WRITEBACK "
    for raw_line in transcript.splitlines():
        line = raw_line.strip()
        if not line.startswith(prefix):
            continue
        payload = line[len(prefix) :]
        records.append(json.loads(payload))
    return records


def parse_lldb_h0_entry_return_dump(transcript: str) -> list[dict[str, Any]]:
    """Parse JSON records emitted by the isolated H0 entry/return probe."""
    records: list[dict[str, Any]] = []
    prefix = "GXTB_H0_ENTRY_RETURN "
    for raw_line in transcript.splitlines():
        line = raw_line.strip()
        if line.startswith(prefix):
            records.append(json.loads(line[len(prefix) :]))
    return records


def parse_lldb_repulsion_energy_dump(transcript: str) -> list[dict[str, Any]]:
    """Parse JSON records emitted by the g-xTB repulsion energy delta probe."""
    records: list[dict[str, Any]] = []
    prefix = "GXTB_REPULSION_ENERGY "
    for raw_line in transcript.splitlines():
        line = raw_line.strip()
        if not line.startswith(prefix):
            continue
        payload = line[len(prefix) :]
        records.append(json.loads(payload))
    return records


def parse_lldb_repulsion_potential_dump(transcript: str) -> list[dict[str, Any]]:
    """Parse JSON records emitted by the g-xTB repulsion potential delta probe."""
    records: list[dict[str, Any]] = []
    prefix = "GXTB_REPULSION_POTENTIAL "
    for raw_line in transcript.splitlines():
        line = raw_line.strip()
        if not line.startswith(prefix):
            continue
        payload = line[len(prefix) :]
        records.append(json.loads(payload))
    return records


def thirdorder_twobody_potential_fixture_from_lldb_capture(
    capture: dict[str, Any],
    *,
    call_index: int,
    natoms: int,
    nshells: int,
    fixture_name: str,
) -> dict[str, Any]:
    """Curate one accepted-density two-body third-order potential call."""
    source = capture.get("source") or {}
    if source.get("probe") != "thirdorder-twobody-get-potential":
        raise ValueError("capture is not a thirdorder-twobody-get-potential probe")
    record = next(
        (
            item
            for item in capture.get("descriptors") or []
            if item.get("call_index") == call_index
        ),
        None,
    )
    if record is None:
        raise ValueError(f"capture has no third-order call {call_index}")

    wfn = record.get("wfn_descriptors_entry") or {}
    potential = record.get("potential_descriptor_deltas") or {}

    def exact_prefix(values: Any, count: int, label: str) -> list[float]:
        if not isinstance(values, list) or len(values) < count:
            raise ValueError(f"{label} needs {count} values")
        prefix = values[:count]
        if not all(isinstance(value, (int, float)) and math.isfinite(value) for value in prefix):
            raise ValueError(f"{label} contains non-finite values")
        return [float(value) for value in prefix]

    return {
        "schema_version": 1,
        "name": fixture_name,
        "method": "g-xTB",
        "call_index": call_index,
        "natoms": natoms,
        "nshells": nshells,
        "atomic_charges": exact_prefix(
            (wfn.get("qat") or {}).get("first_doubles"), natoms, "atomic charges"
        ),
        "shell_charges": exact_prefix(
            (wfn.get("qsh") or {}).get("first_doubles"), nshells, "shell charges"
        ),
        "atom_potential_delta": exact_prefix(
            potential.get("vat"), natoms, "atom potential delta"
        ),
        "shell_potential_delta": exact_prefix(
            potential.get("vsh"), nshells, "shell potential delta"
        ),
    }


def parse_lldb_acp_get_acp_dump(transcript: str) -> list[dict[str, Any]]:
    """Parse JSON records emitted by the g-xTB ACP matrix delta probe."""
    records: list[dict[str, Any]] = []
    prefix = "GXTB_ACP_GET_ACP "
    for raw_line in transcript.splitlines():
        line = raw_line.strip()
        if not line.startswith(prefix):
            continue
        payload = line[len(prefix) :]
        records.append(json.loads(payload))
    return records


def parse_lldb_mfx_get_kfock_dump(transcript: str) -> list[dict[str, Any]]:
    """Parse JSON records emitted by the g-xTB MFX get_kfock probe."""
    records: list[dict[str, Any]] = []
    prefix = "GXTB_MFX_GET_KFOCK "
    for raw_line in transcript.splitlines():
        line = raw_line.strip()
        if not line.startswith(prefix):
            continue
        payload = line[len(prefix) :]
        records.append(json.loads(payload))
    return records


def parse_lldb_mfx_get_bocorr_kmatrix_dump(transcript: str) -> list[dict[str, Any]]:
    """Parse JSON records emitted by the g-xTB BO K-matrix probe."""
    records: list[dict[str, Any]] = []
    prefix = "GXTB_MFX_GET_BOCORR_KMATRIX "
    for raw_line in transcript.splitlines():
        line = raw_line.strip()
        if not line.startswith(prefix):
            continue
        payload = line[len(prefix) :]
        records.append(json.loads(payload))
    return records


def parse_lldb_scf_get_density_dump(transcript: str) -> list[dict[str, Any]]:
    """Parse full solve-Fock/overlap records emitted at the SCF diagonalizer."""
    records: list[dict[str, Any]] = []
    prefix = "GXTB_SCF_GET_DENSITY "
    for raw_line in transcript.splitlines():
        line = raw_line.strip()
        if not line.startswith(prefix):
            continue
        records.append(json.loads(line[len(prefix) :]))
    return records


def parse_lldb_add_pot_to_h1_rank_dump(transcript: str) -> list[dict[str, Any]]:
    """Parse rank-local dynamic H1 deltas emitted at add_vmp_to_h1 call sites."""
    records: list[dict[str, Any]] = []
    prefix = "GXTB_ADD_POT_TO_H1_RANK "
    for raw_line in transcript.splitlines():
        line = raw_line.strip()
        if line.startswith(prefix):
            records.append(json.loads(line[len(prefix) :]))
    return records


def parse_lldb_aes_dip_scale_use_dump(transcript: str) -> list[dict[str, Any]]:
    """Parse hardware-read events for the materialized AES dipole-scale vector."""
    records: list[dict[str, Any]] = []
    prefix = "GXTB_AES_DIP_SCALE_USE "
    for raw_line in transcript.splitlines():
        line = raw_line.strip()
        if line.startswith(prefix):
            records.append(json.loads(line[len(prefix) :]))
    return records


def parse_lldb_scalar_writer_chain_dump(transcript: str) -> list[dict[str, Any]]:
    """Parse globally ordered scalar-writer and Fock-boundary records."""
    records: list[dict[str, Any]] = []
    prefix = "GXTB_SCALAR_WRITER_CHAIN "
    for raw_line in transcript.splitlines():
        line = raw_line.strip()
        if line.startswith(prefix):
            records.append(json.loads(line[len(prefix) :]))
    return records


def curate_add_pot_to_h1_rank_capture(
    capture: dict[str, Any],
    o0_owner: dict[str, Any],
    *,
    owner_fixture: str,
    tolerance: float = 1.0e-12,
) -> dict[str, Any]:
    """Bind two dynamic rank calls to one exact O0 owner invocation.

    Call 1 is the accepted-restart-density boundary. Call 2 is retained only
    to prove density dependence with geometry, restart, and CLI state fixed.
    """
    if not owner_fixture or o0_owner.get("owner_fixture") != owner_fixture:
        raise ValueError("dynamic H1 capture owner name must match the O0 owner fixture")
    if o0_owner.get("schema_version") != 2:
        raise ValueError("dynamic H1 capture requires a schema-v2 O0 owner fixture")
    nao = o0_owner.get("nao")
    nspin = o0_owner.get("nspin")
    atomic_numbers = o0_owner.get("atomic_numbers")
    if not isinstance(nao, int) or nao <= 0 or nspin not in (1, 2):
        raise ValueError("O0 owner fixture has invalid nao/nspin")
    if not isinstance(atomic_numbers, list) or not atomic_numbers:
        raise ValueError("O0 owner fixture has no atomic-number ownership")
    nat = len(atomic_numbers)

    source = capture.get("source")
    if not isinstance(source, dict) or source.get("probe") != "add-pot-to-h1-ranks":
        raise ValueError("dynamic H1 fixture must come from add-pot-to-h1-ranks")
    invocation_state = {
        field: source.get(field)
        for field in (
            "charge",
            "unpaired",
            "charge_flag_explicit",
            "unpaired_flag_explicit",
        )
    }
    invocation_hash = hashlib.sha256(
        json.dumps(invocation_state, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    if invocation_hash != o0_owner.get("invocation_state_sha256"):
        raise ValueError("dynamic H1 invocation state does not match the O0 owner")

    capture_hashes = capture.get("source_hashes_sha256")
    owner_hashes = o0_owner.get("source_hashes_sha256")
    if not isinstance(capture_hashes, dict) or not isinstance(owner_hashes, dict):
        raise ValueError("dynamic H1 and O0 fixtures both require source SHA-256 hashes")
    for field in ("binary", "xyz", "restart"):
        digest = capture_hashes.get(field)
        if not isinstance(digest, str) or len(digest) != 64:
            raise ValueError(f"dynamic H1 capture has invalid {field} SHA-256")
        if digest != owner_hashes.get(field):
            raise ValueError(f"dynamic H1 {field} does not match the O0 owner")

    accepted_density_hash = o0_owner.get("accepted_density_sha256")
    if not isinstance(accepted_density_hash, str) or len(accepted_density_hash) != 64:
        raise ValueError("O0 owner has invalid accepted-density SHA-256")
    raw_records = capture.get("descriptors")
    if not isinstance(raw_records, list):
        raise ValueError("dynamic H1 capture has no rank records")

    def finite_values(value: Any, count: int, label: str) -> list[float]:
        if not isinstance(value, list) or len(value) != count:
            actual = len(value) if isinstance(value, list) else type(value).__name__
            raise ValueError(f"{label} needs {count} values, got {actual}")
        result = []
        for index, item in enumerate(value):
            if not isinstance(item, (int, float)) or not math.isfinite(float(item)):
                raise ValueError(f"{label} value {index} is not finite")
            result.append(float(item))
        return result

    curated_ranks = []
    for rank_name, components, symbol_offset in (
        ("dipole", 3, 0x410),
        ("quadrupole", 6, 0x438),
    ):
        records = sorted(
            (
                record
                for record in raw_records
                if isinstance(record, dict) and record.get("rank") == rank_name
            ),
            key=lambda record: record.get("call_index", -1),
        )
        if [record.get("call_index") for record in records] != [1, 2]:
            raise ValueError(f"{rank_name} capture must contain exactly calls 1 and 2")
        curated_calls = []
        for record in records:
            call_index = record["call_index"]
            if record.get("components") != components:
                raise ValueError(f"{rank_name} call {call_index} component count is wrong")
            if record.get("symbol_offset") != symbol_offset:
                raise ValueError(f"{rank_name} call {call_index} symbol offset is wrong")
            integral = record.get("integral_entry_descriptor")
            potential = record.get("potential_entry_descriptor")
            h1_buffer = record.get("h1_entry_buffer")
            if not all(isinstance(item, dict) for item in (integral, potential, h1_buffer)):
                raise ValueError(f"{rank_name} call {call_index} is missing buffer metadata")
            if integral.get("shape") != [components, nao, nao]:
                raise ValueError(f"{rank_name} call {call_index} integral shape is wrong")
            if potential.get("shape") != [components, nat, nspin]:
                raise ValueError(f"{rank_name} call {call_index} potential shape is wrong")
            if h1_buffer.get("shape") != [nao, nao, nspin]:
                raise ValueError(f"{rank_name} call {call_index} H1 shape is wrong")
            if h1_buffer.get("strides") != [1, nao, nao * nao]:
                raise ValueError(f"{rank_name} call {call_index} H1 strides are wrong")
            integral_values = finite_values(
                integral.get("values"), components * nao * nao, f"{rank_name} integral"
            )
            potential_values = finite_values(
                potential.get("values"), components * nat * nspin, f"{rank_name} potential"
            )
            h1_entry = finite_values(
                record.get("h1_entry"), nao * nao * nspin, f"{rank_name} H1 entry"
            )
            h1_return = finite_values(
                record.get("h1_return"), nao * nao * nspin, f"{rank_name} H1 return"
            )
            h1_delta = finite_values(
                record.get("h1_delta"), nao * nao * nspin, f"{rank_name} H1 delta"
            )
            reconstruction_error = max(
                abs((before + delta) - after)
                for before, delta, after in zip(h1_entry, h1_delta, h1_return)
            )
            if reconstruction_error > tolerance:
                raise ValueError(
                    f"{rank_name} call {call_index} H1 delta does not reconstruct return"
                )
            for spin in range(nspin):
                start = spin * nao * nao
                for col in range(nao):
                    for row in range(col):
                        upper = h1_delta[start + col * nao + row]
                        lower = h1_delta[start + row * nao + col]
                        if abs(upper - lower) > tolerance:
                            raise ValueError(
                                f"{rank_name} call {call_index} spin {spin} delta is not symmetric"
                            )
            curated_calls.append(
                {
                    "call_index": call_index,
                    "call_address": record.get("call_address"),
                    "call_address_hex": record.get("call_address_hex"),
                    "integral": integral_values,
                    "potential": potential_values,
                    "h1_entry": h1_entry,
                    "h1_return": h1_return,
                    "h1_delta": h1_delta,
                    "reconstruction_max_abs": reconstruction_error,
                }
            )

        potential_change = max(
            abs(left - right)
            for left, right in zip(curated_calls[0]["potential"], curated_calls[1]["potential"])
        )
        delta_change = max(
            abs(left - right)
            for left, right in zip(curated_calls[0]["h1_delta"], curated_calls[1]["h1_delta"])
        )
        if potential_change <= 0.0 or delta_change <= 0.0:
            raise ValueError(f"{rank_name} source and AO delta must change at call 2")
        curated_ranks.append(
            {
                "rank": rank_name,
                "components": components,
                "symbol_offset": symbol_offset,
                "integral_shape": [components, nao, nao],
                "potential_shape": [components, nat, nspin],
                "h1_shape": [nao, nao, nspin],
                "h1_strides": [1, nao, nao * nao],
                "accepted_density_call_index": 1,
                "density_variation_call_index": 2,
                "potential_change_max_abs": potential_change,
                "ao_delta_change_max_abs": delta_change,
                "calls": curated_calls,
            }
        )

    return {
        "schema_version": 2,
        "name": f"{owner_fixture} dynamic g-xTB dipole/quadrupole H1 rank owners",
        "owner_fixture": owner_fixture,
        "method": "g-xTB",
        "nao": nao,
        "nat": nat,
        "nspin": nspin,
        "atomic_numbers": atomic_numbers,
        "accepted_density_sha256": accepted_density_hash,
        "invocation_state_sha256": invocation_hash,
        "source_hashes_sha256": dict(capture_hashes),
        "source": dict(source),
        "ranks": curated_ranks,
    }


def curate_scalar_writer_chain_capture(
    capture: dict[str, Any],
    o0_owner: dict[str, Any],
    *,
    owner_fixture: str,
    tolerance: float = 1.0e-12,
) -> dict[str, Any]:
    """Accept two complete released scalar-writer cycles through Fock entry."""
    if not owner_fixture or o0_owner.get("owner_fixture") != owner_fixture:
        raise ValueError("scalar writer owner name must match the O0 owner fixture")
    if o0_owner.get("schema_version") != 2:
        raise ValueError("scalar writer capture requires a schema-v2 O0 owner")
    nspin = o0_owner.get("nspin")
    atomic_numbers = o0_owner.get("atomic_numbers")
    if nspin not in (1, 2) or not isinstance(atomic_numbers, list) or not atomic_numbers:
        raise ValueError("scalar writer O0 owner has invalid spin/atom metadata")
    nat = len(atomic_numbers)
    source = capture.get("source")
    if not isinstance(source, dict) or source.get("probe") != "scalar-writer-chain":
        raise ValueError("scalar writer fixture must come from scalar-writer-chain")
    invocation_state = {
        field: source.get(field)
        for field in (
            "charge",
            "unpaired",
            "charge_flag_explicit",
            "unpaired_flag_explicit",
        )
    }
    invocation_hash = hashlib.sha256(
        json.dumps(invocation_state, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    if invocation_hash != o0_owner.get("invocation_state_sha256"):
        raise ValueError("scalar writer invocation state does not match O0")
    capture_hashes = capture.get("source_hashes_sha256")
    owner_hashes = o0_owner.get("source_hashes_sha256")
    if not isinstance(capture_hashes, dict) or capture_hashes != owner_hashes:
        raise ValueError("scalar writer source hashes do not match O0")
    accepted_density_hash = o0_owner.get("accepted_density_sha256")
    if not isinstance(accepted_density_hash, str) or len(accepted_density_hash) != 64:
        raise ValueError("scalar writer O0 owner has invalid density hash")

    records = capture.get("descriptors")
    if not isinstance(records, list):
        raise ValueError("scalar writer capture has no records")
    ordered = sorted(
        (record for record in records if isinstance(record, dict)),
        key=lambda record: record.get("sequence_index", -1),
    )
    if [record.get("sequence_index") for record in ordered] != list(range(1, 21)):
        raise ValueError("scalar writer capture must have contiguous sequence indices 1..20")
    if any(record.get("writer") == "tb3_onsite" for record in ordered):
        raise ValueError("released scalar chain unexpectedly invoked thirdorder_onsite")
    writer_order = [
        "tb1_firstorder",
        "tb2_charge_type",
        "aes_multipole",
        "tb3_twobody",
        "tb4_fourthorder",
        "d4s_rev",
        "post_d4_with_overlap",
        "post_d4_plain",
        "spin_polarization",
    ]

    def finite_vector(value: Any, count: int, label: str) -> list[float]:
        if not isinstance(value, list) or len(value) != count:
            raise ValueError(f"{label} must contain exactly {count} values")
        result = []
        for index, item in enumerate(value):
            if not isinstance(item, (int, float)) or not math.isfinite(float(item)):
                raise ValueError(f"{label} value {index} is not finite")
            result.append(float(item))
        return result

    nsh: int | None = None
    curated_cycles = []
    for cycle_index in (1, 2):
        chunk = ordered[(cycle_index - 1) * 10 : cycle_index * 10]
        if [record.get("writer") for record in chunk[:9]] != writer_order:
            raise ValueError(
                f"scalar writer cycle {cycle_index} order is not "
                "TB1→TB2→AES→TB3→TB4→D4→exchange→repulsion→spin"
            )
        boundary = chunk[9]
        if (
            boundary.get("kind") != "fock_boundary"
            or boundary.get("boundary") != "add_pot_to_h1"
            or boundary.get("boundary_call_index") != cycle_index
        ):
            raise ValueError(f"scalar writer cycle {cycle_index} has no immediate Fock boundary")
        curated_writers = []
        for writer_name, record in zip(writer_order, chunk[:9]):
            if record.get("kind") != "writer" or record.get("writer_call_index") != cycle_index:
                raise ValueError(f"{writer_name} cycle index is inconsistent")
            expected_virtual_target = {
                "post_d4_with_overlap": "__tblite_exchange_type_MOD_get_potential_w_overlap",
                "post_d4_plain": "__tblite_repulsion_gxtb_MOD_get_potential",
            }.get(writer_name)
            if expected_virtual_target is not None:
                actual_target = record.get("virtual_target", {}).get("symbol")
                if actual_target != expected_virtual_target:
                    raise ValueError(
                        f"{writer_name} resolved to {actual_target!r}, expected "
                        f"{expected_virtual_target!r}"
                    )
            entry = record.get("potential_entry_views", {}).get("direct", {}).get("descriptors", {})
            returned = record.get("potential_return_views", {}).get("direct", {}).get("descriptors", {})
            deltas = record.get("potential_deltas", {}).get("direct", {})
            wfn_entry = record.get("wfn_entry", {})
            vat_shape = entry.get("vat", {}).get("shape")
            vsh_shape = entry.get("vsh", {}).get("shape")
            if vat_shape != [nat, nspin]:
                raise ValueError(f"{writer_name} vat shape is not [{nat}, {nspin}]")
            if (
                not isinstance(vsh_shape, list)
                or len(vsh_shape) != 2
                or vsh_shape[1] != nspin
                or not isinstance(vsh_shape[0], int)
                or vsh_shape[0] <= 0
            ):
                raise ValueError(f"{writer_name} vsh shape is invalid")
            if nsh is None:
                nsh = vsh_shape[0]
            if vsh_shape != [nsh, nspin]:
                raise ValueError(f"{writer_name} vsh shape changed within the chain")
            for descriptor_name, expected_shape in (
                ("vat", [nat, nspin]),
                ("vsh", [nsh, nspin]),
            ):
                if returned.get(descriptor_name, {}).get("shape") != expected_shape:
                    raise ValueError(f"{writer_name} returned {descriptor_name} shape changed")
            vat_count = nat * nspin
            vsh_count = nsh * nspin
            vat_entry = finite_vector(entry["vat"].get("values"), vat_count, f"{writer_name} vat entry")
            vat_return = finite_vector(returned["vat"].get("values"), vat_count, f"{writer_name} vat return")
            vat_delta = finite_vector(deltas.get("vat"), vat_count, f"{writer_name} vat delta")
            vsh_entry = finite_vector(entry["vsh"].get("values"), vsh_count, f"{writer_name} vsh entry")
            vsh_return = finite_vector(returned["vsh"].get("values"), vsh_count, f"{writer_name} vsh return")
            vsh_delta = finite_vector(deltas.get("vsh"), vsh_count, f"{writer_name} vsh delta")
            if wfn_entry.get("qat", {}).get("shape") != [nat, nspin]:
                raise ValueError(f"{writer_name} qat shape is wrong")
            if wfn_entry.get("qsh", {}).get("shape") != [nsh, nspin]:
                raise ValueError(f"{writer_name} qsh shape is wrong")
            qat = finite_vector(
                wfn_entry["qat"].get("values"), nat * nspin, f"{writer_name} qat"
            )
            qsh = finite_vector(
                wfn_entry["qsh"].get("values"), nsh * nspin, f"{writer_name} qsh"
            )
            reconstruction_error = max(
                [
                    abs(before + delta - after)
                    for before, delta, after in zip(vat_entry, vat_delta, vat_return)
                ]
                + [
                    abs(before + delta - after)
                    for before, delta, after in zip(vsh_entry, vsh_delta, vsh_return)
                ]
            )
            if reconstruction_error > tolerance:
                raise ValueError(f"{writer_name} delta does not reconstruct its return")
            curated_writers.append(
                {
                    "writer": writer_name,
                    "writer_call_index": cycle_index,
                    "break_address": record.get("break_address"),
                    "break_address_hex": record.get("break_address_hex"),
                    "self_argument_address": record.get("self_argument_address"),
                    "self_argument_address_hex": record.get("self_argument_address_hex"),
                    "virtual_target": record.get("virtual_target"),
                    "vat_entry": vat_entry,
                    "vat_return": vat_return,
                    "vat_delta": vat_delta,
                    "vsh_entry": vsh_entry,
                    "vsh_return": vsh_return,
                    "vsh_delta": vsh_delta,
                    "qat": qat,
                    "qsh": qsh,
                    "reconstruction_max_abs": reconstruction_error,
                }
            )

        boundary_descriptors = (
            boundary.get("potential_views", {}).get("direct", {}).get("descriptors", {})
        )
        if boundary_descriptors.get("vat", {}).get("shape") != [nat, nspin]:
            raise ValueError(f"scalar writer cycle {cycle_index} boundary vat shape is wrong")
        if boundary_descriptors.get("vsh", {}).get("shape") != [nsh, nspin]:
            raise ValueError(f"scalar writer cycle {cycle_index} boundary vsh shape is wrong")
        boundary_vat = finite_vector(
            boundary_descriptors["vat"].get("values"),
            nat * nspin,
            f"scalar cycle {cycle_index} boundary vat",
        )
        boundary_vsh = finite_vector(
            boundary_descriptors["vsh"].get("values"),
            nsh * nspin,
            f"scalar cycle {cycle_index} boundary vsh",
        )
        post_last_writer_change = max(
            *(abs(a - b) for a, b in zip(curated_writers[-1]["vat_return"], boundary_vat)),
            *(abs(a - b) for a, b in zip(curated_writers[-1]["vsh_return"], boundary_vsh)),
        )
        if post_last_writer_change > tolerance:
            raise ValueError(
                f"scalar writer cycle {cycle_index} has an unowned pre-Fock write: "
                f"{post_last_writer_change:.16e}"
            )

        adjacency_error = 0.0
        reference_qat = curated_writers[0]["qat"]
        reference_qsh = curated_writers[0]["qsh"]
        for writer in curated_writers[1:]:
            wfn_error = max(
                *(abs(a - b) for a, b in zip(reference_qat, writer["qat"])),
                *(abs(a - b) for a, b in zip(reference_qsh, writer["qsh"])),
            )
            if wfn_error > tolerance:
                raise ValueError(f"scalar writer cycle {cycle_index} WFN changed within chain")
        for left, right in zip(curated_writers, curated_writers[1:]):
            adjacency_error = max(
                adjacency_error,
                *(abs(a - b) for a, b in zip(left["vat_return"], right["vat_entry"])),
                *(abs(a - b) for a, b in zip(left["vsh_return"], right["vsh_entry"])),
            )
        initial_vat = curated_writers[0]["vat_entry"]
        initial_vsh = curated_writers[0]["vsh_entry"]
        recomposed_vat = [
            initial_vat[index]
            + sum(writer["vat_delta"][index] for writer in curated_writers)
            for index in range(len(initial_vat))
        ]
        recomposed_vsh = [
            initial_vsh[index]
            + sum(writer["vsh_delta"][index] for writer in curated_writers)
            for index in range(len(initial_vsh))
        ]
        recomposition_error = max(
            *(abs(a - b) for a, b in zip(recomposed_vat, curated_writers[-1]["vat_return"])),
            *(abs(a - b) for a, b in zip(recomposed_vsh, curated_writers[-1]["vsh_return"])),
        )
        if adjacency_error > tolerance or recomposition_error > tolerance:
            raise ValueError(
                f"scalar writer cycle {cycle_index} fails adjacency/recomposition: "
                f"{adjacency_error:.3e}/{recomposition_error:.3e}"
            )
        curated_cycles.append(
            {
                "cycle_index": cycle_index,
                "accepted_density": cycle_index == 1,
                "writers": curated_writers,
                "fock_boundary_sequence_index": boundary["sequence_index"],
                "adjacency_max_abs": adjacency_error,
                "recomposition_max_abs": recomposition_error,
                "final_vat": curated_writers[-1]["vat_return"],
                "final_vsh": curated_writers[-1]["vsh_return"],
                "fock_boundary_vat": boundary_vat,
                "fock_boundary_vsh": boundary_vsh,
                "post_last_writer_change_max_abs": post_last_writer_change,
                "qat": reference_qat,
                "qsh": reference_qsh,
            }
        )

    assert nsh is not None
    return {
        "schema_version": 2,
        "name": f"{owner_fixture} released scalar TB writer chain",
        "owner_fixture": owner_fixture,
        "method": "g-xTB",
        "nat": nat,
        "nsh": nsh,
        "nspin": nspin,
        "atomic_numbers": atomic_numbers,
        "accepted_density_sha256": accepted_density_hash,
        "invocation_state_sha256": invocation_hash,
        "source_hashes_sha256": dict(capture_hashes),
        "source": dict(source),
        "writer_order": writer_order,
        "absent_writer_symbols": ["tb3_onsite", "interaction_list", "local_residual"],
        "cycles": curated_cycles,
    }


def curate_aes_source_capture(
    capture: dict[str, Any],
    dynamic_h1: dict[str, Any],
    o0_owner: dict[str, Any],
    *,
    owner_fixture: str,
    tolerance: float = 1.0e-12,
) -> dict[str, Any]:
    """Freeze AES moment sources, potential writes, and dynamic AO rank owners.

    The scalar-chain capture supplies the exact ``setvsdq``-side WFN and
    potential descriptors. The independently curated dynamic-H1 fixture
    supplies the two ``add_vmp_to_h1`` AO deltas. Both inputs must bind to the
    same schema-v2 O0 owner.
    """
    scalar = curate_scalar_writer_chain_capture(
        capture, o0_owner, owner_fixture=owner_fixture, tolerance=tolerance
    )
    for field in (
        "schema_version",
        "owner_fixture",
        "accepted_density_sha256",
        "invocation_state_sha256",
        "source_hashes_sha256",
    ):
        if dynamic_h1.get(field) != scalar.get(field):
            raise ValueError(f"AES dynamic-H1 {field} does not match scalar/O0 ownership")
    ranks = dynamic_h1.get("ranks")
    if not isinstance(ranks, list) or [rank.get("rank") for rank in ranks] != [
        "dipole",
        "quadrupole",
    ]:
        raise ValueError("AES dynamic-H1 fixture must contain dipole then quadrupole ranks")
    for rank, components in zip(ranks, (3, 6)):
        if rank.get("components") != components:
            raise ValueError(f"AES {rank.get('rank')} component count is wrong")
        calls = rank.get("calls")
        if not isinstance(calls, list) or [call.get("call_index") for call in calls] != [1, 2]:
            raise ValueError(f"AES {rank.get('rank')} must contain calls 1 and 2")

    def vector_sha256(value: Any) -> str | None:
        if not isinstance(value, list):
            return None
        return hashlib.sha256(
            json.dumps(value, separators=(",", ":"), allow_nan=False).encode("utf-8")
        ).hexdigest()

    rank_summaries = []
    for rank in ranks:
        call_summaries = []
        for call in rank["calls"]:
            delta = call.get("h1_delta")
            finite_delta = (
                [float(value) for value in delta]
                if isinstance(delta, list)
                and all(isinstance(value, (int, float)) and math.isfinite(float(value)) for value in delta)
                else []
            )
            call_summaries.append(
                {
                    "call_index": call.get("call_index"),
                    "accepted_density": call.get("accepted_density"),
                    "h1_shape": call.get("h1_shape"),
                    "h1_entry_sha256": vector_sha256(call.get("h1_entry")),
                    "h1_return_sha256": vector_sha256(call.get("h1_return")),
                    "h1_delta_sha256": vector_sha256(delta),
                    "h1_delta_max_abs": max((abs(value) for value in finite_delta), default=0.0),
                }
            )
        rank_summaries.append(
            {
                "rank": rank["rank"],
                "components": rank["components"],
                "potential_change_max_abs": rank.get("potential_change_max_abs"),
                "ao_delta_change_max_abs": rank.get("ao_delta_change_max_abs"),
                "calls": call_summaries,
            }
        )

    nat = scalar["nat"]
    nsh = scalar["nsh"]
    nspin = scalar["nspin"]
    records = sorted(
        (
            record
            for record in capture.get("descriptors", [])
            if isinstance(record, dict) and record.get("writer") == "aes_multipole"
        ),
        key=lambda record: record.get("writer_call_index", -1),
    )
    if [record.get("writer_call_index") for record in records] != [1, 2]:
        raise ValueError("AES scalar capture must contain exactly writer calls 1 and 2")

    def finite_vector(value: Any, count: int, label: str) -> list[float]:
        if not isinstance(value, list) or len(value) != count:
            raise ValueError(f"{label} must contain exactly {count} values")
        result = []
        for index, item in enumerate(value):
            if not isinstance(item, (int, float)) or not math.isfinite(float(item)):
                raise ValueError(f"{label} value {index} is not finite")
            result.append(float(item))
        return result

    expected_shapes = {
        "vat": [nat, nspin],
        "vsh": [nsh, nspin],
        "vdp": [3, nat, nspin],
        "vqp": [6, nat, nspin],
    }
    expected_counts = {
        name: math.prod(shape) for name, shape in expected_shapes.items()
    }
    curated_cycles = []
    for cycle_index, record in enumerate(records, 1):
        wfn = record.get("wfn_entry", {})
        moment_shapes = {
            "qat": [nat, nspin],
            "qsh": [nsh, nspin],
            "dpat": [3, nat, nspin],
            "qpat": [6, nat, nspin],
        }
        moment_values = {}
        for name, shape in moment_shapes.items():
            descriptor = wfn.get(name, {})
            if descriptor.get("shape") != shape:
                raise ValueError(f"AES cycle {cycle_index} {name} shape is not {shape}")
            moment_values[name] = finite_vector(
                descriptor.get("values"), math.prod(shape), f"AES cycle {cycle_index} {name}"
            )

        selected_view = None
        for view_name in ("direct", "indirect"):
            entry = (
                record.get("potential_entry_views", {})
                .get(view_name, {})
                .get("descriptors", {})
            )
            returned = (
                record.get("potential_return_views", {})
                .get(view_name, {})
                .get("descriptors", {})
            )
            if all(
                entry.get(name, {}).get("shape") == shape
                and returned.get(name, {}).get("shape") == shape
                for name, shape in expected_shapes.items()
            ):
                selected_view = view_name
                break
        if selected_view is None:
            raise ValueError(f"AES cycle {cycle_index} has no complete potential view")
        entry = record["potential_entry_views"][selected_view]["descriptors"]
        returned = record["potential_return_views"][selected_view]["descriptors"]
        deltas = record.get("potential_deltas", {}).get(selected_view, {})
        cycle = {
            "cycle_index": cycle_index,
            "accepted_density": cycle_index == 1,
            "potential_view": selected_view,
            "break_address": record.get("break_address"),
            "break_address_hex": record.get("break_address_hex"),
        }
        cycle.update(moment_values)
        cycle.update({f"{name}_shape": shape for name, shape in moment_shapes.items()})
        reconstruction_error = 0.0
        for name in expected_shapes:
            count = expected_counts[name]
            before = finite_vector(
                entry[name].get("values"), count, f"AES cycle {cycle_index} {name} entry"
            )
            after = finite_vector(
                returned[name].get("values"), count, f"AES cycle {cycle_index} {name} return"
            )
            delta = finite_vector(
                deltas.get(name), count, f"AES cycle {cycle_index} {name} delta"
            )
            reconstruction_error = max(
                reconstruction_error,
                *(abs(left + change - right) for left, change, right in zip(before, delta, after)),
            )
            cycle[f"{name}_entry"] = before
            cycle[f"{name}_return"] = after
            cycle[f"{name}_delta"] = delta
        if reconstruction_error > tolerance:
            raise ValueError(
                f"AES cycle {cycle_index} potential deltas do not reconstruct returns"
            )
        cycle["reconstruction_max_abs"] = reconstruction_error
        curated_cycles.append(cycle)

    return {
        "schema_version": 2,
        "name": f"{owner_fixture} AES source and dynamic-H1 ownership",
        "owner_fixture": owner_fixture,
        "method": "g-xTB",
        "nat": nat,
        "nsh": nsh,
        "nao": o0_owner.get("nao"),
        "nspin": nspin,
        "atomic_numbers": scalar["atomic_numbers"],
        "accepted_density_sha256": scalar["accepted_density_sha256"],
        "invocation_state_sha256": scalar["invocation_state_sha256"],
        "source_hashes_sha256": scalar["source_hashes_sha256"],
        "source": scalar["source"],
        "cycles": curated_cycles,
        "dynamic_h1_source": dynamic_h1.get("source"),
        "ranks": rank_summaries,
    }


def _gfortran_real_descriptor_shape(
    descriptor: dict[str, Any],
    *,
    label: str,
) -> list[int]:
    """Decode extents from an ARM64 gfortran real-array descriptor.

    The descriptor header is ``base, offset, elem_len, dtype, span`` followed
    by ``stride, lower, upper`` triplets.  This intentionally does not reuse the
    older recovery-only layout heuristic, which treated ``span`` as the first
    dimension word.
    """
    header_words = descriptor.get("header_words")
    if not isinstance(header_words, list) or len(header_words) < 5:
        raise ValueError(f"{label} is missing a gfortran descriptor header")
    try:
        words = [int(word) for word in header_words]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} descriptor header contains a non-integer word") from exc

    element_length = words[2]
    dtype_word = words[3]
    rank = (dtype_word >> 32) & 0xFF
    type_code = (dtype_word >> 40) & 0xFF
    if element_length != 8 or type_code != 3:
        raise ValueError(
            f"{label} must be a real*8 descriptor, got element_length={element_length}, type_code={type_code}"
        )
    if rank <= 0 or rank > 4:
        raise ValueError(f"{label} descriptor rank must be 1..4, got {rank}")
    needed_words = 5 + 3 * rank
    if len(words) < needed_words:
        raise ValueError(
            f"{label} rank-{rank} descriptor needs {needed_words} header words, got {len(words)}"
        )

    shape: list[int] = []
    expected_stride = 1
    for axis in range(rank):
        stride, lower, upper = words[5 + 3 * axis : 8 + 3 * axis]
        extent = upper - lower + 1
        if extent <= 0:
            raise ValueError(
                f"{label} axis {axis} has invalid bounds lower={lower}, upper={upper}"
            )
        if stride != expected_stride:
            raise ValueError(
                f"{label} must be Fortran-contiguous: axis {axis} stride={stride}, expected={expected_stride}"
            )
        shape.append(extent)
        expected_stride *= extent
    return shape


def _finite_descriptor_prefix(
    descriptor: dict[str, Any],
    count: int,
    *,
    label: str,
) -> list[float]:
    values = descriptor.get("first_doubles")
    if not isinstance(values, list) or len(values) < count:
        actual = len(values) if isinstance(values, list) else type(values).__name__
        raise ValueError(f"{label} needs {count} values, got {actual}")
    prefix: list[float] = []
    for index, value in enumerate(values[:count]):
        if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            raise ValueError(f"{label} value {index} is not finite: {value!r}")
        prefix.append(float(value))
    return prefix


def _require_symmetric_fortran_spin_blocks(
    values: list[float],
    *,
    nao: int,
    nspin: int,
    label: str,
    tolerance: float = 1.0e-12,
) -> None:
    block = nao * nao
    for ispin in range(nspin):
        start = ispin * block
        for col in range(nao):
            for row in range(col):
                upper = values[start + col * nao + row]
                lower = values[start + row * nao + col]
                if abs(upper - lower) > tolerance:
                    raise ValueError(
                        f"{label} spin {ispin} is not symmetric at ({row},{col}): {upper} vs {lower}"
                    )


def scf_solve_fock_fixture_from_lldb_capture(
    capture: dict[str, Any],
    *,
    call_index: int,
    fixture_name: str | None = None,
) -> dict[str, Any]:
    """Curate one validated solve-Fock/overlap call from an LLDB capture."""
    nao = capture.get("nao")
    if not isinstance(nao, int) or nao <= 0:
        raise ValueError(f"SCF solve-Fock capture needs a positive integer nao, got {nao!r}")
    source = capture.get("source")
    if not isinstance(source, dict) or source.get("probe") != "scf-get-density":
        raise ValueError("SCF solve-Fock capture must come from the scf-get-density probe")
    for field in ("binary", "xyz", "restart"):
        if not isinstance(source.get(field), str) or not source[field]:
            raise ValueError(f"SCF solve-Fock capture source is missing {field}")
    descriptors = capture.get("descriptors")
    if not isinstance(descriptors, list):
        raise ValueError("SCF solve-Fock capture needs a descriptor list")
    selected = next(
        (
            record
            for record in descriptors
            if isinstance(record, dict) and record.get("call_index") == call_index
        ),
        None,
    )
    if selected is None:
        raise ValueError(f"SCF solve-Fock capture does not contain call_index {call_index}")

    solve_descriptor = selected.get("solve_fock_descriptor")
    overlap_descriptor = selected.get("overlap_descriptor")
    density_descriptor = selected.get("density_descriptor")
    if (
        not isinstance(solve_descriptor, dict)
        or not isinstance(overlap_descriptor, dict)
        or not isinstance(density_descriptor, dict)
    ):
        raise ValueError(
            f"SCF solve-Fock call {call_index} needs solve-Fock, overlap, and density descriptors"
        )
    solve_shape = _gfortran_real_descriptor_shape(
        solve_descriptor, label=f"SCF solve-Fock call {call_index} solve Fock"
    )
    overlap_shape = _gfortran_real_descriptor_shape(
        overlap_descriptor, label=f"SCF solve-Fock call {call_index} overlap"
    )
    density_shape = _gfortran_real_descriptor_shape(
        density_descriptor, label=f"SCF solve-Fock call {call_index} density"
    )
    if len(solve_shape) != 3 or solve_shape[0] != nao or solve_shape[1] != nao:
        raise ValueError(
            f"SCF solve-Fock call {call_index} shape must be [{nao}, {nao}, nspin], got {solve_shape}"
        )
    nspin = solve_shape[2]
    if nspin not in (1, 2):
        raise ValueError(
            f"SCF solve-Fock call {call_index} spin extent must be 1 or 2, got {nspin}"
        )
    if overlap_shape != [nao, nao]:
        raise ValueError(
            f"SCF solve-Fock call {call_index} overlap shape must be [{nao}, {nao}], got {overlap_shape}"
        )
    if density_shape != solve_shape:
        raise ValueError(
            f"SCF solve-Fock call {call_index} density shape must match solve-Fock shape "
            f"{solve_shape}, got {density_shape}"
        )

    solve_values = _finite_descriptor_prefix(
        solve_descriptor,
        nao * nao * nspin,
        label=f"SCF solve-Fock call {call_index} solve Fock",
    )
    overlap_values = _finite_descriptor_prefix(
        overlap_descriptor,
        nao * nao,
        label=f"SCF solve-Fock call {call_index} overlap",
    )
    density_values = _finite_descriptor_prefix(
        density_descriptor,
        nao * nao * nspin,
        label=f"SCF solve-Fock call {call_index} density",
    )
    _require_symmetric_fortran_spin_blocks(
        solve_values,
        nao=nao,
        nspin=nspin,
        label="solve Fock",
    )
    _require_symmetric_fortran_spin_blocks(
        overlap_values,
        nao=nao,
        nspin=1,
        label="overlap",
    )
    _require_symmetric_fortran_spin_blocks(
        density_values,
        nao=nao,
        nspin=nspin,
        label="density",
    )

    curated_record = {
        "call_index": call_index,
        "solve_fock_shape": solve_shape,
        "solve_fock": solve_values,
        "overlap_shape": overlap_shape,
        "overlap": overlap_values,
        "density_shape": density_shape,
        "density": density_values,
        "solve_fock_descriptor_header_words": solve_descriptor.get("header_words"),
        "overlap_descriptor_header_words": overlap_descriptor.get("header_words"),
        "density_descriptor_header_words": density_descriptor.get("header_words"),
    }
    source_hashes_sha256 = {}
    for field in ("binary", "xyz", "restart"):
        path = Path(source[field])
        if path.is_file():
            source_hashes_sha256[field] = hashlib.sha256(path.read_bytes()).hexdigest()
    xyz_path = Path(source["xyz"])
    atomic_numbers = (
        _xyz_atomic_numbers(xyz_path)
        if xyz_path.is_file() and xyz_path.suffix.casefold() == ".xyz"
        else None
    )

    return {
        "schema_version": 1,
        "name": fixture_name or f"g-xTB SCF solve Fock call {call_index}",
        "nao": nao,
        "nspin": nspin,
        "atomic_numbers": atomic_numbers,
        "source": dict(source),
        "source_hashes_sha256": source_hashes_sha256,
        "descriptors": [curated_record],
    }


def h0_return_fixture_from_entry_return_capture(
    capture: dict[str, Any],
    *,
    call_index: int,
    fixture_name: str | None = None,
) -> dict[str, Any]:
    """Curate the full H0 return and its static atom-vector input."""
    nao = capture.get("nao")
    if not isinstance(nao, int) or nao <= 0:
        raise ValueError(f"H0 entry/return capture needs positive nao, got {nao!r}")
    source = capture.get("source")
    if not isinstance(source, dict) or source.get("probe") != "h0-entry-return":
        raise ValueError("H0 owner fixture must come from the h0-entry-return probe")
    records = capture.get("descriptors")
    if not isinstance(records, list):
        raise ValueError("H0 entry/return capture needs a descriptor list")
    selected = next(
        (
            record
            for record in records
            if isinstance(record, dict) and record.get("call_index") == call_index
        ),
        None,
    )
    if selected is None:
        raise ValueError(f"H0 entry/return capture has no call_index {call_index}")
    entry_descriptor = selected.get("output_descriptor_entry")
    return_descriptor = selected.get("output_descriptor_return")
    if not isinstance(entry_descriptor, dict) or not isinstance(return_descriptor, dict):
        raise ValueError(f"H0 call {call_index} needs entry and return output descriptors")
    argument_descriptors = selected.get("argument_descriptors_entry")
    lattr_descriptor = (
        argument_descriptors.get("x7") if isinstance(argument_descriptors, dict) else None
    )
    if not isinstance(lattr_descriptor, dict):
        raise ValueError(f"H0 call {call_index} needs the x7 atom-vector input descriptor")

    def descriptor_shape(descriptor: dict[str, Any], label: str) -> list[int]:
        shape = descriptor.get("shape")
        if isinstance(shape, list) and all(isinstance(value, int) for value in shape):
            return shape
        return _gfortran_real_descriptor_shape(descriptor, label=label)

    expected_shape = [nao, nao]
    entry_shape = descriptor_shape(entry_descriptor, f"H0 call {call_index} entry output")
    return_shape = descriptor_shape(return_descriptor, f"H0 call {call_index} return output")
    if entry_shape != expected_shape or return_shape != expected_shape:
        raise ValueError(
            f"H0 call {call_index} output shapes must both be {expected_shape}, "
            f"got entry={entry_shape}, return={return_shape}"
        )
    lattr_shape = descriptor_shape(lattr_descriptor, f"H0 call {call_index} x7 atom vector")
    if len(lattr_shape) != 2 or lattr_shape[0] != 3 or lattr_shape[1] <= 0:
        raise ValueError(
            f"H0 call {call_index} x7 atom-vector shape must be [3, nat], got {lattr_shape}"
        )
    count = nao * nao
    entry_values = _finite_descriptor_prefix(
        entry_descriptor,
        count,
        label=f"H0 call {call_index} entry output",
    )
    return_values = _finite_descriptor_prefix(
        return_descriptor,
        count,
        label=f"H0 call {call_index} return output",
    )
    lattr_values = _finite_descriptor_prefix(
        lattr_descriptor,
        3 * lattr_shape[1],
        label=f"H0 call {call_index} x7 atom vector",
    )
    _require_symmetric_fortran_spin_blocks(
        return_values,
        nao=nao,
        nspin=1,
        label="returned H0 matrix",
    )
    output_stack_slot = selected.get("output_stack_slot")
    if not isinstance(output_stack_slot, int) or output_stack_slot < 0:
        raise ValueError(f"H0 call {call_index} has invalid output stack slot")
    delta_values = [post - pre for pre, post in zip(entry_values, return_values)]
    return {
        "schema_version": 1,
        "name": fixture_name or f"H0 return owner call {call_index}",
        "method": "g-XTB",
        "nao": nao,
        "source": {
            "probe": source.get("probe"),
            "symbol": source.get("symbol"),
            "binary": _repo_relative_path_string(source.get("binary")),
            "call_index": call_index,
            "output_stack_slot": output_stack_slot,
            "note": (
                "get_hamiltonian owns an intent(out)-style returned matrix. The return contains "
                "SI Eq. 64 H_EHT plus the static local-centered atom-vector contraction supplied "
                "in x7; entry memory is overwrite provenance and is not subtracted."
            ),
        },
        "binary_lattr_shape": lattr_shape,
        "binary_lattr": [
            lattr_values[3 * atom : 3 * atom + 3] for atom in range(lattr_shape[1])
        ],
        "entry_matrix": square_matrix_rows(entry_values, nao),
        "entry_to_return_delta": square_matrix_rows(delta_values, nao),
        "h0_return": square_matrix_rows(return_values, nao),
    }


def acp_fixture_from_entry_return_capture(
    capture: dict[str, Any],
    *,
    call_index: int,
    fixture_name: str | None = None,
) -> dict[str, Any]:
    """Curate the isolated H_ACP matrix added by one get_acp call."""
    nao = capture.get("nao")
    if not isinstance(nao, int) or nao <= 0:
        raise ValueError(f"ACP entry/return capture needs positive nao, got {nao!r}")
    source = capture.get("source")
    if not isinstance(source, dict) or source.get("probe") != "acp-get-acp":
        raise ValueError("ACP owner fixture must come from the acp-get-acp probe")
    records = capture.get("descriptors")
    if not isinstance(records, list):
        raise ValueError("ACP entry/return capture needs a descriptor list")
    selected = next(
        (
            record
            for record in records
            if isinstance(record, dict) and record.get("call_index") == call_index
        ),
        None,
    )
    if selected is None:
        raise ValueError(f"ACP entry/return capture has no call_index {call_index}")
    entry_registers = selected.get("register_descriptors_entry")
    return_registers = selected.get("saved_register_descriptors_return")
    saved_deltas = selected.get("saved_register_descriptor_deltas")
    pre_descriptor = entry_registers.get("x7") if isinstance(entry_registers, dict) else None
    post_descriptor = return_registers.get("x7") if isinstance(return_registers, dict) else None
    if not isinstance(pre_descriptor, dict) or not isinstance(post_descriptor, dict):
        raise ValueError(f"ACP call {call_index} needs saved x7 Hamiltonian descriptors")

    def descriptor_shape(descriptor: dict[str, Any], label: str) -> list[int]:
        shape = descriptor.get("shape")
        if isinstance(shape, list) and all(isinstance(value, int) for value in shape):
            return shape
        return _gfortran_real_descriptor_shape(descriptor, label=label)

    expected_shape = [nao, nao]
    pre_shape = descriptor_shape(pre_descriptor, f"ACP call {call_index} x7 entry")
    post_shape = descriptor_shape(post_descriptor, f"ACP call {call_index} x7 return")
    if pre_shape != expected_shape or post_shape != expected_shape:
        raise ValueError(
            f"ACP call {call_index} x7 shapes must both be {expected_shape}, "
            f"got pre={pre_shape}, post={post_shape}"
        )
    count = nao * nao
    pre_values = _finite_descriptor_prefix(
        pre_descriptor,
        count,
        label=f"ACP call {call_index} x7 entry",
    )
    post_values = _finite_descriptor_prefix(
        post_descriptor,
        count,
        label=f"ACP call {call_index} x7 return",
    )
    delta_values = _finite_values_from_sequence(
        saved_deltas.get("x7") if isinstance(saved_deltas, dict) else None,
        count,
        f"ACP call {call_index} saved x7 Hamiltonian delta",
    )
    reconstruction_max_abs = max(
        (
            abs((post - pre) - delta)
            for pre, post, delta in zip(pre_values, post_values, delta_values)
        ),
        default=0.0,
    )
    if reconstruction_max_abs > 1.0e-12:
        raise ValueError(
            f"ACP call {call_index} captured delta does not equal post-pre: "
            f"max_abs={reconstruction_max_abs:.16e}"
        )
    _require_symmetric_fortran_spin_blocks(
        delta_values,
        nao=nao,
        nspin=1,
        label="isolated H_ACP",
    )
    output_offset = selected.get("output_offset")
    if not isinstance(output_offset, int) or output_offset < 0:
        raise ValueError(f"ACP call {call_index} has invalid output offset")
    return {
        "schema_version": 1,
        "name": fixture_name or f"isolated H_ACP call {call_index}",
        "method": "g-XTB",
        "nao": nao,
        "source": {
            "probe": source.get("probe"),
            "symbol": source.get("symbol"),
            "binary": _repo_relative_path_string(source.get("binary")),
            "call_index": call_index,
            "output_offset": hex(output_offset),
            "hamiltonian_register": "x7",
            "note": (
                "x7 is the AO Hamiltonian accumulator; x6+output_offset is the "
                "weighted auxiliary-overlap workspace and is not H_ACP."
            ),
        },
        "hamiltonian_entry": square_matrix_rows(pre_values, nao),
        "hamiltonian_return": square_matrix_rows(post_values, nao),
        "h_acp": square_matrix_rows(delta_values, nao),
        "delta_reconstruction_max_abs": reconstruction_max_abs,
    }


def _finite_square_matrix_rows(
    matrix: Any,
    *,
    nao: int,
    label: str,
) -> tuple[list[list[float]], list[float]]:
    if not isinstance(matrix, list) or len(matrix) != nao:
        raise ValueError(f"{label} must have {nao} rows")
    rows: list[list[float]] = []
    values: list[float] = []
    for row_index, row in enumerate(matrix):
        if not isinstance(row, list) or len(row) != nao:
            raise ValueError(f"{label} row {row_index} must have {nao} values")
        finite_row = []
        for col_index, value in enumerate(row):
            if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                raise ValueError(
                    f"{label} value ({row_index},{col_index}) is not finite: {value!r}"
                )
            finite = float(value)
            finite_row.append(finite)
            values.append(finite)
        rows.append(finite_row)
    return rows, values


def match_curated_kfock_fixture_to_solve_fock(
    kfock_fixture: dict[str, Any],
    solve_fixture: dict[str, Any],
    *,
    owner_fixture: str,
    spin_index: int,
    tolerance: float = 1.0e-12,
) -> dict[str, Any]:
    """Bind one curated KFOCK call to one accepted-density solve spin channel."""
    if not owner_fixture:
        raise ValueError("matched KFOCK fixture needs a nonempty owner fixture name")
    nao = solve_fixture.get("nao")
    nspin = solve_fixture.get("nspin")
    if not isinstance(nao, int) or nao <= 0:
        raise ValueError(f"solve-Fock fixture needs positive nao, got {nao!r}")
    if nspin not in (1, 2):
        raise ValueError(f"solve-Fock fixture needs nspin 1 or 2, got {nspin!r}")
    if not isinstance(spin_index, int) or not 0 <= spin_index < nspin:
        raise ValueError(f"spin_index {spin_index!r} is outside nspin={nspin}")
    if kfock_fixture.get("nao") != nao:
        raise ValueError(
            f"KFOCK nao {kfock_fixture.get('nao')!r} does not match solve-Fock nao {nao}"
        )
    source = kfock_fixture.get("source")
    if not isinstance(source, dict) or source.get("probe") != "mfx-get-kfock":
        raise ValueError("KFOCK fixture must come from the mfx-get-kfock probe")
    kfock_call_index = source.get("call_index")
    if not isinstance(kfock_call_index, int) or kfock_call_index <= 0:
        raise ValueError(f"KFOCK fixture has invalid call index {kfock_call_index!r}")
    if kfock_fixture.get("capture_nspin", nspin) != nspin:
        raise ValueError(
            f"KFOCK captured nspin {kfock_fixture.get('capture_nspin')!r} "
            f"does not match solve-Fock nspin {nspin}"
        )
    if source.get("spin_index", spin_index) != spin_index:
        raise ValueError(
            f"KFOCK curated spin {source.get('spin_index')!r} does not match requested {spin_index}"
        )

    solve_records = solve_fixture.get("descriptors")
    if not isinstance(solve_records, list) or len(solve_records) != 1:
        raise ValueError("solve-Fock fixture must contain exactly one curated descriptor")
    solve_record = solve_records[0]
    if not isinstance(solve_record, dict):
        raise ValueError("solve-Fock descriptor must be a JSON object")
    accepted_call_index = solve_record.get("call_index")
    if not isinstance(accepted_call_index, int) or accepted_call_index <= 0:
        raise ValueError(f"solve-Fock fixture has invalid call index {accepted_call_index!r}")
    expected_shape = [nao, nao, nspin]
    if solve_record.get("density_shape") != expected_shape:
        raise ValueError(
            f"solve-Fock density shape must be {expected_shape}, got {solve_record.get('density_shape')!r}"
        )
    solve_density = solve_record.get("density")
    block = nao * nao
    if not isinstance(solve_density, list) or len(solve_density) != block * nspin:
        raise ValueError(
            f"solve-Fock density must have {block * nspin} values, got "
            f"{len(solve_density) if isinstance(solve_density, list) else type(solve_density).__name__}"
        )
    accepted_density = []
    start = spin_index * block
    for value_index, value in enumerate(solve_density[start : start + block]):
        if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            raise ValueError(
                f"accepted density spin {spin_index} value {value_index} is not finite: {value!r}"
            )
        accepted_density.append(float(value))
    if solve_record.get("solve_fock_shape") != expected_shape:
        raise ValueError(
            f"solve-Fock matrix shape must be {expected_shape}, got "
            f"{solve_record.get('solve_fock_shape')!r}"
        )
    solve_fock = solve_record.get("solve_fock")
    if not isinstance(solve_fock, list) or len(solve_fock) != block * nspin:
        raise ValueError(
            f"solve-Fock matrix must have {block * nspin} values, got "
            f"{len(solve_fock) if isinstance(solve_fock, list) else type(solve_fock).__name__}"
        )
    final_solve_fock = []
    for value_index, value in enumerate(solve_fock[start : start + block]):
        if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            raise ValueError(
                f"final solve Fock spin {spin_index} value {value_index} is not finite: {value!r}"
            )
        final_solve_fock.append(float(value))

    density_rows, kfock_density = _finite_square_matrix_rows(
        kfock_fixture.get("density"),
        nao=nao,
        label="KFOCK density",
    )
    overlap_rows, _ = _finite_square_matrix_rows(
        kfock_fixture.get("overlap"),
        nao=nao,
        label="KFOCK overlap",
    )
    delta_rows, delta_values = _finite_square_matrix_rows(
        kfock_fixture.get("ao_fock_cache_delta"),
        nao=nao,
        label="KFOCK AO-Fock delta",
    )
    density_match_max_abs = max(
        (abs(actual - expected) for actual, expected in zip(kfock_density, accepted_density)),
        default=0.0,
    )
    if density_match_max_abs > tolerance:
        raise ValueError(
            "KFOCK density does not match accepted solve density: "
            f"max_abs={density_match_max_abs:.16e}, tolerance={tolerance:.16e}"
        )
    for label, rows in (("overlap", overlap_rows), ("KFOCK AO-Fock delta", delta_rows)):
        for row in range(nao):
            for col in range(row):
                if abs(rows[row][col] - rows[col][row]) > tolerance:
                    raise ValueError(
                        f"{label} is not symmetric at ({row},{col}): "
                        f"{rows[row][col]} vs {rows[col][row]}"
                    )

    pre_exchange_values = [
        final - delta for final, delta in zip(final_solve_fock, delta_values)
    ]
    subtraction_reconstruction_max_abs = max(
        (
            abs((pre_exchange + delta) - final)
            for pre_exchange, delta, final in zip(
                pre_exchange_values,
                delta_values,
                final_solve_fock,
            )
        ),
        default=0.0,
    )
    if subtraction_reconstruction_max_abs > tolerance:
        raise ValueError(
            "pre-exchange subtraction does not reconstruct final solve Fock: "
            f"max_abs={subtraction_reconstruction_max_abs:.16e}"
        )
    final_solve_fock_rows = square_matrix_rows(final_solve_fock, nao)
    pre_exchange_rows = square_matrix_rows(pre_exchange_values, nao)
    for label, rows in (
        ("final solve Fock", final_solve_fock_rows),
        ("pre-exchange Fock", pre_exchange_rows),
    ):
        for row in range(nao):
            for col in range(row):
                if abs(rows[row][col] - rows[col][row]) > tolerance:
                    raise ValueError(
                        f"{label} is not symmetric at ({row},{col}): "
                        f"{rows[row][col]} vs {rows[col][row]}"
                    )

    source_hashes = solve_fixture.get("source_hashes_sha256")
    if not isinstance(source_hashes, dict):
        raise ValueError("solve-Fock fixture is missing source_hashes_sha256")
    for field in ("binary", "xyz", "restart"):
        digest = source_hashes.get(field)
        if not isinstance(digest, str) or len(digest) != 64:
            raise ValueError(f"solve-Fock fixture has invalid {field} SHA-256")
    solve_source = solve_fixture.get("source")
    if not isinstance(solve_source, dict):
        raise ValueError("solve-Fock fixture is missing source provenance")
    invocation_state = {
        field: solve_source.get(field)
        for field in (
            "charge",
            "unpaired",
            "charge_flag_explicit",
            "unpaired_flag_explicit",
        )
    }
    invocation_state_sha256 = hashlib.sha256(
        json.dumps(invocation_state, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    accepted_density_sha256 = hashlib.sha256(
        struct.pack(f"<{len(accepted_density)}d", *accepted_density)
    ).hexdigest()

    matched = dict(kfock_fixture)
    matched.update(
        {
            "schema_version": 2,
            "owner_fixture": owner_fixture,
            "nspin": nspin,
            "spin_index": spin_index,
            "accepted_scf_call_index": accepted_call_index,
            "matched_kfock_call_index": kfock_call_index,
            "accepted_density_sha256": accepted_density_sha256,
            "invocation_state_sha256": invocation_state_sha256,
            "source_hashes_sha256": dict(source_hashes),
            "density_match_max_abs": density_match_max_abs,
            "density": density_rows,
            "overlap": overlap_rows,
            "kfock_delta": delta_rows,
            "final_solve_fock": final_solve_fock_rows,
            "pre_exchange_fock": pre_exchange_rows,
            "subtraction_reconstruction_max_abs": subtraction_reconstruction_max_abs,
        }
    )
    return matched


def match_one_electron_fixtures_to_solve_fock(
    h0_fixture: dict[str, Any],
    acp_fixture: dict[str, Any],
    solve_fixture: dict[str, Any],
    *,
    owner_fixture: str,
    tolerance: float = 1.0e-12,
) -> dict[str, Any]:
    """Bind the full H0 return and isolated H_ACP to one O0 invocation."""
    if not owner_fixture:
        raise ValueError("matched one-electron fixture needs a nonempty owner name")
    nao = solve_fixture.get("nao")
    nspin = solve_fixture.get("nspin")
    if not isinstance(nao, int) or nao <= 0:
        raise ValueError(f"solve-Fock fixture needs positive nao, got {nao!r}")
    if nspin not in (1, 2):
        raise ValueError(f"solve-Fock fixture needs nspin 1 or 2, got {nspin!r}")
    if h0_fixture.get("nao") != nao or acp_fixture.get("nao") != nao:
        raise ValueError(
            f"one-electron nao must match solve-Fock nao={nao}; "
            f"H0={h0_fixture.get('nao')!r}, ACP={acp_fixture.get('nao')!r}"
        )
    h0_source = h0_fixture.get("source")
    if not isinstance(h0_source, dict) or h0_source.get("symbol") != H0_SYMBOL:
        raise ValueError("H0 fixture must come from tblite_xtb_h0::get_hamiltonian")
    acp_source = acp_fixture.get("source")
    if not isinstance(acp_source, dict) or acp_source.get("probe") != "acp-get-acp":
        raise ValueError("ACP fixture must come from the acp-get-acp probe")
    h0_return, _ = _finite_square_matrix_rows(
        h0_fixture.get("h0_return"),
        nao=nao,
        label="H0 return",
    )
    h_acp, _ = _finite_square_matrix_rows(
        acp_fixture.get("h_acp"),
        nao=nao,
        label="H_ACP",
    )
    atomic_numbers = solve_fixture.get("atomic_numbers")
    if not isinstance(atomic_numbers, list) or not atomic_numbers:
        raise ValueError("solve-Fock fixture needs a nonempty atomic-number list")
    binary_lattr = h0_fixture.get("binary_lattr")
    if not isinstance(binary_lattr, list) or len(binary_lattr) != len(atomic_numbers):
        raise ValueError(
            "H0 binary_lattr atom count must match solve-Fock atomic-number count"
        )
    normalized_lattr = []
    for atom, row in enumerate(binary_lattr):
        if not isinstance(row, list) or len(row) != 3:
            raise ValueError(f"H0 binary_lattr atom {atom} must have three components")
        normalized_row = []
        for component, value in enumerate(row):
            if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                raise ValueError(
                    f"H0 binary_lattr atom {atom} component {component} is not finite"
                )
            normalized_row.append(float(value))
        normalized_lattr.append(normalized_row)
    for label, rows in (("H0 return", h0_return), ("H_ACP", h_acp)):
        for row in range(nao):
            for col in range(row):
                if abs(rows[row][col] - rows[col][row]) > tolerance:
                    raise ValueError(
                        f"{label} is not symmetric at ({row},{col}): "
                        f"{rows[row][col]} vs {rows[col][row]}"
                    )
    h0_return_plus_acp = [
        [h0_return[row][col] + h_acp[row][col] for col in range(nao)]
        for row in range(nao)
    ]

    solve_records = solve_fixture.get("descriptors")
    if not isinstance(solve_records, list) or len(solve_records) != 1:
        raise ValueError("solve-Fock fixture must contain exactly one curated descriptor")
    solve_record = solve_records[0]
    if not isinstance(solve_record, dict) or solve_record.get("call_index") != 1:
        raise ValueError("one-electron owner must bind accepted-density solve call 1")
    density = solve_record.get("density")
    expected_density_values = nao * nao * nspin
    if not isinstance(density, list) or len(density) != expected_density_values:
        raise ValueError(
            f"accepted density must have {expected_density_values} values"
        )
    density_values = []
    for index, value in enumerate(density):
        if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            raise ValueError(f"accepted density value {index} is not finite: {value!r}")
        density_values.append(float(value))
    accepted_density_sha256 = hashlib.sha256(
        struct.pack(f"<{len(density_values)}d", *density_values)
    ).hexdigest()

    source_hashes = solve_fixture.get("source_hashes_sha256")
    if not isinstance(source_hashes, dict):
        raise ValueError("solve-Fock fixture is missing source hashes")
    for field in ("binary", "xyz", "restart"):
        digest = source_hashes.get(field)
        if not isinstance(digest, str) or len(digest) != 64:
            raise ValueError(f"solve-Fock fixture has invalid {field} SHA-256")
    solve_source = solve_fixture.get("source")
    if not isinstance(solve_source, dict):
        raise ValueError("solve-Fock fixture is missing invocation source")
    invocation_state = {
        field: solve_source.get(field)
        for field in (
            "charge",
            "unpaired",
            "charge_flag_explicit",
            "unpaired_flag_explicit",
        )
    }
    invocation_state_sha256 = hashlib.sha256(
        json.dumps(invocation_state, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()

    return {
        "schema_version": 2,
        "owner_fixture": owner_fixture,
        "method": "g-xTB",
        "nao": nao,
        "nspin": nspin,
        "atomic_numbers": atomic_numbers,
        "accepted_scf_call_index": 1,
        "accepted_density_sha256": accepted_density_sha256,
        "invocation_state_sha256": invocation_state_sha256,
        "source_hashes_sha256": dict(source_hashes),
        "h0_source": dict(h0_source),
        "acp_source": dict(acp_source),
        "binary_lattr": normalized_lattr,
        "h0_return": h0_return,
        "h_acp": h_acp,
        "h0_return_plus_acp": h0_return_plus_acp,
    }


def compose_one_electron_fixture_files(
    *,
    h0_path: Path,
    acp_path: Path,
    solve_fock_path: Path,
    owner_fixture: str,
    out_path: Path,
) -> dict[str, Any]:
    """Load, provenance-bind, and write one isolated one-electron owner fixture."""
    for path, label in (
        (h0_path, "isolated H_EHT fixture"),
        (acp_path, "isolated H_ACP fixture"),
        (solve_fock_path, "accepted-density solve-Fock fixture"),
    ):
        _require_path(path, label)
    matched = match_one_electron_fixtures_to_solve_fock(
        json.loads(h0_path.read_text(encoding="utf-8")),
        json.loads(acp_path.read_text(encoding="utf-8")),
        json.loads(solve_fock_path.read_text(encoding="utf-8")),
        owner_fixture=owner_fixture,
    )
    _write_json(out_path, matched)
    return matched


def _signed_i32(value: int) -> int:
    value &= 0xFFFFFFFF
    return value - (1 << 32) if value & (1 << 31) else value


def _word_to_f64(word: int) -> float:
    return struct.unpack("<d", struct.pack("<Q", word & 0xFFFFFFFFFFFFFFFF))[0]


def decode_fortran_cgto_type_words(words: list[int]) -> dict[str, Any] | None:
    """Decode a raw gfortran ``cgto_type`` payload.

    `ref/tblite/src/tblite/basis/type.f90` defines the scalar layout as two
    default integers followed by `alpha(maxg)` and `coeff(maxg)` with
    `maxg = 12`.  On the current ARM64 reference binary, the two integers are
    packed into the first 64-bit word before the double arrays.
    """
    needed = 1 + 2 * MAX_CGTO_PRIMITIVES
    if len(words) < needed:
        return None
    header = int(words[0])
    ang = _signed_i32(header)
    nprim = _signed_i32(header >> 32)
    if ang < 0 or ang > 8 or nprim < 0 or nprim > MAX_CGTO_PRIMITIVES:
        return None

    alpha_all = [_word_to_f64(int(word)) for word in words[1 : 1 + MAX_CGTO_PRIMITIVES]]
    coeff_all = [
        _word_to_f64(int(word))
        for word in words[1 + MAX_CGTO_PRIMITIVES : 1 + 2 * MAX_CGTO_PRIMITIVES]
    ]
    if not all(math.isfinite(value) for value in alpha_all[:nprim] + coeff_all[:nprim]):
        return None
    if any(value <= 0.0 for value in alpha_all[:nprim]):
        return None

    return {
        "ang": ang,
        "nprim": nprim,
        "alpha": alpha_all[:nprim],
        "coeff": coeff_all[:nprim],
        "alpha_all": alpha_all,
        "coeff_all": coeff_all,
    }


def _finite_small_matrix(matrix: list[list[float]]) -> bool:
    return all(math.isfinite(value) and abs(value) < 10.0 for row in matrix for value in row)


def _symmetry_error(matrix: list[list[float]]) -> float:
    n = len(matrix)
    return max(abs(matrix[i][j] - matrix[j][i]) for i in range(n) for j in range(n))


def _overlap_score(matrix: list[list[float]]) -> float | None:
    if not _finite_small_matrix(matrix):
        return None
    n = len(matrix)
    diag_error = max(abs(matrix[i][i] - 1.0) for i in range(n))
    sym_error = _symmetry_error(matrix)
    if diag_error > 1.0e-8 or sym_error > 1.0e-8:
        return None
    return diag_error + sym_error


def _hamiltonian_score(matrix: list[list[float]]) -> float | None:
    if not _finite_small_matrix(matrix):
        return None
    n = len(matrix)
    diagonal = [matrix[i][i] for i in range(n)]
    if not all(value < -0.05 for value in diagonal):
        return None
    sym_error = _symmetry_error(matrix)
    if sym_error > 1.0e-8:
        return None
    return sym_error + sum(abs(value) for value in diagonal) / n


def classify_square_descriptors(descriptors: list[dict[str, Any]], nao: int) -> dict[str, Any]:
    """Identify ordinary overlap and H0 among raw descriptor payloads."""
    matrices: list[tuple[str, list[list[float]]]] = []
    for descriptor in descriptors:
        values = descriptor.get("first_doubles")
        if not isinstance(values, list) or len(values) < nao * nao:
            continue
        try:
            matrix = square_matrix_rows([float(value) for value in values], nao)
        except (TypeError, ValueError):
            continue
        matrices.append((str(descriptor.get("name", "")), matrix))

    overlap_candidates = [
        (score, name, matrix)
        for name, matrix in matrices
        if (score := _overlap_score(matrix)) is not None
    ]
    hamiltonian_candidates = [
        (score, name, matrix)
        for name, matrix in matrices
        if (score := _hamiltonian_score(matrix)) is not None
    ]
    if not overlap_candidates:
        raise ValueError("could not classify an ordinary overlap matrix")
    if not hamiltonian_candidates:
        raise ValueError("could not classify a Hamiltonian matrix")

    _, overlap_name, overlap = min(overlap_candidates, key=lambda item: item[0])
    _, hamiltonian_name, hamiltonian = min(
        hamiltonian_candidates, key=lambda item: item[0]
    )
    return {
        "overlap_descriptor": overlap_name,
        "hamiltonian_descriptor": hamiltonian_name,
        "overlap": overlap,
        "hamiltonian": hamiltonian,
        "shell_selfenergy": [hamiltonian[i][i] for i in range(nao)],
    }


def parse_molden_shell_map(source: str) -> dict[str, Any]:
    """Return AO-to-shell metadata from a Molden ``[Atoms]``/``[GTO]`` block."""
    lines = source.splitlines()
    atom_symbols: list[str] = []
    ao_to_atom: list[int] = []
    ao_to_shell: list[int] = []
    shell_to_atom: list[int] = []
    shell_angular: list[str] = []

    idx = 0
    while idx < len(lines):
        line = lines[idx].strip()
        if line.lower().startswith("[atoms]"):
            idx += 1
            while idx < len(lines) and not lines[idx].strip().startswith("["):
                parts = lines[idx].split()
                if parts:
                    atom_symbols.append(parts[0])
                idx += 1
            continue
        if line.lower() == "[gto]":
            idx += 1
            while idx < len(lines):
                stripped = lines[idx].strip()
                if not stripped:
                    idx += 1
                    continue
                if stripped.startswith("["):
                    break
                parts = stripped.split()
                if len(parts) >= 2 and parts[0].isdigit():
                    atom_index = int(parts[0]) - 1
                    idx += 1
                    while idx < len(lines):
                        shell_line = lines[idx].strip()
                        if not shell_line:
                            idx += 1
                            break
                        if shell_line.startswith("["):
                            break
                        shell_parts = shell_line.split()
                        angular = shell_parts[0].lower()
                        if angular not in SHELL_AO_COUNT or len(shell_parts) < 2:
                            raise ValueError(f"unsupported Molden GTO shell line: {shell_line}")
                        nprim = int(shell_parts[1])
                        shell_index = len(shell_angular)
                        shell_to_atom.append(atom_index)
                        shell_angular.append(angular)
                        for _ in range(SHELL_AO_COUNT[angular]):
                            ao_to_atom.append(atom_index)
                            ao_to_shell.append(shell_index)
                        idx += 1 + nprim
                    continue
                raise ValueError(f"unsupported Molden GTO line: {stripped}")
        idx += 1

    return {
        "atom_symbols": atom_symbols,
        "ao_to_atom": ao_to_atom,
        "ao_to_shell": ao_to_shell,
        "shell_to_atom": shell_to_atom,
        "shell_angular": shell_angular,
    }


def _shell_pair_label(shell_map: dict[str, Any], row: int, col: int) -> str:
    ao_to_atom = shell_map["ao_to_atom"]
    ao_to_shell = shell_map["ao_to_shell"]
    atom_symbols = shell_map["atom_symbols"]
    shell_angular = shell_map["shell_angular"]
    row_atom = ao_to_atom[row]
    col_atom = ao_to_atom[col]
    row_shell = ao_to_shell[row]
    col_shell = ao_to_shell[col]
    return (
        f"{atom_symbols[row_atom]}:{shell_angular[row_shell]}-"
        f"{atom_symbols[col_atom]}:{shell_angular[col_shell]}"
    )


def ao_ratio_report(
    overlap: list[list[float]],
    hamiltonian: list[list[float]],
    shell_map: dict[str, Any],
    threshold: float = 1.0e-12,
) -> dict[str, Any]:
    """Compute binary AO-level ``H/S`` ratios grouped by shell-pair label."""
    nao = len(overlap)
    if len(hamiltonian) != nao or any(len(row) != nao for row in overlap + hamiltonian):
        raise ValueError("overlap and Hamiltonian must be square matrices of the same size")
    if len(shell_map["ao_to_atom"]) != nao or len(shell_map["ao_to_shell"]) != nao:
        raise ValueError("Molden AO map length does not match matrix dimension")

    entries: list[dict[str, Any]] = []
    groups: dict[str, list[float]] = {}
    for row in range(nao):
        for col in range(row + 1, nao):
            sij = overlap[row][col]
            if abs(sij) <= threshold:
                continue
            hij = hamiltonian[row][col]
            ratio = hij / sij
            label = _shell_pair_label(shell_map, row, col)
            entries.append(
                {
                    "row": row,
                    "col": col,
                    "shell_pair": label,
                    "overlap": sij,
                    "hamiltonian": hij,
                    "ratio": ratio,
                }
            )
            groups.setdefault(label, []).append(ratio)

    shell_pairs = {}
    for label, values in sorted(groups.items()):
        shell_pairs[label] = {
            "count": len(values),
            "mean_ratio": sum(values) / len(values),
            "min_ratio": min(values),
            "max_ratio": max(values),
        }

    return {"ao_pairs": entries, "shell_pairs": shell_pairs}


def _quote(value: Path | str) -> str:
    return shlex.quote(str(value))


def _hex_list_literal(values: list[int]) -> str:
    return "[" + ", ".join(hex(value) for value in values) + "]"


def build_lldb_commands(
    *,
    plugin_path: Path,
    output_path: Path,
    symbol_address: int,
    xtb_share: Path,
    xyz: Path,
    nao: int,
    descriptor_words: int,
    stack_slots: int,
) -> list[str]:
    double_count = max(nao * nao, 64)
    commands = [
        "breakpoint set --name main",
        f"settings set target.env-vars XTBPATH={_quote(xtb_share)}",
        f"run --gxtb --sp --molden 0.0 {_quote(xyz)}",
        f"breakpoint set --address {hex(symbol_address)}",
        "continue",
    ]
    descriptor_names = ["x4", "x5", "x6", "x7"]
    for name in descriptor_names:
        commands.append(f"expression unsigned long $d_{name} = (unsigned long)${name}")
    for idx in range(stack_slots):
        name = f"stack{idx}"
        descriptor_names.append(name)
        commands.append(f"expression unsigned long $d_{name} = *(unsigned long*)($sp+{idx * 8})")
    commands.append("thread step-out")
    for name in descriptor_names:
        commands.extend(
            [
                f"expression unsigned long $b_{name} = *(unsigned long*)$d_{name}",
                f"script print(\"GXTB_H0_DUMP_DESC {name} HEADER\")",
                f"memory read --format x --size 8 --count {descriptor_words} $d_{name}",
                f"script print(\"GXTB_H0_DUMP_DESC {name} DOUBLES\")",
                f"memory read --format f --size 8 --count {double_count} $b_{name}",
            ]
        )
    commands.append("quit")
    return commands


def build_lldb_h0_entry_return_commands(
    *,
    symbol_address: int,
    xtb_share: Path,
    xyz: Path,
    nao: int,
    descriptor_words: int,
    capture_limit: int,
    output_stack_slot: int,
    charge: int | None = None,
    unpaired: int | None = None,
    watch_linear_indices: list[int] | None = None,
) -> list[str]:
    """Capture the exact H0 output descriptor at subroutine entry and return."""
    if nao <= 0:
        raise ValueError(f"H0 entry/return nao must be positive, got {nao}")
    if output_stack_slot < 0:
        raise ValueError(f"H0 output stack slot must be nonnegative, got {output_stack_slot}")
    watch_linear_indices = list(watch_linear_indices or [])
    if len(watch_linear_indices) > 4:
        raise ValueError("H0 output writer tracing supports at most four hardware watchpoints")
    if len(set(watch_linear_indices)) != len(watch_linear_indices):
        raise ValueError("H0 output writer watch indices must be unique")
    if any(index < 0 or index >= nao * nao for index in watch_linear_indices):
        raise ValueError(
            f"H0 output writer watch indices must be in [0, {nao * nao})"
        )
    state_flags = []
    if charge is not None:
        state_flags.extend(("--chrg", str(charge)))
    if unpaired is not None:
        state_flags.extend(("--uhf", str(unpaired)))
    state_suffix = " " + " ".join(state_flags) if state_flags else ""
    script = f"""
import json
import lldb
import math
import struct

h0_symbol_address = {hex(symbol_address)}
descriptor_words = {max(descriptor_words, 14)}
nao = {nao}
value_count = {nao * nao}
capture_limit = {capture_limit}
output_stack_slot = {output_stack_slot}
watch_linear_indices = {watch_linear_indices!r}
gxtb_h0_entry_return_counter = 0
gxtb_h0_entry_return_context = None
gxtb_h0_output_watchpoints = []
gxtb_h0_output_watch_values = {{}}
gxtb_h0_output_watch_context = {{}}

target = lldb.debugger.GetSelectedTarget()
process = target.GetProcess()

def gxtb_read_memory(address, size):
    if address == 0:
        return None
    error = lldb.SBError()
    data = process.ReadMemory(address, size, error)
    if not error.Success() or len(data) < size:
        return None
    return data

def gxtb_read_u64(address):
    data = gxtb_read_memory(address, 8)
    return struct.unpack_from("<Q", data, 0)[0] if data is not None else 0

def gxtb_read_words(address, count):
    data = gxtb_read_memory(address, count * 8)
    if data is None:
        return []
    return [struct.unpack_from("<Q", data, index * 8)[0] for index in range(count)]

def gxtb_read_doubles(address, count):
    data = gxtb_read_memory(address, count * 8)
    if data is None:
        return []
    values = []
    for index in range(count):
        value = struct.unpack_from("<d", data, index * 8)[0]
        values.append(value if math.isfinite(value) else None)
    return values

def gxtb_register_u64(frame, name):
    register = frame.FindRegister(name)
    return register.GetValueAsUnsigned() if register.IsValid() else 0

def gxtb_resolve_pc(frame):
    pc = gxtb_register_u64(frame, "pc")
    resolved = {{"pc": pc, "pc_hex": hex(pc)}}
    address = target.ResolveLoadAddress(pc)
    symbol = address.GetSymbol()
    if symbol and symbol.IsValid():
        start = symbol.GetStartAddress().GetLoadAddress(target)
        resolved.update({{
            "symbol": symbol.GetName(),
            "symbol_start": start,
            "symbol_start_hex": hex(start),
            "symbol_offset": pc - start,
            "symbol_offset_hex": hex(pc - start),
        }})
    return resolved

def gxtb_descriptor_shape(words):
    if len(words) < 5:
        return []
    rank = (words[3] >> 32) & 0xff
    if rank <= 0 or rank > 4 or len(words) < 5 + 3 * rank:
        return []
    shape = []
    expected_stride = 1
    for axis in range(rank):
        stride, lower, upper = words[5 + 3 * axis:8 + 3 * axis]
        extent = upper - lower + 1
        if extent <= 0 or stride != expected_stride:
            return []
        shape.append(extent)
        expected_stride *= extent
    return shape

def gxtb_descriptor_record(descriptor_address):
    words = gxtb_read_words(descriptor_address, descriptor_words)
    base = words[0] if words else 0
    shape = gxtb_descriptor_shape(words)
    exact_count = math.prod(shape) if shape else 0
    values = (
        gxtb_read_doubles(base, exact_count)
        if base and 0 < exact_count <= 6 * value_count
        else []
    )
    return {{
        "descriptor_address": descriptor_address,
        "descriptor_address_hex": hex(descriptor_address),
        "header_words": words,
        "header_words_hex": [hex(word) for word in words],
        "base_address": base,
        "base_address_hex": hex(base) if base else None,
        "shape": shape,
        "value_count": exact_count,
        "first_doubles": values,
    }}

def gxtb_h0_entry():
    global gxtb_h0_entry_return_counter
    global gxtb_h0_entry_return_context
    global gxtb_h0_output_watchpoints
    global gxtb_h0_output_watch_values
    global gxtb_h0_output_watch_context
    if gxtb_h0_entry_return_counter >= capture_limit:
        gxtb_h0_entry_return_context = None
        return
    frame = process.GetSelectedThread().GetSelectedFrame()
    gxtb_h0_entry_return_counter += 1
    stack_pointer = gxtb_register_u64(frame, "sp")
    output_descriptor_address = gxtb_read_u64(stack_pointer + output_stack_slot * 8)
    return_address = gxtb_register_u64(frame, "lr")
    argument_descriptors_entry = {{
        "x6": gxtb_descriptor_record(gxtb_register_u64(frame, "x6")),
        "x7": gxtb_descriptor_record(gxtb_register_u64(frame, "x7")),
        **{{
            f"stack{{slot}}": gxtb_descriptor_record(
                gxtb_read_u64(stack_pointer + slot * 8)
            )
            for slot in range(output_stack_slot + 1)
        }},
    }}
    gxtb_h0_entry_return_context = {{
        "call_index": gxtb_h0_entry_return_counter,
        "break_address": h0_symbol_address,
        "break_address_hex": hex(h0_symbol_address),
        "return_address": return_address,
        "return_address_hex": hex(return_address),
        "output_stack_slot": output_stack_slot,
        "output_descriptor_address": output_descriptor_address,
        "argument_descriptors_entry": argument_descriptors_entry,
        "output_descriptor_entry": gxtb_descriptor_record(output_descriptor_address),
    }}
    output_descriptor = gxtb_h0_entry_return_context["output_descriptor_entry"]
    output_base = output_descriptor.get("base_address") or 0
    gxtb_h0_output_watchpoints = []
    gxtb_h0_output_watch_values = {{}}
    gxtb_h0_output_watch_context = {{}}
    for linear_index in watch_linear_indices:
        address = output_base + 8 * linear_index
        error = lldb.SBError()
        watchpoint = target.WatchAddress(address, 8, False, True, error)
        if not error.Success() or not watchpoint.IsValid():
            print("GXTB_H0_OUTPUT_WATCH_ERROR " + json.dumps({{
                "linear_index": linear_index,
                "address": address,
                "address_hex": hex(address),
                "error": error.GetCString(),
            }}, sort_keys=True))
            continue
        gxtb_h0_output_watch_context[watchpoint.GetID()] = (linear_index, address)
        lldb.debugger.HandleCommand(
            f'watchpoint command add -s python '
            f'-o "gxtb_h0_output_write({{linear_index}}, {{address}}); return False" '
            f'{{watchpoint.GetID()}}'
        )
        gxtb_h0_output_watchpoints.append(watchpoint)
        values = gxtb_read_doubles(address, 1)
        gxtb_h0_output_watch_values[linear_index] = values[0] if values else None
    return_breakpoint = target.BreakpointCreateByAddress(return_address)
    return_breakpoint.SetOneShot(True)
    commands = lldb.SBStringList()
    commands.AppendString("script gxtb_h0_return()")
    commands.AppendString("continue")
    return_breakpoint.SetCommandLineCommands(commands)

def gxtb_h0_return():
    global gxtb_h0_entry_return_context
    global gxtb_h0_output_watchpoints
    context = gxtb_h0_entry_return_context
    gxtb_h0_entry_return_context = None
    if context is None:
        return
    record = dict(context)
    record["output_descriptor_return"] = gxtb_descriptor_record(
        context.get("output_descriptor_address") or 0
    )
    for watchpoint in gxtb_h0_output_watchpoints:
        watchpoint.SetEnabled(False)
    print("GXTB_H0_ENTRY_RETURN " + json.dumps(record, sort_keys=True))

def gxtb_h0_output_write(linear_index, address):
    global gxtb_h0_output_watch_values
    thread = process.GetSelectedThread()
    frame = thread.GetSelectedFrame()
    values = gxtb_read_doubles(address, 1)
    value = values[0] if values else None
    watch_register_names = ["d15", "d29", "d30", "d31", "x7"]
    register_values = {{}}
    for name in watch_register_names:
        register = frame.FindRegister(name)
        register_values[name] = register.GetValue() if register.IsValid() else None
    record = {{
        "linear_index": linear_index,
        "row": linear_index % nao,
        "col": linear_index // nao,
        "address": address,
        "address_hex": hex(address),
        "previous_value": gxtb_h0_output_watch_values.get(linear_index),
        "value": value,
        "pc": gxtb_resolve_pc(frame),
        "lr": gxtb_register_u64(frame, "lr"),
        "lr_hex": hex(gxtb_register_u64(frame, "lr")),
        "register_values": register_values,
    }}
    gxtb_h0_output_watch_values[linear_index] = value
    print("GXTB_H0_OUTPUT_WRITE " + json.dumps(record, sort_keys=True))

"""
    return [
        "breakpoint set --name main",
        f"settings set target.env-vars XTBPATH={_quote(xtb_share)} OMP_NUM_THREADS=1",
        f"run --gxtb --sp --molden 0.0{state_suffix} {_quote(xyz)}",
        "script exec(" + repr(script) + ")",
        f"breakpoint set --address {hex(symbol_address)}",
        "breakpoint command add 2",
        "script gxtb_h0_entry()",
        "continue",
        "DONE",
        "continue",
        "quit",
    ]


def build_lldb_subroutine_output_commands(
    *,
    symbol_address: int,
    xtb_share: Path,
    xyz: Path,
    output_registers: list[str],
    double_count: int,
    descriptor_words: int,
) -> list[str]:
    """Build LLDB commands that dump array descriptors after a subroutine returns."""
    commands = [
        "breakpoint set --name main",
        f"settings set target.env-vars XTBPATH={_quote(xtb_share)}",
        f"run --gxtb --sp --molden 0.0 {_quote(xyz)}",
        f"breakpoint set --address {hex(symbol_address)}",
        "continue",
    ]
    for register in output_registers:
        commands.append(f"expression unsigned long $d_{register} = (unsigned long)${register}")
    commands.append("thread step-out")
    for register in output_registers:
        commands.extend(
            [
                f"expression unsigned long $b_{register} = *(unsigned long*)$d_{register}",
                f"script print(\"GXTB_H0_DUMP_DESC {register} HEADER\")",
                f"memory read --format x --size 8 --count {descriptor_words} $d_{register}",
                f"script print(\"GXTB_H0_DUMP_DESC {register} DOUBLES\")",
                f"memory read --format f --size 8 --count {double_count} $b_{register}",
            ]
        )
    commands.append("quit")
    return commands


def build_lldb_h0_object_commands(
    *,
    symbol_address: int,
    xtb_share: Path,
    xyz: Path,
    object_register: str,
    slots: dict[str, int],
    descriptor_words: int,
    double_count: int,
) -> list[str]:
    """Build LLDB commands that dump inline allocatable descriptors from H0 object."""
    commands = [
        "breakpoint set --name main",
        f"settings set target.env-vars XTBPATH={_quote(xtb_share)}",
        f"run --gxtb --sp --molden 0.0 {_quote(xyz)}",
        f"breakpoint set --address {hex(symbol_address)}",
        "continue",
        f"expression unsigned long $obj = (unsigned long)${object_register}",
    ]
    for name, offset in slots.items():
        safe_name = f"object_{name}"
        commands.extend(
            [
                f"expression unsigned long $d_{safe_name} = $obj + {hex(offset)}",
                f"expression unsigned long $b_{safe_name} = *(unsigned long*)$d_{safe_name}",
                f"script print(\"GXTB_H0_DUMP_DESC {safe_name} HEADER\")",
                f"memory read --format x --size 8 --count {descriptor_words} $d_{safe_name}",
                f"script print(\"GXTB_H0_DUMP_DESC {safe_name} DOUBLES\")",
                f"memory read --format f --size 8 --count {double_count} $b_{safe_name}",
            ]
        )
    commands.append("quit")
    return commands


def build_lldb_h0_object_scan_commands(
    *,
    symbol_address: int,
    xtb_share: Path,
    xyz: Path,
    object_register: str,
    scan_bytes: int,
    descriptor_words: int,
    double_count: int,
) -> list[str]:
    """Build LLDB commands that scan object memory for Fortran descriptors."""
    script = f"""
import json
import lldb
import math
import struct

object_register = {object_register!r}
scan_bytes = {scan_bytes}
descriptor_words = {max(descriptor_words, 14)}
double_count = {double_count}

target = lldb.debugger.GetSelectedTarget()
process = target.GetProcess()
frame = process.GetSelectedThread().GetSelectedFrame()
obj = frame.FindRegister(object_register).GetValueAsUnsigned()
err = lldb.SBError()
raw = process.ReadMemory(obj, scan_bytes, err)
if not err.Success():
    print("GXTB_H0_OBJECT_SCAN_ERROR " + err.GetCString())
else:
    def u64_at(data, offset):
        return struct.unpack_from("<Q", data, offset)[0]

    def i64(value):
        return value - (1 << 64) if value & (1 << 63) else value

    def read_doubles(address):
        read_err = lldb.SBError()
        data = process.ReadMemory(address, double_count * 8, read_err)
        if not read_err.Success() or len(data) < double_count * 8:
            return None
        values = []
        for idx in range(double_count):
            value = struct.unpack_from("<d", data, idx * 8)[0]
            values.append(value)
        return values

    seen = set()
    for offset in range(0, max(0, len(raw) - descriptor_words * 8 + 1), 8):
        words = [u64_at(raw, offset + word_idx * 8) for word_idx in range(descriptor_words)]
        base = words[0]
        lower = i64(words[1])
        elem_size = words[2]
        type_word = words[3]
        if base == 0 or elem_size != 8:
            continue
        if not (-128 <= lower < 0):
            continue
        if (type_word >> 40) != 3:
            continue
        key = (offset, base)
        if key in seen:
            continue
        first_doubles = read_doubles(base)
        if first_doubles is None:
            continue
        seen.add(key)
        record = {{
            "offset": offset,
            "offset_hex": hex(offset),
            "base_address": base,
            "base_address_hex": hex(base),
            "header_words": words,
            "header_words_hex": [hex(word) for word in words],
            "first_doubles": first_doubles,
        }}
        print("GXTB_H0_OBJECT_SCAN " + json.dumps(record, sort_keys=True))
"""
    commands = [
        "breakpoint set --name main",
        f"settings set target.env-vars XTBPATH={_quote(xtb_share)}",
        f"run --gxtb --sp --molden 0.0 {_quote(xyz)}",
        f"breakpoint set --address {hex(symbol_address)}",
        "continue",
        "script exec(" + repr(script) + ")",
        "quit",
    ]
    return commands


def build_lldb_h0_diat_trafo_commands(
    *,
    symbol_address: int,
    diat_trafo_address: int,
    xtb_share: Path,
    xyz: Path,
    descriptor_words: int,
    double_count: int,
    capture_limit: int,
) -> list[str]:
    """Build LLDB commands that capture H0 diatomic-transform input/output blocks."""
    script = f"""
import json
import lldb
import math
import struct

diat_trafo_symbol = {DIAT_TRAFO_SYMBOL!r}
diat_trafo_address = {hex(diat_trafo_address)}
descriptor_words = {descriptor_words}
double_count = {double_count}
capture_limit = {capture_limit}
gxtb_diat_counter = 0
gxtb_diat_context = None

target = lldb.debugger.GetSelectedTarget()
process = target.GetProcess()

def gxtb_read_memory(address, size):
    if address == 0:
        return None
    err = lldb.SBError()
    data = process.ReadMemory(address, size, err)
    if not err.Success() or len(data) < size:
        return None
    return data

def gxtb_read_double(address):
    data = gxtb_read_memory(address, 8)
    if data is None:
        return None
    return struct.unpack_from("<d", data, 0)[0]

def gxtb_read_i32s(address, count):
    data = gxtb_read_memory(address, count * 4)
    if data is None:
        return []
    return [struct.unpack_from("<i", data, idx * 4)[0] for idx in range(count)]

def gxtb_read_descriptor(descriptor_address):
    data = gxtb_read_memory(descriptor_address, descriptor_words * 8)
    if data is None:
        return {{
            "descriptor_address": descriptor_address,
            "descriptor_address_hex": hex(descriptor_address),
            "header_words": [],
            "header_words_hex": [],
            "base_address": 0,
            "base_address_hex": "0x0",
            "first_doubles": [],
        }}
    words = [struct.unpack_from("<Q", data, idx * 8)[0] for idx in range(descriptor_words)]
    base = words[0] if words else 0
    values = []
    payload = gxtb_read_memory(base, double_count * 8)
    if payload is not None:
        values = [struct.unpack_from("<d", payload, idx * 8)[0] for idx in range(double_count)]
    return {{
        "descriptor_address": descriptor_address,
        "descriptor_address_hex": hex(descriptor_address),
        "header_words": words,
        "header_words_hex": [hex(word) for word in words],
        "base_address": base,
        "base_address_hex": hex(base),
        "first_doubles": values,
    }}

def gxtb_diat_entry():
    global gxtb_diat_counter
    global gxtb_diat_context
    if gxtb_diat_counter >= capture_limit:
        gxtb_diat_context = None
        return
    thread = process.GetSelectedThread()
    frame = thread.GetSelectedFrame()
    gxtb_diat_counter += 1
    descriptor_address = frame.FindRegister("x0").GetValueAsUnsigned()
    vector_address = frame.FindRegister("x1").GetValueAsUnsigned()
    ksig_address = frame.FindRegister("x2").GetValueAsUnsigned()
    kpi_address = frame.FindRegister("x3").GetValueAsUnsigned()
    kdel_address = frame.FindRegister("x4").GetValueAsUnsigned()
    dims_address = frame.FindRegister("x5").GetValueAsUnsigned()
    lr = frame.FindRegister("lr").GetValueAsUnsigned()
    pre = gxtb_read_descriptor(descriptor_address)
    gxtb_diat_context = {{
        "call_index": gxtb_diat_counter,
        "descriptor_address": descriptor_address,
        "descriptor_address_hex": hex(descriptor_address),
        "base_address": pre["base_address"],
        "base_address_hex": pre["base_address_hex"],
        "pre_header_words": pre["header_words"],
        "pre_header_words_hex": pre["header_words_hex"],
        "pre_first_doubles": pre["first_doubles"],
        "vector_address": vector_address,
        "vector_address_hex": hex(vector_address),
        "vector": [gxtb_read_double(vector_address + axis * 8) for axis in range(3)],
        "ksig_address": ksig_address,
        "ksig_address_hex": hex(ksig_address),
        "kpi_address": kpi_address,
        "kpi_address_hex": hex(kpi_address),
        "kdel_address": kdel_address,
        "kdel_address_hex": hex(kdel_address),
        "ksig": gxtb_read_double(ksig_address),
        "kpi": gxtb_read_double(kpi_address),
        "kdel": gxtb_read_double(kdel_address),
        "dims_address": dims_address,
        "dims_address_hex": hex(dims_address),
        "dims_i32": gxtb_read_i32s(dims_address, 2),
        "return_address": lr,
        "return_address_hex": hex(lr),
    }}
    ret_bp = target.BreakpointCreateByAddress(lr)
    ret_bp.SetOneShot(True)
    commands = lldb.SBStringList()
    commands.AppendString("script gxtb_diat_return()")
    commands.AppendString("continue")
    ret_bp.SetCommandLineCommands(commands)

def gxtb_diat_return():
    global gxtb_diat_context
    context = gxtb_diat_context
    gxtb_diat_context = None
    if context is None:
        return
    post = gxtb_read_descriptor(context["descriptor_address"])
    record = dict(context)
    record["post_header_words"] = post["header_words"]
    record["post_header_words_hex"] = post["header_words_hex"]
    record["post_first_doubles"] = post["first_doubles"]
    print("GXTB_H0_DIAT_TRAFO " + json.dumps(record, sort_keys=True))
"""
    commands = [
        "breakpoint set --name main",
        f"settings set target.env-vars XTBPATH={_quote(xtb_share)} OMP_NUM_THREADS=1",
        f"run --gxtb --sp --molden 0.0 {_quote(xyz)}",
        f"breakpoint set --address {hex(symbol_address)}",
        "continue",
        "script exec(" + repr(script) + ")",
        f"breakpoint set --address {hex(diat_trafo_address)}",
        "breakpoint command add 3",
        "script gxtb_diat_entry()",
        "continue",
        "DONE",
        "continue",
        "quit",
    ]
    return commands


def build_lldb_h0_multipole_cgto_commands(
    *,
    symbol_address: int,
    multipole_cgto_address: int,
    xtb_share: Path,
    xyz: Path,
    descriptor_words: int,
    double_count: int,
    cgto_words: int,
    capture_limit: int,
) -> list[str]:
    """Build LLDB commands that capture H0 multipole-CGTO input/output blocks."""
    script = f"""
import json
import lldb
import struct

multipole_cgto_symbol = {MULTIPOLE_CGTO_SYMBOL!r}
multipole_cgto_address = {hex(multipole_cgto_address)}
descriptor_words = {descriptor_words}
double_count = {double_count}
cgto_words = {cgto_words}
capture_limit = {capture_limit}
gxtb_multipole_counter = 0
gxtb_multipole_context = None

target = lldb.debugger.GetSelectedTarget()
process = target.GetProcess()

def gxtb_read_memory(address, size):
    if address == 0:
        return None
    err = lldb.SBError()
    data = process.ReadMemory(address, size, err)
    if not err.Success() or len(data) < size:
        return None
    return data

def gxtb_read_double(address):
    data = gxtb_read_memory(address, 8)
    if data is None:
        return None
    return struct.unpack_from("<d", data, 0)[0]

def gxtb_read_doubles(address, count):
    data = gxtb_read_memory(address, count * 8)
    if data is None:
        return []
    return [struct.unpack_from("<d", data, idx * 8)[0] for idx in range(count)]

def gxtb_read_words(address, count):
    data = gxtb_read_memory(address, count * 8)
    if data is None:
        return []
    return [struct.unpack_from("<Q", data, idx * 8)[0] for idx in range(count)]

def gxtb_read_stack_candidates(stack_pointer, count):
    words = gxtb_read_words(stack_pointer, count)
    candidates = []
    for idx, word in enumerate(words):
        values = gxtb_read_doubles(word, double_count)
        if not values:
            continue
        candidates.append({{
            "slot": idx,
            "address": word,
            "address_hex": hex(word),
            "first_doubles": values,
        }})
    return {{
        "stack_pointer": stack_pointer,
        "stack_pointer_hex": hex(stack_pointer),
        "stack_words": words,
        "stack_words_hex": [hex(word) for word in words],
        "stack_candidates": candidates,
    }}

def gxtb_read_descriptor(descriptor_address):
    data = gxtb_read_memory(descriptor_address, descriptor_words * 8)
    if data is None:
        return {{
            "descriptor_address": descriptor_address,
            "descriptor_address_hex": hex(descriptor_address),
            "header_words": [],
            "header_words_hex": [],
            "base_address": 0,
            "base_address_hex": "0x0",
            "first_doubles": [],
        }}
    words = [struct.unpack_from("<Q", data, idx * 8)[0] for idx in range(descriptor_words)]
    base = words[0] if words else 0
    values = gxtb_read_doubles(base, double_count) if base != 0 else []
    return {{
        "descriptor_address": descriptor_address,
        "descriptor_address_hex": hex(descriptor_address),
        "header_words": words,
        "header_words_hex": [hex(word) for word in words],
        "base_address": base,
        "base_address_hex": hex(base),
        "first_doubles": values,
    }}

def gxtb_descriptor_prefixed(prefix, descriptor):
    return {{
        prefix + "_descriptor_address": descriptor["descriptor_address"],
        prefix + "_descriptor_address_hex": descriptor["descriptor_address_hex"],
        prefix + "_base_address": descriptor["base_address"],
        prefix + "_base_address_hex": descriptor["base_address_hex"],
        prefix + "_header_words": descriptor["header_words"],
        prefix + "_header_words_hex": descriptor["header_words_hex"],
        prefix + "_first_doubles": descriptor["first_doubles"],
    }}

def gxtb_multipole_entry():
    global gxtb_multipole_counter
    global gxtb_multipole_context
    if gxtb_multipole_counter >= capture_limit:
        gxtb_multipole_context = None
        return
    thread = process.GetSelectedThread()
    frame = thread.GetSelectedFrame()
    gxtb_multipole_counter += 1
    cgtoj_address = frame.FindRegister("x0").GetValueAsUnsigned()
    cgtoi_address = frame.FindRegister("x1").GetValueAsUnsigned()
    r2_address = frame.FindRegister("x4").GetValueAsUnsigned()
    vector_address = frame.FindRegister("x5").GetValueAsUnsigned()
    intcut_address = frame.FindRegister("x6").GetValueAsUnsigned()
    overlap_buffer_address = frame.FindRegister("x7").GetValueAsUnsigned()
    stack_pointer = frame.FindRegister("sp").GetValueAsUnsigned()
    lr = frame.FindRegister("lr").GetValueAsUnsigned()
    stack = gxtb_read_stack_candidates(stack_pointer, 12)
    gxtb_multipole_context = {{
        "call_index": gxtb_multipole_counter,
        "cgtoj_address": cgtoj_address,
        "cgtoj_address_hex": hex(cgtoj_address),
        "cgtoi_address": cgtoi_address,
        "cgtoi_address_hex": hex(cgtoi_address),
        "cgtoj_words": gxtb_read_words(cgtoj_address, cgto_words),
        "cgtoj_words_hex": [hex(word) for word in gxtb_read_words(cgtoj_address, cgto_words)],
        "cgtoi_words": gxtb_read_words(cgtoi_address, cgto_words),
        "cgtoi_words_hex": [hex(word) for word in gxtb_read_words(cgtoi_address, cgto_words)],
        "r2_address": r2_address,
        "r2_address_hex": hex(r2_address),
        "r2": gxtb_read_double(r2_address),
        "vector_address": vector_address,
        "vector_address_hex": hex(vector_address),
        "vector": [gxtb_read_double(vector_address + axis * 8) for axis in range(3)],
        "intcut_address": intcut_address,
        "intcut_address_hex": hex(intcut_address),
        "intcut": gxtb_read_double(intcut_address),
        "overlap_buffer_address": overlap_buffer_address,
        "overlap_buffer_address_hex": hex(overlap_buffer_address),
        "overlap_pre_first_doubles": gxtb_read_doubles(overlap_buffer_address, double_count),
        "entry_stack_pointer": stack["stack_pointer"],
        "entry_stack_pointer_hex": stack["stack_pointer_hex"],
        "entry_stack_words": stack["stack_words"],
        "entry_stack_words_hex": stack["stack_words_hex"],
        "entry_stack_candidates": stack["stack_candidates"],
        "return_address": lr,
        "return_address_hex": hex(lr),
    }}
    ret_bp = target.BreakpointCreateByAddress(lr)
    ret_bp.SetOneShot(True)
    commands = lldb.SBStringList()
    commands.AppendString("script gxtb_multipole_return()")
    commands.AppendString("continue")
    ret_bp.SetCommandLineCommands(commands)

def gxtb_multipole_return():
    global gxtb_multipole_context
    context = gxtb_multipole_context
    gxtb_multipole_context = None
    if context is None:
        return
    stack_pointer = context["entry_stack_pointer"]
    stack = gxtb_read_stack_candidates(stack_pointer, 12)
    record = dict(context)
    record["overlap_post_first_doubles"] = gxtb_read_doubles(
        context["overlap_buffer_address"], double_count
    )
    record["return_stack_words"] = stack["stack_words"]
    record["return_stack_words_hex"] = stack["stack_words_hex"]
    record["return_stack_candidates"] = stack["stack_candidates"]
    print("GXTB_H0_MULTIPOLE_CGTO " + json.dumps(record, sort_keys=True))
"""
    commands = [
        "breakpoint set --name main",
        f"settings set target.env-vars XTBPATH={_quote(xtb_share)} OMP_NUM_THREADS=1",
        f"run --gxtb --sp --molden 0.0 {_quote(xyz)}",
        f"breakpoint set --address {hex(symbol_address)}",
        "continue",
        "script exec(" + repr(script) + ")",
        f"breakpoint set --address {hex(multipole_cgto_address)}",
        "breakpoint command add 3",
        "script gxtb_multipole_entry()",
        "continue",
        "DONE",
        "continue",
        "quit",
    ]
    return commands


def build_lldb_h0_overlap_cgto_commands(
    *,
    symbol_address: int,
    overlap_cgto_address: int,
    xtb_share: Path,
    xyz: Path,
    descriptor_words: int,
    double_count: int,
    cgto_words: int,
    capture_limit: int,
) -> list[str]:
    """Build LLDB commands that capture H0 overlap-CGTO input/output blocks."""
    script = f"""
import json
import lldb
import math
import struct

overlap_cgto_symbol = {OVERLAP_CGTO_SYMBOL!r}
overlap_cgto_address = {hex(overlap_cgto_address)}
descriptor_words = {descriptor_words}
double_count = {double_count}
cgto_words = {cgto_words}
capture_limit = {capture_limit}
gxtb_overlap_counter = 0
gxtb_overlap_context = None

target = lldb.debugger.GetSelectedTarget()
process = target.GetProcess()

def gxtb_read_memory(address, size):
    if address == 0:
        return None
    err = lldb.SBError()
    data = process.ReadMemory(address, size, err)
    if not err.Success() or len(data) < size:
        return None
    return data

def gxtb_read_double(address):
    data = gxtb_read_memory(address, 8)
    if data is None:
        return None
    return struct.unpack_from("<d", data, 0)[0]

def gxtb_read_doubles(address, count):
    data = gxtb_read_memory(address, count * 8)
    if data is None:
        return []
    return [struct.unpack_from("<d", data, idx * 8)[0] for idx in range(count)]

def gxtb_read_words(address, count):
    data = gxtb_read_memory(address, count * 8)
    if data is None:
        return []
    return [struct.unpack_from("<Q", data, idx * 8)[0] for idx in range(count)]

def gxtb_signed_i32(value):
    value = value & 0xffffffff
    return value - (1 << 32) if value & (1 << 31) else value

def gxtb_decode_cgto_words(words):
    needed = 25
    if len(words) < needed:
        return None
    header = words[0]
    ang = gxtb_signed_i32(header)
    nprim = gxtb_signed_i32(header >> 32)
    if ang < 0 or ang > 8 or nprim < 0 or nprim > 12:
        return None
    alpha_all = [struct.unpack("<d", struct.pack("<Q", word & 0xffffffffffffffff))[0] for word in words[1:13]]
    coeff_all = [struct.unpack("<d", struct.pack("<Q", word & 0xffffffffffffffff))[0] for word in words[13:25]]
    for value in alpha_all[:nprim] + coeff_all[:nprim]:
        if not math.isfinite(value):
            return None
    for value in alpha_all[:nprim]:
        if value <= 0.0:
            return None
    return {{
        "ang": ang,
        "nprim": nprim,
        "alpha": alpha_all[:nprim],
        "coeff": coeff_all[:nprim],
        "alpha_all": alpha_all,
        "coeff_all": coeff_all,
    }}

def gxtb_read_cgto_argument(argument_address):
    words = gxtb_read_words(argument_address, cgto_words)
    pointer_candidates = []
    seen = set()
    target_word_count = max(cgto_words, 25)
    for word_index, address in enumerate(words[:min(len(words), 8)]):
        if address == 0 or address in seen:
            continue
        seen.add(address)
        target_words = gxtb_read_words(address, target_word_count)
        if not target_words:
            continue
        pointer_candidates.append({{
            "word_index": word_index,
            "address": address,
            "address_hex": hex(address),
            "words": target_words,
            "words_hex": [hex(word) for word in target_words],
            "decoded_cgto": gxtb_decode_cgto_words(target_words),
        }})
    return {{
        "words": words,
        "words_hex": [hex(word) for word in words],
        "decoded_cgto": gxtb_decode_cgto_words(words),
        "pointer_candidates": pointer_candidates,
    }}

def gxtb_overlap_entry():
    global gxtb_overlap_counter
    global gxtb_overlap_context
    if gxtb_overlap_counter >= capture_limit:
        gxtb_overlap_context = None
        return
    thread = process.GetSelectedThread()
    frame = thread.GetSelectedFrame()
    gxtb_overlap_counter += 1
    cgtoj_address = frame.FindRegister("x0").GetValueAsUnsigned()
    cgtoi_address = frame.FindRegister("x1").GetValueAsUnsigned()
    r2_address = frame.FindRegister("x4").GetValueAsUnsigned()
    vector_address = frame.FindRegister("x5").GetValueAsUnsigned()
    intcut_address = frame.FindRegister("x6").GetValueAsUnsigned()
    overlap_buffer_address = frame.FindRegister("x7").GetValueAsUnsigned()
    lr = frame.FindRegister("lr").GetValueAsUnsigned()
    cgtoj = gxtb_read_cgto_argument(cgtoj_address)
    cgtoi = gxtb_read_cgto_argument(cgtoi_address)
    gxtb_overlap_context = {{
        "call_index": gxtb_overlap_counter,
        "cgtoj_address": cgtoj_address,
        "cgtoj_address_hex": hex(cgtoj_address),
        "cgtoi_address": cgtoi_address,
        "cgtoi_address_hex": hex(cgtoi_address),
        "cgtoj_words": cgtoj["words"],
        "cgtoj_words_hex": cgtoj["words_hex"],
        "cgtoj_decoded_cgto": cgtoj["decoded_cgto"],
        "cgtoj_pointer_candidates": cgtoj["pointer_candidates"],
        "cgtoi_words": cgtoi["words"],
        "cgtoi_words_hex": cgtoi["words_hex"],
        "cgtoi_decoded_cgto": cgtoi["decoded_cgto"],
        "cgtoi_pointer_candidates": cgtoi["pointer_candidates"],
        "r2_address": r2_address,
        "r2_address_hex": hex(r2_address),
        "r2": gxtb_read_double(r2_address),
        "vector_address": vector_address,
        "vector_address_hex": hex(vector_address),
        "vector": [gxtb_read_double(vector_address + axis * 8) for axis in range(3)],
        "intcut_address": intcut_address,
        "intcut_address_hex": hex(intcut_address),
        "intcut": gxtb_read_double(intcut_address),
        "overlap_buffer_address": overlap_buffer_address,
        "overlap_buffer_address_hex": hex(overlap_buffer_address),
        "overlap_pre_first_doubles": gxtb_read_doubles(overlap_buffer_address, double_count),
        "return_address": lr,
        "return_address_hex": hex(lr),
    }}
    ret_bp = target.BreakpointCreateByAddress(lr)
    ret_bp.SetOneShot(True)
    commands = lldb.SBStringList()
    commands.AppendString("script gxtb_overlap_return()")
    commands.AppendString("continue")
    ret_bp.SetCommandLineCommands(commands)

def gxtb_overlap_return():
    global gxtb_overlap_context
    context = gxtb_overlap_context
    gxtb_overlap_context = None
    if context is None:
        return
    record = dict(context)
    record["overlap_post_first_doubles"] = gxtb_read_doubles(
        context["overlap_buffer_address"], double_count
    )
    print("GXTB_H0_OVERLAP_CGTO " + json.dumps(record, sort_keys=True))
"""
    commands = [
        "breakpoint set --name main",
        f"settings set target.env-vars XTBPATH={_quote(xtb_share)} OMP_NUM_THREADS=1",
        f"run --gxtb --sp --molden 0.0 {_quote(xyz)}",
        f"breakpoint set --address {hex(symbol_address)}",
        "continue",
        "script exec(" + repr(script) + ")",
        f"breakpoint set --address {hex(overlap_cgto_address)}",
        "breakpoint command add 3",
        "script gxtb_overlap_entry()",
        "continue",
        "DONE",
        "continue",
        "quit",
    ]
    return commands


def build_lldb_h0_overlap_materialized_commands(
    *,
    symbol_address: int,
    materialized_address: int,
    xtb_share: Path,
    xyz: Path,
    cgto_words: int,
    capture_limit: int,
) -> list[str]:
    """Build LLDB commands that capture `overlap_cgto` materialized coefficients.

    The ARM64 overlap kernel first calls the gfortran descriptor callbacks for
    both CGTO arguments, then multiplies coefficient arrays stored in temporary
    frame-owned buffers.  The breakpoint address is immediately after those two
    callbacks in the current ARM64 parity binary.
    """
    script = f"""
import json
import lldb
import math
import struct

materialized_address = {hex(materialized_address)}
h0_symbol_address = {hex(symbol_address)}
cgto_words = {cgto_words}
capture_limit = {capture_limit}
gxtb_materialized_counter = 0

target = lldb.debugger.GetSelectedTarget()

def gxtb_read_memory(address, size):
    if address == 0:
        return None
    process = target.GetProcess()
    err = lldb.SBError()
    data = process.ReadMemory(address, size, err)
    if not err.Success() or len(data) < size:
        return None
    return data

def gxtb_read_u64(address):
    data = gxtb_read_memory(address, 8)
    if data is None:
        return None
    return struct.unpack_from("<Q", data, 0)[0]

def gxtb_read_words(address, count):
    data = gxtb_read_memory(address, count * 8)
    if data is None:
        return []
    return [struct.unpack_from("<Q", data, idx * 8)[0] for idx in range(count)]

def gxtb_read_doubles(address, count):
    data = gxtb_read_memory(address, count * 8)
    if data is None:
        return []
    return [struct.unpack_from("<d", data, idx * 8)[0] for idx in range(count)]

def gxtb_signed_i32(value):
    value = value & 0xffffffff
    return value - (1 << 32) if value & (1 << 31) else value

def gxtb_decode_cgto_words(words):
    needed = 25
    if len(words) < needed:
        return None
    header = words[0]
    ang = gxtb_signed_i32(header)
    nprim = gxtb_signed_i32(header >> 32)
    if ang < 0 or ang > 8 or nprim < 0 or nprim > 12:
        return None
    alpha_all = [struct.unpack("<d", struct.pack("<Q", word & 0xffffffffffffffff))[0] for word in words[1:13]]
    coeff_all = [struct.unpack("<d", struct.pack("<Q", word & 0xffffffffffffffff))[0] for word in words[13:25]]
    qcoeff_all = []
    if len(words) >= 37:
        qcoeff_all = [struct.unpack("<d", struct.pack("<Q", word & 0xffffffffffffffff))[0] for word in words[25:37]]
    for value in alpha_all[:nprim] + coeff_all[:nprim] + qcoeff_all[:nprim]:
        if not math.isfinite(value):
            return None
    for value in alpha_all[:nprim]:
        if value <= 0.0:
            return None
    return {{
        "ang": ang,
        "nprim": nprim,
        "alpha": alpha_all[:nprim],
        "coeff": coeff_all[:nprim],
        "qcoeff": qcoeff_all[:nprim],
        "alpha_all": alpha_all,
        "coeff_all": coeff_all,
        "qcoeff_all": qcoeff_all,
    }}

def gxtb_decode_cgto_at(address):
    words = gxtb_read_words(address, max(cgto_words, 37))
    return {{
        "address": address,
        "address_hex": hex(address),
        "words": words,
        "words_hex": [hex(word) for word in words],
        "decoded_cgto": gxtb_decode_cgto_words(words),
    }}

def gxtb_resolve_symbol(address):
    if address == 0:
        return None
    sbaddr = target.ResolveLoadAddress(address)
    symbol = sbaddr.GetSymbol()
    section = sbaddr.GetSection()
    module = sbaddr.GetModule()
    resolved = {{
        "address": address,
        "address_hex": hex(address),
    }}
    if symbol and symbol.IsValid():
        start = symbol.GetStartAddress().GetLoadAddress(target)
        resolved["symbol"] = symbol.GetName()
        resolved["symbol_start"] = start
        resolved["symbol_start_hex"] = hex(start)
        resolved["symbol_offset"] = address - start
    if section and section.IsValid():
        resolved["section"] = section.GetName()
    if module and module.IsValid():
        file_spec = module.GetFileSpec()
        resolved["module"] = str(file_spec) if file_spec else None
    return resolved

def gxtb_descriptor_record(address):
    words = gxtb_read_words(address, 16)
    type_descriptor = words[1] if len(words) > 1 else 0
    callback = gxtb_read_u64(type_descriptor + 0x38) if type_descriptor else None
    return {{
        "address": address,
        "address_hex": hex(address),
        "words": words,
        "words_hex": [hex(word) for word in words],
        "raw_cgto_pointer": words[0] if words else None,
        "raw_cgto_pointer_hex": hex(words[0]) if words else None,
        "type_descriptor": type_descriptor,
        "type_descriptor_hex": hex(type_descriptor),
        "type_descriptor_words": gxtb_read_words(type_descriptor, 12)
        if type_descriptor
        else [],
        "type_descriptor_words_hex": [hex(word) for word in gxtb_read_words(type_descriptor, 12)]
        if type_descriptor
        else [],
        "callback_0x38": callback,
        "callback_0x38_hex": hex(callback) if callback else None,
        "callback_0x38_symbol": gxtb_resolve_symbol(callback) if callback else None,
    }}

def gxtb_overlap_materialized_hit():
    global gxtb_materialized_counter
    if gxtb_materialized_counter >= capture_limit:
        return
    process = target.GetProcess()
    thread = process.GetSelectedThread()
    frame = thread.GetSelectedFrame()
    gxtb_materialized_counter += 1
    fp = frame.FindRegister("fp").GetValueAsUnsigned()
    lr = frame.FindRegister("lr").GetValueAsUnsigned()

    first_raw = gxtb_read_u64(fp + 0x150)
    second_raw = gxtb_read_u64(fp + 0x138)
    first_temp = gxtb_read_u64(fp + 0x100)
    second_temp = gxtb_read_u64(fp + 0x108)
    first = gxtb_decode_cgto_at(first_raw)
    second = gxtb_decode_cgto_at(second_raw)
    first_nprim = (first.get("decoded_cgto") or {{}}).get("nprim", 0)
    second_nprim = (second.get("decoded_cgto") or {{}}).get("nprim", 0)
    first_argument_descriptor = frame.FindRegister("x23").GetValueAsUnsigned()
    second_argument_descriptor = frame.FindRegister("x26").GetValueAsUnsigned()

    record = {{
        "call_index": gxtb_materialized_counter,
        "break_address": materialized_address,
        "break_address_hex": hex(materialized_address),
        "frame_pointer": fp,
        "frame_pointer_hex": hex(fp),
        "link_register": lr,
        "link_register_hex": hex(lr),
        "first_argument_descriptor": first_argument_descriptor,
        "first_argument_descriptor_hex": hex(first_argument_descriptor),
        "second_argument_descriptor": second_argument_descriptor,
        "second_argument_descriptor_hex": hex(second_argument_descriptor),
        "first_descriptor_record": gxtb_descriptor_record(first_argument_descriptor),
        "second_descriptor_record": gxtb_descriptor_record(second_argument_descriptor),
        "stack_words_after_fp": gxtb_read_words(fp, 64),
        "stack_words_after_fp_hex": [hex(word) for word in gxtb_read_words(fp, 64)],
        "first_raw_cgto": first,
        "second_raw_cgto": second,
        "first_temp_coeff_address": first_temp,
        "first_temp_coeff_address_hex": hex(first_temp),
        "second_temp_coeff_address": second_temp,
        "second_temp_coeff_address_hex": hex(second_temp),
        "first_temp_coeff": gxtb_read_doubles(first_temp, first_nprim),
        "second_temp_coeff": gxtb_read_doubles(second_temp, second_nprim),
    }}
    print("GXTB_H0_OVERLAP_MATERIALIZED " + json.dumps(record, sort_keys=True))
"""
    commands = [
        "breakpoint set --name main",
        f"settings set target.env-vars XTBPATH={_quote(xtb_share)} OMP_NUM_THREADS=1",
        f"run --gxtb --sp --molden 0.0 {_quote(xyz)}",
        f"breakpoint set --address {hex(symbol_address)}",
        "continue",
        "script exec(" + repr(script) + ")",
        f"breakpoint set --address {hex(materialized_address)}",
        "breakpoint command add 3",
        "script gxtb_overlap_materialized_hit()",
        "continue",
        "DONE",
        "continue",
        "quit",
    ]
    return commands


def build_lldb_qvszp_get_coeffs_commands(
    *,
    symbol_address: int,
    qvszp_get_coeffs_address: int,
    xtb_share: Path,
    xyz: Path,
    cgto_words: int,
    capture_limit: int,
) -> list[str]:
    """Build LLDB commands that capture q-vSZP get_coeffs callback state.

    The H0 overlap kernel materializes q-vSZP contraction coefficients through
    this type-bound callback.  Capturing the callback entry gives the state
    pointer that carries qeff and the normalization factor used by the closed
    binary before the primitive overlap loop.
    """
    script = f"""
import json
import lldb
import math
import struct

qvszp_get_coeffs_address = {hex(qvszp_get_coeffs_address)}
h0_symbol_address = {hex(symbol_address)}
cgto_words = {cgto_words}
capture_limit = {capture_limit}
gxtb_qvszp_coeffs_counter = 0

target = lldb.debugger.GetSelectedTarget()

def gxtb_read_memory(address, size):
    if address == 0:
        return None
    process = target.GetProcess()
    err = lldb.SBError()
    data = process.ReadMemory(address, size, err)
    if not err.Success() or len(data) < size:
        return None
    return data

def gxtb_read_u64(address):
    data = gxtb_read_memory(address, 8)
    if data is None:
        return None
    return struct.unpack_from("<Q", data, 0)[0]

def gxtb_read_f64(address):
    data = gxtb_read_memory(address, 8)
    if data is None:
        return None
    return struct.unpack_from("<d", data, 0)[0]

def gxtb_read_words(address, count):
    data = gxtb_read_memory(address, count * 8)
    if data is None:
        return []
    return [struct.unpack_from("<Q", data, idx * 8)[0] for idx in range(count)]

def gxtb_read_doubles(address, count):
    data = gxtb_read_memory(address, count * 8)
    if data is None:
        return []
    return [struct.unpack_from("<d", data, idx * 8)[0] for idx in range(count)]

def gxtb_signed_i32(value):
    value = value & 0xffffffff
    return value - (1 << 32) if value & (1 << 31) else value

def gxtb_decode_cgto_words(words):
    if len(words) < 25:
        return None
    header = words[0]
    ang = gxtb_signed_i32(header)
    nprim = gxtb_signed_i32(header >> 32)
    if ang < 0 or ang > 8 or nprim < 0 or nprim > 12:
        return None
    alpha_all = [struct.unpack("<d", struct.pack("<Q", word & 0xffffffffffffffff))[0] for word in words[1:13]]
    coeff_all = [struct.unpack("<d", struct.pack("<Q", word & 0xffffffffffffffff))[0] for word in words[13:25]]
    qcoeff_all = []
    if len(words) >= 37:
        qcoeff_all = [struct.unpack("<d", struct.pack("<Q", word & 0xffffffffffffffff))[0] for word in words[25:37]]
    for value in alpha_all[:nprim] + coeff_all[:nprim] + qcoeff_all[:nprim]:
        if not math.isfinite(value):
            return None
    for value in alpha_all[:nprim]:
        if value <= 0.0:
            return None
    return {{
        "ang": ang,
        "nprim": nprim,
        "alpha": alpha_all[:nprim],
        "coeff": coeff_all[:nprim],
        "qcoeff": qcoeff_all[:nprim],
        "alpha_all": alpha_all,
        "coeff_all": coeff_all,
        "qcoeff_all": qcoeff_all,
    }}

def gxtb_resolve_symbol(address):
    if address == 0:
        return None
    sbaddr = target.ResolveLoadAddress(address)
    symbol = sbaddr.GetSymbol()
    resolved = {{
        "address": address,
        "address_hex": hex(address),
    }}
    if symbol and symbol.IsValid():
        start = symbol.GetStartAddress().GetLoadAddress(target)
        resolved["symbol"] = symbol.GetName()
        resolved["symbol_start"] = start
        resolved["symbol_start_hex"] = hex(start)
        resolved["symbol_offset"] = address - start
    return resolved

def gxtb_descriptor_record(address):
    words = gxtb_read_words(address, 16)
    type_descriptor = words[1] if len(words) > 1 else 0
    callback = gxtb_read_u64(type_descriptor + 0x38) if type_descriptor else None
    raw_pointer = words[0] if words else 0
    raw_words = gxtb_read_words(raw_pointer, max(cgto_words, 37)) if raw_pointer else []
    return {{
        "address": address,
        "address_hex": hex(address),
        "words": words,
        "words_hex": [hex(word) for word in words],
        "raw_cgto_pointer": raw_pointer,
        "raw_cgto_pointer_hex": hex(raw_pointer) if raw_pointer else None,
        "raw_cgto_words": raw_words,
        "raw_cgto_words_hex": [hex(word) for word in raw_words],
        "decoded_cgto": gxtb_decode_cgto_words(raw_words),
        "type_descriptor": type_descriptor,
        "type_descriptor_hex": hex(type_descriptor) if type_descriptor else None,
        "callback_0x38": callback,
        "callback_0x38_hex": hex(callback) if callback else None,
        "callback_0x38_symbol": gxtb_resolve_symbol(callback) if callback else None,
    }}

def gxtb_output_descriptor_record(address):
    words = gxtb_read_words(address, 8)
    base = words[0] if len(words) > 0 else 0
    length = words[6] if len(words) > 6 else 0
    stride = words[7] if len(words) > 7 else 0
    return {{
        "address": address,
        "address_hex": hex(address),
        "words": words,
        "words_hex": [hex(word) for word in words],
        "base_pointer": base,
        "base_pointer_hex": hex(base) if base else None,
        "length": length,
        "stride": stride,
        "pre_coefficients": gxtb_read_doubles(base, min(length, 12)) if base and length else [],
    }}

def gxtb_qvszp_get_coeffs_entry():
    global gxtb_qvszp_coeffs_counter
    if gxtb_qvszp_coeffs_counter >= capture_limit:
        return
    process = target.GetProcess()
    thread = process.GetSelectedThread()
    frame = thread.GetSelectedFrame()
    gxtb_qvszp_coeffs_counter += 1

    descriptor = frame.FindRegister("x0").GetValueAsUnsigned()
    state = frame.FindRegister("x1").GetValueAsUnsigned()
    output_descriptor = frame.FindRegister("x2").GetValueAsUnsigned()
    lr = frame.FindRegister("lr").GetValueAsUnsigned()

    record = {{
        "call_index": gxtb_qvszp_coeffs_counter,
        "break_address": qvszp_get_coeffs_address,
        "break_address_hex": hex(qvszp_get_coeffs_address),
        "link_register": lr,
        "link_register_hex": hex(lr),
        "link_register_symbol": gxtb_resolve_symbol(lr),
        "descriptor": descriptor,
        "descriptor_hex": hex(descriptor),
        "descriptor_record": gxtb_descriptor_record(descriptor),
        "state": state,
        "state_hex": hex(state),
        "state_words": gxtb_read_words(state, 8),
        "state_words_hex": [hex(word) for word in gxtb_read_words(state, 8)],
        "state_doubles": gxtb_read_doubles(state, 8),
        "qeff": gxtb_read_f64(state),
        "normalization": gxtb_read_f64(state + 0x18),
        "normalization_derivative": gxtb_read_f64(state + 0x20),
        "output_descriptor": output_descriptor,
        "output_descriptor_hex": hex(output_descriptor),
        "output": gxtb_output_descriptor_record(output_descriptor),
    }}
    record["output_length"] = record["output"].get("length")
    print("GXTB_QVSZP_GET_COEFFS " + json.dumps(record, sort_keys=True))
"""
    commands = [
        "breakpoint set --name main",
        f"settings set target.env-vars XTBPATH={_quote(xtb_share)} OMP_NUM_THREADS=1",
        f"run --gxtb --sp --molden 0.0 {_quote(xyz)}",
        f"breakpoint set --address {hex(symbol_address)}",
        "continue",
        "script exec(" + repr(script) + ")",
        f"breakpoint set --address {hex(qvszp_get_coeffs_address)}",
        "breakpoint command add 3",
        "script gxtb_qvszp_get_coeffs_entry()",
        "continue",
        "DONE",
        "continue",
        "quit",
    ]
    return commands


def build_lldb_qvszp_get_qeff_commands(
    *,
    qvszp_get_qeff_address: int,
    xtb_share: Path,
    xyz: Path,
    double_count: int,
    descriptor_words: int,
    capture_limit: int,
) -> list[str]:
    """Build LLDB commands that capture q-vSZP get_qeff callback state.

    q-vSZP formulas and tables are sourced from ``ref/qvSZP`` in production.
    This probe only audits the closed g-xTB runtime state: which descriptors
    call the scalar helper and which floating register carries the qeff result
    for normal versus H0-adapted descriptor callbacks.
    """
    script = f"""
import json
import lldb
import math
import struct

qvszp_get_qeff_address = {hex(qvszp_get_qeff_address)}
descriptor_words = {descriptor_words}
double_count = {double_count}
capture_limit = {capture_limit}
register_names = ["x0", "x1", "x2", "x3", "x4", "x5", "x6", "x7", "x28"]
float_register_names = ["d0", "d1", "d2", "d3", "d4", "d5", "d6", "d7"]
gxtb_qvszp_qeff_counter = 0
gxtb_qvszp_qeff_context = None

target = lldb.debugger.GetSelectedTarget()
process = target.GetProcess()

def gxtb_read_memory(address, size):
    if address == 0:
        return None
    err = lldb.SBError()
    data = process.ReadMemory(address, size, err)
    if not err.Success() or len(data) < size:
        return None
    return data

def gxtb_read_words(address, count):
    data = gxtb_read_memory(address, count * 8)
    if data is None:
        return []
    return [struct.unpack_from("<Q", data, idx * 8)[0] for idx in range(count)]

def gxtb_read_doubles(address, count):
    data = gxtb_read_memory(address, count * 8)
    if data is None:
        return []
    values = []
    for idx in range(count):
        value = struct.unpack_from("<d", data, idx * 8)[0]
        values.append(value if math.isfinite(value) else None)
    return values

def gxtb_read_f64(address):
    values = gxtb_read_doubles(address, 1)
    return values[0] if values else None

def gxtb_register_u64(frame, name):
    register = frame.FindRegister(name)
    if not register.IsValid():
        return 0
    return register.GetValueAsUnsigned()

def gxtb_register_words(frame):
    return {{
        name: {{
            "value": gxtb_register_u64(frame, name),
            "value_hex": hex(gxtb_register_u64(frame, name)),
        }}
        for name in register_names + ["sp", "fp", "lr", "pc"]
    }}

def gxtb_register_f64(frame, name):
    register = frame.FindRegister(name)
    if not register.IsValid():
        return {{"value": None, "bits_hex": None, "text": None}}
    data = register.GetData()
    err = lldb.SBError()
    bits = data.GetUnsignedInt64(err, 0)
    text = register.GetValue()
    if not err.Success():
        return {{"value": None, "bits_hex": None, "text": text}}
    value = struct.unpack("<d", struct.pack("<Q", bits & 0xffffffffffffffff))[0]
    return {{
        "value": value if math.isfinite(value) else None,
        "bits_hex": hex(bits),
        "text": text,
    }}

def gxtb_float_registers(frame):
    return {{name: gxtb_register_f64(frame, name) for name in float_register_names}}

def gxtb_resolve_symbol(address):
    if address == 0:
        return None
    resolved = {{
        "address": address,
        "address_hex": hex(address),
    }}
    sbaddr = target.ResolveLoadAddress(address)
    symbol = sbaddr.GetSymbol()
    if symbol and symbol.IsValid():
        start = symbol.GetStartAddress().GetLoadAddress(target)
        resolved["symbol"] = symbol.GetName()
        resolved["symbol_start"] = start
        resolved["symbol_start_hex"] = hex(start)
        resolved["symbol_offset"] = address - start
    return resolved

def gxtb_descriptor_record(register_name, descriptor_address):
    words = gxtb_read_words(descriptor_address, descriptor_words)
    base = words[0] if words else 0
    extent_candidates = [
        word for word in words[1:] if isinstance(word, int) and 0 < word <= double_count
    ]
    values = gxtb_read_doubles(base, double_count) if base else []
    return {{
        "register": register_name,
        "descriptor_address": descriptor_address,
        "descriptor_address_hex": hex(descriptor_address),
        "header_words": words,
        "header_words_hex": [hex(word) for word in words],
        "base_address": base,
        "base_address_hex": hex(base) if base else None,
        "extent_candidates": extent_candidates,
        "first_doubles": values,
    }}

def gxtb_register_descriptor_records(frame):
    records = {{}}
    for register_name in register_names:
        records[register_name] = gxtb_descriptor_record(
            register_name, gxtb_register_u64(frame, register_name)
        )
    return records

def gxtb_refresh_saved_descriptors(records):
    refreshed = {{}}
    for name, record in records.items():
        refreshed[name] = gxtb_descriptor_record(
            name, record.get("descriptor_address") or 0
        )
    return refreshed

def gxtb_values(records, register_name):
    record = records.get(register_name) or {{}}
    return record.get("first_doubles") or []

def gxtb_qvszp_parameter_slots(cgto_address):
    wrapper_words = gxtb_read_words(cgto_address, 1)
    payload_address = wrapper_words[0] if wrapper_words else 0
    slots = {{
        "k0": 0x128,
        "k1": 0x130,
        "k2": 0x138,
        "k3": 0x140,
    }}
    return {{
        name: {{
            "offset": offset,
            "offset_hex": hex(offset),
            "payload_address": payload_address,
            "payload_address_hex": hex(payload_address) if payload_address else None,
            "address": payload_address + offset if payload_address else 0,
            "address_hex": hex(payload_address + offset) if payload_address else None,
            "value": gxtb_read_f64(payload_address + offset) if payload_address else None,
        }}
        for name, offset in slots.items()
    }}

def gxtb_qvszp_get_qeff_entry():
    global gxtb_qvszp_qeff_counter
    global gxtb_qvszp_qeff_context
    if gxtb_qvszp_qeff_counter >= capture_limit:
        gxtb_qvszp_qeff_context = None
        return
    thread = process.GetSelectedThread()
    frame = thread.GetSelectedFrame()
    gxtb_qvszp_qeff_counter += 1

    lr = gxtb_register_u64(frame, "lr")
    x0 = gxtb_register_u64(frame, "x0")
    x1 = gxtb_register_u64(frame, "x1")
    x2 = gxtb_register_u64(frame, "x2")
    register_descriptors = gxtb_register_descriptor_records(frame)
    gxtb_qvszp_qeff_context = {{
        "call_index": gxtb_qvszp_qeff_counter,
        "break_address": qvszp_get_qeff_address,
        "break_address_hex": hex(qvszp_get_qeff_address),
        "return_address": lr,
        "return_address_hex": hex(lr),
        "return_address_symbol": gxtb_resolve_symbol(lr),
        "register_values_entry": gxtb_register_words(frame),
        "entry_float_registers": gxtb_float_registers(frame),
        "register_descriptors_pre": register_descriptors,
        "qvszp_parameter_slots": gxtb_qvszp_parameter_slots(x0),
        "arg1_address": x1,
        "arg1_address_hex": hex(x1),
        "arg1_scalar": gxtb_read_f64(x1),
        "arg2_address": x2,
        "arg2_address_hex": hex(x2),
        "arg2_scalar": gxtb_read_f64(x2),
        "charge_values": gxtb_values(register_descriptors, "x1"),
        "coordination_number_values": gxtb_values(register_descriptors, "x2"),
        "eeqbc_charge_argument_values": gxtb_values(register_descriptors, "x3"),
        "qeff_pre_values": gxtb_values(register_descriptors, "x4"),
    }}

    ret_bp = target.BreakpointCreateByAddress(lr)
    ret_bp.SetOneShot(True)
    commands = lldb.SBStringList()
    commands.AppendString("script gxtb_qvszp_get_qeff_return()")
    commands.AppendString("continue")
    ret_bp.SetCommandLineCommands(commands)

def gxtb_qvszp_get_qeff_return():
    global gxtb_qvszp_qeff_context
    context = gxtb_qvszp_qeff_context
    gxtb_qvszp_qeff_context = None
    if context is None:
        return
    thread = process.GetSelectedThread()
    frame = thread.GetSelectedFrame()
    post_descriptors = gxtb_refresh_saved_descriptors(
        context.get("register_descriptors_pre") or {{}}
    )
    record = dict(context)
    record["register_values_return"] = gxtb_register_words(frame)
    return_float_registers = gxtb_float_registers(frame)
    record["return_float_registers"] = return_float_registers
    record["qeff_return_register"] = "d1"
    record["secondary_return_register"] = "d0"
    qeff_return = return_float_registers.get("d1") or {{}}
    secondary_return = return_float_registers.get("d0") or {{}}
    record["qeff_return_candidate"] = qeff_return.get("value")
    record["qeff_return_candidate_bits_hex"] = qeff_return.get("bits_hex")
    record["secondary_return_candidate"] = secondary_return.get("value")
    record["secondary_return_candidate_bits_hex"] = secondary_return.get("bits_hex")
    record["register_descriptors_post"] = post_descriptors
    record["qeff_post_values"] = gxtb_values(post_descriptors, "x4")
    print("GXTB_QVSZP_GET_QEFF " + json.dumps(record, sort_keys=True))
"""
    commands = [
        "breakpoint set --name main",
        f"settings set target.env-vars XTBPATH={_quote(xtb_share)} OMP_NUM_THREADS=1",
        f"run --gxtb --sp --molden 0.0 {_quote(xyz)}",
        "script exec(" + repr(script) + ")",
        f"breakpoint set --address {hex(qvszp_get_qeff_address)}",
        "breakpoint command add 2",
        "script gxtb_qvszp_get_qeff_entry()",
        "continue",
        "DONE",
        "continue",
        "quit",
    ]
    return commands


def build_lldb_qvszp_cgto_update_commands(
    *,
    qvszp_cgto_update_address: int,
    xtb_share: Path,
    xyz: Path,
    double_count: int,
    descriptor_words: int,
    capture_limit: int,
) -> list[str]:
    """Build LLDB commands that capture q-vSZP cgto_update routing state.

    ``basis_update`` calls ``cgto_update`` per shell.  The fourth and fifth
    ABI arguments are the first known upstream scalar inputs before
    ``get_qeff``/``get_coeffs`` materialize callback state, so this probe is
    targeted at the closed normal/H0 charge router rather than at q-vSZP basis
    formulas.
    """
    script = f"""
import json
import lldb
import math
import struct

qvszp_cgto_update_address = {hex(qvszp_cgto_update_address)}
descriptor_words = {descriptor_words}
double_count = {double_count}
capture_limit = {capture_limit}
register_names = ["x0", "x1", "x2", "x3", "x4", "x5", "x6", "x7"]
gxtb_qvszp_cgto_update_counter = 0

target = lldb.debugger.GetSelectedTarget()
process = target.GetProcess()

def gxtb_read_memory(address, size):
    if address == 0:
        return None
    err = lldb.SBError()
    data = process.ReadMemory(address, size, err)
    if not err.Success() or len(data) < size:
        return None
    return data

def gxtb_read_words(address, count):
    data = gxtb_read_memory(address, count * 8)
    if data is None:
        return []
    return [struct.unpack_from("<Q", data, idx * 8)[0] for idx in range(count)]

def gxtb_read_i32s(address, count):
    data = gxtb_read_memory(address, count * 4)
    if data is None:
        return []
    return [struct.unpack_from("<i", data, idx * 4)[0] for idx in range(count)]

def gxtb_read_doubles(address, count):
    data = gxtb_read_memory(address, count * 8)
    if data is None:
        return []
    values = []
    for idx in range(count):
        value = struct.unpack_from("<d", data, idx * 8)[0]
        values.append(value if math.isfinite(value) else None)
    return values

def gxtb_read_f64(address):
    values = gxtb_read_doubles(address, 1)
    return values[0] if values else None

def gxtb_register_u64(frame, name):
    register = frame.FindRegister(name)
    if not register.IsValid():
        return 0
    return register.GetValueAsUnsigned()

def gxtb_register_words(frame):
    return {{
        name: {{
            "value": gxtb_register_u64(frame, name),
            "value_hex": hex(gxtb_register_u64(frame, name)),
        }}
        for name in register_names + ["sp", "fp", "lr", "pc"]
    }}

def gxtb_resolve_symbol(address):
    if address == 0:
        return None
    resolved = {{
        "address": address,
        "address_hex": hex(address),
    }}
    sbaddr = target.ResolveLoadAddress(address)
    symbol = sbaddr.GetSymbol()
    if symbol and symbol.IsValid():
        start = symbol.GetStartAddress().GetLoadAddress(target)
        resolved["symbol"] = symbol.GetName()
        resolved["symbol_start"] = start
        resolved["symbol_start_hex"] = hex(start)
        resolved["symbol_offset"] = address - start
    return resolved

def gxtb_descriptor_record(register_name, descriptor_address):
    words = gxtb_read_words(descriptor_address, descriptor_words)
    base = words[0] if words else 0
    extent_candidates = [
        word for word in words[1:] if isinstance(word, int) and 0 < word <= double_count
    ]
    values = gxtb_read_doubles(base, double_count) if base else []
    return {{
        "register": register_name,
        "descriptor_address": descriptor_address,
        "descriptor_address_hex": hex(descriptor_address),
        "header_words": words,
        "header_words_hex": [hex(word) for word in words],
        "base_address": base,
        "base_address_hex": hex(base) if base else None,
        "extent_candidates": extent_candidates,
        "first_doubles": values,
        "first_i32": gxtb_read_i32s(descriptor_address, min(descriptor_words * 2, 24)),
    }}

def gxtb_register_descriptor_records(frame):
    records = {{}}
    for register_name in register_names:
        records[register_name] = gxtb_descriptor_record(
            register_name, gxtb_register_u64(frame, register_name)
        )
    return records

def gxtb_qvszp_parameter_slots(cgto_address):
    wrapper_words = gxtb_read_words(cgto_address, 1)
    payload_address = wrapper_words[0] if wrapper_words else 0
    slots = {{
        "k0": 0x128,
        "k1": 0x130,
        "k2": 0x138,
        "k3": 0x140,
    }}
    return {{
        name: {{
            "offset": offset,
            "offset_hex": hex(offset),
            "payload_address": payload_address,
            "payload_address_hex": hex(payload_address) if payload_address else None,
            "address": payload_address + offset if payload_address else 0,
            "address_hex": hex(payload_address + offset) if payload_address else None,
            "value": gxtb_read_f64(payload_address + offset) if payload_address else None,
        }}
        for name, offset in slots.items()
    }}

def gxtb_qvszp_cgto_update_entry():
    global gxtb_qvszp_cgto_update_counter
    if gxtb_qvszp_cgto_update_counter >= capture_limit:
        return
    thread = process.GetSelectedThread()
    frame = thread.GetSelectedFrame()
    gxtb_qvszp_cgto_update_counter += 1

    x3 = gxtb_register_u64(frame, "x3")
    x4 = gxtb_register_u64(frame, "x4")
    x0 = gxtb_register_u64(frame, "x0")
    lr = gxtb_register_u64(frame, "lr")
    record = {{
        "call_index": gxtb_qvszp_cgto_update_counter,
        "break_address": qvszp_cgto_update_address,
        "break_address_hex": hex(qvszp_cgto_update_address),
        "return_address": lr,
        "return_address_hex": hex(lr),
        "return_address_symbol": gxtb_resolve_symbol(lr),
        "register_values_entry": gxtb_register_words(frame),
        "register_descriptors_pre": gxtb_register_descriptor_records(frame),
        "qvszp_parameter_slots": gxtb_qvszp_parameter_slots(x0),
        "arg3_address": x3,
        "arg3_address_hex": hex(x3),
        "arg3_scalar": gxtb_read_f64(x3),
        "arg3_words": gxtb_read_words(x3, 4),
        "arg3_i32": gxtb_read_i32s(x3, 8),
        "arg4_address": x4,
        "arg4_address_hex": hex(x4),
        "arg4_scalar": gxtb_read_f64(x4),
        "arg4_words": gxtb_read_words(x4, 4),
        "arg4_i32": gxtb_read_i32s(x4, 8),
    }}
    print("GXTB_QVSZP_CGTO_UPDATE " + json.dumps(record, sort_keys=True))
"""
    commands = [
        "breakpoint set --name main",
        f"settings set target.env-vars XTBPATH={_quote(xtb_share)} OMP_NUM_THREADS=1",
        f"run --gxtb --sp --molden 0.0 {_quote(xyz)}",
        "script exec(" + repr(script) + ")",
        f"breakpoint set --address {hex(qvszp_cgto_update_address)}",
        "breakpoint command add 2",
        "script gxtb_qvszp_cgto_update_entry()",
        "continue",
        "DONE",
        "continue",
        "quit",
    ]
    return commands


def build_lldb_scf_get_density_commands(
    *,
    symbol_address: int,
    xtb_share: Path,
    xyz: Path,
    double_count: int,
    descriptor_words: int,
    capture_limit: int,
    charge: int | None,
    unpaired: int | None,
) -> list[str]:
    """Capture the solve Fock and overlap descriptors at each SCF macrocycle.

    GNU Fortran's ARM64 calling convention passes the solve-Fock descriptor in
    ``x1`` and the overlap descriptor in ``x2`` at ``get_density`` entry.  This
    is the native counterpart of ``tools/gxtb_binary_macrotrace.py``'s validated
    x86-64 ``rsi``/``rdx`` hook.
    """
    state_flags = []
    if charge is not None:
        state_flags.extend(("--chrg", str(charge)))
    if unpaired is not None:
        state_flags.extend(("--uhf", str(unpaired)))
    state_suffix = " " + " ".join(state_flags) if state_flags else ""
    script = f"""
import json
import lldb
import math
import struct

symbol_address = {hex(symbol_address)}
descriptor_words = {max(descriptor_words, 14)}
double_count = {double_count}
capture_limit = {capture_limit}
gxtb_scf_get_density_counter = 0

target = lldb.debugger.GetSelectedTarget()
process = target.GetProcess()

def gxtb_read_memory(address, size):
    if address == 0:
        return None
    err = lldb.SBError()
    data = process.ReadMemory(address, size, err)
    if not err.Success() or len(data) < size:
        return None
    return data

def gxtb_read_words(address, count):
    data = gxtb_read_memory(address, count * 8)
    if data is None:
        return []
    return [struct.unpack_from("<Q", data, idx * 8)[0] for idx in range(count)]

def gxtb_read_doubles(address, count):
    data = gxtb_read_memory(address, count * 8)
    if data is None:
        return []
    values = []
    for idx in range(count):
        value = struct.unpack_from("<d", data, idx * 8)[0]
        values.append(value if math.isfinite(value) else None)
    return values

def gxtb_register_u64(frame, name):
    register = frame.FindRegister(name)
    if not register.IsValid():
        return 0
    return register.GetValueAsUnsigned()

def gxtb_descriptor_shape(words):
    if len(words) < 5:
        return []
    dtype_word = words[3]
    rank = (dtype_word >> 32) & 0xff
    if rank <= 0 or rank > 4 or len(words) < 5 + 3 * rank:
        return []
    shape = []
    expected_stride = 1
    for axis in range(rank):
        stride, lower, upper = words[5 + 3 * axis:8 + 3 * axis]
        extent = upper - lower + 1
        if extent <= 0 or stride != expected_stride:
            return []
        shape.append(extent)
        expected_stride *= extent
    return shape

def gxtb_descriptor_record(register_name, descriptor_address):
    words = gxtb_read_words(descriptor_address, descriptor_words)
    base = words[0] if words else 0
    shape = gxtb_descriptor_shape(words)
    value_count = math.prod(shape) if shape else double_count
    return {{
        "register": register_name,
        "descriptor_address": descriptor_address,
        "descriptor_address_hex": hex(descriptor_address),
        "header_words": words,
        "header_words_hex": [hex(word) for word in words],
        "base_address": base,
        "base_address_hex": hex(base) if base else None,
        "shape": shape,
        "value_count": value_count,
        "first_doubles": gxtb_read_doubles(base, value_count) if base else [],
    }}

def gxtb_scf_get_density_entry():
    global gxtb_scf_get_density_counter
    if gxtb_scf_get_density_counter >= capture_limit:
        return
    frame = process.GetSelectedThread().GetSelectedFrame()
    gxtb_scf_get_density_counter += 1
    solve_fock_descriptor = gxtb_descriptor_record(
        "x1", gxtb_register_u64(frame, "x1")
    )
    overlap_descriptor = gxtb_descriptor_record(
        "x2", gxtb_register_u64(frame, "x2")
    )
    density_descriptor = gxtb_descriptor_record(
        "x5", gxtb_register_u64(frame, "x5")
    )
    record = {{
        "call_index": gxtb_scf_get_density_counter,
        "break_address": symbol_address,
        "break_address_hex": hex(symbol_address),
        "solve_fock_descriptor": solve_fock_descriptor,
        "overlap_descriptor": overlap_descriptor,
        "density_descriptor": density_descriptor,
        "solve_fock": solve_fock_descriptor.get("first_doubles") or [],
        "overlap": overlap_descriptor.get("first_doubles") or [],
        "density": density_descriptor.get("first_doubles") or [],
    }}
    print("GXTB_SCF_GET_DENSITY " + json.dumps(record, sort_keys=True))
"""
    return [
        "breakpoint set --name main",
        f"settings set target.env-vars XTBPATH={_quote(xtb_share)} OMP_NUM_THREADS=1",
        f"run --gxtb --sp --molden 0.0{state_suffix} {_quote(xyz)}",
        "script exec(" + repr(script) + ")",
        f"breakpoint set --address {hex(symbol_address)}",
        "breakpoint command add 2",
        "script gxtb_scf_get_density_entry()",
        "continue",
        "DONE",
        "continue",
        "quit",
    ]


def build_lldb_add_pot_to_h1_rank_commands(
    *,
    symbol_address: int,
    xtb_share: Path,
    xyz: Path,
    descriptor_words: int,
    capture_limit: int,
    charge: int | None,
    unpaired: int | None,
) -> list[str]:
    """Capture dipole and quadrupole ``add_vmp_to_h1`` deltas separately.

    The released ARM64 ``add_pot_to_h1`` has two rank-lowering calls at fixed
    offsets from its exported entry: dipole at ``+0x410`` and quadrupole at
    ``+0x438``.  Each call returns at the following instruction.  The limit is
    applied independently to each rank, so a limit of one yields exactly one
    dipole and one quadrupole record for a normal invocation.
    """
    if capture_limit <= 0:
        raise ValueError("add_pot_to_h1 capture limit must be positive")

    dipole_call = symbol_address + 0x410
    dipole_return = dipole_call + 4
    quadrupole_call = symbol_address + 0x438
    quadrupole_return = quadrupole_call + 4
    state_flags: list[str] = []
    if charge is not None:
        state_flags.extend(("--chrg", str(charge)))
    if unpaired is not None:
        state_flags.extend(("--uhf", str(unpaired)))
    state_suffix = " " + " ".join(state_flags) if state_flags else ""

    script = f"""
import json
import lldb
import math
import struct

symbol_address = {hex(symbol_address)}
descriptor_words = {max(descriptor_words, 14)}
capture_limit = {capture_limit}
max_descriptor_values = 1000000
rank_metadata = {{
    "dipole": {{
        "components": 3,
        "call_address": {hex(dipole_call)},
        "return_address": {hex(dipole_return)},
    }},
    "quadrupole": {{
        "components": 6,
        "call_address": {hex(quadrupole_call)},
        "return_address": {hex(quadrupole_return)},
    }},
}}
gxtb_add_pot_to_h1_rank_counters = {{"dipole": 0, "quadrupole": 0}}
gxtb_add_pot_to_h1_rank_contexts = {{"dipole": None, "quadrupole": None}}

target = lldb.debugger.GetSelectedTarget()
process = target.GetProcess()

def gxtb_read_memory(address, size):
    if address == 0 or size <= 0:
        return None
    err = lldb.SBError()
    data = process.ReadMemory(address, size, err)
    if not err.Success() or len(data) < size:
        return None
    return data

def gxtb_read_words(address, count):
    data = gxtb_read_memory(address, count * 8)
    if data is None:
        return []
    return [struct.unpack_from("<Q", data, index * 8)[0] for index in range(count)]

def gxtb_read_doubles(address, count):
    data = gxtb_read_memory(address, count * 8)
    if data is None:
        return []
    values = []
    for index in range(count):
        value = struct.unpack_from("<d", data, index * 8)[0]
        values.append(value if math.isfinite(value) else None)
    return values

def gxtb_register_u64(frame, name):
    register = frame.FindRegister(name)
    if not register.IsValid():
        return 0
    return register.GetValueAsUnsigned()

def gxtb_register_snapshot(frame):
    return {{
        name: {{
            "value": gxtb_register_u64(frame, name),
            "value_hex": hex(gxtb_register_u64(frame, name)),
        }}
        for name in ["x0", "x1", "x2", "x3", "x4", "x5", "x6", "x7", "sp", "fp", "lr", "pc"]
    }}

def gxtb_resolve_symbol(address):
    resolved = {{"address": address, "address_hex": hex(address)}}
    if address == 0:
        return resolved
    sbaddr = target.ResolveLoadAddress(address)
    symbol = sbaddr.GetSymbol()
    if symbol and symbol.IsValid():
        start = symbol.GetStartAddress().GetLoadAddress(target)
        resolved["symbol"] = symbol.GetName()
        resolved["symbol_start"] = start
        resolved["symbol_start_hex"] = hex(start)
        resolved["symbol_offset"] = address - start
    return resolved

def gxtb_descriptor_shape(words):
    if len(words) < 5:
        return []
    rank = (words[3] >> 32) & 0xff
    if rank <= 0 or rank > 3 or len(words) < 5 + 3 * rank:
        return []
    shape = []
    expected_stride = 1
    for axis in range(rank):
        stride, lower, upper = words[5 + 3 * axis:8 + 3 * axis]
        extent = upper - lower + 1
        if extent <= 0 or stride != expected_stride:
            return []
        shape.append(extent)
        expected_stride *= extent
    return shape

def gxtb_descriptor_record(register_name, descriptor_address):
    words = gxtb_read_words(descriptor_address, descriptor_words)
    base = words[0] if words else 0
    shape = gxtb_descriptor_shape(words)
    logical_value_count = math.prod(shape) if shape else 0
    captured_value_count = min(logical_value_count, max_descriptor_values)
    return {{
        "register": register_name,
        "descriptor_address": descriptor_address,
        "descriptor_address_hex": hex(descriptor_address),
        "header_words": words,
        "header_words_hex": [hex(word) for word in words],
        "base_address": base,
        "base_address_hex": hex(base) if base else None,
        "shape": shape,
        "logical_value_count": logical_value_count,
        "captured_value_count": captured_value_count,
        "truncated": captured_value_count != logical_value_count,
        "values": gxtb_read_doubles(base, captured_value_count)
        if base and captured_value_count > 0
        else [],
    }}

def gxtb_h1_buffer_record(base_address, ao_stride, row_stride, spin_stride, nspin, nao):
    layout_valid = (
        base_address != 0
        and nao > 0
        and nspin > 0
        and ao_stride == 1
        and row_stride == nao
        and spin_stride == nao * nao
        and spin_stride * nspin <= max_descriptor_values
    )
    value_count = spin_stride * nspin if layout_valid else 0
    return {{
        "base_address": base_address,
        "base_address_hex": hex(base_address),
        "shape": [nao, nao, nspin] if layout_valid else [],
        "strides": [ao_stride, row_stride, spin_stride],
        "layout_valid": layout_valid,
        "value_count": value_count,
        "values": gxtb_read_doubles(base_address, value_count)
        if layout_valid
        else [],
    }}

def gxtb_finite_delta(after, before):
    if len(after) != len(before):
        return []
    return [
        (right - left) if right is not None and left is not None else None
        for right, left in zip(after, before)
    ]

def gxtb_add_pot_to_h1_rank_entry(rank_name):
    metadata = rank_metadata[rank_name]
    if gxtb_add_pot_to_h1_rank_counters[rank_name] >= capture_limit:
        gxtb_add_pot_to_h1_rank_contexts[rank_name] = None
        return
    frame = process.GetSelectedThread().GetSelectedFrame()
    gxtb_add_pot_to_h1_rank_counters[rank_name] += 1
    call_index = gxtb_add_pot_to_h1_rank_counters[rank_name]
    target_owner_address = gxtb_register_u64(frame, "x0")
    integral_address = gxtb_register_u64(frame, "x1")
    potential_address = gxtb_register_u64(frame, "x2")
    h1_base_address = gxtb_register_u64(frame, "x3")
    ao_stride = gxtb_register_u64(frame, "x4")
    row_stride = gxtb_register_u64(frame, "x5")
    spin_stride = gxtb_register_u64(frame, "x6")
    nspin = gxtb_register_u64(frame, "x7")
    integral_entry = gxtb_descriptor_record("x1", integral_address)
    integral_shape = integral_entry.get("shape") or []
    nao = integral_shape[1] if len(integral_shape) == 3 else 0
    h1_entry = gxtb_h1_buffer_record(
        h1_base_address, ao_stride, row_stride, spin_stride, nspin, nao
    )
    gxtb_add_pot_to_h1_rank_contexts[rank_name] = {{
        "call_index": call_index,
        "rank": rank_name,
        "components": metadata["components"],
        "symbol_address": symbol_address,
        "symbol_address_hex": hex(symbol_address),
        "symbol_offset": metadata["call_address"] - symbol_address,
        "call_address": metadata["call_address"],
        "call_address_hex": hex(metadata["call_address"]),
        "return_address": metadata["return_address"],
        "return_address_hex": hex(metadata["return_address"]),
        "register_values_entry": gxtb_register_snapshot(frame),
        "target_owner_address": target_owner_address,
        "target_owner_address_hex": hex(target_owner_address),
        "h1_base_address": h1_base_address,
        "h1_base_address_hex": hex(h1_base_address),
        "h1_entry_buffer": h1_entry,
        "h1_entry": h1_entry.get("values") or [],
        "integral_entry_descriptor": integral_entry,
        "potential_entry_descriptor": gxtb_descriptor_record("x2", potential_address),
    }}

def gxtb_add_pot_to_h1_rank_return(rank_name):
    context = gxtb_add_pot_to_h1_rank_contexts.get(rank_name)
    gxtb_add_pot_to_h1_rank_contexts[rank_name] = None
    if context is None:
        return
    frame = process.GetSelectedThread().GetSelectedFrame()
    entry_buffer = context["h1_entry_buffer"]
    strides = entry_buffer.get("strides") or [0, 0, 0]
    shape = entry_buffer.get("shape") or [0, 0, 0]
    h1_return = gxtb_h1_buffer_record(
        context["h1_base_address"],
        strides[0],
        strides[1],
        strides[2],
        shape[2],
        shape[0],
    )
    before = context.get("h1_entry") or []
    after = h1_return.get("values") or []
    record = dict(context)
    record["register_values_return"] = gxtb_register_snapshot(frame)
    record["h1_return_buffer"] = h1_return
    record["h1_return"] = after
    record["h1_delta"] = gxtb_finite_delta(after, before)
    print("GXTB_ADD_POT_TO_H1_RANK " + json.dumps(record, sort_keys=True))
"""

    return [
        "breakpoint set --name main",
        f"settings set target.env-vars XTBPATH={_quote(xtb_share)} OMP_NUM_THREADS=1",
        f"run --gxtb --sp --molden 0.0{state_suffix} {_quote(xyz)}",
        "script exec(" + repr(script) + ")",
        f"breakpoint set --address {hex(dipole_call)}",
        "breakpoint command add 2",
        "script gxtb_add_pot_to_h1_rank_entry('dipole')",
        "continue",
        "DONE",
        f"breakpoint set --address {hex(dipole_return)}",
        "breakpoint command add 3",
        "script gxtb_add_pot_to_h1_rank_return('dipole')",
        "continue",
        "DONE",
        f"breakpoint set --address {hex(quadrupole_call)}",
        "breakpoint command add 4",
        "script gxtb_add_pot_to_h1_rank_entry('quadrupole')",
        "continue",
        "DONE",
        f"breakpoint set --address {hex(quadrupole_return)}",
        "breakpoint command add 5",
        "script gxtb_add_pot_to_h1_rank_return('quadrupole')",
        "continue",
        "DONE",
        "continue",
        "quit",
    ]


def build_lldb_aes_dip_scale_use_commands(
    *,
    symbol_address: int,
    xtb_share: Path,
    xyz: Path,
    descriptor_words: int,
    capture_limit: int,
    charge: int | None,
    unpaired: int | None,
) -> list[str]:
    """Watch reads of the atom-ordered ``pa_aes_dip_scale`` object vector."""
    if capture_limit <= 0:
        raise ValueError("AES dip-scale use capture limit must be positive")
    state_flags: list[str] = []
    if charge is not None:
        state_flags.extend(("--chrg", str(charge)))
    if unpaired is not None:
        state_flags.extend(("--uhf", str(unpaired)))
    state_suffix = " " + " ".join(state_flags) if state_flags else ""
    script = f"""
import json
import lldb
import math
import struct

symbol_address = {hex(symbol_address)}
descriptor_words = {max(descriptor_words, 8)}
capture_limit = {capture_limit}
object_dip_scale_descriptor_offset = 0x100
gxtb_aes_context = None
gxtb_aes_watchpoints = []
gxtb_aes_watch_count = 0
gxtb_aes_watch_context = {{}}

target = lldb.debugger.GetSelectedTarget()
process = target.GetProcess()

def gxtb_read_memory(address, size):
    if address == 0 or size <= 0:
        return None
    error = lldb.SBError()
    data = process.ReadMemory(address, size, error)
    if not error.Success() or len(data) < size:
        return None
    return data

def gxtb_read_words(address, count):
    data = gxtb_read_memory(address, count * 8)
    if data is None:
        return []
    return [struct.unpack_from("<Q", data, index * 8)[0] for index in range(count)]

def gxtb_read_doubles(address, count):
    data = gxtb_read_memory(address, count * 8)
    if data is None:
        return []
    return [struct.unpack_from("<d", data, index * 8)[0] for index in range(count)]

def gxtb_register_u64(frame, name):
    register = frame.FindRegister(name)
    return register.GetValueAsUnsigned() if register.IsValid() else 0

def gxtb_descriptor(address):
    words = gxtb_read_words(address, descriptor_words)
    base = words[0] if words else 0
    rank = ((words[3] >> 32) & 0xff) if len(words) >= 4 else 0
    shape = []
    if rank == 1 and len(words) >= 8:
        stride, lower, upper = words[5:8]
        if stride == 1 and upper >= lower:
            shape = [upper - lower + 1]
    count = shape[0] if shape else 0
    return {{
        "descriptor_address": address,
        "descriptor_address_hex": hex(address),
        "header_words": words,
        "header_words_hex": [hex(word) for word in words],
        "base_address": base,
        "base_address_hex": hex(base) if base else None,
        "shape": shape,
        "values": gxtb_read_doubles(base, count) if base and count else [],
    }}

def gxtb_resolve(address):
    result = {{"address": address, "address_hex": hex(address)}}
    sbaddress = target.ResolveLoadAddress(address)
    symbol = sbaddress.GetSymbol()
    if symbol and symbol.IsValid():
        start = symbol.GetStartAddress().GetLoadAddress(target)
        result.update({{
            "symbol": symbol.GetName(),
            "symbol_start": start,
            "symbol_start_hex": hex(start),
            "symbol_offset": address - start,
        }})
    instructions = target.ReadInstructions(sbaddress, 3)
    result["instructions"] = [
        {{
            "address": instruction.GetAddress().GetLoadAddress(target),
            "mnemonic": instruction.GetMnemonic(target),
            "operands": instruction.GetOperands(target),
        }}
        for instruction in instructions
    ]
    return result

def gxtb_aes_dip_scale_read(linear_index, address):
    global gxtb_aes_watch_count
    gxtb_aes_watch_count += 1
    frame = process.GetSelectedThread().GetSelectedFrame()
    pc = gxtb_register_u64(frame, "pc")
    lr = gxtb_register_u64(frame, "lr")
    values = gxtb_read_doubles(address, 1)
    print("GXTB_AES_DIP_SCALE_USE " + json.dumps({{
        "kind": "read",
        "event_index": gxtb_aes_watch_count,
        "linear_index": linear_index,
        "address": address,
        "address_hex": hex(address),
        "value": values[0] if values else None,
        "pc": gxtb_resolve(pc),
        "lr": gxtb_resolve(lr),
    }}, sort_keys=True))
    if gxtb_aes_watch_count >= capture_limit:
        for watchpoint in gxtb_aes_watchpoints:
            watchpoint.SetEnabled(False)

def gxtb_aes_constructor_entry():
    global gxtb_aes_context
    frame = process.GetSelectedThread().GetSelectedFrame()
    object_address = gxtb_register_u64(frame, "x0")
    input_descriptor_address = gxtb_register_u64(frame, "x3")
    return_address = gxtb_register_u64(frame, "lr")
    gxtb_aes_context = {{
        "object_address": object_address,
        "object_address_hex": hex(object_address),
        "input_descriptor": gxtb_descriptor(input_descriptor_address),
        "return_address": return_address,
        "return_address_hex": hex(return_address),
    }}
    breakpoint = target.BreakpointCreateByAddress(return_address)
    breakpoint.SetOneShot(True)
    commands = lldb.SBStringList()
    commands.AppendString("script gxtb_aes_constructor_return()")
    commands.AppendString("continue")
    breakpoint.SetCommandLineCommands(commands)

def gxtb_aes_constructor_return():
    global gxtb_aes_context
    global gxtb_aes_watchpoints
    context = gxtb_aes_context
    gxtb_aes_context = None
    if context is None:
        return
    output_descriptor = gxtb_descriptor(
        context["object_address"] + object_dip_scale_descriptor_offset
    )
    print("GXTB_AES_DIP_SCALE_USE " + json.dumps({{
        "kind": "materialized",
        **context,
        "object_descriptor_offset": object_dip_scale_descriptor_offset,
        "object_descriptor_offset_hex": hex(object_dip_scale_descriptor_offset),
        "object_descriptor": output_descriptor,
    }}, sort_keys=True))
    values = output_descriptor.get("values") or []
    base = output_descriptor.get("base_address") or 0
    gxtb_aes_watchpoints = []
    for linear_index in range(min(len(values), 4)):
        address = base + 8 * linear_index
        error = lldb.SBError()
        watchpoint = target.WatchAddress(address, 8, True, False, error)
        if not error.Success() or not watchpoint.IsValid():
            continue
        lldb.debugger.HandleCommand(
            f'watchpoint command add -s python '
            f'-o "gxtb_aes_dip_scale_read({{linear_index}}, {{address}}); return False" '
            f'{{watchpoint.GetID()}}'
        )
        gxtb_aes_watchpoints.append(watchpoint)
"""
    return [
        "breakpoint set --name main",
        f"settings set target.env-vars XTBPATH={_quote(xtb_share)} OMP_NUM_THREADS=1",
        f"run --gxtb --sp --molden 0.0{state_suffix} {_quote(xyz)}",
        "script exec(" + repr(script) + ")",
        f"breakpoint set --address {hex(symbol_address)}",
        "breakpoint command add 2",
        "script gxtb_aes_constructor_entry()",
        "continue",
        "DONE",
        "continue",
        "quit",
    ]


def build_lldb_scalar_writer_chain_commands(
    *,
    symbol_addresses: dict[str, int],
    xtb_share: Path,
    xyz: Path,
    descriptor_words: int,
    capture_limit: int,
    charge: int | None,
    unpaired: int | None,
) -> list[str]:
    """Capture the globally ordered TB scalar-potential writer chain.

    Every writer records direct and one-level-indirect potential-object views;
    curation may accept only the view whose `vat`/`vsh` descriptor shapes match
    the O0 owner. `add_pot_to_h1` is an order marker delimiting each Fock build.
    The capture limit applies independently to every writer and to the marker.
    """
    missing = set(SCALAR_WRITER_SYMBOLS) - set(symbol_addresses)
    if missing:
        raise ValueError(f"scalar writer chain is missing addresses for {sorted(missing)}")
    if capture_limit <= 0:
        raise ValueError("scalar writer capture limit must be positive")
    state_flags: list[str] = []
    if charge is not None:
        state_flags.extend(("--chrg", str(charge)))
    if unpaired is not None:
        state_flags.extend(("--uhf", str(unpaired)))
    state_suffix = " " + " ".join(state_flags) if state_flags else ""
    writer_addresses = {
        name: address
        for name, address in symbol_addresses.items()
        if name != "add_pot_to_h1"
    }
    virtual_calls = [dict(item) for item in SCALAR_POST_D4_VIRTUAL_CALLS]
    all_writer_names = [*writer_addresses, *(item["name"] for item in virtual_calls)]
    script = f"""
import json
import lldb
import math
import struct

symbol_addresses = {writer_addresses!r}
virtual_calls = {virtual_calls!r}
fock_boundary_address = {hex(symbol_addresses['add_pot_to_h1'])}
descriptor_words = {max(descriptor_words, 14)}
capture_limit = {capture_limit}
potential_descriptor_offsets = {{
    "vat": 0x08,
    "vsh": 0x60,
    "vdp": 0x110,
    "vqp": 0x180,
}}
wfn_descriptor_offsets = {{
    "qat": 0x270,
    "qsh": 0x2c8,
    "dpat": 0x320,
    "qpat": 0x390,
}}
gxtb_scalar_sequence_index = 0
gxtb_scalar_boundary_counter = 0
gxtb_scalar_writer_counters = {{name: 0 for name in {all_writer_names!r}}}
gxtb_scalar_writer_contexts = {{name: None for name in {all_writer_names!r}}}

target = lldb.debugger.GetSelectedTarget()
process = target.GetProcess()

def gxtb_read_memory(address, size):
    if address == 0 or size <= 0:
        return None
    err = lldb.SBError()
    data = process.ReadMemory(address, size, err)
    if not err.Success() or len(data) < size:
        return None
    return data

def gxtb_read_words(address, count):
    data = gxtb_read_memory(address, count * 8)
    if data is None:
        return []
    return [struct.unpack_from("<Q", data, index * 8)[0] for index in range(count)]

def gxtb_read_u64(address):
    words = gxtb_read_words(address, 1)
    return words[0] if words else 0

def gxtb_read_doubles(address, count):
    data = gxtb_read_memory(address, count * 8)
    if data is None:
        return []
    values = []
    for index in range(count):
        value = struct.unpack_from("<d", data, index * 8)[0]
        values.append(value if math.isfinite(value) else None)
    return values

def gxtb_register_u64(frame, name):
    register = frame.FindRegister(name)
    if not register.IsValid():
        return 0
    return register.GetValueAsUnsigned()

def gxtb_register_snapshot(frame):
    return {{
        name: {{"value": gxtb_register_u64(frame, name), "value_hex": hex(gxtb_register_u64(frame, name))}}
        for name in ["x0", "x1", "x2", "x3", "x4", "x5", "x6", "x7", "sp", "fp", "lr", "pc"]
    }}

def gxtb_resolve_symbol(address):
    resolved = {{"address": address, "address_hex": hex(address)}}
    if address == 0:
        return resolved
    sbaddr = target.ResolveLoadAddress(address)
    symbol = sbaddr.GetSymbol()
    if symbol and symbol.IsValid():
        start = symbol.GetStartAddress().GetLoadAddress(target)
        resolved["symbol"] = symbol.GetName()
        resolved["symbol_start"] = start
        resolved["symbol_start_hex"] = hex(start)
        resolved["symbol_offset"] = address - start
    return resolved

def gxtb_descriptor_shape(words):
    if len(words) < 5:
        return []
    rank = (words[3] >> 32) & 0xff
    if rank <= 0 or rank > 3 or len(words) < 5 + 3 * rank:
        return []
    shape = []
    expected_stride = 1
    for axis in range(rank):
        stride, lower, upper = words[5 + 3 * axis:8 + 3 * axis]
        extent = upper - lower + 1
        if extent <= 0 or stride != expected_stride:
            return []
        shape.append(extent)
        expected_stride *= extent
    return shape

def gxtb_descriptor_record(name, descriptor_address):
    words = gxtb_read_words(descriptor_address, descriptor_words)
    shape = gxtb_descriptor_shape(words)
    base = words[0] if words else 0
    value_count = math.prod(shape) if shape and math.prod(shape) <= 1000000 else 0
    return {{
        "name": name,
        "descriptor_address": descriptor_address,
        "descriptor_address_hex": hex(descriptor_address),
        "header_words": words,
        "header_words_hex": [hex(word) for word in words],
        "base_address": base,
        "base_address_hex": hex(base) if base else None,
        "shape": shape,
        "values": gxtb_read_doubles(base, value_count) if base and value_count else [],
    }}

def gxtb_potential_snapshot(object_address, view_name):
    if object_address == 0:
        return {{"view": view_name, "object_address": 0, "descriptors": {{}}}}
    return {{
        "view": view_name,
        "object_address": object_address,
        "object_address_hex": hex(object_address),
        "descriptors": {{
            name: gxtb_descriptor_record(name, object_address + offset)
            for name, offset in potential_descriptor_offsets.items()
        }},
    }}

def gxtb_potential_views(argument_address):
    indirect_address = gxtb_read_u64(argument_address)
    return {{
        "direct": gxtb_potential_snapshot(argument_address, "direct"),
        "indirect": gxtb_potential_snapshot(indirect_address, "indirect"),
    }}

def gxtb_wfn_snapshot(object_address):
    return {{
        name: gxtb_descriptor_record(name, object_address + offset)
        for name, offset in wfn_descriptor_offsets.items()
    }} if object_address else {{}}

def gxtb_delta(before, after):
    if len(before) != len(after):
        return []
    return [
        (right - left) if right is not None and left is not None else None
        for left, right in zip(before, after)
    ]

def gxtb_view_deltas(before_views, after_views):
    result = {{}}
    for view_name in ["direct", "indirect"]:
        result[view_name] = {{}}
        before_descriptors = before_views.get(view_name, {{}}).get("descriptors", {{}})
        after_descriptors = after_views.get(view_name, {{}}).get("descriptors", {{}})
        for descriptor_name in ["vat", "vsh", "vdp", "vqp"]:
            before = before_descriptors.get(descriptor_name, {{}}).get("values", [])
            after = after_descriptors.get(descriptor_name, {{}}).get("values", [])
            result[view_name][descriptor_name] = gxtb_delta(before, after)
    return result

def gxtb_scalar_writer_entry(writer_name, break_address):
    global gxtb_scalar_sequence_index
    if gxtb_scalar_writer_counters[writer_name] >= capture_limit:
        gxtb_scalar_writer_contexts[writer_name] = None
        return
    frame = process.GetSelectedThread().GetSelectedFrame()
    gxtb_scalar_writer_counters[writer_name] += 1
    gxtb_scalar_sequence_index += 1
    lr = gxtb_register_u64(frame, "lr")
    potential_argument = gxtb_register_u64(frame, "x4")
    wfn_argument = gxtb_register_u64(frame, "x3")
    context = {{
        "sequence_index": gxtb_scalar_sequence_index,
        "kind": "writer",
        "writer": writer_name,
        "writer_call_index": gxtb_scalar_writer_counters[writer_name],
        "break_address": break_address,
        "break_address_hex": hex(break_address),
        "return_address": lr,
        "return_address_hex": hex(lr),
        "self_argument_address": gxtb_register_u64(frame, "x0"),
        "self_argument_address_hex": hex(gxtb_register_u64(frame, "x0")),
        "potential_argument_address": potential_argument,
        "potential_argument_address_hex": hex(potential_argument),
        "wfn_argument_address": wfn_argument,
        "wfn_argument_address_hex": hex(wfn_argument),
        "wfn_entry": gxtb_wfn_snapshot(wfn_argument),
        "register_values_entry": gxtb_register_snapshot(frame),
        "potential_entry_views": gxtb_potential_views(potential_argument),
    }}
    gxtb_scalar_writer_contexts[writer_name] = context
    ret_bp = target.BreakpointCreateByAddress(lr)
    ret_bp.SetOneShot(True)
    commands = lldb.SBStringList()
    commands.AppendString("script gxtb_scalar_writer_return(" + repr(writer_name) + ")")
    commands.AppendString("continue")
    ret_bp.SetCommandLineCommands(commands)

def gxtb_scalar_writer_return(writer_name):
    context = gxtb_scalar_writer_contexts.get(writer_name)
    gxtb_scalar_writer_contexts[writer_name] = None
    if context is None:
        return
    frame = process.GetSelectedThread().GetSelectedFrame()
    after_views = gxtb_potential_views(context["potential_argument_address"])
    record = dict(context)
    record["register_values_return"] = gxtb_register_snapshot(frame)
    record["potential_return_views"] = after_views
    record["potential_deltas"] = gxtb_view_deltas(
        context["potential_entry_views"], after_views
    )
    print("GXTB_SCALAR_WRITER_CHAIN " + json.dumps(record, sort_keys=True))

def gxtb_scalar_virtual_entry(writer_name, break_address, return_address, target_register, potential_register):
    global gxtb_scalar_sequence_index
    if gxtb_scalar_writer_counters[writer_name] >= capture_limit:
        gxtb_scalar_writer_contexts[writer_name] = None
        return
    frame = process.GetSelectedThread().GetSelectedFrame()
    gxtb_scalar_writer_counters[writer_name] += 1
    gxtb_scalar_sequence_index += 1
    potential_argument = gxtb_register_u64(frame, potential_register)
    wfn_argument = gxtb_register_u64(frame, "x3")
    target_address = gxtb_register_u64(frame, target_register)
    gxtb_scalar_writer_contexts[writer_name] = {{
        "sequence_index": gxtb_scalar_sequence_index,
        "kind": "writer",
        "writer": writer_name,
        "writer_call_index": gxtb_scalar_writer_counters[writer_name],
        "break_address": break_address,
        "break_address_hex": hex(break_address),
        "return_address": return_address,
        "return_address_hex": hex(return_address),
        "virtual_target_register": target_register,
        "virtual_target": gxtb_resolve_symbol(target_address),
        "potential_register": potential_register,
        "potential_argument_address": potential_argument,
        "potential_argument_address_hex": hex(potential_argument),
        "wfn_argument_address": wfn_argument,
        "wfn_argument_address_hex": hex(wfn_argument),
        "wfn_entry": gxtb_wfn_snapshot(wfn_argument),
        "register_values_entry": gxtb_register_snapshot(frame),
        "potential_entry_views": gxtb_potential_views(potential_argument),
    }}

def gxtb_scalar_virtual_return(writer_name):
    context = gxtb_scalar_writer_contexts.get(writer_name)
    gxtb_scalar_writer_contexts[writer_name] = None
    if context is None:
        return
    frame = process.GetSelectedThread().GetSelectedFrame()
    after_views = gxtb_potential_views(context["potential_argument_address"])
    record = dict(context)
    record["register_values_return"] = gxtb_register_snapshot(frame)
    record["potential_return_views"] = after_views
    record["potential_deltas"] = gxtb_view_deltas(
        context["potential_entry_views"], after_views
    )
    print("GXTB_SCALAR_WRITER_CHAIN " + json.dumps(record, sort_keys=True))

def gxtb_scalar_fock_boundary():
    global gxtb_scalar_sequence_index
    global gxtb_scalar_boundary_counter
    if gxtb_scalar_boundary_counter >= capture_limit:
        return
    frame = process.GetSelectedThread().GetSelectedFrame()
    gxtb_scalar_boundary_counter += 1
    gxtb_scalar_sequence_index += 1
    potential_argument = gxtb_register_u64(frame, "x2")
    record = {{
        "sequence_index": gxtb_scalar_sequence_index,
        "kind": "fock_boundary",
        "boundary": "add_pot_to_h1",
        "boundary_call_index": gxtb_scalar_boundary_counter,
        "break_address": fock_boundary_address,
        "break_address_hex": hex(fock_boundary_address),
        "register_values": gxtb_register_snapshot(frame),
        "potential_argument_address": potential_argument,
        "potential_argument_address_hex": hex(potential_argument),
        "potential_views": gxtb_potential_views(potential_argument),
    }}
    print("GXTB_SCALAR_WRITER_CHAIN " + json.dumps(record, sort_keys=True))
"""

    commands = [
        "breakpoint set --name main",
        f"settings set target.env-vars XTBPATH={_quote(xtb_share)} OMP_NUM_THREADS=1",
        f"run --gxtb --sp --molden 0.0{state_suffix} {_quote(xyz)}",
        "script exec(" + repr(script) + ")",
    ]
    breakpoint_id = 2
    for writer_name, address in writer_addresses.items():
        commands.extend(
            [
                f"breakpoint set --address {hex(address)}",
                f"breakpoint command add {breakpoint_id}",
                f"script gxtb_scalar_writer_entry({writer_name!r}, {hex(address)})",
                "continue",
                "DONE",
            ]
        )
        breakpoint_id += 1
    for metadata in virtual_calls:
        commands.extend(
            [
                f"breakpoint set --address {hex(metadata['call_address'])}",
                f"breakpoint command add {breakpoint_id}",
                (
                    "script gxtb_scalar_virtual_entry("
                    f"{metadata['name']!r}, {hex(metadata['call_address'])}, "
                    f"{hex(metadata['return_address'])}, {metadata['target_register']!r}, "
                    f"{metadata['potential_register']!r})"
                ),
                "continue",
                "DONE",
            ]
        )
        breakpoint_id += 1
        commands.extend(
            [
                f"breakpoint set --address {hex(metadata['return_address'])}",
                f"breakpoint command add {breakpoint_id}",
                f"script gxtb_scalar_virtual_return({metadata['name']!r})",
                "continue",
                "DONE",
            ]
        )
        breakpoint_id += 1
    commands.extend(
        [
            f"breakpoint set --address {hex(symbol_addresses['add_pot_to_h1'])}",
            f"breakpoint command add {breakpoint_id}",
            "script gxtb_scalar_fock_boundary()",
            "continue",
            "DONE",
            "continue",
            "quit",
        ]
    )
    return commands


def build_lldb_multicharge_charge_commands(
    *,
    charge_symbol_address: int,
    xtb_share: Path,
    xyz: Path,
    result_register: str,
    tag: str,
    double_count: int,
    descriptor_words: int,
    capture_limit: int,
) -> list[str]:
    """Build LLDB commands that capture multicharge qvec output state.

    ``get_charges`` passes the output charge vector descriptor in ``x3`` on
    ARM64, while ``get_eeqbc_charges`` passes it in ``x2``.  Capturing the
    descriptor before and after return shows whether the q-vSZP charge scalar
    comes directly from the multicharge EEQBC solve or from a later g-xTB router.
    """
    script = f"""
import json
import lldb
import math
import struct

charge_symbol_address = {hex(charge_symbol_address)}
descriptor_words = {descriptor_words}
double_count = {double_count}
capture_limit = {capture_limit}
result_register = "{result_register}"
record_tag = "{tag}"
register_names = ["x0", "x1", "x2", "x3", "x4", "x5", "x6", "x7"]
gxtb_multicharge_charge_counter = 0
gxtb_multicharge_charge_context = None

target = lldb.debugger.GetSelectedTarget()
process = target.GetProcess()

def gxtb_read_memory(address, size):
    if address == 0:
        return None
    err = lldb.SBError()
    data = process.ReadMemory(address, size, err)
    if not err.Success() or len(data) < size:
        return None
    return data

def gxtb_read_words(address, count):
    data = gxtb_read_memory(address, count * 8)
    if data is None:
        return []
    return [struct.unpack_from("<Q", data, idx * 8)[0] for idx in range(count)]

def gxtb_read_i32s(address, count):
    data = gxtb_read_memory(address, count * 4)
    if data is None:
        return []
    return [struct.unpack_from("<i", data, idx * 4)[0] for idx in range(count)]

def gxtb_read_doubles(address, count):
    data = gxtb_read_memory(address, count * 8)
    if data is None:
        return []
    values = []
    for idx in range(count):
        value = struct.unpack_from("<d", data, idx * 8)[0]
        values.append(value if math.isfinite(value) else None)
    return values

def gxtb_register_u64(frame, name):
    register = frame.FindRegister(name)
    if not register.IsValid():
        return 0
    return register.GetValueAsUnsigned()

def gxtb_register_words(frame):
    return {{
        name: {{
            "value": gxtb_register_u64(frame, name),
            "value_hex": hex(gxtb_register_u64(frame, name)),
        }}
        for name in register_names + ["sp", "fp", "lr", "pc"]
    }}

def gxtb_resolve_symbol(address):
    if address == 0:
        return None
    resolved = {{
        "address": address,
        "address_hex": hex(address),
    }}
    sbaddr = target.ResolveLoadAddress(address)
    symbol = sbaddr.GetSymbol()
    if symbol and symbol.IsValid():
        start = symbol.GetStartAddress().GetLoadAddress(target)
        resolved["symbol"] = symbol.GetName()
        resolved["symbol_start"] = start
        resolved["symbol_start_hex"] = hex(start)
        resolved["symbol_offset"] = address - start
    return resolved

def gxtb_descriptor_record(register_name, descriptor_address):
    words = gxtb_read_words(descriptor_address, descriptor_words)
    base = words[0] if words else 0
    extent_candidates = [
        word for word in words[1:] if isinstance(word, int) and 0 < word <= double_count
    ]
    values = gxtb_read_doubles(base, double_count) if base else []
    return {{
        "register": register_name,
        "descriptor_address": descriptor_address,
        "descriptor_address_hex": hex(descriptor_address),
        "header_words": words,
        "header_words_hex": [hex(word) for word in words],
        "base_address": base,
        "base_address_hex": hex(base) if base else None,
        "extent_candidates": extent_candidates,
        "first_doubles": values,
        "first_i32": gxtb_read_i32s(descriptor_address, min(descriptor_words * 2, 24)),
    }}

def gxtb_register_descriptor_records(frame):
    records = {{}}
    for register_name in register_names:
        records[register_name] = gxtb_descriptor_record(
            register_name, gxtb_register_u64(frame, register_name)
        )
    return records

def gxtb_multicharge_charge_entry():
    global gxtb_multicharge_charge_counter
    global gxtb_multicharge_charge_context
    if gxtb_multicharge_charge_counter >= capture_limit:
        gxtb_multicharge_charge_context = None
        return
    thread = process.GetSelectedThread()
    frame = thread.GetSelectedFrame()
    gxtb_multicharge_charge_counter += 1

    lr = gxtb_register_u64(frame, "lr")
    qvec_descriptor_address = gxtb_register_u64(frame, result_register)
    register_descriptors = gxtb_register_descriptor_records(frame)
    qvec_descriptor_pre = gxtb_descriptor_record(result_register, qvec_descriptor_address)
    gxtb_multicharge_charge_context = {{
        "call_index": gxtb_multicharge_charge_counter,
        "break_address": charge_symbol_address,
        "break_address_hex": hex(charge_symbol_address),
        "return_address": lr,
        "return_address_hex": hex(lr),
        "return_address_symbol": gxtb_resolve_symbol(lr),
        "result_register": result_register,
        "register_values_entry": gxtb_register_words(frame),
        "register_descriptors_pre": register_descriptors,
        "qvec_descriptor_address": qvec_descriptor_address,
        "qvec_descriptor_address_hex": hex(qvec_descriptor_address),
        "qvec_descriptor_pre": qvec_descriptor_pre,
        "qvec_values_pre": qvec_descriptor_pre.get("first_doubles") or [],
    }}

    ret_bp = target.BreakpointCreateByAddress(lr)
    ret_bp.SetOneShot(True)
    commands = lldb.SBStringList()
    commands.AppendString("script gxtb_multicharge_charge_return()")
    commands.AppendString("continue")
    ret_bp.SetCommandLineCommands(commands)

def gxtb_multicharge_charge_return():
    global gxtb_multicharge_charge_context
    context = gxtb_multicharge_charge_context
    gxtb_multicharge_charge_context = None
    if context is None:
        return
    thread = process.GetSelectedThread()
    frame = thread.GetSelectedFrame()
    qvec_descriptor_address = context.get("qvec_descriptor_address") or 0
    qvec_descriptor_post = gxtb_descriptor_record(result_register, qvec_descriptor_address)
    record = dict(context)
    record["register_values_return"] = gxtb_register_words(frame)
    record["qvec_descriptor_post"] = qvec_descriptor_post
    record["qvec_values_post"] = qvec_descriptor_post.get("first_doubles") or []
    print(record_tag + " " + json.dumps(record, sort_keys=True))
"""
    commands = [
        "breakpoint set --name main",
        f"settings set target.env-vars XTBPATH={_quote(xtb_share)} OMP_NUM_THREADS=1",
        f"run --gxtb --sp --molden 0.0 {_quote(xyz)}",
        "script exec(" + repr(script) + ")",
        f"breakpoint set --address {hex(charge_symbol_address)}",
        "breakpoint command add 2",
        "script gxtb_multicharge_charge_entry()",
        "continue",
        "DONE",
        "continue",
        "quit",
    ]
    return commands


def build_lldb_repulsion_energy_commands(
    *,
    symbol_address: int,
    xtb_share: Path,
    xyz: Path,
    energy_register: str,
    double_count: int,
    descriptor_words: int,
    capture_limit: int,
) -> list[str]:
    """Build LLDB commands that capture isolated g-xTB repulsion energy deltas.

    ``tblite_repulsion_gxtb::get_energy`` adds atomwise repulsion contributions
    into an existing SCF energy accumulator.  The accumulator is passed in
    ``x4`` on the current ARM64 parity binary, so post-return values are not
    isolated energies by themselves.  This probe records the descriptor payload
    at function entry and return and emits the per-atom difference.
    """
    script = f"""
import json
import lldb
import math
import struct

repulsion_energy_symbol_address = {hex(symbol_address)}
descriptor_words = {descriptor_words}
double_count = {double_count}
capture_limit = {capture_limit}
energy_register = "{energy_register}"
register_names = ["x0", "x1", "x2", "x3", "x4", "x5", "x6", "x7", "x28"]
cache_descriptor_offsets = {{
    "matrix": 0x00,
    "scaled_zeff": 0x58,
    "matvec": 0x98,
    "atomic_alpha": 0xd8,
    "atomic_alpha_derivative": 0x118,
}}
repulsion_descriptor_offsets = {{
    "rep_alpha": 0x18,
    "rep_zeff": 0x58,
    "rep_cn": 0x98,
    "rep_q": 0xd8,
    "pair_r_offset": 0x118,
    "pair_first_order": 0x178,
    "pair_second_order": 0x1d0,
    "pair_inverse_scale": 0x250,
}}
repulsion_scalar_offsets = {{
    "cutoff": 0x10,
    "primary_exponent": 0x170,
    "third_order": 0x228,
    "fourth_order": 0x230,
    "secondary_weight": 0x238,
    "secondary_alpha_scale": 0x240,
    "secondary_exponent": 0x248,
}}
gxtb_repulsion_energy_counter = 0
gxtb_repulsion_energy_context = None

target = lldb.debugger.GetSelectedTarget()
process = target.GetProcess()

def gxtb_read_memory(address, size):
    if address == 0:
        return None
    err = lldb.SBError()
    data = process.ReadMemory(address, size, err)
    if not err.Success() or len(data) < size:
        return None
    return data

def gxtb_read_words(address, count):
    data = gxtb_read_memory(address, count * 8)
    if data is None:
        return []
    return [struct.unpack_from("<Q", data, idx * 8)[0] for idx in range(count)]

def gxtb_read_u64(address):
    data = gxtb_read_memory(address, 8)
    if data is None:
        return 0
    return struct.unpack_from("<Q", data, 0)[0]

def gxtb_read_f64(address):
    data = gxtb_read_memory(address, 8)
    if data is None:
        return None
    value = struct.unpack_from("<d", data, 0)[0]
    return value if math.isfinite(value) else None

def gxtb_read_doubles(address, count):
    data = gxtb_read_memory(address, count * 8)
    if data is None:
        return []
    values = []
    for idx in range(count):
        value = struct.unpack_from("<d", data, idx * 8)[0]
        values.append(value if math.isfinite(value) else None)
    return values

def gxtb_register_u64(frame, name):
    register = frame.FindRegister(name)
    if not register.IsValid():
        return 0
    return register.GetValueAsUnsigned()

def gxtb_register_words(frame):
    return {{
        name: {{
            "value": gxtb_register_u64(frame, name),
            "value_hex": hex(gxtb_register_u64(frame, name)),
        }}
        for name in register_names + ["sp", "fp", "lr", "pc"]
    }}

def gxtb_resolve_symbol(address):
    if address == 0:
        return None
    resolved = {{
        "address": address,
        "address_hex": hex(address),
    }}
    sbaddr = target.ResolveLoadAddress(address)
    symbol = sbaddr.GetSymbol()
    if symbol and symbol.IsValid():
        start = symbol.GetStartAddress().GetLoadAddress(target)
        resolved["symbol"] = symbol.GetName()
        resolved["symbol_start"] = start
        resolved["symbol_start_hex"] = hex(start)
        resolved["symbol_offset"] = address - start
    return resolved

def gxtb_descriptor_record(register_name, descriptor_address):
    words = gxtb_read_words(descriptor_address, descriptor_words)
    base = words[0] if words else 0
    extent_candidates = [
        word for word in words[1:] if isinstance(word, int) and 0 < word <= double_count
    ]
    values = gxtb_read_doubles(base, double_count) if base else []
    return {{
        "register": register_name,
        "descriptor_address": descriptor_address,
        "descriptor_address_hex": hex(descriptor_address),
        "header_words": words,
        "header_words_hex": [hex(word) for word in words],
        "base_address": base,
        "base_address_hex": hex(base) if base else None,
        "extent_candidates": extent_candidates,
        "first_doubles": values,
    }}

def gxtb_cache_object_from_container(cache_container):
    if cache_container == 0:
        return 0
    return gxtb_read_u64(cache_container + 0x8)

def gxtb_cache_descriptors(cache_object):
    if cache_object == 0:
        return {{}}
    return {{
        name: gxtb_descriptor_record(f"cache_{{name}}", cache_object + offset)
        for name, offset in cache_descriptor_offsets.items()
    }}

def gxtb_cache_values(cache_descriptors, name):
    record = cache_descriptors.get(name) or {{}}
    return record.get("first_doubles") or []

def gxtb_repulsion_object_from_argument(argument_address):
    if argument_address == 0:
        return 0
    return gxtb_read_u64(argument_address)

def gxtb_repulsion_descriptors(repulsion_object):
    if repulsion_object == 0:
        return {{}}
    return {{
        name: gxtb_descriptor_record(f"repulsion_{{name}}", repulsion_object + offset)
        for name, offset in repulsion_descriptor_offsets.items()
    }}

def gxtb_repulsion_scalars(repulsion_object):
    if repulsion_object == 0:
        return {{}}
    return {{
        name: {{
            "offset": offset,
            "offset_hex": hex(offset),
            "value": gxtb_read_f64(repulsion_object + offset),
            "bits_hex": hex(gxtb_read_u64(repulsion_object + offset)),
        }}
        for name, offset in repulsion_scalar_offsets.items()
    }}

def gxtb_delta(pre_values, post_values):
    count = min(len(pre_values), len(post_values))
    delta = []
    for idx in range(count):
        pre = pre_values[idx]
        post = post_values[idx]
        if isinstance(pre, (int, float)) and isinstance(post, (int, float)):
            if math.isfinite(pre) and math.isfinite(post):
                delta.append(post - pre)
                continue
        delta.append(None)
    return delta

def gxtb_repulsion_energy_entry():
    global gxtb_repulsion_energy_counter
    global gxtb_repulsion_energy_context
    if gxtb_repulsion_energy_counter >= capture_limit:
        gxtb_repulsion_energy_context = None
        return
    thread = process.GetSelectedThread()
    frame = thread.GetSelectedFrame()
    gxtb_repulsion_energy_counter += 1

    lr = gxtb_register_u64(frame, "lr")
    repulsion_argument_address = gxtb_register_u64(frame, "x0")
    repulsion_object_address = gxtb_repulsion_object_from_argument(
        repulsion_argument_address
    )
    repulsion_descriptors_entry = gxtb_repulsion_descriptors(
        repulsion_object_address
    )
    repulsion_scalar_values = gxtb_repulsion_scalars(repulsion_object_address)
    cache_container_address = gxtb_register_u64(frame, "x2")
    cache_object_address = gxtb_cache_object_from_container(cache_container_address)
    cache_descriptors_entry = gxtb_cache_descriptors(cache_object_address)
    energy_descriptor_address = gxtb_register_u64(frame, energy_register)
    energy_descriptor_pre = gxtb_descriptor_record(
        energy_register, energy_descriptor_address
    )
    gxtb_repulsion_energy_context = {{
        "call_index": gxtb_repulsion_energy_counter,
        "break_address": repulsion_energy_symbol_address,
        "break_address_hex": hex(repulsion_energy_symbol_address),
        "return_address": lr,
        "return_address_hex": hex(lr),
        "return_address_symbol": gxtb_resolve_symbol(lr),
        "energy_register": energy_register,
        "cache_descriptor_offsets": cache_descriptor_offsets,
        "repulsion_descriptor_offsets": repulsion_descriptor_offsets,
        "repulsion_scalar_offsets": repulsion_scalar_offsets,
        "repulsion_argument_address": repulsion_argument_address,
        "repulsion_argument_address_hex": hex(repulsion_argument_address),
        "repulsion_object_address": repulsion_object_address,
        "repulsion_object_address_hex": hex(repulsion_object_address)
        if repulsion_object_address
        else None,
        "repulsion_descriptors_entry": repulsion_descriptors_entry,
        "repulsion_scalar_values": repulsion_scalar_values,
        "cache_container_address": cache_container_address,
        "cache_container_address_hex": hex(cache_container_address),
        "cache_object_address": cache_object_address,
        "cache_object_address_hex": hex(cache_object_address) if cache_object_address else None,
        "cache_descriptors_entry": cache_descriptors_entry,
        "register_values_entry": gxtb_register_words(frame),
        "energy_descriptor_address": energy_descriptor_address,
        "energy_descriptor_address_hex": hex(energy_descriptor_address),
        "energy_descriptor_pre": energy_descriptor_pre,
        "energy_values_pre": energy_descriptor_pre.get("first_doubles") or [],
    }}

    ret_bp = target.BreakpointCreateByAddress(lr)
    ret_bp.SetOneShot(True)
    commands = lldb.SBStringList()
    commands.AppendString("script gxtb_repulsion_energy_return()")
    commands.AppendString("continue")
    ret_bp.SetCommandLineCommands(commands)

def gxtb_repulsion_energy_return():
    global gxtb_repulsion_energy_context
    context = gxtb_repulsion_energy_context
    gxtb_repulsion_energy_context = None
    if context is None:
        return
    thread = process.GetSelectedThread()
    frame = thread.GetSelectedFrame()
    energy_descriptor_address = context.get("energy_descriptor_address") or 0
    energy_descriptor_post = gxtb_descriptor_record(
        energy_register, energy_descriptor_address
    )
    cache_descriptors_return = gxtb_cache_descriptors(
        context.get("cache_object_address") or 0
    )
    repulsion_descriptors_return = gxtb_repulsion_descriptors(
        context.get("repulsion_object_address") or 0
    )
    post_values = energy_descriptor_post.get("first_doubles") or []
    delta = gxtb_delta(context.get("energy_values_pre") or [], post_values)
    record = dict(context)
    record["register_values_return"] = gxtb_register_words(frame)
    record["cache_descriptors_return"] = cache_descriptors_return
    record["repulsion_descriptors_return"] = repulsion_descriptors_return
    record["matrix_post_values"] = gxtb_cache_values(cache_descriptors_return, "matrix")
    record["scaled_zeff_post_values"] = gxtb_cache_values(
        cache_descriptors_return, "scaled_zeff"
    )
    record["matvec_post_values"] = gxtb_cache_values(
        cache_descriptors_return, "matvec"
    )
    record["atomic_alpha_post_values"] = gxtb_cache_values(
        cache_descriptors_return, "atomic_alpha"
    )
    record["atomic_alpha_derivative_post_values"] = gxtb_cache_values(
        cache_descriptors_return, "atomic_alpha_derivative"
    )
    record["energy_descriptor_post"] = energy_descriptor_post
    record["energy_values_post"] = post_values
    record["atomwise_delta"] = delta
    record["atomwise_delta_sum"] = sum(value for value in delta if value is not None)
    print("GXTB_REPULSION_ENERGY " + json.dumps(record, sort_keys=True))
"""
    commands = [
        "breakpoint set --name main",
        f"settings set target.env-vars XTBPATH={_quote(xtb_share)} OMP_NUM_THREADS=1",
        f"run --gxtb --sp --molden 0.0 {_quote(xyz)}",
        "script exec(" + repr(script) + ")",
        f"breakpoint set --address {hex(symbol_address)}",
        "breakpoint command add 2",
        "script gxtb_repulsion_energy_entry()",
        "continue",
        "DONE",
        "continue",
        "quit",
    ]
    return commands


def build_lldb_repulsion_potential_commands(
    *,
    symbol_address: int,
    xtb_share: Path,
    xyz: Path,
    potential_register: str,
    double_count: int,
    descriptor_words: int,
    capture_limit: int,
) -> list[str]:
    """Build LLDB commands that capture isolated g-xTB repulsion potential deltas.

    ``tblite_repulsion_gxtb::get_potential`` adds an atom-resolved charge
    potential into ``potential_type%vat``.  The ARM64 parity binary passes the
    potential object in ``x4``; this probe records named descriptor candidates
    and a small descriptor scan because the gfortran derived-type padding is
    not part of the public ABI.
    """
    script = f"""
import json
import lldb
import math
import struct

repulsion_potential_symbol_address = {hex(symbol_address)}
descriptor_words = {descriptor_words}
double_count = {double_count}
capture_limit = {capture_limit}
potential_register = "{potential_register}"
register_names = ["x0", "x1", "x2", "x3", "x4", "x5", "x6", "x7"]
cache_descriptor_offsets = {{
    "matrix": 0x00,
    "scaled_zeff": 0x58,
    "matvec": 0x98,
    "atomic_alpha": 0xd8,
    "atomic_alpha_derivative": 0x118,
    "thirdorder_workspace": 0x2a0,
    "thirdorder_tau": 0x5d8,
}}
repulsion_descriptor_offsets = {{
    "rep_alpha": 0x18,
    "rep_zeff": 0x58,
    "rep_cn": 0x98,
    "rep_q": 0xd8,
    "pair_r_offset": 0x118,
    "pair_first_order": 0x178,
    "pair_second_order": 0x1d0,
    "pair_inverse_scale": 0x250,
}}
interaction_scalar_offsets = {{
    "kernel_strength": 0x1a0,
    "screening_exponent": 0x1a8,
    "constructor_range": 0x1b0,
}}
potential_descriptor_offsets = {{
    "vat": 0x08,
    "vsh": 0x60,
    "vao": 0xb8,
    "vdp": 0x110,
    "vqp": 0x168,
    "dvatdr": 0x1c0,
    "dvatdL": 0x218,
    "dvshdr": 0x270,
    "dvshdL": 0x2c8,
}}
wfn_descriptor_offsets = {{
    "n0at": 0x60,
    "n0sh": 0xa0,
    "qat": 0x270,
    "qsh": 0x2c8,
}}
potential_scan_offsets = list(range(0x00, 0x380, 0x8))
wfn_scan_offsets = list(range(0x00, 0x420, 0x8))
gxtb_repulsion_potential_counter = 0
gxtb_repulsion_potential_context = None

target = lldb.debugger.GetSelectedTarget()
process = target.GetProcess()

def gxtb_read_memory(address, size):
    if address == 0:
        return None
    err = lldb.SBError()
    data = process.ReadMemory(address, size, err)
    if not err.Success() or len(data) < size:
        return None
    return data

def gxtb_read_words(address, count):
    data = gxtb_read_memory(address, count * 8)
    if data is None:
        return []
    return [struct.unpack_from("<Q", data, idx * 8)[0] for idx in range(count)]

def gxtb_read_u64(address):
    data = gxtb_read_memory(address, 8)
    if data is None:
        return 0
    return struct.unpack_from("<Q", data, 0)[0]

def gxtb_read_f64(address):
    data = gxtb_read_memory(address, 8)
    if data is None:
        return None
    value = struct.unpack_from("<d", data, 0)[0]
    return value if math.isfinite(value) else None

def gxtb_read_doubles(address, count):
    data = gxtb_read_memory(address, count * 8)
    if data is None:
        return []
    values = []
    for idx in range(count):
        value = struct.unpack_from("<d", data, idx * 8)[0]
        values.append(value if math.isfinite(value) else None)
    return values

def gxtb_register_u64(frame, name):
    register = frame.FindRegister(name)
    if not register.IsValid():
        return 0
    return register.GetValueAsUnsigned()

def gxtb_register_words(frame):
    return {{
        name: {{
            "value": gxtb_register_u64(frame, name),
            "value_hex": hex(gxtb_register_u64(frame, name)),
        }}
        for name in register_names + ["sp", "fp", "lr", "pc"]
    }}

def gxtb_resolve_symbol(address):
    if address == 0:
        return None
    resolved = {{
        "address": address,
        "address_hex": hex(address),
    }}
    sbaddr = target.ResolveLoadAddress(address)
    symbol = sbaddr.GetSymbol()
    if symbol and symbol.IsValid():
        start = symbol.GetStartAddress().GetLoadAddress(target)
        resolved["symbol"] = symbol.GetName()
        resolved["symbol_start"] = start
        resolved["symbol_start_hex"] = hex(start)
        resolved["symbol_offset"] = address - start
    return resolved

def gxtb_descriptor_base(words):
    candidate_base_words = []
    for idx in [0, 5, 8, 10]:
        if idx >= len(words):
            continue
        value = words[idx]
        if not isinstance(value, int) or value <= 0x10000:
            continue
        readable = gxtb_read_memory(value, 8) is not None
        candidate_base_words.append({{
            "word_index": idx,
            "value": value,
            "value_hex": hex(value),
            "readable": readable,
        }})
        if readable:
            return value, idx, candidate_base_words
    if words:
        return words[0], 0, candidate_base_words
    return 0, None, candidate_base_words

def gxtb_descriptor_record(name, descriptor_address):
    words = gxtb_read_words(descriptor_address, descriptor_words)
    base, base_word_index, candidate_base_words = gxtb_descriptor_base(words)
    extent_candidates = [
        word for word in words[1:] if isinstance(word, int) and 0 < word <= double_count
    ]
    values = gxtb_read_doubles(base, double_count) if base else []
    return {{
        "name": name,
        "descriptor_address": descriptor_address,
        "descriptor_address_hex": hex(descriptor_address),
        "header_words": words,
        "header_words_hex": [hex(word) for word in words],
        "base_address": base,
        "base_address_hex": hex(base) if base else None,
        "base_word_index": base_word_index,
        "candidate_base_words": candidate_base_words,
        "extent_candidates": extent_candidates,
        "first_doubles": values,
    }}

def gxtb_cache_object_from_container(cache_container):
    if cache_container == 0:
        return 0
    return gxtb_read_u64(cache_container + 0x8)

def gxtb_cache_descriptors(cache_object):
    if cache_object == 0:
        return {{}}
    return {{
        name: gxtb_descriptor_record(f"cache_{{name}}", cache_object + offset)
        for name, offset in cache_descriptor_offsets.items()
    }}

def gxtb_cache_values(cache_descriptors, name):
    record = cache_descriptors.get(name) or {{}}
    return record.get("first_doubles") or []

def gxtb_repulsion_object_from_argument(argument_address):
    if argument_address == 0:
        return 0
    return gxtb_read_u64(argument_address)

def gxtb_repulsion_descriptors(repulsion_object):
    if repulsion_object == 0:
        return {{}}
    return {{
        name: gxtb_descriptor_record(f"repulsion_{{name}}", repulsion_object + offset)
        for name, offset in repulsion_descriptor_offsets.items()
    }}

def gxtb_interaction_scalars(interaction_object):
    if interaction_object == 0:
        return {{}}
    return {{
        name: gxtb_read_f64(interaction_object + offset)
        for name, offset in interaction_scalar_offsets.items()
    }}

def gxtb_potential_descriptors(potential_object):
    if potential_object == 0:
        return {{}}
    return {{
        name: gxtb_descriptor_record(f"potential_{{name}}", potential_object + offset)
        for name, offset in potential_descriptor_offsets.items()
    }}

def gxtb_potential_scan(potential_object):
    if potential_object == 0:
        return {{}}
    records = {{}}
    for offset in potential_scan_offsets:
        record = gxtb_descriptor_record(f"potential_plus_{{hex(offset)}}", potential_object + offset)
        values = record.get("first_doubles") or []
        extents = record.get("extent_candidates") or []
        if values or extents:
            records[hex(offset)] = record
    return records

def gxtb_wfn_descriptors(wfn_object):
    if wfn_object == 0:
        return {{}}
    return {{
        name: gxtb_descriptor_record(f"wfn_{{name}}", wfn_object + offset)
        for name, offset in wfn_descriptor_offsets.items()
    }}

def gxtb_wfn_scan(wfn_object):
    if wfn_object == 0:
        return {{}}
    records = {{}}
    for offset in wfn_scan_offsets:
        record = gxtb_descriptor_record(f"wfn_plus_{{hex(offset)}}", wfn_object + offset)
        values = record.get("first_doubles") or []
        extents = record.get("extent_candidates") or []
        if values or extents:
            records[hex(offset)] = record
    return records

def gxtb_delta(pre_values, post_values):
    count = max(len(pre_values), len(post_values))
    delta = []
    for idx in range(count):
        pre = pre_values[idx] if idx < len(pre_values) else 0.0
        post = post_values[idx] if idx < len(post_values) else None
        if isinstance(pre, (int, float)) and isinstance(post, (int, float)):
            if math.isfinite(pre) and math.isfinite(post):
                delta.append(post - pre)
                continue
        delta.append(None)
    return delta

def gxtb_descriptors_delta(pre, post):
    delta = {{}}
    for name, post_descriptor in post.items():
        pre_descriptor = pre.get(name) or {{}}
        delta[name] = gxtb_delta(
            pre_descriptor.get("first_doubles") or [],
            post_descriptor.get("first_doubles") or [],
        )
    return delta

def gxtb_repulsion_potential_entry():
    global gxtb_repulsion_potential_counter
    global gxtb_repulsion_potential_context
    if gxtb_repulsion_potential_counter >= capture_limit:
        gxtb_repulsion_potential_context = None
        return
    thread = process.GetSelectedThread()
    frame = thread.GetSelectedFrame()
    gxtb_repulsion_potential_counter += 1

    lr = gxtb_register_u64(frame, "lr")
    repulsion_argument_address = gxtb_register_u64(frame, "x0")
    repulsion_object_address = gxtb_repulsion_object_from_argument(
        repulsion_argument_address
    )
    cache_container_address = gxtb_register_u64(frame, "x2")
    cache_object_address = gxtb_cache_object_from_container(cache_container_address)
    wfn_argument_address = gxtb_register_u64(frame, "x3")
    wfn_descriptors_entry = gxtb_wfn_descriptors(wfn_argument_address)
    wfn_scan_entry = gxtb_wfn_scan(wfn_argument_address)
    potential_argument_address = gxtb_register_u64(frame, potential_register)
    potential_indirect_object_address = gxtb_read_u64(potential_argument_address)
    potential_descriptors_entry = gxtb_potential_descriptors(
        potential_argument_address
    )
    potential_indirect_descriptors_entry = gxtb_potential_descriptors(
        potential_indirect_object_address
    )
    potential_scan_entry = gxtb_potential_scan(potential_argument_address)
    potential_indirect_scan_entry = gxtb_potential_scan(
        potential_indirect_object_address
    )
    gxtb_repulsion_potential_context = {{
        "call_index": gxtb_repulsion_potential_counter,
        "break_address": repulsion_potential_symbol_address,
        "break_address_hex": hex(repulsion_potential_symbol_address),
        "return_address": lr,
        "return_address_hex": hex(lr),
        "return_address_symbol": gxtb_resolve_symbol(lr),
        "potential_register": potential_register,
        "cache_descriptor_offsets": cache_descriptor_offsets,
        "repulsion_descriptor_offsets": repulsion_descriptor_offsets,
        "potential_descriptor_offsets": potential_descriptor_offsets,
        "wfn_descriptor_offsets": wfn_descriptor_offsets,
        "repulsion_argument_address": repulsion_argument_address,
        "repulsion_argument_address_hex": hex(repulsion_argument_address),
        "repulsion_object_address": repulsion_object_address,
        "repulsion_object_address_hex": hex(repulsion_object_address)
        if repulsion_object_address
        else None,
        "repulsion_descriptors_entry": gxtb_repulsion_descriptors(
            repulsion_object_address
        ),
        "interaction_object_scan_entry": gxtb_potential_scan(
            repulsion_object_address
        ),
        "interaction_scalars_entry": gxtb_interaction_scalars(
            repulsion_object_address
        ),
        "cache_container_address": cache_container_address,
        "cache_container_address_hex": hex(cache_container_address),
        "cache_object_address": cache_object_address,
        "cache_object_address_hex": hex(cache_object_address) if cache_object_address else None,
        "cache_descriptors_entry": gxtb_cache_descriptors(cache_object_address),
        "wfn_argument_address": wfn_argument_address,
        "wfn_argument_address_hex": hex(wfn_argument_address),
        "wfn_descriptors_entry": wfn_descriptors_entry,
        "wfn_scan_entry": wfn_scan_entry,
        "potential_argument_address": potential_argument_address,
        "potential_argument_address_hex": hex(potential_argument_address),
        "potential_indirect_object_address": potential_indirect_object_address,
        "potential_indirect_object_address_hex": hex(potential_indirect_object_address)
        if potential_indirect_object_address
        else None,
        "potential_descriptors_entry": potential_descriptors_entry,
        "potential_indirect_descriptors_entry": potential_indirect_descriptors_entry,
        "potential_scan_entry": potential_scan_entry,
        "potential_indirect_scan_entry": potential_indirect_scan_entry,
        "register_values_entry": gxtb_register_words(frame),
    }}

    ret_bp = target.BreakpointCreateByAddress(lr)
    ret_bp.SetOneShot(True)
    commands = lldb.SBStringList()
    commands.AppendString("script gxtb_repulsion_potential_return()")
    commands.AppendString("continue")
    ret_bp.SetCommandLineCommands(commands)

def gxtb_repulsion_potential_return():
    global gxtb_repulsion_potential_context
    context = gxtb_repulsion_potential_context
    gxtb_repulsion_potential_context = None
    if context is None:
        return
    thread = process.GetSelectedThread()
    frame = thread.GetSelectedFrame()
    cache_descriptors_return = gxtb_cache_descriptors(
        context.get("cache_object_address") or 0
    )
    repulsion_descriptors_return = gxtb_repulsion_descriptors(
        context.get("repulsion_object_address") or 0
    )
    wfn_descriptors_return = gxtb_wfn_descriptors(
        context.get("wfn_argument_address") or 0
    )
    wfn_scan_return = gxtb_wfn_scan(
        context.get("wfn_argument_address") or 0
    )
    potential_descriptors_return = gxtb_potential_descriptors(
        context.get("potential_argument_address") or 0
    )
    potential_indirect_descriptors_return = gxtb_potential_descriptors(
        context.get("potential_indirect_object_address") or 0
    )
    potential_scan_return = gxtb_potential_scan(
        context.get("potential_argument_address") or 0
    )
    potential_indirect_scan_return = gxtb_potential_scan(
        context.get("potential_indirect_object_address") or 0
    )
    record = dict(context)
    record["register_values_return"] = gxtb_register_words(frame)
    record["cache_descriptors_return"] = cache_descriptors_return
    record["repulsion_descriptors_return"] = repulsion_descriptors_return
    record["interaction_object_scan_return"] = gxtb_potential_scan(
        context.get("repulsion_object_address") or 0
    )
    record["wfn_descriptors_return"] = wfn_descriptors_return
    record["wfn_scan_return"] = wfn_scan_return
    record["wfn_descriptor_deltas"] = gxtb_descriptors_delta(
        context.get("wfn_descriptors_entry") or {{}},
        wfn_descriptors_return,
    )
    record["wfn_scan_deltas"] = gxtb_descriptors_delta(
        context.get("wfn_scan_entry") or {{}},
        wfn_scan_return,
    )
    record["potential_descriptors_return"] = potential_descriptors_return
    record["potential_indirect_descriptors_return"] = potential_indirect_descriptors_return
    record["potential_descriptor_deltas"] = gxtb_descriptors_delta(
        context.get("potential_descriptors_entry") or {{}},
        potential_descriptors_return,
    )
    record["potential_indirect_descriptor_deltas"] = gxtb_descriptors_delta(
        context.get("potential_indirect_descriptors_entry") or {{}},
        potential_indirect_descriptors_return,
    )
    record["potential_scan_return"] = potential_scan_return
    record["potential_indirect_scan_return"] = potential_indirect_scan_return
    record["potential_scan_deltas"] = gxtb_descriptors_delta(
        context.get("potential_scan_entry") or {{}},
        potential_scan_return,
    )
    record["potential_indirect_scan_deltas"] = gxtb_descriptors_delta(
        context.get("potential_indirect_scan_entry") or {{}},
        potential_indirect_scan_return,
    )
    record["matrix_post_values"] = gxtb_cache_values(cache_descriptors_return, "matrix")
    record["scaled_zeff_post_values"] = gxtb_cache_values(
        cache_descriptors_return, "scaled_zeff"
    )
    record["matvec_post_values"] = gxtb_cache_values(
        cache_descriptors_return, "matvec"
    )
    record["atomic_alpha_post_values"] = gxtb_cache_values(
        cache_descriptors_return, "atomic_alpha"
    )
    record["atomic_alpha_derivative_post_values"] = gxtb_cache_values(
        cache_descriptors_return, "atomic_alpha_derivative"
    )
    print("GXTB_REPULSION_POTENTIAL " + json.dumps(record, sort_keys=True))
"""
    commands = [
        "breakpoint set --name main",
        f"settings set target.env-vars XTBPATH={_quote(xtb_share)} OMP_NUM_THREADS=1",
        f"run --gxtb --sp --molden 0.0 {_quote(xyz)}",
        "script exec(" + repr(script) + ")",
        f"breakpoint set --address {hex(symbol_address)}",
        "breakpoint command add 2",
        "script gxtb_repulsion_potential_entry()",
        "continue",
        "DONE",
        "continue",
        "quit",
    ]
    return commands


def build_lldb_acp_get_acp_commands(
    *,
    symbol_address: int,
    xtb_share: Path,
    xyz: Path,
    double_count: int,
    descriptor_words: int,
    capture_limit: int,
    output_offset: int,
    charge: int | None = None,
    unpaired: int | None = None,
) -> list[str]:
    """Build LLDB commands that capture isolated g-xTB ACP matrix additions.

    The ARM64 `tblite_acp_type::get_acp` entry keeps the ACP object in `x0`
    and the Hamiltonian/cache-like output container in `x6`.  Disassembly and
    the x64 decompile show the final DGEMM writes through a descriptor at
    `x6 + 0xb0`, so this probe records that descriptor before and after the
    subroutine and emits the post-minus-pre matrix payload.
    """
    state_flags = []
    if charge is not None:
        state_flags.extend(("--chrg", str(charge)))
    if unpaired is not None:
        state_flags.extend(("--uhf", str(unpaired)))
    state_suffix = " " + " ".join(state_flags) if state_flags else ""
    script = f"""
import json
import lldb
import math
import struct

acp_get_acp_symbol_address = {hex(symbol_address)}
descriptor_words = {max(descriptor_words, 14)}
double_count = {double_count}
capture_limit = {capture_limit}
output_offset = {output_offset}
register_names = ["x0", "x1", "x2", "x3", "x4", "x5", "x6", "x7"]
default_output_descriptor_name = "x6_plus_0xb0"
candidate_offsets = sorted(set([output_offset, 0xb0, 0xc0, 0xd0, 0xe0, 0xf0]))
gxtb_acp_get_acp_counter = 0
gxtb_acp_get_acp_context = None

target = lldb.debugger.GetSelectedTarget()
process = target.GetProcess()

def gxtb_read_memory(address, size):
    if address == 0:
        return None
    err = lldb.SBError()
    data = process.ReadMemory(address, size, err)
    if not err.Success() or len(data) < size:
        return None
    return data

def gxtb_read_words(address, count):
    data = gxtb_read_memory(address, count * 8)
    if data is None:
        return []
    return [struct.unpack_from("<Q", data, idx * 8)[0] for idx in range(count)]

def gxtb_read_i32s(address, count):
    data = gxtb_read_memory(address, count * 4)
    if data is None:
        return []
    return [struct.unpack_from("<i", data, idx * 4)[0] for idx in range(count)]

def gxtb_read_doubles(address, count):
    data = gxtb_read_memory(address, count * 8)
    if data is None:
        return []
    values = []
    for idx in range(count):
        value = struct.unpack_from("<d", data, idx * 8)[0]
        values.append(value if math.isfinite(value) else None)
    return values

def gxtb_register_u64(frame, name):
    register = frame.FindRegister(name)
    if not register.IsValid():
        return 0
    return register.GetValueAsUnsigned()

def gxtb_register_words(frame):
    return {{
        name: {{
            "value": gxtb_register_u64(frame, name),
            "value_hex": hex(gxtb_register_u64(frame, name)),
        }}
        for name in register_names + ["sp", "fp", "lr", "pc"]
    }}

def gxtb_resolve_symbol(address):
    if address == 0:
        return None
    resolved = {{
        "address": address,
        "address_hex": hex(address),
    }}
    sbaddr = target.ResolveLoadAddress(address)
    symbol = sbaddr.GetSymbol()
    if symbol and symbol.IsValid():
        start = symbol.GetStartAddress().GetLoadAddress(target)
        resolved["symbol"] = symbol.GetName()
        resolved["symbol_start"] = start
        resolved["symbol_start_hex"] = hex(start)
        resolved["symbol_offset"] = address - start
    return resolved

def gxtb_descriptor_base(words):
    candidate_base_words = []
    for idx in [0, 5, 8, 10]:
        if idx >= len(words):
            continue
        value = words[idx]
        if not isinstance(value, int) or value <= 0x10000:
            continue
        readable = gxtb_read_memory(value, 8) is not None
        candidate_base_words.append({{
            "word_index": idx,
            "value": value,
            "value_hex": hex(value),
            "readable": readable,
        }})
        if readable:
            return value, idx, candidate_base_words
    if words:
        return words[0], 0, candidate_base_words
    return 0, None, candidate_base_words

def gxtb_descriptor_shape(words):
    if len(words) < 5:
        return []
    rank = (words[3] >> 32) & 0xff
    if rank <= 0 or rank > 4 or len(words) < 5 + 3 * rank:
        return []
    shape = []
    expected_stride = 1
    for axis in range(rank):
        stride, lower, upper = words[5 + 3 * axis:8 + 3 * axis]
        extent = upper - lower + 1
        if extent <= 0 or stride != expected_stride:
            return []
        shape.append(extent)
        expected_stride *= extent
    return shape

def gxtb_descriptor_record(name, descriptor_address):
    words = gxtb_read_words(descriptor_address, descriptor_words)
    base, base_word_index, candidate_base_words = gxtb_descriptor_base(words)
    extent_candidates = [
        word for word in words[1:] if isinstance(word, int) and 0 < word <= double_count
    ]
    shape = gxtb_descriptor_shape(words)
    shaped_count = math.prod(shape) if shape else 0
    value_count = shaped_count if 0 < shaped_count <= double_count else double_count
    values = gxtb_read_doubles(base, value_count) if base else []
    return {{
        "name": name,
        "descriptor_address": descriptor_address,
        "descriptor_address_hex": hex(descriptor_address),
        "header_words": words,
        "header_words_hex": [hex(word) for word in words],
        "base_address": base,
        "base_address_hex": hex(base) if base else None,
        "base_word_index": base_word_index,
        "candidate_base_words": candidate_base_words,
        "extent_candidates": extent_candidates,
        "shape": shape,
        "value_count": value_count,
        "first_doubles": values,
    }}

def gxtb_register_descriptor_records(frame):
    records = {{}}
    for register_name in register_names:
        records[register_name] = gxtb_descriptor_record(
            register_name, gxtb_register_u64(frame, register_name)
        )
    return records

def gxtb_refresh_saved_descriptors(records):
    refreshed = {{}}
    for name, record in records.items():
        refreshed[name] = gxtb_descriptor_record(
            name, record.get("descriptor_address") or 0
        )
    return refreshed

def gxtb_output_descriptor_name(offset):
    if offset == 0xb0:
        return default_output_descriptor_name
    return f"x6_plus_{{hex(offset)}}"

def gxtb_output_candidate_descriptors(output_container):
    if output_container == 0:
        return {{}}
    return {{
        gxtb_output_descriptor_name(offset): gxtb_descriptor_record(
            gxtb_output_descriptor_name(offset), output_container + offset
        )
        for offset in candidate_offsets
    }}

def gxtb_delta(pre_values, post_values):
    count = max(len(pre_values), len(post_values))
    delta = []
    for idx in range(count):
        pre = pre_values[idx] if idx < len(pre_values) else 0.0
        post = post_values[idx] if idx < len(post_values) else None
        if isinstance(pre, (int, float)) and isinstance(post, (int, float)):
            if math.isfinite(pre) and math.isfinite(post):
                delta.append(post - pre)
                continue
        delta.append(None)
    return delta

def gxtb_descriptors_delta(pre, post):
    delta = {{}}
    for name, post_descriptor in post.items():
        pre_descriptor = pre.get(name) or {{}}
        delta[name] = gxtb_delta(
            pre_descriptor.get("first_doubles") or [],
            post_descriptor.get("first_doubles") or [],
        )
    return delta

def gxtb_acp_get_acp_entry():
    global gxtb_acp_get_acp_counter
    global gxtb_acp_get_acp_context
    if gxtb_acp_get_acp_counter >= capture_limit:
        gxtb_acp_get_acp_context = None
        return
    thread = process.GetSelectedThread()
    frame = thread.GetSelectedFrame()
    gxtb_acp_get_acp_counter += 1

    lr = gxtb_register_u64(frame, "lr")
    acp_object = gxtb_register_u64(frame, "x0")
    output_container = gxtb_register_u64(frame, "x6")
    output_descriptor_address = output_container + output_offset if output_container else 0
    output_descriptor_pre = gxtb_descriptor_record(
        gxtb_output_descriptor_name(output_offset), output_descriptor_address
    )
    candidate_descriptors_pre = gxtb_output_candidate_descriptors(output_container)
    gxtb_acp_get_acp_context = {{
        "call_index": gxtb_acp_get_acp_counter,
        "break_address": acp_get_acp_symbol_address,
        "break_address_hex": hex(acp_get_acp_symbol_address),
        "return_address": lr,
        "return_address_hex": hex(lr),
        "return_address_symbol": gxtb_resolve_symbol(lr),
        "output_offset": output_offset,
        "output_offset_hex": hex(output_offset),
        "output_descriptor_name": gxtb_output_descriptor_name(output_offset),
        "acp_object_address": acp_object,
        "acp_object_address_hex": hex(acp_object),
        "acp_object_i32_prefix": gxtb_read_i32s(acp_object, 16),
        "output_container_address": output_container,
        "output_container_address_hex": hex(output_container),
        "register_values_entry": gxtb_register_words(frame),
        "register_descriptors_entry": gxtb_register_descriptor_records(frame),
        "output_descriptor_address": output_descriptor_address,
        "output_descriptor_address_hex": hex(output_descriptor_address),
        "output_descriptor_pre": output_descriptor_pre,
        "output_values_pre": output_descriptor_pre.get("first_doubles") or [],
        "candidate_descriptors_pre": candidate_descriptors_pre,
    }}

    ret_bp = target.BreakpointCreateByAddress(lr)
    ret_bp.SetOneShot(True)
    commands = lldb.SBStringList()
    commands.AppendString("script gxtb_acp_get_acp_return()")
    commands.AppendString("continue")
    ret_bp.SetCommandLineCommands(commands)

def gxtb_acp_get_acp_return():
    global gxtb_acp_get_acp_context
    context = gxtb_acp_get_acp_context
    gxtb_acp_get_acp_context = None
    if context is None:
        return
    thread = process.GetSelectedThread()
    frame = thread.GetSelectedFrame()
    output_descriptor_address = context.get("output_descriptor_address") or 0
    output_descriptor_post = gxtb_descriptor_record(
        context.get("output_descriptor_name") or "x6_plus_output_offset",
        output_descriptor_address,
    )
    candidate_descriptors_post = gxtb_output_candidate_descriptors(
        context.get("output_container_address") or 0
    )
    post_values = output_descriptor_post.get("first_doubles") or []
    record = dict(context)
    record["register_values_return"] = gxtb_register_words(frame)
    record["register_descriptors_return"] = gxtb_register_descriptor_records(frame)
    record["saved_register_descriptors_return"] = gxtb_refresh_saved_descriptors(
        context.get("register_descriptors_entry") or {{}}
    )
    record["saved_register_descriptor_deltas"] = gxtb_descriptors_delta(
        context.get("register_descriptors_entry") or {{}},
        record["saved_register_descriptors_return"],
    )
    record["output_descriptor_post"] = output_descriptor_post
    record["output_values_post"] = post_values
    record["hamiltonian_delta"] = gxtb_delta(
        context.get("output_values_pre") or [], post_values
    )
    record["candidate_descriptors_post"] = candidate_descriptors_post
    record["candidate_hamiltonian_deltas"] = gxtb_descriptors_delta(
        context.get("candidate_descriptors_pre") or {{}},
        candidate_descriptors_post,
    )
    print("GXTB_ACP_GET_ACP " + json.dumps(record, sort_keys=True))
"""
    commands = [
        "breakpoint set --name main",
        f"settings set target.env-vars XTBPATH={_quote(xtb_share)} OMP_NUM_THREADS=1",
        f"run --gxtb --sp --molden 0.0{state_suffix} {_quote(xyz)}",
        "script exec(" + repr(script) + ")",
        f"breakpoint set --address {hex(symbol_address)}",
        "breakpoint command add 2",
        "script gxtb_acp_get_acp_entry()",
        "continue",
        "DONE",
        "continue",
        "quit",
    ]
    return commands


def build_lldb_mfx_get_kfock_commands(
    *,
    symbol_address: int,
    xtb_share: Path,
    xyz: Path,
    double_count: int,
    descriptor_words: int,
    capture_limit: int,
    stack_slots: int,
    cache_scan_bytes: int,
    internal_snapshot_addresses: list[int] | None = None,
    shell_scale_callsites: list[dict[str, Any]] | None = None,
    atom_hadamard_callsites: list[dict[str, Any]] | None = None,
    bo_scale_producer_snapshots: list[dict[str, Any]] | None = None,
    onsite_hadamard_callsites: list[dict[str, Any]] | None = None,
    charge: int | None = None,
    unpaired: int | None = None,
) -> list[str]:
    """Build LLDB commands that capture g-xTB exchange Fock descriptor deltas.

    The ARM64 binary exports ``tblite_exchange_fock::get_kfock`` but not the
    scalar ``get_gmulliken_0d`` helper. This first exchange probe records
    descriptor-shaped payloads for argument registers and their first
    indirection at entry/return. The resulting fixture identifies the real Fock
    output descriptor before production Rust depends on a hard-coded ABI guess.
    """
    internal_snapshot_addresses = list(internal_snapshot_addresses or [])
    shell_scale_callsites = list(shell_scale_callsites or [])
    atom_hadamard_callsites = list(atom_hadamard_callsites or [])
    bo_scale_producer_snapshots = list(bo_scale_producer_snapshots or [])
    onsite_hadamard_callsites = list(onsite_hadamard_callsites or [])
    state_flags = []
    if charge is not None:
        state_flags.extend(("--chrg", str(charge)))
    if unpaired is not None:
        state_flags.extend(("--uhf", str(unpaired)))
    state_suffix = " " + " ".join(state_flags) if state_flags else ""
    script = f"""
import json
import lldb
import math
import struct

mfx_get_kfock_symbol_address = {hex(symbol_address)}
mfx_get_kfock_internal_snapshot_addresses = {_hex_list_literal(internal_snapshot_addresses)}
mfx_get_kfock_shell_scale_callsites = {_mfx_get_kfock_shell_scale_callsites_literal(shell_scale_callsites)}
mfx_get_kfock_atom_hadamard_callsites = {_mfx_get_kfock_atom_hadamard_callsites_literal(atom_hadamard_callsites)}
mfx_get_kfock_bo_scale_producer_snapshots = {_mfx_get_kfock_bo_scale_producer_snapshots_literal(bo_scale_producer_snapshots)}
mfx_get_kfock_onsite_hadamard_callsites = {_mfx_get_kfock_onsite_hadamard_callsites_literal(onsite_hadamard_callsites)}
descriptor_words = {max(descriptor_words, 14)}
double_count = {double_count}
capture_limit = {capture_limit}
stack_slots = {stack_slots}
cache_scan_bytes = {cache_scan_bytes}
register_names = ["x0", "x1", "x2", "x3", "x4", "x5", "x6", "x7", "x28"]
cache_descriptor_offsets = {{
    "cache_ao_fock_0x3b0": 0x3b0,
    "cache_shell_fock_0x428": 0x428,
}}
gxtb_mfx_get_kfock_counter = 0
gxtb_mfx_get_kfock_context = None

target = lldb.debugger.GetSelectedTarget()
process = target.GetProcess()

def gxtb_read_memory(address, size):
    if address == 0:
        return None
    err = lldb.SBError()
    data = process.ReadMemory(address, size, err)
    if not err.Success() or len(data) < size:
        return None
    return data

def gxtb_read_words(address, count):
    data = gxtb_read_memory(address, count * 8)
    if data is None:
        return []
    return [struct.unpack_from("<Q", data, idx * 8)[0] for idx in range(count)]

def gxtb_read_u64(address):
    data = gxtb_read_memory(address, 8)
    if data is None:
        return 0
    return struct.unpack_from("<Q", data, 0)[0]

def gxtb_read_doubles(address, count):
    data = gxtb_read_memory(address, count * 8)
    if data is None:
        return []
    values = []
    for idx in range(count):
        value = struct.unpack_from("<d", data, idx * 8)[0]
        values.append(value if math.isfinite(value) else None)
    return values

def gxtb_register_u64(frame, name):
    register = frame.FindRegister(name)
    if not register.IsValid():
        return 0
    return register.GetValueAsUnsigned()

def gxtb_register_words(frame):
    return {{
        name: {{
            "value": gxtb_register_u64(frame, name),
            "value_hex": hex(gxtb_register_u64(frame, name)),
        }}
        for name in register_names + ["sp", "fp", "lr", "pc"]
    }}

def gxtb_resolve_symbol(address):
    if address == 0:
        return None
    resolved = {{
        "address": address,
        "address_hex": hex(address),
    }}
    sbaddr = target.ResolveLoadAddress(address)
    symbol = sbaddr.GetSymbol()
    if symbol and symbol.IsValid():
        start = symbol.GetStartAddress().GetLoadAddress(target)
        resolved["symbol"] = symbol.GetName()
        resolved["symbol_start"] = start
        resolved["symbol_start_hex"] = hex(start)
        resolved["symbol_offset"] = address - start
    return resolved

def gxtb_descriptor_base(words):
    candidate_base_words = []
    for idx in [0, 5, 8, 10]:
        if idx >= len(words):
            continue
        value = words[idx]
        if not isinstance(value, int) or value <= 0x10000:
            continue
        readable = gxtb_read_memory(value, 8) is not None
        candidate_base_words.append({{
            "word_index": idx,
            "value": value,
            "value_hex": hex(value),
            "readable": readable,
        }})
        if readable:
            return value, idx, candidate_base_words
    if words:
        return words[0], 0, candidate_base_words
    return 0, None, candidate_base_words

def gxtb_signed_i64(value):
    return value - (1 << 64) if value >= (1 << 63) else value

def gxtb_descriptor_layout(words):
    if len(words) < 5:
        return None
    dtype_word = words[3]
    rank = (dtype_word >> 32) & 0xff
    type_code = (dtype_word >> 40) & 0xff
    raw_dim_words = words[5:]
    triplet_word_count = min(len(raw_dim_words) // 3, rank) * 3
    dimension_triplets = [
        raw_dim_words[index : index + 3]
        for index in range(0, triplet_word_count, 3)
    ]
    return {{
        "base_address_hex": hex(words[0]),
        "signed_offset": gxtb_signed_i64(words[1]),
        "element_length": words[2],
        "dtype_word": dtype_word,
        "span": words[4],
        "rank": rank,
        "type_code": type_code,
        "dimension_triplets": dimension_triplets,
        "trailing_words": raw_dim_words[triplet_word_count:],
    }}

def gxtb_descriptor_shape(words):
    if len(words) < 5:
        return []
    rank = (words[3] >> 32) & 0xff
    if rank <= 0 or rank > 4 or len(words) < 5 + 3 * rank:
        return []
    shape = []
    expected_stride = 1
    for axis in range(rank):
        stride, lower, upper = words[5 + 3 * axis:8 + 3 * axis]
        extent = upper - lower + 1
        if extent <= 0 or stride != expected_stride:
            return []
        shape.append(extent)
        expected_stride *= extent
    return shape

def gxtb_descriptor_record(name, descriptor_address):
    words = gxtb_read_words(descriptor_address, descriptor_words)
    base, base_word_index, candidate_base_words = gxtb_descriptor_base(words)
    extent_candidates = [
        word for word in words[1:] if isinstance(word, int) and 0 < word <= double_count
    ]
    shape = gxtb_descriptor_shape(words)
    shaped_count = math.prod(shape) if shape else 0
    value_count = shaped_count if 0 < shaped_count <= 2 * double_count else double_count
    values = gxtb_read_doubles(base, value_count) if base else []
    record = {{
        "name": name,
        "descriptor_address": descriptor_address,
        "descriptor_address_hex": hex(descriptor_address),
        "header_words": words,
        "header_words_hex": [hex(word) for word in words],
        "base_address": base,
        "base_address_hex": hex(base) if base else None,
        "base_word_index": base_word_index,
        "candidate_base_words": candidate_base_words,
        "extent_candidates": extent_candidates,
        "shape": shape,
        "value_count": value_count,
        "first_doubles": values,
    }}
    record["layout"] = gxtb_descriptor_layout(words)
    return record

def gxtb_register_addresses(frame):
    return {{name: gxtb_register_u64(frame, name) for name in register_names}}

def gxtb_register_descriptors(addresses):
    return {{
        name: gxtb_descriptor_record(name, address)
        for name, address in addresses.items()
    }}

def gxtb_indirect_descriptors(addresses):
    records = {{}}
    for name, address in addresses.items():
        indirect = gxtb_read_u64(address)
        records[f"{{name}}_indirect"] = gxtb_descriptor_record(
            f"{{name}}_indirect", indirect
        )
    return records

def gxtb_stack_slots(frame):
    sp = gxtb_register_u64(frame, "sp")
    slots = {{}}
    for idx in range(stack_slots):
        slot_address = sp + idx * 8
        value = gxtb_read_u64(slot_address)
        slots[f"sp_plus_{{idx * 8:#x}}"] = {{
            "slot_index": idx,
            "slot_address": slot_address,
            "slot_address_hex": hex(slot_address),
            "value": value,
            "value_hex": hex(value),
        }}
    return slots

def gxtb_stack_descriptors(slots):
    return {{
        name: gxtb_descriptor_record(name, slot["value"])
        for name, slot in slots.items()
        if slot.get("value")
    }}

def gxtb_shell_hadamard_argument_descriptors(addresses):
    argument_registers = [
        ("arg1_extent_x0", "x0"),
        ("arg2_target_x1", "x1"),
        ("arg3_source_x2", "x2"),
        ("arg4_shell_scale_x3", "x3"),
        ("arg5_source_x4", "x4"),
        ("arg6_literal_or_slot_x5", "x5"),
    ]
    return {{
        name: gxtb_descriptor_record(name, addresses.get(register, 0))
        for name, register in argument_registers
    }}

def gxtb_cache_descriptors(cache_address):
    records = {{}}
    for name, offset in cache_descriptor_offsets.items():
        records[name] = gxtb_descriptor_record(name, cache_address + offset)
    return records

def gxtb_descriptor_has_payload(record):
    if record.get("base_word_index") is None:
        return False
    if not record.get("candidate_base_words"):
        return False
    if record.get("extent_candidates"):
        return True
    for value in record.get("first_doubles") or []:
        if isinstance(value, (int, float)) and math.isfinite(value) and abs(value) > 1.0e-300:
            return True
    return False

def gxtb_cache_scan_descriptors(cache_address):
    records = {{}}
    for offset in range(0, cache_scan_bytes, 8):
        name = f"cache_plus_{{offset:#x}}"
        record = gxtb_descriptor_record(name, cache_address + offset)
        if gxtb_descriptor_has_payload(record):
            record["offset"] = offset
            record["offset_hex"] = hex(offset)
            records[name] = record
    return records

def gxtb_delta(pre_values, post_values):
    count = max(len(pre_values), len(post_values))
    delta = []
    for idx in range(count):
        pre = pre_values[idx] if idx < len(pre_values) else 0.0
        post = post_values[idx] if idx < len(post_values) else None
        if isinstance(pre, (int, float)) and isinstance(post, (int, float)):
            if math.isfinite(pre) and math.isfinite(post):
                delta.append(post - pre)
                continue
        delta.append(None)
    return delta

def gxtb_descriptors_delta(pre, post):
    delta = {{}}
    for name, post_descriptor in post.items():
        pre_descriptor = pre.get(name) or {{}}
        delta[name] = gxtb_delta(
            pre_descriptor.get("first_doubles") or [],
            post_descriptor.get("first_doubles") or [],
        )
    return delta

def gxtb_mfx_get_kfock_entry():
    global gxtb_mfx_get_kfock_counter
    global gxtb_mfx_get_kfock_context
    if gxtb_mfx_get_kfock_counter >= capture_limit:
        gxtb_mfx_get_kfock_context = None
        return
    thread = process.GetSelectedThread()
    frame = thread.GetSelectedFrame()
    gxtb_mfx_get_kfock_counter += 1

    lr = gxtb_register_u64(frame, "lr")
    addresses = gxtb_register_addresses(frame)
    register_descriptors = gxtb_register_descriptors(addresses)
    indirect_descriptors = gxtb_indirect_descriptors(addresses)
    stack_values = gxtb_stack_slots(frame)
    stack_descriptors = gxtb_stack_descriptors(stack_values)
    cache_address = addresses.get("x2", 0)
    cache_descriptors = gxtb_cache_descriptors(cache_address)
    cache_scan_descriptors = gxtb_cache_scan_descriptors(cache_address)
    gxtb_mfx_get_kfock_context = {{
        "call_index": gxtb_mfx_get_kfock_counter,
        "break_address": mfx_get_kfock_symbol_address,
        "break_address_hex": hex(mfx_get_kfock_symbol_address),
        "return_address": lr,
        "return_address_hex": hex(lr),
        "return_address_symbol": gxtb_resolve_symbol(lr),
        "register_addresses": addresses,
        "register_addresses_hex": {{name: hex(value) for name, value in addresses.items()}},
        "register_values_entry": gxtb_register_words(frame),
        "register_descriptors_entry": register_descriptors,
        "indirect_descriptors_entry": indirect_descriptors,
        "stack_values_entry": stack_values,
        "stack_descriptors_entry": stack_descriptors,
        "cache_address": cache_address,
        "cache_address_hex": hex(cache_address),
        "cache_descriptors_entry": cache_descriptors,
        "cache_scan_descriptors_entry": cache_scan_descriptors,
        "internal_snapshots": [],
        "shell_scale_callsite_snapshots": [],
        "atom_hadamard_callsite_snapshots": [],
        "bo_scale_producer_snapshots": [],
        "onsite_hadamard_callsite_snapshots": [],
    }}

    ret_bp = target.BreakpointCreateByAddress(lr)
    ret_bp.SetOneShot(True)
    commands = lldb.SBStringList()
    commands.AppendString("script gxtb_mfx_get_kfock_return()")
    commands.AppendString("continue")
    ret_bp.SetCommandLineCommands(commands)

def gxtb_mfx_get_kfock_internal_snapshot(snapshot_address):
    global gxtb_mfx_get_kfock_context
    context = gxtb_mfx_get_kfock_context
    if context is None:
        return
    thread = process.GetSelectedThread()
    frame = thread.GetSelectedFrame()
    addresses = gxtb_register_addresses(frame)
    register_descriptors = gxtb_register_descriptors(addresses)
    indirect_descriptors = gxtb_indirect_descriptors(addresses)
    stack_values = gxtb_stack_slots(frame)
    stack_descriptors = gxtb_stack_descriptors(stack_values)
    cache_address = context.get("cache_address") or 0
    cache_descriptors = gxtb_cache_descriptors(cache_address)
    cache_scan_descriptors = gxtb_cache_scan_descriptors(cache_address)
    record = {{
        "snapshot_address": snapshot_address,
        "snapshot_address_hex": hex(snapshot_address),
        "snapshot_address_symbol": gxtb_resolve_symbol(snapshot_address),
        "register_addresses": addresses,
        "register_addresses_hex": {{name: hex(value) for name, value in addresses.items()}},
        "register_values": gxtb_register_words(frame),
        "register_descriptors": register_descriptors,
        "indirect_descriptors": indirect_descriptors,
        "stack_values": stack_values,
        "stack_descriptors": stack_descriptors,
        "cache_descriptors": cache_descriptors,
        "cache_scan_descriptors": cache_scan_descriptors,
        "cache_descriptor_deltas_from_entry": gxtb_descriptors_delta(
            context.get("cache_descriptors_entry") or {{}},
            cache_descriptors,
        ),
        "cache_scan_descriptor_deltas_from_entry": gxtb_descriptors_delta(
            context.get("cache_scan_descriptors_entry") or {{}},
            cache_scan_descriptors,
        ),
    }}
    context.setdefault("internal_snapshots", []).append(record)

def gxtb_mfx_get_kfock_shell_scale_callsite(cluster, snapshot_address):
    global gxtb_mfx_get_kfock_context
    context = gxtb_mfx_get_kfock_context
    if context is None:
        return
    thread = process.GetSelectedThread()
    frame = thread.GetSelectedFrame()
    addresses = gxtb_register_addresses(frame)
    argument_descriptors = gxtb_shell_hadamard_argument_descriptors(addresses)
    stack_values = gxtb_stack_slots(frame)
    record = {{
        "cluster": cluster,
        "object_slot": "ShellPairScaleDescriptor",
        "snapshot_address": snapshot_address,
        "snapshot_address_hex": hex(snapshot_address),
        "snapshot_address_symbol": gxtb_resolve_symbol(snapshot_address),
        "register_addresses": addresses,
        "register_addresses_hex": {{name: hex(value) for name, value in addresses.items()}},
        "register_values": gxtb_register_words(frame),
        "argument_descriptors": argument_descriptors,
        "shell_scale_arg4_register": "x3",
        "shell_scale_arg4_descriptor": argument_descriptors.get("arg4_shell_scale_x3"),
        "source_arg5_register": "x4",
        "source_arg5_descriptor": argument_descriptors.get("arg5_source_x4"),
        "literal_arg6_register": "x5",
        "stack_values": stack_values,
    }}
    context.setdefault("shell_scale_callsite_snapshots", []).append(record)

def gxtb_mfx_get_kfock_atom_hadamard_record(
    cluster, snapshot_address, phase, callsite_address
):
    global gxtb_mfx_get_kfock_context
    context = gxtb_mfx_get_kfock_context
    if context is None:
        return
    thread = process.GetSelectedThread()
    frame = thread.GetSelectedFrame()
    addresses = gxtb_register_addresses(frame)
    register_descriptors = gxtb_register_descriptors(addresses)
    stack_values = gxtb_stack_slots(frame)
    stack_descriptors = gxtb_stack_descriptors(stack_values)
    record = {{
        "cluster": cluster,
        "phase": phase,
        "callsite_address": callsite_address,
        "callsite_address_hex": hex(callsite_address),
        "snapshot_address": snapshot_address,
        "snapshot_address_hex": hex(snapshot_address),
        "snapshot_address_symbol": gxtb_resolve_symbol(snapshot_address),
        "register_addresses": addresses,
        "register_addresses_hex": {{name: hex(value) for name, value in addresses.items()}},
        "register_values": gxtb_register_words(frame),
        "register_descriptors": register_descriptors,
        "stack_values": stack_values,
        "stack_descriptors": stack_descriptors,
        "source_register": "x7",
        "source_descriptor": register_descriptors.get("x7"),
        "scale_register": "x6",
        "scale_descriptor": register_descriptors.get("x6"),
        "target_stack_descriptor": stack_descriptors.get("sp_plus_0x0"),
    }}
    context.setdefault("atom_hadamard_callsite_snapshots", []).append(record)

def gxtb_mfx_get_kfock_atom_hadamard_callsite(cluster, snapshot_address):
    gxtb_mfx_get_kfock_atom_hadamard_record(
        cluster, snapshot_address, "before", snapshot_address
    )

def gxtb_mfx_get_kfock_atom_hadamard_after_callsite(
    cluster, callsite_address, snapshot_address
):
    gxtb_mfx_get_kfock_atom_hadamard_record(
        cluster, snapshot_address, "after", callsite_address
    )

def gxtb_mfx_get_kfock_bo_scale_producer_snapshot(
    cluster, label, object_slot, snapshot_address
):
    global gxtb_mfx_get_kfock_context
    context = gxtb_mfx_get_kfock_context
    if context is None:
        return
    thread = process.GetSelectedThread()
    frame = thread.GetSelectedFrame()
    addresses = gxtb_register_addresses(frame)
    register_descriptors = gxtb_register_descriptors(addresses)
    stack_values = gxtb_stack_slots(frame)
    stack_descriptors = gxtb_stack_descriptors(stack_values)
    cache_address = context.get("cache_address") or 0
    cache_descriptors = gxtb_cache_descriptors(cache_address)
    cache_scan_descriptors = gxtb_cache_scan_descriptors(cache_address)
    record = {{
        "cluster": cluster,
        "label": label,
        "object_slot": object_slot,
        "snapshot_address": snapshot_address,
        "snapshot_address_hex": hex(snapshot_address),
        "snapshot_address_symbol": gxtb_resolve_symbol(snapshot_address),
        "register_addresses": addresses,
        "register_addresses_hex": {{name: hex(value) for name, value in addresses.items()}},
        "register_values": gxtb_register_words(frame),
        "register_descriptors": register_descriptors,
        "stack_values": stack_values,
        "stack_descriptors": stack_descriptors,
        "cache_descriptors": cache_descriptors,
        "cache_scan_descriptors": cache_scan_descriptors,
        "cache_descriptor_deltas_from_entry": gxtb_descriptors_delta(
            context.get("cache_descriptors_entry") or {{}},
            cache_descriptors,
        ),
        "cache_scan_descriptor_deltas_from_entry": gxtb_descriptors_delta(
            context.get("cache_scan_descriptors_entry") or {{}},
            cache_scan_descriptors,
        ),
    }}
    context.setdefault("bo_scale_producer_snapshots", []).append(record)

def gxtb_mfx_get_kfock_onsite_hadamard_record(
    cluster, helper, snapshot_address, phase, callsite_address
):
    global gxtb_mfx_get_kfock_context
    context = gxtb_mfx_get_kfock_context
    if context is None:
        return
    thread = process.GetSelectedThread()
    frame = thread.GetSelectedFrame()
    addresses = gxtb_register_addresses(frame)
    register_descriptors = gxtb_register_descriptors(addresses)
    stack_values = gxtb_stack_slots(frame)
    stack_descriptors = gxtb_stack_descriptors(stack_values)
    record = {{
        "cluster": cluster,
        "helper": helper,
        "phase": phase,
        "callsite_address": callsite_address,
        "callsite_address_hex": hex(callsite_address),
        "snapshot_address": snapshot_address,
        "snapshot_address_hex": hex(snapshot_address),
        "snapshot_address_symbol": gxtb_resolve_symbol(snapshot_address),
        "register_addresses": addresses,
        "register_addresses_hex": {{name: hex(value) for name, value in addresses.items()}},
        "register_values": gxtb_register_words(frame),
        "register_descriptors": register_descriptors,
        "stack_values": stack_values,
        "stack_descriptors": stack_descriptors,
        "source_register": "x7",
        "source_descriptor": register_descriptors.get("x7"),
        "scale_register": "x6",
        "scale_descriptor": register_descriptors.get("x6"),
        "secondary_register": "x6",
        "secondary_descriptor": register_descriptors.get("x6"),
        "target_stack_descriptor": stack_descriptors.get("sp_plus_0x0"),
    }}
    context.setdefault("onsite_hadamard_callsite_snapshots", []).append(record)

def gxtb_mfx_get_kfock_onsite_hadamard_callsite(cluster, helper, snapshot_address):
    gxtb_mfx_get_kfock_onsite_hadamard_record(
        cluster, helper, snapshot_address, "before", snapshot_address
    )

def gxtb_mfx_get_kfock_onsite_hadamard_after_callsite(
    cluster, helper, callsite_address, snapshot_address
):
    gxtb_mfx_get_kfock_onsite_hadamard_record(
        cluster, helper, snapshot_address, "after", callsite_address
    )

def gxtb_mfx_get_kfock_return():
    global gxtb_mfx_get_kfock_context
    context = gxtb_mfx_get_kfock_context
    gxtb_mfx_get_kfock_context = None
    if context is None:
        return
    thread = process.GetSelectedThread()
    frame = thread.GetSelectedFrame()
    addresses = context.get("register_addresses") or {{}}
    register_descriptors_return = gxtb_register_descriptors(addresses)
    indirect_descriptors_return = gxtb_indirect_descriptors(addresses)
    stack_values_return = gxtb_stack_slots(frame)
    stack_descriptors_return = gxtb_stack_descriptors(context.get("stack_values_entry") or {{}})
    cache_descriptors_return = gxtb_cache_descriptors(context.get("cache_address") or 0)
    cache_scan_descriptors_return = gxtb_cache_scan_descriptors(context.get("cache_address") or 0)
    record = dict(context)
    record["register_values_return"] = gxtb_register_words(frame)
    record["register_descriptors_return"] = register_descriptors_return
    record["indirect_descriptors_return"] = indirect_descriptors_return
    record["stack_values_return"] = stack_values_return
    record["stack_descriptors_return"] = stack_descriptors_return
    record["cache_descriptors_return"] = cache_descriptors_return
    record["cache_scan_descriptors_return"] = cache_scan_descriptors_return
    record["fock_descriptor_deltas"] = gxtb_descriptors_delta(
        context.get("register_descriptors_entry") or {{}},
        register_descriptors_return,
    )
    record["indirect_descriptor_deltas"] = gxtb_descriptors_delta(
        context.get("indirect_descriptors_entry") or {{}},
        indirect_descriptors_return,
    )
    record["stack_descriptor_deltas"] = gxtb_descriptors_delta(
        context.get("stack_descriptors_entry") or {{}},
        stack_descriptors_return,
    )
    record["cache_descriptor_deltas"] = gxtb_descriptors_delta(
        context.get("cache_descriptors_entry") or {{}},
        cache_descriptors_return,
    )
    record["cache_scan_descriptor_deltas"] = gxtb_descriptors_delta(
        context.get("cache_scan_descriptors_entry") or {{}},
        cache_scan_descriptors_return,
    )
    print("GXTB_MFX_GET_KFOCK " + json.dumps(record, sort_keys=True))
"""
    next_breakpoint_id = 3
    shell_scale_callsite_breakpoint_commands = []
    for callsite in shell_scale_callsites:
        cluster = str(callsite["cluster"])
        address = int(callsite["address"])
        shell_scale_callsite_breakpoint_commands.extend(
            [
                f"breakpoint set --address {hex(address)}",
                f"breakpoint command add {next_breakpoint_id}",
                (
                    "script gxtb_mfx_get_kfock_shell_scale_callsite("
                    f"{cluster!r}, {hex(address)})"
                ),
                "continue",
                "DONE",
            ]
        )
        next_breakpoint_id += 1

    atom_hadamard_callsite_breakpoint_commands = []
    for callsite in atom_hadamard_callsites:
        cluster = str(callsite["cluster"])
        address = int(callsite["address"])
        after_address = (
            int(callsite["after_address"])
            if callsite.get("after_address") is not None
            else None
        )
        atom_hadamard_callsite_breakpoint_commands.extend(
            [
                f"breakpoint set --address {hex(address)}",
                f"breakpoint command add {next_breakpoint_id}",
                (
                    "script gxtb_mfx_get_kfock_atom_hadamard_callsite("
                    f"{cluster!r}, {hex(address)})"
                ),
                "continue",
                "DONE",
            ]
        )
        next_breakpoint_id += 1
        if after_address is not None:
            atom_hadamard_callsite_breakpoint_commands.extend(
                [
                    f"breakpoint set --address {hex(after_address)}",
                    f"breakpoint command add {next_breakpoint_id}",
                    (
                        "script gxtb_mfx_get_kfock_atom_hadamard_after_callsite("
                        f"{cluster!r}, {hex(address)}, {hex(after_address)})"
                    ),
                    "continue",
                    "DONE",
                ]
            )
            next_breakpoint_id += 1

    bo_scale_producer_breakpoint_commands = []
    for snapshot in bo_scale_producer_snapshots:
        cluster = str(snapshot["cluster"])
        label = str(snapshot["label"])
        object_slot = str(
            snapshot.get("object_slot")
            or MFX_GET_KFOCK_BO_SCALE_PRODUCER_LABELS[(cluster, label)]
        )
        address = int(snapshot["address"])
        bo_scale_producer_breakpoint_commands.extend(
            [
                f"breakpoint set --address {hex(address)}",
                f"breakpoint command add {next_breakpoint_id}",
                (
                    "script gxtb_mfx_get_kfock_bo_scale_producer_snapshot("
                    f"{cluster!r}, {label!r}, {object_slot!r}, {hex(address)})"
                ),
                "continue",
                "DONE",
            ]
        )
        next_breakpoint_id += 1

    onsite_hadamard_callsite_breakpoint_commands = []
    for callsite in onsite_hadamard_callsites:
        cluster = str(callsite["cluster"])
        helper = str(callsite["helper"])
        address = int(callsite["address"])
        after_address = (
            int(callsite["after_address"])
            if callsite.get("after_address") is not None
            else None
        )
        onsite_hadamard_callsite_breakpoint_commands.extend(
            [
                f"breakpoint set --address {hex(address)}",
                f"breakpoint command add {next_breakpoint_id}",
                (
                    "script gxtb_mfx_get_kfock_onsite_hadamard_callsite("
                    f"{cluster!r}, {helper!r}, {hex(address)})"
                ),
                "continue",
                "DONE",
            ]
        )
        next_breakpoint_id += 1
        if after_address is not None:
            onsite_hadamard_callsite_breakpoint_commands.extend(
                [
                    f"breakpoint set --address {hex(after_address)}",
                    f"breakpoint command add {next_breakpoint_id}",
                    (
                        "script gxtb_mfx_get_kfock_onsite_hadamard_after_callsite("
                        f"{cluster!r}, {helper!r}, {hex(address)}, {hex(after_address)})"
                    ),
                    "continue",
                    "DONE",
                ]
            )
            next_breakpoint_id += 1

    internal_breakpoint_commands = []
    for address in internal_snapshot_addresses:
        internal_breakpoint_commands.extend(
            [
                f"breakpoint set --address {hex(address)}",
                f"breakpoint command add {next_breakpoint_id}",
                f"script gxtb_mfx_get_kfock_internal_snapshot({hex(address)})",
                "continue",
                "DONE",
            ]
        )
        next_breakpoint_id += 1
    commands = [
        "breakpoint set --name main",
        f"settings set target.env-vars XTBPATH={_quote(xtb_share)} OMP_NUM_THREADS=1",
        f"run --gxtb --sp --molden 0.0{state_suffix} {_quote(xyz)}",
        "script exec(" + repr(script) + ")",
        f"breakpoint set --address {hex(symbol_address)}",
        "breakpoint command add 2",
        "script gxtb_mfx_get_kfock_entry()",
        "continue",
        "DONE",
        *shell_scale_callsite_breakpoint_commands,
        *atom_hadamard_callsite_breakpoint_commands,
        *bo_scale_producer_breakpoint_commands,
        *onsite_hadamard_callsite_breakpoint_commands,
        *internal_breakpoint_commands,
        "continue",
        "quit",
    ]
    return commands


def build_lldb_mfx_get_bocorr_kmatrix_commands(
    *,
    symbol_address: int,
    xtb_share: Path,
    xyz: Path,
    double_count: int,
    descriptor_words: int,
    capture_limit: int,
    result_descriptor_offset: int,
    reference_descriptor_offset: int,
    strength_descriptor_offset: int,
    steepness_scalar_offset: int,
    width_descriptor_offset: int,
    charge_exchange_scale_descriptor_offset: int,
) -> list[str]:
    """Build LLDB commands that capture finite BO K-matrix input descriptors."""
    object_descriptor_offsets = {
        f"reference_distance_object_plus_0x{reference_descriptor_offset:x}": reference_descriptor_offset,
        f"strength_object_plus_0x{strength_descriptor_offset:x}": strength_descriptor_offset,
        f"steepness_object_plus_0x{steepness_scalar_offset:x}": steepness_scalar_offset,
        f"width_object_plus_0x{width_descriptor_offset:x}": width_descriptor_offset,
        (
            "charge_exchange_scale_object_plus_0x"
            f"{charge_exchange_scale_descriptor_offset:x}"
        ): charge_exchange_scale_descriptor_offset,
    }
    script = f"""
import json
import lldb
import math
import struct

mfx_get_bocorr_kmatrix_symbol_address = {hex(symbol_address)}
descriptor_words = {descriptor_words}
double_count = {double_count}
capture_limit = {capture_limit}
result_descriptor_offset = {hex(result_descriptor_offset)}
register_names = ["x0", "x1", "x2", "x3", "x28"]
object_scan_start = 0x280
object_scan_end = 0x500
object_scan_stride = 8
object_descriptor_offsets = {json.dumps(object_descriptor_offsets, sort_keys=True)}
gxtb_mfx_get_bocorr_kmatrix_counter = 0
gxtb_mfx_get_bocorr_kmatrix_context = None

target = lldb.debugger.GetSelectedTarget()
process = target.GetProcess()

def gxtb_read_memory(address, size):
    if address == 0:
        return None
    err = lldb.SBError()
    data = process.ReadMemory(address, size, err)
    if not err.Success() or len(data) < size:
        return None
    return data

def gxtb_read_u32(address):
    data = gxtb_read_memory(address, 4)
    if data is None:
        return 0
    return struct.unpack_from("<I", data, 0)[0]

def gxtb_read_u64(address):
    data = gxtb_read_memory(address, 8)
    if data is None:
        return 0
    return struct.unpack_from("<Q", data, 0)[0]

def gxtb_signed_i64(value):
    value = value & 0xffffffffffffffff
    return value - (1 << 64) if value & (1 << 63) else value

def gxtb_read_words(address, count):
    data = gxtb_read_memory(address, count * 8)
    if data is None:
        return []
    return [struct.unpack_from("<Q", data, idx * 8)[0] for idx in range(count)]

def gxtb_read_doubles(address, count):
    data = gxtb_read_memory(address, count * 8)
    if data is None:
        return []
    values = []
    for idx in range(count):
        value = struct.unpack_from("<d", data, idx * 8)[0]
        values.append(value if math.isfinite(value) else None)
    return values

def gxtb_read_double(address):
    data = gxtb_read_memory(address, 8)
    if data is None:
        return None
    value = struct.unpack_from("<d", data, 0)[0]
    return value if math.isfinite(value) else None

def gxtb_register_u64(frame, name):
    register = frame.FindRegister(name)
    if not register.IsValid():
        return 0
    return register.GetValueAsUnsigned()

def gxtb_resolve_symbol(address):
    if address == 0:
        return None
    sbaddr = target.ResolveLoadAddress(address)
    symbol = sbaddr.GetSymbol()
    resolved = {{
        "address": address,
        "address_hex": hex(address),
    }}
    if symbol and symbol.IsValid():
        start = symbol.GetStartAddress().GetLoadAddress(target)
        resolved["symbol"] = symbol.GetName()
        resolved["symbol_start"] = start
        resolved["symbol_start_hex"] = hex(start)
        resolved["symbol_offset"] = address - start
    return resolved

def gxtb_descriptor_layout(words):
    if len(words) < 4:
        return None
    dtype_word = words[3]
    rank = (dtype_word >> 32) & 0xff
    type_code = (dtype_word >> 40) & 0xff
    raw_dim_words = words[4:]
    triplet_word_count = min(len(raw_dim_words) // 3, rank) * 3
    dimension_triplets = [
        raw_dim_words[index:index + 3]
        for index in range(0, triplet_word_count, 3)
    ]
    return {{
        "base_address_hex": hex(words[0]),
        "signed_offset": gxtb_signed_i64(words[1]),
        "element_length": words[2],
        "dtype_word": dtype_word,
        "rank": rank,
        "type_code": type_code,
        "dimension_triplets": dimension_triplets,
        "trailing_words": raw_dim_words[triplet_word_count:],
    }}

def gxtb_is_sane_numeric_descriptor(layout):
    if layout is None:
        return False
    return (
        layout.get("element_length") in (8, 40)
        and isinstance(layout.get("rank"), int)
        and 1 <= layout["rank"] <= 4
        and layout.get("type_code") in (3, 5)
    )

def gxtb_descriptor_record(name, descriptor_address):
    words = gxtb_read_words(descriptor_address, descriptor_words)
    base = words[0] if words else 0
    layout = gxtb_descriptor_layout(words)
    values = gxtb_read_doubles(base, double_count) if base else []
    return {{
        "name": name,
        "descriptor_address": descriptor_address,
        "descriptor_address_hex": hex(descriptor_address),
        "header_words": words,
        "header_words_hex": [hex(word) for word in words],
        "base_address": base,
        "base_address_hex": hex(base) if base else None,
        "layout": layout,
        "first_doubles": values,
    }}

def gxtb_object_descriptor_records(object_base):
    return {{
        name: gxtb_descriptor_record(name, object_base + offset)
        for name, offset in object_descriptor_offsets.items()
    }}

def gxtb_object_descriptor_scan(object_base):
    records = []
    for offset in range(object_scan_start, object_scan_end + 1, object_scan_stride):
        record = gxtb_descriptor_record(
            "object_plus_0x" + format(offset, "x"),
            object_base + offset,
        )
        if not gxtb_is_sane_numeric_descriptor(record.get("layout")):
            continue
        if not record.get("first_doubles"):
            continue
        record["offset"] = offset
        record["offset_hex"] = hex(offset)
        records.append(record)
    return records

def gxtb_object_scalar_doubles(object_base):
    records = []
    for offset in range(object_scan_start, object_scan_end + 1, object_scan_stride):
        address = object_base + offset
        value = gxtb_read_double(address)
        if value is None or value == 0.0:
            continue
        records.append({{
            "offset": offset,
            "offset_hex": hex(offset),
            "address": address,
            "address_hex": hex(address),
            "value": value,
            "word": gxtb_read_u64(address),
            "word_hex": hex(gxtb_read_u64(address)),
        }})
    return records

def gxtb_delta(pre_values, post_values):
    count = max(len(pre_values), len(post_values))
    delta = []
    for idx in range(count):
        pre = pre_values[idx] if idx < len(pre_values) else 0.0
        post = post_values[idx] if idx < len(post_values) else None
        if isinstance(pre, (int, float)) and isinstance(post, (int, float)):
            if math.isfinite(pre) and math.isfinite(post):
                delta.append(post - pre)
                continue
        delta.append(None)
    return delta

def gxtb_bocorr_branch(positions_descriptor_address):
    extent = gxtb_read_u64(positions_descriptor_address + 0x1e8)
    base = gxtb_read_u64(positions_descriptor_address + 0x1b8)
    if not base or extent <= 0:
        return "finite"
    flags = 0
    for idx in range(min(extent, 256)):
        flags |= gxtb_read_u32(base + idx * 4)
    return "periodic" if (flags & 0x1) else "finite"

def gxtb_mfx_get_bocorr_kmatrix_entry():
    global gxtb_mfx_get_bocorr_kmatrix_counter
    global gxtb_mfx_get_bocorr_kmatrix_context
    if gxtb_mfx_get_bocorr_kmatrix_counter >= capture_limit:
        gxtb_mfx_get_bocorr_kmatrix_context = None
        return
    thread = process.GetSelectedThread()
    frame = thread.GetSelectedFrame()
    gxtb_mfx_get_bocorr_kmatrix_counter += 1

    arg1 = gxtb_register_u64(frame, "x0")
    arg2 = gxtb_register_u64(frame, "x1")
    arg3 = gxtb_register_u64(frame, "x2")
    lr = gxtb_register_u64(frame, "lr")
    object_base = gxtb_read_u64(arg1)
    result_descriptor_address = arg3 + result_descriptor_offset
    positions_descriptor = gxtb_descriptor_record("positions_arg2", arg2)
    result_descriptor = gxtb_descriptor_record(
        "result_arg3_plus_0x310", result_descriptor_address
    )
    context = {{
        "call_index": gxtb_mfx_get_bocorr_kmatrix_counter,
        "break_address": mfx_get_bocorr_kmatrix_symbol_address,
        "break_address_hex": hex(mfx_get_bocorr_kmatrix_symbol_address),
        "return_address": lr,
        "return_address_hex": hex(lr),
        "return_address_symbol": gxtb_resolve_symbol(lr),
        "arg1_exchange_object_pointer": arg1,
        "arg1_exchange_object_pointer_hex": hex(arg1),
        "exchange_object_base": object_base,
        "exchange_object_base_hex": hex(object_base) if object_base else None,
        "arg2_positions_descriptor": arg2,
        "arg2_positions_descriptor_hex": hex(arg2),
        "arg3_result_container": arg3,
        "arg3_result_container_hex": hex(arg3),
        "branch": gxtb_bocorr_branch(arg2),
        "positions_arg2": positions_descriptor,
        "object_descriptors": gxtb_object_descriptor_records(object_base),
        "object_descriptor_scan": gxtb_object_descriptor_scan(object_base),
        "object_scalar_doubles": gxtb_object_scalar_doubles(object_base),
        "result_arg3_plus_0x310": result_descriptor,
    }}
    gxtb_mfx_get_bocorr_kmatrix_context = context

    ret_bp = target.BreakpointCreateByAddress(lr)
    ret_bp.SetOneShot(True)
    commands = lldb.SBStringList()
    commands.AppendString("script gxtb_mfx_get_bocorr_kmatrix_return()")
    commands.AppendString("continue")
    ret_bp.SetCommandLineCommands(commands)

def gxtb_mfx_get_bocorr_kmatrix_return():
    global gxtb_mfx_get_bocorr_kmatrix_context
    context = gxtb_mfx_get_bocorr_kmatrix_context
    if context is None:
        return
    result_descriptor_address = (
        context.get("arg3_result_container") or 0
    ) + result_descriptor_offset
    result_return = gxtb_descriptor_record(
        "result_arg3_plus_0x310", result_descriptor_address
    )
    result_entry = context.get("result_arg3_plus_0x310") or {{}}
    record = dict(context)
    record["result_arg3_plus_0x310_return"] = result_return
    record["result_descriptor_delta"] = gxtb_delta(
        result_entry.get("first_doubles") or [],
        result_return.get("first_doubles") or [],
    )
    print("GXTB_MFX_GET_BOCORR_KMATRIX " + json.dumps(record, sort_keys=True))
    gxtb_mfx_get_bocorr_kmatrix_context = None
"""
    commands = [
        "breakpoint set --name main",
        f"settings set target.env-vars XTBPATH={_quote(xtb_share)} OMP_NUM_THREADS=1",
        f"run --gxtb --sp --molden 0.0 {_quote(xyz)}",
        "script exec(" + repr(script) + ")",
        f"breakpoint set --address {hex(symbol_address)}",
        "breakpoint command add 2",
        "script gxtb_mfx_get_bocorr_kmatrix_entry()",
        "continue",
        "DONE",
        "continue",
        "quit",
    ]
    return commands


def build_lldb_eeqbc_param_commands(
    *,
    param_symbol_addresses: dict[str, int],
    xtb_share: Path,
    xyz: Path,
    capture_limit: int,
) -> list[str]:
    """Build LLDB commands that capture closed EEQBC2025 parameter helpers.

    The public ``ref/multicharge`` EEQBC2025 source is the default Rust
    implementation anchor. The closed g-xTB binary carries an additional
    ``rvdw_scale`` helper and omits a public ``kqeta`` helper, so this probe
    records the scalar helper returns used while ``new_eeqbc2025_model`` builds
    its charge model for the current molecule.
    """
    script = f"""
import json
import lldb
import math
import struct

capture_limit = {capture_limit}
float_register_names = ["d0", "d1", "d2", "d3"]
register_names = ["x0", "x1", "x2", "x3", "lr", "pc"]
gxtb_eeqbc_param_counter = 0
gxtb_eeqbc_param_context = None

target = lldb.debugger.GetSelectedTarget()
process = target.GetProcess()

def gxtb_read_memory(address, size):
    if address == 0:
        return None
    err = lldb.SBError()
    data = process.ReadMemory(address, size, err)
    if not err.Success() or len(data) < size:
        return None
    return data

def gxtb_read_i32(address):
    data = gxtb_read_memory(address, 4)
    if data is None:
        return None
    return struct.unpack_from("<i", data, 0)[0]

def gxtb_read_i32s(address, count):
    data = gxtb_read_memory(address, count * 4)
    if data is None:
        return []
    return [struct.unpack_from("<i", data, idx * 4)[0] for idx in range(count)]

def gxtb_register_u64(frame, name):
    register = frame.FindRegister(name)
    if not register.IsValid():
        return 0
    return register.GetValueAsUnsigned()

def gxtb_register_words(frame):
    return {{
        name: {{
            "value": gxtb_register_u64(frame, name),
            "value_hex": hex(gxtb_register_u64(frame, name)),
        }}
        for name in register_names
    }}

def gxtb_u64_to_f64(bits):
    value = struct.unpack("<d", struct.pack("<Q", bits & 0xffffffffffffffff))[0]
    return value if math.isfinite(value) else None

def gxtb_register_f64(frame, name):
    register = frame.FindRegister(name)
    if not register.IsValid():
        return {{"value": None, "bits_hex": None, "text": None}}
    data = register.GetData()
    err = lldb.SBError()
    bits = data.GetUnsignedInt64(err, 0)
    text = register.GetValue()
    if not err.Success():
        return {{"value": None, "bits_hex": None, "text": text}}
    return {{
        "value": gxtb_u64_to_f64(bits),
        "bits_hex": hex(bits),
        "text": text,
    }}

def gxtb_float_registers(frame):
    return {{name: gxtb_register_f64(frame, name) for name in float_register_names}}

def gxtb_resolve_symbol(address):
    if address == 0:
        return None
    resolved = {{
        "address": address,
        "address_hex": hex(address),
    }}
    sbaddr = target.ResolveLoadAddress(address)
    symbol = sbaddr.GetSymbol()
    if symbol and symbol.IsValid():
        start = symbol.GetStartAddress().GetLoadAddress(target)
        resolved["symbol"] = symbol.GetName()
        resolved["symbol_start"] = start
        resolved["symbol_start_hex"] = hex(start)
        resolved["symbol_offset"] = address - start
    return resolved

def gxtb_element_number(argument):
    if 0 < argument <= 118:
        return argument
    pointed = gxtb_read_i32(argument)
    if pointed is not None and 0 < pointed <= 118:
        return pointed
    return None

def gxtb_eeqbc_param_entry(name, address):
    global gxtb_eeqbc_param_counter
    global gxtb_eeqbc_param_context
    if gxtb_eeqbc_param_counter >= capture_limit:
        gxtb_eeqbc_param_context = None
        return
    frame = process.GetSelectedThread().GetSelectedFrame()
    gxtb_eeqbc_param_counter += 1
    x0 = gxtb_register_u64(frame, "x0")
    lr = gxtb_register_u64(frame, "lr")
    gxtb_eeqbc_param_context = {{
        "call_index": gxtb_eeqbc_param_counter,
        "name": name,
        "break_address": address,
        "break_address_hex": hex(address),
        "return_address": lr,
        "return_address_hex": hex(lr),
        "return_address_symbol": gxtb_resolve_symbol(lr),
        "register_values_entry": gxtb_register_words(frame),
        "entry_float_registers": gxtb_float_registers(frame),
        "argument_address": x0,
        "argument_address_hex": hex(x0),
        "argument_i32_values": gxtb_read_i32s(x0, 4),
        "element_number": gxtb_element_number(x0),
    }}
    ret_bp = target.BreakpointCreateByAddress(lr)
    ret_bp.SetOneShot(True)
    commands = lldb.SBStringList()
    commands.AppendString("script gxtb_eeqbc_param_return()")
    commands.AppendString("continue")
    ret_bp.SetCommandLineCommands(commands)

def gxtb_eeqbc_param_return():
    global gxtb_eeqbc_param_context
    context = gxtb_eeqbc_param_context
    gxtb_eeqbc_param_context = None
    if context is None:
        return
    frame = process.GetSelectedThread().GetSelectedFrame()
    float_registers = gxtb_float_registers(frame)
    x0 = gxtb_register_u64(frame, "x0")
    record = dict(context)
    record["register_values_return"] = gxtb_register_words(frame)
    record["return_float_registers"] = float_registers
    record["return_register"] = "d0"
    record["return_value"] = (float_registers.get("d0") or {{}}).get("value")
    record["return_bits_hex"] = (float_registers.get("d0") or {{}}).get("bits_hex")
    record["x0_return_as_f64"] = gxtb_u64_to_f64(x0)
    print("GXTB_EEQBC_PARAM " + json.dumps(record, sort_keys=True))
"""
    commands = [
        "breakpoint set --name main",
        f"settings set target.env-vars XTBPATH={_quote(xtb_share)} OMP_NUM_THREADS=1",
        f"run --gxtb --sp --molden 0.0 {_quote(xyz)}",
        "script exec(" + repr(script) + ")",
    ]
    first_param_breakpoint_id = 2
    for breakpoint_id, (name, address) in enumerate(
        param_symbol_addresses.items(), start=first_param_breakpoint_id
    ):
        commands.extend(
            [
                f"breakpoint set --address {hex(address)}",
                f"breakpoint command add {breakpoint_id}",
                f"script gxtb_eeqbc_param_entry({name!r}, {hex(address)})",
                "continue",
                "DONE",
            ]
        )
    commands.extend(["continue", "quit"])
    return commands


def build_lldb_h0_writeback_commands(
    *,
    symbol_address: int,
    writeback_address: int,
    reverse_writeback_address: int,
    xtb_share: Path,
    xyz: Path,
    capture_limit: int,
    hamiltonian_stack_slot: int,
    nao: int,
    source_window_radius: int = 0,
    register_names: list[str] | None = None,
) -> list[str]:
    """Build LLDB commands that capture the scaled H0 matrix writeback loop."""
    register_names_json = json.dumps(register_names or [])
    script = f"""
import json
import lldb
import math
import struct

writeback_address = {hex(writeback_address)}
reverse_writeback_address = {hex(reverse_writeback_address)}
capture_limit = {capture_limit}
hamiltonian_stack_slot = {hamiltonian_stack_slot}
nao = {nao}
source_window_radius = {source_window_radius}
register_names = {register_names_json}
gxtb_h0_writeback_counter = 0
gxtb_h0_hamiltonian_descriptor = 0
gxtb_h0_hamiltonian_base = 0
gxtb_h0_hamiltonian_header = []
gxtb_h0_writeback_breakpoints = []

target = lldb.debugger.GetSelectedTarget()
process = target.GetProcess()

def gxtb_read_memory(address, size):
    if address == 0:
        return None
    err = lldb.SBError()
    data = process.ReadMemory(address, size, err)
    if not err.Success() or len(data) < size:
        return None
    return data

def gxtb_read_u64(address):
    data = gxtb_read_memory(address, 8)
    if data is None:
        return None
    return struct.unpack_from("<Q", data, 0)[0]

def gxtb_read_words(address, count):
    data = gxtb_read_memory(address, count * 8)
    if data is None:
        return []
    return [struct.unpack_from("<Q", data, idx * 8)[0] for idx in range(count)]

def gxtb_read_double(address):
    data = gxtb_read_memory(address, 8)
    if data is None:
        return None
    return struct.unpack_from("<d", data, 0)[0]

def gxtb_register_u64(frame, name):
    register = frame.FindRegister(name)
    if not register.IsValid():
        return 0
    return register.GetValueAsUnsigned()

def gxtb_register_text(frame, name):
    register = frame.FindRegister(name)
    if not register.IsValid():
        return None
    return register.GetValue()

def gxtb_register_f64(frame, name):
    register = frame.FindRegister(name)
    if not register.IsValid():
        return (None, None)
    err = lldb.SBError()
    data = register.GetData()
    raw = data.GetUnsignedInt64(err, 0)
    if err.Success():
        return (struct.unpack("<d", struct.pack("<Q", raw))[0], hex(raw))
    return (None, register.GetValue())

def gxtb_register_snapshot(frame):
    snapshot = {{}}
    for name in register_names:
        register = frame.FindRegister(name)
        if not register.IsValid():
            snapshot[name] = {{"valid": False}}
            continue
        text = register.GetValue()
        if name.startswith("d") or name.startswith("q"):
            f64_value, bits = gxtb_register_f64(frame, name)
            snapshot[name] = {{
                "valid": True,
                "text": text,
                "f64": f64_value,
                "u64_hex": bits,
            }}
        else:
            value = gxtb_register_u64(frame, name)
            snapshot[name] = {{
                "valid": True,
                "text": text,
                "u64": value,
                "u64_hex": hex(value),
            }}
    return snapshot

def gxtb_disable_writeback_breakpoints():
    for breakpoint in gxtb_h0_writeback_breakpoints:
        breakpoint.SetEnabled(False)

def gxtb_h0_capture_hamiltonian_descriptor():
    global gxtb_h0_hamiltonian_descriptor
    global gxtb_h0_hamiltonian_base
    global gxtb_h0_hamiltonian_header
    global gxtb_h0_writeback_breakpoints
    thread = process.GetSelectedThread()
    frame = thread.GetSelectedFrame()
    stack_pointer = frame.FindRegister("sp").GetValueAsUnsigned()
    stack_words = gxtb_read_words(stack_pointer, max(hamiltonian_stack_slot + 1, 8))
    if len(stack_words) <= hamiltonian_stack_slot:
        print("GXTB_H0_WRITEBACK_ERROR missing hamiltonian stack slot")
        return
    gxtb_h0_hamiltonian_descriptor = stack_words[hamiltonian_stack_slot]
    gxtb_h0_hamiltonian_header = gxtb_read_words(gxtb_h0_hamiltonian_descriptor, 16)
    if gxtb_h0_hamiltonian_header:
        gxtb_h0_hamiltonian_base = gxtb_h0_hamiltonian_header[0]
    else:
        gxtb_h0_hamiltonian_base = 0

    for breakpoint in gxtb_h0_writeback_breakpoints:
        breakpoint.SetEnabled(False)
    gxtb_h0_writeback_breakpoints = []

    forward_bp = target.BreakpointCreateByAddress(writeback_address)
    forward_commands = lldb.SBStringList()
    forward_commands.AppendString("script gxtb_h0_writeback_hit('forward')")
    forward_commands.AppendString("continue")
    forward_bp.SetCommandLineCommands(forward_commands)
    gxtb_h0_writeback_breakpoints.append(forward_bp)

    reverse_bp = target.BreakpointCreateByAddress(reverse_writeback_address)
    reverse_commands = lldb.SBStringList()
    reverse_commands.AppendString("script gxtb_h0_writeback_hit('reverse')")
    reverse_commands.AppendString("continue")
    reverse_bp.SetCommandLineCommands(reverse_commands)
    gxtb_h0_writeback_breakpoints.append(reverse_bp)

def gxtb_h0_writeback_hit(side):
    global gxtb_h0_writeback_counter
    if gxtb_h0_writeback_counter >= capture_limit:
        gxtb_disable_writeback_breakpoints()
        return
    thread = process.GetSelectedThread()
    frame = thread.GetSelectedFrame()
    gxtb_h0_writeback_counter += 1

    source_base = gxtb_register_u64(frame, "x25")
    source_index = gxtb_register_u64(frame, "x2")
    source_address = source_base + source_index * 8
    source_value = gxtb_read_double(source_address)
    source_window_values = []
    if source_base != 0 and source_window_radius > 0:
        for relative_index in range(-source_window_radius, source_window_radius + 1):
            window_index = source_index + relative_index
            if window_index < 0:
                continue
            window_address = source_base + window_index * 8
            source_window_values.append({{
                "relative_index": relative_index,
                "index": window_index,
                "address": window_address,
                "address_hex": hex(window_address),
                "value": gxtb_read_double(window_address),
            }})

    worker_context = gxtb_register_u64(frame, "x26")
    target_base_from_worker = gxtb_read_u64(worker_context + 0x108)
    target_offset_register = "x14" if side == "forward" else "x24"
    target_offset = gxtb_register_u64(frame, target_offset_register)
    target_address = (target_base_from_worker or 0) + target_offset
    target_old_value = gxtb_read_double(target_address)
    target_linear_index = None
    target_row = None
    target_col = None
    if gxtb_h0_hamiltonian_base != 0 and target_address >= gxtb_h0_hamiltonian_base:
        byte_offset = target_address - gxtb_h0_hamiltonian_base
        if byte_offset % 8 == 0:
            target_linear_index = byte_offset // 8
            if nao > 0:
                target_row = target_linear_index // nao
                target_col = target_linear_index % nao

    scale_factor, scale_factor_bits = gxtb_register_f64(frame, "d29")
    addition = None
    if scale_factor is not None and source_value is not None and math.isfinite(scale_factor):
        addition = scale_factor * source_value

    record = {{
        "call_index": gxtb_h0_writeback_counter,
        "side": side,
        "pc": gxtb_register_u64(frame, "pc"),
        "pc_hex": hex(gxtb_register_u64(frame, "pc")),
        "source_base_address": source_base,
        "source_base_address_hex": hex(source_base),
        "source_index": source_index,
        "source_address": source_address,
        "source_address_hex": hex(source_address),
        "source_value": source_value,
        "scale_factor": scale_factor,
        "scale_factor_bits_hex": scale_factor_bits,
        "scale_factor_text": gxtb_register_text(frame, "d29"),
        "addition": addition,
        "source_window_radius": source_window_radius,
        "source_window_values": source_window_values,
        "register_snapshot": gxtb_register_snapshot(frame),
        "worker_context_address": worker_context,
        "worker_context_address_hex": hex(worker_context),
        "target_base_from_worker": target_base_from_worker,
        "target_base_from_worker_hex": hex(target_base_from_worker or 0),
        "target_offset_register": target_offset_register,
        "target_offset": target_offset,
        "target_offset_hex": hex(target_offset),
        "target_address": target_address,
        "target_address_hex": hex(target_address),
        "target_old_value": target_old_value,
        "target_linear_index": target_linear_index,
        "target_row": target_row,
        "target_col": target_col,
        "hamiltonian_descriptor_address": gxtb_h0_hamiltonian_descriptor,
        "hamiltonian_descriptor_address_hex": hex(gxtb_h0_hamiltonian_descriptor),
        "hamiltonian_base_address": gxtb_h0_hamiltonian_base,
        "hamiltonian_base_address_hex": hex(gxtb_h0_hamiltonian_base),
        "hamiltonian_header_words": gxtb_h0_hamiltonian_header,
        "hamiltonian_header_words_hex": [hex(word) for word in gxtb_h0_hamiltonian_header],
    }}
    print("GXTB_H0_WRITEBACK " + json.dumps(record, sort_keys=True))
    if gxtb_h0_writeback_counter >= capture_limit:
        gxtb_disable_writeback_breakpoints()
"""
    commands = [
        "breakpoint set --name main",
        f"settings set target.env-vars XTBPATH={_quote(xtb_share)} OMP_NUM_THREADS=1",
        f"run --gxtb --sp --molden 0.0 {_quote(xyz)}",
        f"breakpoint set --address {hex(symbol_address)}",
        "continue",
        "script exec(" + repr(script) + ")",
        "script gxtb_h0_capture_hamiltonian_descriptor()",
        "continue",
        "quit",
    ]
    return commands


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Dump raw g-xTB H0 descriptors from the ARM64 parity binary."
    )
    parser.add_argument(
        "--probe",
        choices=(
            "h0-wrapper",
            "h0-entry-return",
            "diat-scale",
            "hscale",
            "h0-object",
            "h0-object-scan",
            "h0-diat-trafo",
            "h0-overlap-cgto",
            "h0-overlap-materialized",
            "qvszp-get-coeffs",
            "qvszp-get-qeff",
            "qvszp-cgto-update",
            "mctc-ncoord-get-coordination-number",
            "multicharge-get-charges",
            "multicharge-get-eeqbc-charges",
            "eeqbc-param-functions",
            "h0-multipole-cgto",
            "h0-writeback",
            "repulsion-get-energy",
            "repulsion-get-potential",
            "thirdorder-twobody-get-potential",
            "acp-get-acp",
            "mfx-get-kfock",
            "mfx-get-bocorr-kmatrix",
            "scf-get-density",
            "add-pot-to-h1-ranks",
            "scalar-writer-chain",
            "aes-dip-scale-use",
        ),
        default="h0-wrapper",
        help="Runtime probe to run. h0-wrapper dumps public H0 matrices; diat-scale/hscale dump scalar accessor outputs; h0-object dumps named generic H0 object slots; h0-object-scan scans descriptor-looking object views; h0-diat-trafo captures H0 diatomic-transform blocks; h0-overlap-cgto captures H0 overlap blocks before diatomic transformation; h0-overlap-materialized captures the coefficient arrays materialized by overlap_cgto descriptor callbacks; qvszp-get-coeffs captures qeff/normalization state at the q-vSZP get_coeffs callback; qvszp-get-qeff captures q-vSZP scalar effective-charge callback returns; qvszp-cgto-update captures upstream per-shell charge/CN router arguments; mctc-ncoord-get-coordination-number captures CN/EN-CN output descriptors; multicharge-get-charges and multicharge-get-eeqbc-charges capture qvec output descriptors; eeqbc-param-functions captures closed EEQBC2025 scalar parameter helper returns; h0-multipole-cgto captures H0 multipole integral blocks before writeback; h0-writeback captures scaled H0 matrix writeback additions; repulsion-get-energy captures atomwise repulsion energy deltas; repulsion-get-potential captures atomwise repulsion potential deltas; acp-get-acp captures isolated H_ACP output deltas; mfx-get-kfock captures exchange Fock descriptor deltas; mfx-get-bocorr-kmatrix captures finite BO correction K-matrix input descriptors.",
    )
    parser.add_argument(
        "--compose-one-electron",
        action="store_true",
        help="Compose a matched schema-v2 one-electron fixture without starting LLDB.",
    )
    parser.add_argument("--h0-fixture", type=Path)
    parser.add_argument("--acp-fixture", type=Path)
    parser.add_argument("--solve-fock-fixture", type=Path)
    parser.add_argument("--xtb", type=Path, default=DEFAULT_XTB)
    parser.add_argument("--xtb-share", type=Path, default=DEFAULT_XTB_SHARE)
    parser.add_argument("--xyz", type=Path, default=DEFAULT_XYZ)
    parser.add_argument("--molden", type=Path, default=DEFAULT_MOLDEN)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument(
        "--restart",
        type=Path,
        help="Optional xtbrestart file copied into the isolated debugger run directory.",
    )
    parser.add_argument(
        "--charge",
        type=int,
        help="Molecular charge passed explicitly to the released binary as --chrg; omit to preserve flag absence.",
    )
    parser.add_argument(
        "--unpaired",
        type=int,
        help="Unpaired-electron count passed explicitly to the released binary as --uhf; omit to preserve flag absence.",
    )
    parser.add_argument("--nao", type=int, default=6)
    parser.add_argument("--descriptor-words", type=int, default=12)
    parser.add_argument("--stack-slots", type=int, default=4)
    parser.add_argument("--double-count", type=int, default=64)
    parser.add_argument("--output-registers", nargs="+")
    parser.add_argument(
        "--object-register",
        default="x5",
        help="Register holding the H0 object at the public H0 entry; ARM64 arg6 is x5.",
    )
    parser.add_argument(
        "--object-layout",
        choices=tuple(H0_OBJECT_SLOTS_BY_LAYOUT),
        default="arm64-runtime",
        help="Descriptor offset layout for --probe h0-object.",
    )
    parser.add_argument(
        "--object-slots",
        nargs="+",
        help="Optional subset of named slots from the selected --object-layout.",
    )
    parser.add_argument("--object-scan-bytes", type=lambda value: int(value, 0), default=0x680)
    parser.add_argument("--diat-trafo-limit", type=int, default=32)
    parser.add_argument("--overlap-cgto-limit", type=int, default=32)
    parser.add_argument("--overlap-materialized-limit", type=int, default=32)
    parser.add_argument("--qvszp-get-coeffs-limit", type=int, default=32)
    parser.add_argument("--qvszp-get-qeff-limit", type=int, default=32)
    parser.add_argument("--qvszp-cgto-update-limit", type=int, default=32)
    parser.add_argument("--multicharge-charge-limit", type=int, default=8)
    parser.add_argument("--eeqbc-param-limit", type=int, default=128)
    parser.add_argument("--multipole-cgto-limit", type=int, default=32)
    parser.add_argument("--repulsion-energy-limit", type=int, default=8)
    parser.add_argument("--repulsion-potential-limit", type=int, default=8)
    parser.add_argument("--acp-get-acp-limit", type=int, default=4)
    parser.add_argument(
        "--acp-get-acp-curate-call-index",
        type=int,
        help="For acp-get-acp, curate the isolated H_ACP delta from this call.",
    )
    parser.add_argument("--h0-entry-return-limit", type=int, default=1)
    parser.add_argument(
        "--h0-entry-return-watch-index",
        dest="h0_entry_return_watch_indices",
        action="append",
        type=int,
        default=[],
        help="Zero-based Fortran-linear AO output index to hardware-watch for every H0 write (repeat up to four times).",
    )
    parser.add_argument(
        "--h0-entry-return-curate-call-index",
        type=int,
        help="For h0-entry-return, curate the returned H_EHT owner matrix from this call.",
    )
    parser.add_argument("--mfx-get-kfock-limit", type=int, default=4)
    parser.add_argument(
        "--mfx-get-kfock-curate-call-index",
        type=int,
        help="For mfx-get-kfock, curate this captured producer call.",
    )
    parser.add_argument(
        "--mfx-get-kfock-match-solve-fock",
        type=Path,
        help="Accepted-density solve_fock.json used to prove the curated KFOCK call match.",
    )
    parser.add_argument(
        "--owner-fixture",
        help="Owner-panel fixture name recorded by matched KFOCK curation.",
    )
    parser.add_argument(
        "--spin-index",
        type=int,
        default=0,
        help="Accepted solve-Fock spin channel matched by a curated KFOCK call.",
    )
    parser.add_argument("--mfx-get-bocorr-kmatrix-limit", type=int, default=4)
    parser.add_argument("--scf-get-density-limit", type=int, default=1)
    parser.add_argument(
        "--add-pot-to-h1-limit",
        type=int,
        default=1,
        help=(
            "For add-pot-to-h1-ranks, capture this many calls independently "
            "for each of the dipole and quadrupole ranks."
        ),
    )
    parser.add_argument(
        "--scalar-writer-limit",
        type=int,
        default=16,
        help=(
            "For scalar-writer-chain, capture this many calls independently "
            "for every TB writer and the add_pot_to_h1 boundary."
        ),
    )
    parser.add_argument(
        "--aes-dip-scale-use-limit",
        type=int,
        default=32,
        help="Maximum hardware-read events captured for pa_aes_dip_scale object values.",
    )
    parser.add_argument(
        "--scalar-writer-match-owner",
        type=Path,
        help=(
            "For scalar-writer-chain, bind the two ordered cycles to this "
            "schema-v2 O0 one_electron.json and emit the compact O3 fixture."
        ),
    )
    parser.add_argument(
        "--aes-source-dynamic-h1",
        type=Path,
        help=(
            "With scalar-writer-chain curation, combine the extended AES WFN/potential "
            "descriptors with this schema-v2 dynamic_h1_ranks.json and emit aes_source.json."
        ),
    )
    parser.add_argument(
        "--add-pot-to-h1-match-owner",
        type=Path,
        help=(
            "For add-pot-to-h1-ranks, bind calls 1/2 to this schema-v2 O0 "
            "one_electron.json and emit the compact accepted fixture."
        ),
    )
    parser.add_argument(
        "--scf-get-density-curate-call-index",
        type=int,
        help=(
            "For scf-get-density, validate and write only this call as the "
            "curated solve-Fock fixture schema."
        ),
    )
    parser.add_argument(
        "--mfx-get-bocorr-kmatrix-result-offset",
        type=lambda value: int(value, 0),
        default=0x310,
        help=(
            "Offset of the source-level BO correction result descriptor from "
            "the get_bocorr_kmatrix third argument. The ARM64 parity-test "
            "build uses 0x310; x64 metadata records the sibling offset 0x350."
        ),
    )
    parser.add_argument(
        "--mfx-get-bocorr-kmatrix-reference-offset",
        type=lambda value: int(value, 0),
        default=0x2D8,
        help=(
            "ARM64 object offset of the BO reference-distance descriptor. "
            "The x64 source-level sibling is object+0x330."
        ),
    )
    parser.add_argument(
        "--mfx-get-bocorr-kmatrix-strength-offset",
        type=lambda value: int(value, 0),
        default=0x388,
        help=(
            "ARM64 object offset of the BO strength/cscale descriptor. "
            "The x64 source-level sibling is object+0x3f0."
        ),
    )
    parser.add_argument(
        "--mfx-get-bocorr-kmatrix-steepness-offset",
        type=lambda value: int(value, 0),
        default=0x3E0,
        help=(
            "ARM64 object offset of the BO damping steepness scalar. "
            "The x64 source-level sibling is object+0x450."
        ),
    )
    parser.add_argument(
        "--mfx-get-bocorr-kmatrix-width-offset",
        type=lambda value: int(value, 0),
        default=0x3E8,
        help=(
            "ARM64 object offset of the BO radius/crad descriptor. "
            "The x64 source-level sibling is object+0x458."
        ),
    )
    parser.add_argument(
        "--mfx-get-bocorr-kmatrix-charge-exchange-scale-offset",
        type=lambda value: int(value, 0),
        default=0x330,
        help=(
            "ARM64 object offset of the charge-exchange scale descriptor "
            "adjacent to the reference-distance descriptor. Kept as provenance "
            "because it was previously mistaken for the BO reference slot."
        ),
    )
    parser.add_argument("--mfx-get-kfock-stack-slots", type=int, default=24)
    parser.add_argument(
        "--mfx-get-kfock-cache-scan-bytes",
        type=lambda value: int(value, 0),
        default=0x600,
    )
    parser.add_argument(
        "--mfx-get-kfock-internal-snapshot-address",
        dest="mfx_get_kfock_internal_snapshot_addresses",
        action="append",
        type=lambda value: int(value, 0),
        default=[],
        help=(
            "Additional in-function get_kfock address to snapshot while an "
            "entry/return capture is active. Repeat to probe multiple write sites."
        ),
    )
    parser.add_argument(
        "--mfx-get-kfock-shell-scale-callsite",
        dest="mfx_get_kfock_shell_scale_callsites",
        action="append",
        type=parse_mfx_get_kfock_shell_scale_callsite,
        default=[],
        help=(
            "Named ARM64 shell_hadamard_add call site to snapshot while a get_kfock "
            "entry/return capture is active, formatted as cluster1=0xADDR. Repeat "
            "for cluster2 and cluster3."
        ),
    )
    parser.add_argument(
        "--mfx-get-kfock-atom-hadamard-callsite",
        dest="mfx_get_kfock_atom_hadamard_callsites",
        action="append",
        type=parse_mfx_get_kfock_atom_hadamard_callsite,
        default=[],
        help=(
            "Named ARM64 atom_hadamard_add call site to snapshot while a get_kfock "
            "entry/return capture is active, formatted as cluster1=0xADDR, "
            "optionally with ,after=0xNEXT to also snapshot immediately after "
            "the helper call."
        ),
    )
    parser.add_argument(
        "--mfx-get-kfock-bo-scale-producer-snapshot",
        dest="mfx_get_kfock_bo_scale_producer_snapshots",
        action="append",
        type=parse_mfx_get_kfock_bo_scale_producer_snapshot,
        default=[],
        help=(
            "Named ARM64 get_kfock BO scale producer address to snapshot while "
            "an entry/return capture is active, formatted as "
            "cluster1:atom_x6=0xADDR. Repeat to probe multiple candidate "
            "x6 payload construction points."
        ),
    )
    parser.add_argument(
        "--mfx-get-kfock-onsite-hadamard-callsite",
        dest="mfx_get_kfock_onsite_hadamard_callsites",
        action="append",
        type=parse_mfx_get_kfock_onsite_hadamard_callsite,
        default=[],
        help=(
            "Named ARM64 onsite Hadamard helper call site to snapshot while a "
            "get_kfock entry/return capture is active, formatted as "
            "cluster1:onsite_fx=0xADDR, optionally with ,after=0xNEXT to "
            "also snapshot immediately after the helper call. Repeat for the "
            "cluster/helper pairs to capture."
        ),
    )
    parser.add_argument(
        "--acp-output-offset",
        type=lambda value: int(value, 0),
        default=0xB0,
        help="Offset from the ARM64 get_acp x6 output container to the Hamiltonian descriptor.",
    )
    parser.add_argument(
        "--repulsion-energy-register",
        default="x4",
        help="Register holding the atomwise energy descriptor at g-xTB repulsion get_energy entry.",
    )
    parser.add_argument(
        "--repulsion-potential-register",
        default="x4",
        help="Register holding the potential_type object at g-xTB repulsion get_potential entry.",
    )
    parser.add_argument("--cgto-words", type=int, default=16)
    parser.add_argument("--writeback-limit", type=int, default=64)
    parser.add_argument(
        "--writeback-source-window-radius",
        type=int,
        default=0,
        help="For --probe h0-writeback, also dump this many doubles before and after the source index.",
    )
    parser.add_argument(
        "--writeback-registers",
        nargs="+",
        default=["x0", "x1", "x2", "x14", "x24", "x25", "x26", "d29"],
        help="For --probe h0-writeback, include these registers in each captured writeback record.",
    )
    parser.add_argument(
        "--writeback-address",
        type=lambda value: int(value, 0),
        default=H0_ARM64_WRITEBACK_ADDRESS,
    )
    parser.add_argument(
        "--reverse-writeback-address",
        type=lambda value: int(value, 0),
        default=H0_ARM64_REVERSE_WRITEBACK_ADDRESS,
    )
    parser.add_argument(
        "--overlap-materialized-address",
        type=lambda value: int(value, 0),
        default=H0_ARM64_OVERLAP_CGTO_MATERIALIZED_ADDRESS,
    )
    parser.add_argument("--hamiltonian-stack-slot", type=int, default=3)
    parser.add_argument("--symbol-address", type=lambda value: int(value, 0))
    parser.add_argument("--lldb", default="lldb")
    parser.add_argument("--nm", default="nm")
    parser.add_argument("--timeout", type=float, default=120.0)
    return parser.parse_args(argv)


def _require_path(path: Path, label: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"missing {label}: {path}")


def _find_text_symbol(nm: str, xtb: Path, symbol: str) -> int:
    proc = subprocess.run(
        [nm, "-gU", str(xtb)],
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    return parse_text_symbol_address(proc.stdout, symbol)


def _find_h0_symbol(nm: str, xtb: Path) -> int:
    return _find_text_symbol(nm, xtb, H0_SYMBOL)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def run_dump(args: argparse.Namespace) -> dict[str, Any]:
    xtb = args.xtb.resolve()
    xtb_share = args.xtb_share.resolve()
    xyz = args.xyz.resolve()
    molden = args.molden.resolve() if args.molden is not None else None
    out = args.out.resolve()
    _require_path(xtb, "xtb-gxtb binary")
    _require_path(xtb_share, "xtb-gxtb share directory")
    _require_path(xyz, "input geometry")
    restart = args.restart.resolve() if args.restart is not None else None
    if restart is not None:
        _require_path(restart, "xtbrestart input")
    if args.probe == "h0-wrapper" and molden is not None:
        _require_path(molden, "Molden basis export")

    probe_symbol = probe_symbol_name(args.probe)
    symbol_address = (
        args.symbol_address
        if args.symbol_address is not None
        else _find_text_symbol(args.nm, xtb, probe_symbol)
    )

    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="gxtb-h0-lldb-") as tmp:
        tmp_path = Path(tmp)
        plugin_path = tmp_path / "unused_lldb_plugin.py"
        commands_path = tmp_path / "commands.lldb"
        run_dir = tmp_path / "run"
        run_dir.mkdir()
        if restart is not None:
            shutil.copy2(restart, run_dir / "xtbrestart")
        if args.probe == "h0-wrapper":
            commands = build_lldb_commands(
                plugin_path=plugin_path,
                output_path=out,
                symbol_address=symbol_address,
                xtb_share=xtb_share,
                xyz=xyz,
                nao=args.nao,
                descriptor_words=args.descriptor_words,
                stack_slots=args.stack_slots,
            )
        elif args.probe == "h0-entry-return":
            commands = build_lldb_h0_entry_return_commands(
                symbol_address=symbol_address,
                xtb_share=xtb_share,
                xyz=xyz,
                nao=args.nao,
                descriptor_words=args.descriptor_words,
                capture_limit=args.h0_entry_return_limit,
                output_stack_slot=args.hamiltonian_stack_slot,
                charge=args.charge,
                unpaired=args.unpaired,
                watch_linear_indices=args.h0_entry_return_watch_indices,
            )
        elif args.probe in {"diat-scale", "hscale"}:
            output_registers = args.output_registers or (
                ["x3", "x4", "x5"] if args.probe == "diat-scale" else ["x3"]
            )
            commands = build_lldb_subroutine_output_commands(
                symbol_address=symbol_address,
                xtb_share=xtb_share,
                xyz=xyz,
                output_registers=output_registers,
                double_count=args.double_count,
                descriptor_words=args.descriptor_words,
            )
        elif args.probe == "h0-object":
            commands = build_lldb_h0_object_commands(
                symbol_address=symbol_address,
                xtb_share=xtb_share,
                xyz=xyz,
                object_register=args.object_register,
                slots=select_h0_object_slots(args.object_layout, args.object_slots),
                descriptor_words=args.descriptor_words,
                double_count=args.double_count,
            )
        elif args.probe == "h0-object-scan":
            commands = build_lldb_h0_object_scan_commands(
                symbol_address=symbol_address,
                xtb_share=xtb_share,
                xyz=xyz,
                object_register=args.object_register,
                scan_bytes=args.object_scan_bytes,
                descriptor_words=args.descriptor_words,
                double_count=args.double_count,
            )
        elif args.probe == "h0-diat-trafo":
            diat_trafo_address = _find_text_symbol(args.nm, xtb, DIAT_TRAFO_SYMBOL)
            commands = build_lldb_h0_diat_trafo_commands(
                symbol_address=symbol_address,
                diat_trafo_address=diat_trafo_address,
                xtb_share=xtb_share,
                xyz=xyz,
                descriptor_words=args.descriptor_words,
                double_count=args.double_count,
                capture_limit=args.diat_trafo_limit,
            )
        elif args.probe == "h0-overlap-cgto":
            overlap_cgto_address = _find_text_symbol(args.nm, xtb, OVERLAP_CGTO_SYMBOL)
            commands = build_lldb_h0_overlap_cgto_commands(
                symbol_address=symbol_address,
                overlap_cgto_address=overlap_cgto_address,
                xtb_share=xtb_share,
                xyz=xyz,
                descriptor_words=args.descriptor_words,
                double_count=args.double_count,
                cgto_words=args.cgto_words,
                capture_limit=args.overlap_cgto_limit,
            )
        elif args.probe == "h0-overlap-materialized":
            commands = build_lldb_h0_overlap_materialized_commands(
                symbol_address=symbol_address,
                materialized_address=args.overlap_materialized_address,
                xtb_share=xtb_share,
                xyz=xyz,
                cgto_words=args.cgto_words,
                capture_limit=args.overlap_materialized_limit,
            )
        elif args.probe == "qvszp-get-qeff":
            commands = build_lldb_qvszp_get_qeff_commands(
                qvszp_get_qeff_address=symbol_address,
                xtb_share=xtb_share,
                xyz=xyz,
                double_count=args.double_count,
                descriptor_words=args.descriptor_words,
                capture_limit=args.qvszp_get_qeff_limit,
            )
        elif args.probe == "qvszp-cgto-update":
            commands = build_lldb_qvszp_cgto_update_commands(
                qvszp_cgto_update_address=symbol_address,
                xtb_share=xtb_share,
                xyz=xyz,
                double_count=args.double_count,
                descriptor_words=args.descriptor_words,
                capture_limit=args.qvszp_cgto_update_limit,
            )
        elif args.probe in {
            "mctc-ncoord-get-coordination-number",
            "multicharge-get-charges",
            "multicharge-get-eeqbc-charges",
        }:
            if args.probe == "multicharge-get-charges":
                result_register = "x3"
                tag = "GXTB_MULTICHARGE_CHARGES"
            elif args.probe == "mctc-ncoord-get-coordination-number":
                result_register = "x3"
                tag = "GXTB_MCTC_NCOORD"
            else:
                result_register = "x2"
                tag = "GXTB_MULTICHARGE_EEQBC_CHARGES"
            commands = build_lldb_multicharge_charge_commands(
                charge_symbol_address=symbol_address,
                xtb_share=xtb_share,
                xyz=xyz,
                result_register=result_register,
                tag=tag,
                double_count=args.double_count,
                descriptor_words=args.descriptor_words,
                capture_limit=args.multicharge_charge_limit,
            )
        elif args.probe == "eeqbc-param-functions":
            param_symbol_addresses = {
                name: _find_text_symbol(args.nm, xtb, symbol)
                for name, symbol in MULTICHARGE_PARAM_EEQBC2025_SYMBOLS.items()
            }
            commands = build_lldb_eeqbc_param_commands(
                param_symbol_addresses=param_symbol_addresses,
                xtb_share=xtb_share,
                xyz=xyz,
                capture_limit=args.eeqbc_param_limit,
            )
        elif args.probe == "qvszp-get-coeffs":
            qvszp_get_coeffs_address = _find_text_symbol(
                args.nm, xtb, QVSZP_GET_COEFFS_SYMBOL
            )
            commands = build_lldb_qvszp_get_coeffs_commands(
                symbol_address=symbol_address,
                qvszp_get_coeffs_address=qvszp_get_coeffs_address,
                xtb_share=xtb_share,
                xyz=xyz,
                cgto_words=args.cgto_words,
                capture_limit=args.qvszp_get_coeffs_limit,
            )
        elif args.probe == "h0-multipole-cgto":
            multipole_cgto_address = _find_text_symbol(args.nm, xtb, MULTIPOLE_CGTO_SYMBOL)
            commands = build_lldb_h0_multipole_cgto_commands(
                symbol_address=symbol_address,
                multipole_cgto_address=multipole_cgto_address,
                xtb_share=xtb_share,
                xyz=xyz,
                descriptor_words=args.descriptor_words,
                double_count=args.double_count,
                cgto_words=args.cgto_words,
                capture_limit=args.multipole_cgto_limit,
            )
        elif args.probe == "repulsion-get-energy":
            commands = build_lldb_repulsion_energy_commands(
                symbol_address=symbol_address,
                xtb_share=xtb_share,
                xyz=xyz,
                energy_register=args.repulsion_energy_register,
                double_count=args.double_count,
                descriptor_words=args.descriptor_words,
                capture_limit=args.repulsion_energy_limit,
            )
        elif args.probe in {
            "repulsion-get-potential",
            "thirdorder-twobody-get-potential",
        }:
            commands = build_lldb_repulsion_potential_commands(
                symbol_address=symbol_address,
                xtb_share=xtb_share,
                xyz=xyz,
                potential_register=args.repulsion_potential_register,
                double_count=args.double_count,
                descriptor_words=args.descriptor_words,
                capture_limit=args.repulsion_potential_limit,
            )
        elif args.probe == "acp-get-acp":
            commands = build_lldb_acp_get_acp_commands(
                symbol_address=symbol_address,
                xtb_share=xtb_share,
                xyz=xyz,
                double_count=args.double_count,
                descriptor_words=args.descriptor_words,
                capture_limit=args.acp_get_acp_limit,
                output_offset=args.acp_output_offset,
                charge=args.charge,
                unpaired=args.unpaired,
            )
        elif args.probe == "scf-get-density":
            commands = build_lldb_scf_get_density_commands(
                symbol_address=symbol_address,
                xtb_share=xtb_share,
                xyz=xyz,
                double_count=args.double_count,
                descriptor_words=args.descriptor_words,
                capture_limit=args.scf_get_density_limit,
                charge=args.charge,
                unpaired=args.unpaired,
            )
        elif args.probe == "add-pot-to-h1-ranks":
            commands = build_lldb_add_pot_to_h1_rank_commands(
                symbol_address=symbol_address,
                xtb_share=xtb_share,
                xyz=xyz,
                descriptor_words=args.descriptor_words,
                capture_limit=args.add_pot_to_h1_limit,
                charge=args.charge,
                unpaired=args.unpaired,
            )
        elif args.probe == "scalar-writer-chain":
            scalar_writer_addresses = {
                name: _find_text_symbol(args.nm, xtb, symbol)
                for name, symbol in SCALAR_WRITER_SYMBOLS.items()
            }
            commands = build_lldb_scalar_writer_chain_commands(
                symbol_addresses=scalar_writer_addresses,
                xtb_share=xtb_share,
                xyz=xyz,
                descriptor_words=args.descriptor_words,
                capture_limit=args.scalar_writer_limit,
                charge=args.charge,
                unpaired=args.unpaired,
            )
        elif args.probe == "aes-dip-scale-use":
            commands = build_lldb_aes_dip_scale_use_commands(
                symbol_address=symbol_address,
                xtb_share=xtb_share,
                xyz=xyz,
                descriptor_words=args.descriptor_words,
                capture_limit=args.aes_dip_scale_use_limit,
                charge=args.charge,
                unpaired=args.unpaired,
            )
        elif args.probe == "mfx-get-kfock":
            commands = build_lldb_mfx_get_kfock_commands(
                symbol_address=symbol_address,
                xtb_share=xtb_share,
                xyz=xyz,
                double_count=args.double_count,
                descriptor_words=args.descriptor_words,
                capture_limit=args.mfx_get_kfock_limit,
                stack_slots=args.mfx_get_kfock_stack_slots,
                cache_scan_bytes=args.mfx_get_kfock_cache_scan_bytes,
                internal_snapshot_addresses=args.mfx_get_kfock_internal_snapshot_addresses,
                shell_scale_callsites=args.mfx_get_kfock_shell_scale_callsites,
                atom_hadamard_callsites=args.mfx_get_kfock_atom_hadamard_callsites,
                bo_scale_producer_snapshots=args.mfx_get_kfock_bo_scale_producer_snapshots,
                onsite_hadamard_callsites=args.mfx_get_kfock_onsite_hadamard_callsites,
                charge=args.charge,
                unpaired=args.unpaired,
            )
        elif args.probe == "mfx-get-bocorr-kmatrix":
            commands = build_lldb_mfx_get_bocorr_kmatrix_commands(
                symbol_address=symbol_address,
                xtb_share=xtb_share,
                xyz=xyz,
                double_count=args.double_count,
                descriptor_words=args.descriptor_words,
                capture_limit=args.mfx_get_bocorr_kmatrix_limit,
                result_descriptor_offset=args.mfx_get_bocorr_kmatrix_result_offset,
                reference_descriptor_offset=args.mfx_get_bocorr_kmatrix_reference_offset,
                strength_descriptor_offset=args.mfx_get_bocorr_kmatrix_strength_offset,
                steepness_scalar_offset=args.mfx_get_bocorr_kmatrix_steepness_offset,
                width_descriptor_offset=args.mfx_get_bocorr_kmatrix_width_offset,
                charge_exchange_scale_descriptor_offset=(
                    args.mfx_get_bocorr_kmatrix_charge_exchange_scale_offset
                ),
            )
        else:
            commands = build_lldb_h0_writeback_commands(
                symbol_address=symbol_address,
                writeback_address=args.writeback_address,
                reverse_writeback_address=args.reverse_writeback_address,
                xtb_share=xtb_share,
                xyz=xyz,
                capture_limit=args.writeback_limit,
                hamiltonian_stack_slot=args.hamiltonian_stack_slot,
                nao=args.nao,
                source_window_radius=args.writeback_source_window_radius,
                register_names=args.writeback_registers,
            )
        commands_path.write_text("\n".join(commands) + "\n", encoding="utf-8")

        proc = subprocess.run(
            [args.lldb, "-b", "-s", str(commands_path), str(xtb)],
            cwd=run_dir,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=args.timeout,
        )
        stdout_path = out.with_suffix(out.suffix + ".lldb_stdout.txt")
        stderr_path = out.with_suffix(out.suffix + ".lldb_stderr.txt")
        stdout_path.write_text(proc.stdout, encoding="utf-8", errors="replace")
        stderr_path.write_text(proc.stderr, encoding="utf-8", errors="replace")
        if proc.returncode != 0:
            raise RuntimeError(
                f"lldb exited with {proc.returncode}; see {stdout_path} and {stderr_path}"
            )

    if args.probe == "h0-object-scan":
        descriptors = parse_lldb_object_scan_dump(proc.stdout)
    elif args.probe == "h0-diat-trafo":
        descriptors = parse_lldb_diat_trafo_dump(proc.stdout)
    elif args.probe == "h0-overlap-cgto":
        descriptors = parse_lldb_overlap_cgto_dump(proc.stdout)
    elif args.probe == "h0-overlap-materialized":
        descriptors = parse_lldb_overlap_materialized_dump(proc.stdout)
    elif args.probe == "qvszp-get-qeff":
        descriptors = parse_lldb_qvszp_get_qeff_dump(proc.stdout)
    elif args.probe == "qvszp-cgto-update":
        descriptors = parse_lldb_qvszp_cgto_update_dump(proc.stdout)
    elif args.probe in {
        "mctc-ncoord-get-coordination-number",
        "multicharge-get-charges",
        "multicharge-get-eeqbc-charges",
    }:
        descriptors = parse_lldb_multicharge_charge_dump(proc.stdout)
    elif args.probe == "eeqbc-param-functions":
        descriptors = parse_lldb_eeqbc_param_dump(proc.stdout)
    elif args.probe == "qvszp-get-coeffs":
        descriptors = parse_lldb_qvszp_get_coeffs_dump(proc.stdout)
    elif args.probe == "h0-multipole-cgto":
        descriptors = parse_lldb_multipole_cgto_dump(proc.stdout)
    elif args.probe == "h0-writeback":
        descriptors = parse_lldb_h0_writeback_dump(proc.stdout)
    elif args.probe == "h0-entry-return":
        descriptors = parse_lldb_h0_entry_return_dump(proc.stdout)
    elif args.probe == "repulsion-get-energy":
        descriptors = parse_lldb_repulsion_energy_dump(proc.stdout)
    elif args.probe in {
        "repulsion-get-potential",
        "thirdorder-twobody-get-potential",
    }:
        descriptors = parse_lldb_repulsion_potential_dump(proc.stdout)
    elif args.probe == "acp-get-acp":
        descriptors = parse_lldb_acp_get_acp_dump(proc.stdout)
    elif args.probe == "scf-get-density":
        descriptors = parse_lldb_scf_get_density_dump(proc.stdout)
    elif args.probe == "add-pot-to-h1-ranks":
        descriptors = parse_lldb_add_pot_to_h1_rank_dump(proc.stdout)
    elif args.probe == "scalar-writer-chain":
        descriptors = parse_lldb_scalar_writer_chain_dump(proc.stdout)
    elif args.probe == "aes-dip-scale-use":
        descriptors = parse_lldb_aes_dip_scale_use_dump(proc.stdout)
    elif args.probe == "mfx-get-kfock":
        descriptors = parse_lldb_mfx_get_kfock_dump(proc.stdout)
    elif args.probe == "mfx-get-bocorr-kmatrix":
        descriptors = parse_lldb_mfx_get_bocorr_kmatrix_dump(proc.stdout)
    else:
        descriptors = parse_lldb_descriptor_dump(proc.stdout)
    payload = {
        "schema_version": 1,
        "source": {
            "binary": str(xtb),
            "xyz": str(xyz),
            "restart": str(restart) if restart is not None else None,
            "molden": str(molden) if molden is not None else None,
            "charge": args.charge if args.charge is not None else 0,
            "unpaired": args.unpaired if args.unpaired is not None else 0,
            "charge_flag_explicit": args.charge is not None,
            "unpaired_flag_explicit": args.unpaired is not None,
            "xtb_share": str(xtb_share),
            "probe": args.probe,
            "symbol": probe_symbol,
            "symbol_address": hex(symbol_address),
            "object_register": (
                args.object_register if args.probe in {"h0-object", "h0-object-scan"} else None
            ),
            "object_layout": args.object_layout if args.probe == "h0-object" else None,
            "object_scan_bytes": args.object_scan_bytes if args.probe == "h0-object-scan" else None,
            "diat_trafo_limit": args.diat_trafo_limit if args.probe == "h0-diat-trafo" else None,
            "overlap_cgto_limit": args.overlap_cgto_limit
            if args.probe == "h0-overlap-cgto"
            else None,
            "overlap_materialized_limit": args.overlap_materialized_limit
            if args.probe == "h0-overlap-materialized"
            else None,
            "overlap_materialized_address": hex(args.overlap_materialized_address)
            if args.probe == "h0-overlap-materialized"
            else None,
            "qvszp_get_coeffs_limit": args.qvszp_get_coeffs_limit
            if args.probe == "qvszp-get-coeffs"
            else None,
            "qvszp_get_qeff_limit": args.qvszp_get_qeff_limit
            if args.probe == "qvszp-get-qeff"
            else None,
            "qvszp_cgto_update_limit": args.qvszp_cgto_update_limit
            if args.probe == "qvszp-cgto-update"
            else None,
            "multicharge_charge_limit": args.multicharge_charge_limit
            if args.probe
            in {
                "mctc-ncoord-get-coordination-number",
                "multicharge-get-charges",
                "multicharge-get-eeqbc-charges",
            }
            else None,
            "eeqbc_param_limit": args.eeqbc_param_limit
            if args.probe == "eeqbc-param-functions"
            else None,
            "eeqbc_param_symbols": MULTICHARGE_PARAM_EEQBC2025_SYMBOLS
            if args.probe == "eeqbc-param-functions"
            else None,
            "multipole_cgto_limit": args.multipole_cgto_limit
            if args.probe == "h0-multipole-cgto"
            else None,
            "repulsion_energy_limit": args.repulsion_energy_limit
            if args.probe == "repulsion-get-energy"
            else None,
            "repulsion_energy_register": args.repulsion_energy_register
            if args.probe == "repulsion-get-energy"
            else None,
            "repulsion_potential_limit": args.repulsion_potential_limit
            if args.probe == "repulsion-get-potential"
            else None,
            "repulsion_potential_register": args.repulsion_potential_register
            if args.probe == "repulsion-get-potential"
            else None,
            "acp_get_acp_limit": args.acp_get_acp_limit
            if args.probe == "acp-get-acp"
            else None,
            "acp_output_offset": hex(args.acp_output_offset)
            if args.probe == "acp-get-acp"
            else None,
            "h0_entry_return_limit": args.h0_entry_return_limit
            if args.probe == "h0-entry-return"
            else None,
            "h0_output_stack_slot": args.hamiltonian_stack_slot
            if args.probe == "h0-entry-return"
            else None,
            "mfx_get_kfock_limit": args.mfx_get_kfock_limit
            if args.probe == "mfx-get-kfock"
            else None,
            "scf_get_density_limit": args.scf_get_density_limit
            if args.probe == "scf-get-density"
            else None,
            "add_pot_to_h1_limit_per_rank": args.add_pot_to_h1_limit
            if args.probe == "add-pot-to-h1-ranks"
            else None,
            "scalar_writer_limit_per_symbol": args.scalar_writer_limit
            if args.probe == "scalar-writer-chain"
            else None,
            "scalar_writer_symbols": SCALAR_WRITER_SYMBOLS
            if args.probe == "scalar-writer-chain"
            else None,
            "aes_dip_scale_use_limit": args.aes_dip_scale_use_limit
            if args.probe == "aes-dip-scale-use"
            else None,
            "mfx_get_kfock_stack_slots": args.mfx_get_kfock_stack_slots
            if args.probe == "mfx-get-kfock"
            else None,
            "mfx_get_kfock_cache_scan_bytes": hex(args.mfx_get_kfock_cache_scan_bytes)
            if args.probe == "mfx-get-kfock"
            else None,
            "mfx_get_bocorr_kmatrix_limit": args.mfx_get_bocorr_kmatrix_limit
            if args.probe == "mfx-get-bocorr-kmatrix"
            else None,
            "mfx_get_bocorr_kmatrix_result_offset": hex(
                args.mfx_get_bocorr_kmatrix_result_offset
            )
            if args.probe == "mfx-get-bocorr-kmatrix"
            else None,
            "mfx_get_bocorr_kmatrix_reference_offset": hex(
                args.mfx_get_bocorr_kmatrix_reference_offset
            )
            if args.probe == "mfx-get-bocorr-kmatrix"
            else None,
            "mfx_get_bocorr_kmatrix_strength_offset": hex(
                args.mfx_get_bocorr_kmatrix_strength_offset
            )
            if args.probe == "mfx-get-bocorr-kmatrix"
            else None,
            "mfx_get_bocorr_kmatrix_steepness_offset": hex(
                args.mfx_get_bocorr_kmatrix_steepness_offset
            )
            if args.probe == "mfx-get-bocorr-kmatrix"
            else None,
            "mfx_get_bocorr_kmatrix_width_offset": hex(
                args.mfx_get_bocorr_kmatrix_width_offset
            )
            if args.probe == "mfx-get-bocorr-kmatrix"
            else None,
            "mfx_get_bocorr_kmatrix_charge_exchange_scale_offset": hex(
                args.mfx_get_bocorr_kmatrix_charge_exchange_scale_offset
            )
            if args.probe == "mfx-get-bocorr-kmatrix"
            else None,
            "mfx_get_kfock_internal_snapshot_addresses": [
                hex(address) for address in args.mfx_get_kfock_internal_snapshot_addresses
            ]
            if args.probe == "mfx-get-kfock"
            else None,
            "mfx_get_kfock_shell_scale_callsites": [
                {"cluster": item["cluster"], "address": hex(int(item["address"]))}
                for item in args.mfx_get_kfock_shell_scale_callsites
            ]
            if args.probe == "mfx-get-kfock"
            else None,
            "mfx_get_kfock_atom_hadamard_callsites": [
                {
                    "cluster": item["cluster"],
                    "address": hex(int(item["address"])),
                    **(
                        {"after_address": hex(int(item["after_address"]))}
                        if item.get("after_address") is not None
                        else {}
                    ),
                }
                for item in args.mfx_get_kfock_atom_hadamard_callsites
            ]
            if args.probe == "mfx-get-kfock"
            else None,
            "mfx_get_kfock_onsite_hadamard_callsites": [
                {
                    "cluster": item["cluster"],
                    "helper": item["helper"],
                    "address": hex(int(item["address"])),
                    **(
                        {"after_address": hex(int(item["after_address"]))}
                        if item.get("after_address") is not None
                        else {}
                    ),
                }
                for item in args.mfx_get_kfock_onsite_hadamard_callsites
            ]
            if args.probe == "mfx-get-kfock"
            else None,
            "cgto_words": args.cgto_words
            if args.probe
            in {
                "h0-overlap-cgto",
                "h0-overlap-materialized",
                "qvszp-get-coeffs",
                "h0-multipole-cgto",
            }
            else None,
            "writeback_limit": args.writeback_limit if args.probe == "h0-writeback" else None,
            "writeback_source_window_radius": args.writeback_source_window_radius
            if args.probe == "h0-writeback"
            else None,
            "writeback_registers": args.writeback_registers
            if args.probe == "h0-writeback"
            else None,
            "writeback_address": hex(args.writeback_address)
            if args.probe == "h0-writeback"
            else None,
            "reverse_writeback_address": hex(args.reverse_writeback_address)
            if args.probe == "h0-writeback"
            else None,
            "hamiltonian_stack_slot": args.hamiltonian_stack_slot
            if args.probe == "h0-writeback"
            else None,
            "capture": "LLDB stop at symbol entry, preserve descriptor args or targeted runtime breakpoint state, parse tagged memory reads",
        },
        "nao": args.nao,
        "source_hashes_sha256": {
            field: hashlib.sha256(path.read_bytes()).hexdigest()
            for field, path in (("binary", xtb), ("xyz", xyz), ("restart", restart))
            if path is not None and path.is_file()
        },
        "descriptors": descriptors,
    }
    if args.probe == "h0-wrapper":
        payload["classified"] = classify_square_descriptors(
            payload["descriptors"], payload["nao"]
        )
    if args.probe == "h0-wrapper" and molden is not None:
        shell_map = parse_molden_shell_map(molden.read_text(encoding="utf-8", errors="replace"))
        payload["molden_shell_map"] = shell_map
        payload["ao_ratio_report"] = ao_ratio_report(
            payload["classified"]["overlap"],
            payload["classified"]["hamiltonian"],
            shell_map,
        )
    if args.probe == "h0-entry-return" and args.h0_entry_return_curate_call_index is not None:
        payload = h0_return_fixture_from_entry_return_capture(
            payload,
            call_index=args.h0_entry_return_curate_call_index,
            fixture_name=f"{xyz.stem} released g-xTB H0 return call {args.h0_entry_return_curate_call_index}",
        )
    if args.probe == "acp-get-acp" and args.acp_get_acp_curate_call_index is not None:
        payload = acp_fixture_from_entry_return_capture(
            payload,
            call_index=args.acp_get_acp_curate_call_index,
            fixture_name=f"{xyz.stem} isolated g-xTB H_ACP call {args.acp_get_acp_curate_call_index}",
        )
    if args.probe == "scf-get-density" and args.scf_get_density_curate_call_index is not None:
        payload = scf_solve_fock_fixture_from_lldb_capture(
            payload,
            call_index=args.scf_get_density_curate_call_index,
            fixture_name=(
                f"{xyz.stem} accepted-density g-xTB solve Fock "
                f"call {args.scf_get_density_curate_call_index}"
            ),
        )
    if args.probe == "mfx-get-kfock" and args.mfx_get_kfock_curate_call_index is not None:
        payload["source"]["raw_dump"] = str(out)
        curator = (
            minimal_kfock_fixture_from_lldb_capture
            if args.mfx_get_kfock_match_solve_fock is not None
            else mfx_get_kfock_fixture_from_lldb_capture
        )
        payload = curator(
            payload,
            call_index=args.mfx_get_kfock_curate_call_index,
            **(
                {"spin_index": args.spin_index}
                if curator is minimal_kfock_fixture_from_lldb_capture
                else {}
            ),
            fixture_name=(
                f"{args.owner_fixture or xyz.stem} matched g-xTB KFOCK "
                f"call {args.mfx_get_kfock_curate_call_index}"
            ),
        )
        if args.mfx_get_kfock_match_solve_fock is not None:
            if not args.owner_fixture:
                raise ValueError(
                    "--mfx-get-kfock-match-solve-fock requires --owner-fixture"
                )
            solve_path = args.mfx_get_kfock_match_solve_fock.resolve()
            _require_path(solve_path, "accepted-density solve-Fock fixture")
            solve_fixture = json.loads(solve_path.read_text(encoding="utf-8"))
            payload = match_curated_kfock_fixture_to_solve_fock(
                payload,
                solve_fixture,
                owner_fixture=args.owner_fixture,
                spin_index=args.spin_index,
            )
    if args.probe == "add-pot-to-h1-ranks" and args.add_pot_to_h1_match_owner is not None:
        if not args.owner_fixture:
            raise ValueError("--add-pot-to-h1-match-owner requires --owner-fixture")
        owner_path = args.add_pot_to_h1_match_owner.resolve()
        _require_path(owner_path, "schema-v2 O0 owner fixture")
        payload["source"]["raw_lldb_stdout"] = str(stdout_path)
        payload["source"]["raw_lldb_stderr"] = str(stderr_path)
        payload = curate_add_pot_to_h1_rank_capture(
            payload,
            json.loads(owner_path.read_text(encoding="utf-8")),
            owner_fixture=args.owner_fixture,
        )
    if args.probe == "scalar-writer-chain" and args.scalar_writer_match_owner is not None:
        if not args.owner_fixture:
            raise ValueError("--scalar-writer-match-owner requires --owner-fixture")
        owner_path = args.scalar_writer_match_owner.resolve()
        _require_path(owner_path, "schema-v2 O0 owner fixture")
        payload["source"]["raw_lldb_stdout"] = str(stdout_path)
        payload["source"]["raw_lldb_stderr"] = str(stderr_path)
        owner = json.loads(owner_path.read_text(encoding="utf-8"))
        if args.aes_source_dynamic_h1 is not None:
            dynamic_path = args.aes_source_dynamic_h1.resolve()
            _require_path(dynamic_path, "schema-v2 dynamic-H1 fixture")
            payload = curate_aes_source_capture(
                payload,
                json.loads(dynamic_path.read_text(encoding="utf-8")),
                owner,
                owner_fixture=args.owner_fixture,
            )
        else:
            payload = curate_scalar_writer_chain_capture(
                payload,
                owner,
                owner_fixture=args.owner_fixture,
            )
    _write_json(out, payload)
    return payload


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.compose_one_electron:
        missing = [
            flag
            for flag, value in (
                ("--h0-fixture", args.h0_fixture),
                ("--acp-fixture", args.acp_fixture),
                ("--solve-fock-fixture", args.solve_fock_fixture),
                ("--owner-fixture", args.owner_fixture),
            )
            if value is None
        ]
        if missing:
            raise ValueError(
                "--compose-one-electron requires " + ", ".join(missing)
            )
        compose_one_electron_fixture_files(
            h0_path=args.h0_fixture.resolve(),
            acp_path=args.acp_fixture.resolve(),
            solve_fock_path=args.solve_fock_fixture.resolve(),
            owner_fixture=args.owner_fixture,
            out_path=args.out.resolve(),
        )
        print(f"wrote {args.out}\ndescriptors: curated")
        return
    payload = run_dump(args)
    if args.probe == "h0-wrapper":
        classified = payload["classified"]
        print(
            textwrap.dedent(
                f"""\
                wrote {args.out}
                overlap descriptor: {classified['overlap_descriptor']}
                hamiltonian descriptor: {classified['hamiltonian_descriptor']}
                """
            ).strip()
        )
    else:
        labels = []
        descriptors = payload.get("descriptors")
        if not isinstance(descriptors, list):
            matched_call = payload.get("matched_kfock_call_index")
            label = f"matched-call{matched_call}" if isinstance(matched_call, int) else "curated"
            print(f"wrote {args.out}\ndescriptors: {label}")
            return
        for idx, descriptor in enumerate(descriptors):
            call_label = (
                f"call{descriptor['call_index']}" if "call_index" in descriptor else None
            )
            labels.append(
                descriptor.get("name") or descriptor.get("offset_hex") or call_label or str(idx)
            )
        print(f"wrote {args.out}\ndescriptors: {', '.join(labels)}")


if __name__ == "__main__":
    main()
