#!/usr/bin/env python3
"""Extract compact semantic call slices from x64 g-xTB ``get_kfock`` C.

Raw Rizin/rev.ng C remains under ``tmp/decomp``.  This script reduces the
helper-heavy ``get_kfock`` output to the call clusters that are useful for the
safe Rust port: helper order, stack descriptors, object-slot offsets, and
literal selectors.  The report is intentionally small enough to review before
manual production changes.
"""

from __future__ import annotations

import argparse
import json
import re
import struct
from dataclasses import dataclass
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_GET_KFOCK_C = (
    REPO_ROOT
    / "tmp/decomp/revng/prescf/rizin_exchange/exchange_fock_get_kfock.a.rz-ghidra.clean.c"
)
DEFAULT_GET_GONS_C = (
    REPO_ROOT
    / "tmp/decomp/revng/prescf/rizin_exchange/helpers/tblite_exchange_fock_mp_get_gons__a.c"
)
DEFAULT_GET_GONS_WORKER_C = (
    REPO_ROOT
    / "tmp/decomp/revng/prescf/rizin_exchange/helpers/fcn.0804d862_get_gons_worker_body.c"
)
DEFAULT_GET_GONS_WORKER_ASM = (
    REPO_ROOT
    / "tmp/decomp/revng/prescf/rizin_exchange/helpers/fcn.0804d862_get_gons_worker_body.asm"
)
DEFAULT_KFOCK_OUTLINED_WORKER_ASM = (
    REPO_ROOT
    / "tmp/decomp/revng/prescf/rizin_exchange/helpers/fcn.08016cf2_get_kfock_outlined_worker_body.asm"
)
DEFAULT_KFOCK_POST_CLUSTER3_WORKER_ASM = (
    REPO_ROOT
    / "tmp/decomp/revng/prescf/rizin_exchange/helpers/fcn.0801667b_get_kfock_post_cluster3_worker_body.asm"
)
DEFAULT_OUT_DIR = REPO_ROOT / "tmp/decomp/revng/prescf/rizin_exchange/reports"

ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
HELPER_RE = re.compile(
    r"sym\.tblite_exchange_fock_mp_"
    r"(shell_hadamard_add|atom_hadamard_add|onsite_fx_hadamard_add|"
    r"onsite_ri_hadamard_add|onsite_fx_symv)\b"
)
STACK_DESCRIPTOR_RE = re.compile(r"&((?:var|uStack|iStack|pcStack|piStack)_[0-9A-Za-z]+h?)")
STACK_ARG_ASSIGN_RE = re.compile(
    r"\*\([^)]+\)\s*\((?:\(int64_t\)piVar31|var_450h)\s*\+\s*(-(?:0x[0-9a-fA-F]+|\d+))\)\s*=\s*([^;]+);"
)
RETURN_ADDRESS_RE = re.compile(r"^0x80[0-9a-fA-F]{5,}$")
OBJECT_SLOT_RE = re.compile(r"\+\s*(0x[0-9a-fA-F]+)")
NLITPACK_RE = re.compile(r"obj\.__NLITPACK_[A-Za-z0-9_.]+")
BLAS_LEVEL3_RE = re.compile(r"\btblite_blas_level3_mp_wrap_(dsymm|dgemm)_\b")
BLAS_LEVEL1_RE = re.compile(r"\btblite_blas_level1_mp_wrap_(daxpy)_\b")
DAXPY_DESCRIPTOR_RE = re.compile(r"\b((?:iStack|var)_[0-9A-Za-z]+h?)\b")
KFOCK_OUTLINED_WORKER_RE = re.compile(r"\bfcn\.08016cf2\s*\(")
KFOCK_POST_CLUSTER3_WORKER_RE = re.compile(r"\bfcn\.0801667b\s*\(")
KFOCK_ELEMENTWISE_PRODUCT_TARGETS = ("iStack_920",)
KFOCK_ELEMENTWISE_PRODUCT_SOURCES = ("var_760h",)
GONS_WORKER_RE = re.compile(r"\b(fcn\.[0-9a-fA-F]+)\s*\(")
GONS_OUTPUT_RE = re.compile(r"&((?:arg_10h|arg_18h|arg_20h|arg_28h))")
GONS_DESCRIPTOR_RE = re.compile(r"\b(arg_10h|arg_18h|arg_20h|arg_28h)\b")
GONS_POINTER_BINDING_RE = re.compile(
    r"\b([A-Za-z_][A-Za-z0-9_]*)\s*=\s*\*\(([^)]+)\)\s*(arg_10h|arg_18h|arg_20h|arg_28h)\b"
)
MEMORY_ZERO_WRITE_RE = re.compile(
    r"\*\s*(?:\([^)]*\)\s*)?(?:\([^;\n]*\)|[A-Za-z_][A-Za-z0-9_]*(?:\[[^\]]+\])?)\s*=\s*0\b"
)
HEX_FLOAT_RE = re.compile(r"0x[0-9a-fA-F]{16}")
GONS_ARITHMETIC_RE = re.compile(r"\b(?:vmulsd_avx|vaddsd_avx|vsubsd_avx|vfmadd\w*|vfmsub\w*)\b")
GONS_ARITHMETIC_SYMBOL_RE = re.compile(
    r"\b(?:var_[0-9A-Za-z]+h?|[a-z]{1,3}Var[0-9]+|[iu]Stack_[0-9A-Za-z]+h?)\b"
)
GONS_ASM_STORE_RE = re.compile(
    r"vmovsd\s+qword\s+\[(?P<base>[a-z0-9]+)\s+\+\s+(?P<index>[a-z0-9]+)\],\s*(?P<value>xmm[0-9]+)"
)
GONS_ASM_LOAD_RE = re.compile(
    r"vmovsd\s+(?P<value>xmm[0-9]+),\s*qword\s+\[(?P<base>[a-z0-9]+)\s+\+\s+(?P<index>[a-z0-9]+)\]"
)
GONS_ASM_MUL_MEMORY_RE = re.compile(
    r"vmulsd\s+(?P<value>xmm[0-9]+),\s*(?P<src>xmm[0-9]+),\s*qword\s+\[(?P<base>[a-z0-9]+)\s+\+\s+(?P<index>[a-z0-9]+)\]"
)
ASM_MOV_QWORD_VAR_RE = re.compile(
    r"\bmov\s+(?P<dst>[a-z0-9]+),\s*qword\s+\[(?P<var>var_[0-9A-Za-z]+h?)\]"
)
ASM_MOV_REG_RE = re.compile(r"\bmov\s+(?P<dst>[a-z0-9]+),\s*(?P<src>[a-z0-9]+)\b")
ASM_LEA_SUM_RE = re.compile(
    r"\blea\s+(?P<dst>[a-z0-9]+),\s*\[(?P<lhs>[a-z0-9]+)\s+\+\s+(?P<rhs>[a-z0-9]+)\]"
)
ASM_ADD_QWORD_VAR_RE = re.compile(
    r"\badd\s+(?P<dst>[a-z0-9]+),\s*qword\s+\[(?P<var>var_[0-9A-Za-z]+h?)\]"
)
ASM_IMUL_REG_RE = re.compile(r"\bimul\s+(?P<dst>[a-z0-9]+),\s*(?P<src>[a-z0-9]+)\b")
ASM_IMUL_QWORD_VAR_RE = re.compile(
    r"\bimul\s+(?P<dst>[a-z0-9]+),\s*qword\s+\[(?P<var>var_[0-9A-Za-z]+h?)\]"
)
EXCHANGE_OBJECT_SLOTS = {
    "0x4c",
    "0x58",
    "0xa0",
    "0xe8",
    "0x130",
    "0x140",
    "0x1a0",
    "0x290",
    "0x350",
}


@dataclass(frozen=True)
class KfockCall:
    line: int
    helper: str
    text: str
    object_expression: str | None
    stack_descriptors: tuple[str, ...]
    object_slots: tuple[str, ...]
    literal_selectors: tuple[str, ...]
    explicit_descriptors: tuple[str, ...]
    hidden_stack_args: tuple[tuple[str, str], ...]

    def to_json(self) -> dict[str, object]:
        return {
            "line": self.line,
            "helper": self.helper,
            "object_expression": self.object_expression,
            "stack_descriptors": list(self.stack_descriptors),
            "object_slots": list(self.object_slots),
            "literal_selectors": list(self.literal_selectors),
            "explicit_descriptors": list(self.explicit_descriptors),
            "hidden_stack_args": [
                {"offset": offset, "value": value}
                for offset, value in self.hidden_stack_args
            ],
            "text": compact(self.text, 480),
        }


@dataclass(frozen=True)
class KfockCluster:
    start_line: int
    end_line: int
    helpers: tuple[str, ...]
    stack_descriptors: tuple[str, ...]
    object_slots: tuple[str, ...]
    literal_selectors: tuple[str, ...]
    calls: tuple[KfockCall, ...]

    def to_json(self) -> dict[str, object]:
        return {
            "start_line": self.start_line,
            "end_line": self.end_line,
            "helpers": list(self.helpers),
            "stack_descriptors": list(self.stack_descriptors),
            "object_slots": list(self.object_slots),
            "literal_selectors": list(self.literal_selectors),
            "calls": [call.to_json() for call in self.calls],
        }


@dataclass(frozen=True)
class GonsArithmeticFragment:
    line: int
    symbols: tuple[str, ...]
    text: str

    def to_json(self) -> dict[str, object]:
        return {
            "line": self.line,
            "symbols": list(self.symbols),
            "text": compact(self.text, 480),
        }


@dataclass(frozen=True)
class GonsSemanticOperation:
    name: str
    rust_expression: str
    evidence_lines: tuple[int, ...]
    evidence: str

    def to_json(self) -> dict[str, object]:
        return {
            "name": self.name,
            "rust_expression": self.rust_expression,
            "evidence_lines": list(self.evidence_lines),
            "evidence": compact(self.evidence, 480),
        }


@dataclass(frozen=True)
class GonsStoreDestination:
    name: str
    value_register: str
    base_register: str
    index_register: str
    base_origin: str | None
    index_origin: str | None
    evidence_lines: tuple[int, ...]
    evidence: str

    def to_json(self) -> dict[str, object]:
        return {
            "name": self.name,
            "value_register": self.value_register,
            "base_register": self.base_register,
            "index_register": self.index_register,
            "base_origin": self.base_origin,
            "index_origin": self.index_origin,
            "evidence_lines": list(self.evidence_lines),
            "evidence": compact(self.evidence, 480),
        }


@dataclass(frozen=True)
class GonsSourceLoad:
    name: str
    value_register: str
    base_register: str
    index_register: str
    base_origin: str | None
    index_origin: str | None
    evidence_lines: tuple[int, ...]
    evidence: str

    def to_json(self) -> dict[str, object]:
        return {
            "name": self.name,
            "value_register": self.value_register,
            "base_register": self.base_register,
            "index_register": self.index_register,
            "base_origin": self.base_origin,
            "index_origin": self.index_origin,
            "evidence_lines": list(self.evidence_lines),
            "evidence": compact(self.evidence, 480),
        }


@dataclass(frozen=True)
class GonsReport:
    worker: str | None
    output_descriptors: tuple[str, ...]
    zeroed_descriptors: tuple[str, ...]
    worker_pointer_bindings: tuple[tuple[str, str, str], ...]
    worker_constants: tuple[tuple[str, float, str], ...]
    worker_arithmetic_fragments: tuple[GonsArithmeticFragment, ...]
    worker_semantic_operations: tuple[GonsSemanticOperation, ...]
    worker_source_loads: tuple[GonsSourceLoad, ...]
    worker_store_destinations: tuple[GonsStoreDestination, ...]

    def to_json(self) -> dict[str, object]:
        return {
            "worker": self.worker,
            "output_descriptors": list(self.output_descriptors),
            "zeroed_descriptors": list(self.zeroed_descriptors),
            "worker_pointer_bindings": [
                {
                    "descriptor": descriptor,
                    "local": local,
                    "pointer_type": pointer_type,
                }
                for descriptor, local, pointer_type in self.worker_pointer_bindings
            ],
            "worker_constants": [
                {
                    "hex": hex_value,
                    "value": value,
                    "label": label,
                }
                for hex_value, value, label in self.worker_constants
            ],
            "worker_arithmetic_fragments": [
                fragment.to_json() for fragment in self.worker_arithmetic_fragments
            ],
            "worker_semantic_operations": [
                operation.to_json() for operation in self.worker_semantic_operations
            ],
            "worker_source_loads": [
                source_load.to_json()
                for source_load in self.worker_source_loads
            ],
            "worker_store_destinations": [
                destination.to_json()
                for destination in self.worker_store_destinations
            ],
        }


@dataclass(frozen=True)
class KfockSourceSetupEvent:
    line: int
    kind: str
    text: str
    descriptors: tuple[str, ...]
    hidden_stack_args: tuple[tuple[str, str], ...]
    literal_selectors: tuple[str, ...]
    source_factor_descriptor: str | None = None

    def to_json(self) -> dict[str, object]:
        return {
            "line": self.line,
            "kind": self.kind,
            "descriptors": list(self.descriptors),
            "source_factor_descriptor": self.source_factor_descriptor,
            "hidden_stack_args": [
                {"offset": offset, "value": value}
                for offset, value in self.hidden_stack_args
            ],
            "literal_selectors": list(self.literal_selectors),
            "text": compact(self.text, 480),
        }


@dataclass(frozen=True)
class KfockHadamardSourceAlias:
    cluster: str
    descriptors: tuple[str, ...]
    source_base: str
    pointer_expression: str
    evidence_lines: tuple[int, ...]
    evidence: str

    def to_json(self) -> dict[str, object]:
        return {
            "cluster": self.cluster,
            "descriptors": list(self.descriptors),
            "source_base": self.source_base,
            "pointer_expression": self.pointer_expression,
            "evidence_lines": list(self.evidence_lines),
            "evidence": compact(self.evidence, 480),
        }


@dataclass(frozen=True)
class KfockShellScaleArg4Role:
    cluster: str
    source_expression: str
    object_slot: str
    source_descriptor: str
    evidence_line: int
    evidence: str

    def to_json(self) -> dict[str, object]:
        return {
            "cluster": self.cluster,
            "source_expression": self.source_expression,
            "object_slot": self.object_slot,
            "source_descriptor": self.source_descriptor,
            "evidence_line": self.evidence_line,
            "evidence": compact(self.evidence, 480),
        }


@dataclass(frozen=True)
class KfockPostHadamardSourceUpdate:
    after_cluster: str
    kind: str
    source: str
    target: str
    pointer_expression: str
    evidence_lines: tuple[int, ...]
    evidence: str

    def to_json(self) -> dict[str, object]:
        return {
            "after_cluster": self.after_cluster,
            "kind": self.kind,
            "source": self.source,
            "target": self.target,
            "pointer_expression": self.pointer_expression,
            "evidence_lines": list(self.evidence_lines),
            "evidence": compact(self.evidence, 480),
        }


@dataclass(frozen=True)
class KfockPostCluster3WorkerCall:
    worker: str
    serial_line: int
    fork_line: int
    fork_arg_count: int
    serial_descriptors: tuple[str, ...]
    fork_descriptors: tuple[str, ...]
    serial_scalar_args: tuple[str, ...]
    loop_index_slot: str
    post_call_loop_increment: str
    fork_hidden_stack_args: tuple[tuple[str, str], ...]
    evidence: str

    def to_json(self) -> dict[str, object]:
        return {
            "worker": self.worker,
            "serial_line": self.serial_line,
            "fork_line": self.fork_line,
            "fork_arg_count": self.fork_arg_count,
            "serial_descriptors": list(self.serial_descriptors),
            "fork_descriptors": list(self.fork_descriptors),
            "serial_scalar_args": list(self.serial_scalar_args),
            "loop_index_slot": self.loop_index_slot,
            "post_call_loop_increment": self.post_call_loop_increment,
            "fork_hidden_stack_args": [
                {"offset": offset, "value": value}
                for offset, value in self.fork_hidden_stack_args
            ],
            "evidence": compact(self.evidence, 720),
        }


@dataclass(frozen=True)
class KfockOutlinedWorkerEntryLoadRole:
    label: str
    descriptor: str | None
    source_expression: str
    loaded_value: str
    local_stack_slot: str
    evidence_addresses: tuple[str, ...]
    evidence_lines: tuple[int, ...]
    evidence: str

    def to_json(self) -> dict[str, object]:
        return {
            "label": self.label,
            "descriptor": self.descriptor,
            "source_expression": self.source_expression,
            "loaded_value": self.loaded_value,
            "local_stack_slot": self.local_stack_slot,
            "evidence_addresses": list(self.evidence_addresses),
            "evidence_lines": list(self.evidence_lines),
            "evidence": compact(self.evidence, 480),
        }


@dataclass(frozen=True)
class KfockOutlinedWorkerTailSlotRole:
    role: str
    local_stack_slot: str
    register: str
    evidence_lines: tuple[int, ...]
    evidence: str

    def to_json(self) -> dict[str, object]:
        return {
            "role": self.role,
            "local_stack_slot": self.local_stack_slot,
            "register": self.register,
            "evidence_lines": list(self.evidence_lines),
            "evidence": compact(self.evidence, 480),
        }


@dataclass(frozen=True)
class KfockOutlinedWorkerTailSlotSeedRole:
    role: str
    local_stack_slot: str
    source_expression: str
    source_descriptors: tuple[str, ...]
    evidence_addresses: tuple[str, ...]
    evidence_lines: tuple[int, ...]
    evidence: str

    def to_json(self) -> dict[str, object]:
        return {
            "role": self.role,
            "local_stack_slot": self.local_stack_slot,
            "source_expression": self.source_expression,
            "source_descriptors": list(self.source_descriptors),
            "evidence_addresses": list(self.evidence_addresses),
            "evidence_lines": list(self.evidence_lines),
            "evidence": compact(self.evidence, 480),
        }


@dataclass(frozen=True)
class KfockOutlinedWorkerSourceOperandRole:
    branch: str
    field: str
    operand_expression: str
    evidence_addresses: tuple[str, ...]
    evidence_lines: tuple[int, ...]
    evidence: str

    def to_json(self) -> dict[str, object]:
        return {
            "branch": self.branch,
            "field": self.field,
            "operand_expression": self.operand_expression,
            "evidence_addresses": list(self.evidence_addresses),
            "evidence_lines": list(self.evidence_lines),
            "evidence": compact(self.evidence, 480),
        }


@dataclass(frozen=True)
class KfockOutlinedWorkerSourceBaseRole:
    branch: str
    field: str
    base_register: str
    base_expression: str
    evidence_addresses: tuple[str, ...]
    evidence_lines: tuple[int, ...]
    evidence: str

    def to_json(self) -> dict[str, object]:
        return {
            "branch": self.branch,
            "field": self.field,
            "base_register": self.base_register,
            "base_expression": self.base_expression,
            "evidence_addresses": list(self.evidence_addresses),
            "evidence_lines": list(self.evidence_lines),
            "evidence": compact(self.evidence, 480),
        }


@dataclass(frozen=True)
class KfockOutlinedWorkerSourceBaseSeedRole:
    local_stack_slot: str
    seed_expression: str
    source_descriptors: tuple[str, ...]
    evidence_addresses: tuple[str, ...]
    evidence_lines: tuple[int, ...]
    evidence: str

    def to_json(self) -> dict[str, object]:
        return {
            "local_stack_slot": self.local_stack_slot,
            "seed_expression": self.seed_expression,
            "source_descriptors": list(self.source_descriptors),
            "evidence_addresses": list(self.evidence_addresses),
            "evidence_lines": list(self.evidence_lines),
            "evidence": compact(self.evidence, 480),
        }


@dataclass(frozen=True)
class KfockOutlinedWorkerSourceViewDescriptorRole:
    branch: str
    field: str
    local_stack_slot: str
    base_expression: str
    source_descriptors: tuple[str, ...]
    value_offset_rule: str
    evidence_addresses: tuple[str, ...]
    evidence_lines: tuple[int, ...]
    evidence: str

    def to_json(self) -> dict[str, object]:
        return {
            "branch": self.branch,
            "field": self.field,
            "local_stack_slot": self.local_stack_slot,
            "base_expression": self.base_expression,
            "source_descriptors": list(self.source_descriptors),
            "value_offset_rule": self.value_offset_rule,
            "evidence_addresses": list(self.evidence_addresses),
            "evidence_lines": list(self.evidence_lines),
            "evidence": compact(self.evidence, 480),
        }


@dataclass(frozen=True)
class KfockSliceReport:
    hadamard_clusters: tuple[KfockCluster, ...]
    hadamard_source_aliases: tuple[KfockHadamardSourceAlias, ...]
    shell_scale_arg4_roles: tuple[KfockShellScaleArg4Role, ...]
    post_hadamard_source_updates: tuple[KfockPostHadamardSourceUpdate, ...]
    post_cluster3_worker_call: KfockPostCluster3WorkerCall | None
    onsite_fx_symv_lines: tuple[int, ...]
    get_gons: GonsReport
    source_setup_events: tuple[KfockSourceSetupEvent, ...]
    outlined_worker_semantic_operations: tuple[GonsSemanticOperation, ...]
    outlined_worker_entry_load_roles: tuple[KfockOutlinedWorkerEntryLoadRole, ...]
    outlined_worker_source_operand_roles: tuple[KfockOutlinedWorkerSourceOperandRole, ...]
    outlined_worker_source_base_roles: tuple[KfockOutlinedWorkerSourceBaseRole, ...]
    outlined_worker_source_base_seed_roles: tuple[
        KfockOutlinedWorkerSourceBaseSeedRole, ...
    ]
    outlined_worker_mixed_source_base_seed_roles: tuple[
        KfockOutlinedWorkerSourceBaseSeedRole, ...
    ]
    outlined_worker_source_view_descriptor_roles: tuple[
        KfockOutlinedWorkerSourceViewDescriptorRole, ...
    ]
    outlined_worker_tail_slots: tuple[KfockOutlinedWorkerTailSlotRole, ...]
    outlined_worker_tail_slot_seed_roles: tuple[KfockOutlinedWorkerTailSlotSeedRole, ...]
    post_cluster3_worker_semantic_operations: tuple[GonsSemanticOperation, ...]

    def to_json(self) -> dict[str, object]:
        return {
            "name": "gxtb_get_kfock",
            "source_setup_events": [event.to_json() for event in self.source_setup_events],
            "outlined_worker_semantic_operations": [
                operation.to_json()
                for operation in self.outlined_worker_semantic_operations
            ],
            "outlined_worker_entry_load_roles": [
                role.to_json() for role in self.outlined_worker_entry_load_roles
            ],
            "outlined_worker_source_operand_roles": [
                role.to_json() for role in self.outlined_worker_source_operand_roles
            ],
            "outlined_worker_source_base_roles": [
                role.to_json() for role in self.outlined_worker_source_base_roles
            ],
            "outlined_worker_source_base_seed_roles": [
                role.to_json()
                for role in self.outlined_worker_source_base_seed_roles
            ],
            "outlined_worker_mixed_source_base_seed_roles": [
                role.to_json()
                for role in self.outlined_worker_mixed_source_base_seed_roles
            ],
            "outlined_worker_source_view_descriptor_roles": [
                role.to_json()
                for role in self.outlined_worker_source_view_descriptor_roles
            ],
            "outlined_worker_tail_slots": [
                slot.to_json() for slot in self.outlined_worker_tail_slots
            ],
            "outlined_worker_tail_slot_seed_roles": [
                slot.to_json() for slot in self.outlined_worker_tail_slot_seed_roles
            ],
            "post_cluster3_worker_semantic_operations": [
                operation.to_json()
                for operation in self.post_cluster3_worker_semantic_operations
            ],
            "hadamard_clusters": [cluster.to_json() for cluster in self.hadamard_clusters],
            "hadamard_source_aliases": [
                alias.to_json() for alias in self.hadamard_source_aliases
            ],
            "shell_scale_arg4_roles": [
                role.to_json() for role in self.shell_scale_arg4_roles
            ],
            "post_hadamard_source_updates": [
                update.to_json() for update in self.post_hadamard_source_updates
            ],
            "post_cluster3_worker_call": (
                self.post_cluster3_worker_call.to_json()
                if self.post_cluster3_worker_call is not None
                else None
            ),
            "onsite_fx_symv_lines": list(self.onsite_fx_symv_lines),
            "get_gons": self.get_gons.to_json(),
        }

    def to_markdown(self) -> str:
        lines = [
            "# g-xTB get_kfock Semantic Slice",
            "",
            "Raw decompiler output stays under `tmp/decomp`; this report records the reviewable helper-call choreography used by the safe Rust port.",
            "",
            "## get_gons",
            "",
            f"- outlined worker: `{self.get_gons.worker or 'unknown'}`",
            "- output descriptors: "
            + (
                ", ".join(f"`{name}`" for name in self.get_gons.output_descriptors)
                if self.get_gons.output_descriptors
                else "none found"
            ),
            "- zeroed descriptors before worker: "
            + (
                ", ".join(f"`{name}`" for name in self.get_gons.zeroed_descriptors)
                if self.get_gons.zeroed_descriptors
                else "none found"
            ),
            "- worker pointer bindings: "
            + (
                ", ".join(
                    f"`{descriptor}` -> `{local}` ({pointer_type})"
                    for descriptor, local, pointer_type in self.get_gons.worker_pointer_bindings
                )
                if self.get_gons.worker_pointer_bindings
                else "none found"
            ),
            "- worker scalar constants: "
            + (
                ", ".join(
                    f"`{hex_value}` = {value:g} ({label})"
                    for hex_value, value, label in self.get_gons.worker_constants
                )
                if self.get_gons.worker_constants
                else "none found"
            ),
            "- worker arithmetic fragments: "
            + (
                "; ".join(
                    f"line {fragment.line} symbols={','.join(fragment.symbols) or 'none'}"
                    for fragment in self.get_gons.worker_arithmetic_fragments
                )
                if self.get_gons.worker_arithmetic_fragments
                else "none found"
            ),
            "- Rust-like semantic operations: "
            + (
                "; ".join(
                    f"`{operation.name}` lines={','.join(str(line) for line in operation.evidence_lines)}"
                    for operation in self.get_gons.worker_semantic_operations
                )
                if self.get_gons.worker_semantic_operations
                else "none found"
            ),
            "- worker source loads: "
            + (
                "; ".join(
                    f"`{source_load.name}` {source_load.value_register}<-[{source_load.base_register}+{source_load.index_register}]"
                    f" origin=[{source_load.base_origin or '?'}+{source_load.index_origin or '?'}]"
                    f" lines={','.join(str(line) for line in source_load.evidence_lines)}"
                    for source_load in self.get_gons.worker_source_loads
                )
                if self.get_gons.worker_source_loads
                else "none found"
            ),
            "- worker store destinations: "
            + (
                "; ".join(
                    f"`{destination.name}` {destination.value_register}->[{destination.base_register}+{destination.index_register}]"
                    f" origin=[{destination.base_origin or '?'}+{destination.index_origin or '?'}]"
                    f" lines={','.join(str(line) for line in destination.evidence_lines)}"
                    for destination in self.get_gons.worker_store_destinations
                )
                if self.get_gons.worker_store_destinations
                else "none found"
            ),
            "",
            "## onsite_fx_symv",
            "",
            "- lines: "
            + (
                ", ".join(str(line) for line in self.onsite_fx_symv_lines)
                if self.onsite_fx_symv_lines
                else "none found"
            ),
        ]
        lines.extend(
            [
                "## Shell Scale Arg4 Roles",
                "",
            ]
        )
        if not self.shell_scale_arg4_roles:
            lines.append("- none found")
        for role in self.shell_scale_arg4_roles:
            lines.append(
                f"- `{role.cluster}` `{role.object_slot}` from `{role.source_expression}` "
                f"source `{role.source_descriptor}` line {role.evidence_line}"
            )
        lines.extend(["", "## Source Setup Events", ""])
        if not self.source_setup_events:
            lines.append("- none found")
        for event in self.source_setup_events:
            hidden_args = (
                ", ".join(
                    f"`{offset}` = `{value}`" for offset, value in event.hidden_stack_args
                )
                if event.hidden_stack_args
                else "none"
            )
            descriptors = (
                ", ".join(f"`{descriptor}`" for descriptor in event.descriptors)
                if event.descriptors
                else "none"
            )
            source_factor = (
                f"`{event.source_factor_descriptor}`"
                if event.source_factor_descriptor is not None
                else "none"
            )
            literals = (
                ", ".join(f"`{literal}`" for literal in event.literal_selectors)
                if event.literal_selectors
                else "none"
            )
            lines.extend(
                [
                    f"- line {event.line} `{event.kind}`",
                    f"  - descriptors: {descriptors}",
                    f"  - source factor descriptor: {source_factor}",
                    f"  - hidden stack args: {hidden_args}",
                    f"  - literal selectors: {literals}",
                ]
            )
        lines.extend(
            [
                "",
                "## Outlined Worker",
                "",
                "- Rust-like semantic operations: "
                + (
                    "; ".join(
                        f"`{operation.name}` lines={','.join(str(line) for line in operation.evidence_lines)}"
                        for operation in self.outlined_worker_semantic_operations
                    )
                    if self.outlined_worker_semantic_operations
                    else "none found"
                ),
                "- Entry load roles: "
                + (
                    "; ".join(
                        f"`{role.label}` {role.descriptor or 'raw'} "
                        f"{role.source_expression}->{role.loaded_value} "
                        f"slot={role.local_stack_slot} "
                        f"addrs={','.join(role.evidence_addresses)}"
                        for role in self.outlined_worker_entry_load_roles
                    )
                    if self.outlined_worker_entry_load_roles
                    else "none found"
                ),
                "- Tail slot roles: "
                + (
                    "; ".join(
                        f"`{slot.role}` {slot.local_stack_slot}->{slot.register} "
                        f"lines={','.join(str(line) for line in slot.evidence_lines)}"
                        for slot in self.outlined_worker_tail_slots
                    )
                    if self.outlined_worker_tail_slots
                    else "none found"
                ),
                "- Tail slot seed roles: "
                + (
                    "; ".join(
                        f"`{slot.role}` {slot.local_stack_slot} "
                        f"from {slot.source_expression} "
                        f"descriptors={','.join(slot.source_descriptors) or 'unresolved'} "
                        f"addrs={','.join(slot.evidence_addresses)}"
                        for slot in self.outlined_worker_tail_slot_seed_roles
                    )
                    if self.outlined_worker_tail_slot_seed_roles
                    else "none found"
                ),
                "- Source operand roles: "
                + (
                    "; ".join(
                        f"`{role.branch}.{role.field}` {role.operand_expression} "
                        f"addrs={','.join(role.evidence_addresses)}"
                        for role in self.outlined_worker_source_operand_roles
                    )
                    if self.outlined_worker_source_operand_roles
                    else "none found"
                ),
                "- Source base roles: "
                + (
                    "; ".join(
                        f"`{role.branch}.{role.field}` {role.base_register} "
                        f"from {role.base_expression} "
                        f"addrs={','.join(role.evidence_addresses)}"
                        for role in self.outlined_worker_source_base_roles
                    )
                    if self.outlined_worker_source_base_roles
                    else "none found"
                ),
                "- Source base seed roles: "
                + (
                    "; ".join(
                        f"`{role.local_stack_slot}` from {role.seed_expression} "
                        f"descriptors={','.join(role.source_descriptors)} "
                        f"addrs={','.join(role.evidence_addresses)}"
                        for role in self.outlined_worker_source_base_seed_roles
                    )
                    if self.outlined_worker_source_base_seed_roles
                    else "none found"
                ),
                "- Mixed source base seed roles: "
                + (
                    "; ".join(
                        f"`{role.local_stack_slot}` from {role.seed_expression} "
                        f"descriptors={','.join(role.source_descriptors)} "
                        f"addrs={','.join(role.evidence_addresses)}"
                        for role in self.outlined_worker_mixed_source_base_seed_roles
                    )
                    if self.outlined_worker_mixed_source_base_seed_roles
                    else "none found"
                ),
                "- Source view descriptor roles: "
                + (
                    "; ".join(
                        f"`{role.branch}.{role.field}` slot={role.local_stack_slot} "
                        f"descriptors={','.join(role.source_descriptors)} "
                        f"offset={role.value_offset_rule} "
                        f"from {role.base_expression}"
                        for role in self.outlined_worker_source_view_descriptor_roles
                    )
                    if self.outlined_worker_source_view_descriptor_roles
                    else "none found"
                ),
                "",
            ]
        )
        lines.extend(
            [
                "",
                "## Hadamard Source Aliases",
                "",
            ]
        )
        if not self.hadamard_source_aliases:
            lines.append("- none found")
        for alias in self.hadamard_source_aliases:
            lines.append(
                f"- `{alias.cluster}` descriptors "
                + ", ".join(f"`{descriptor}`" for descriptor in alias.descriptors)
                + f" <- `{alias.source_base}` via `{alias.pointer_expression}` "
                + f"lines={','.join(str(line) for line in alias.evidence_lines)}"
            )
        lines.extend(
            [
                "",
                "## Post-Hadamard Source Updates",
                "",
            ]
        )
        if not self.post_hadamard_source_updates:
            lines.append("- none found")
        for update in self.post_hadamard_source_updates:
            lines.append(
                f"- after `{update.after_cluster}` `{update.kind}` `{update.source}` -> "
                f"`{update.target}` via `{update.pointer_expression}` "
                + f"lines={','.join(str(line) for line in update.evidence_lines)}"
            )
        lines.extend(
            [
                "",
                "## Post-Cluster3 Worker Call",
                "",
            ]
        )
        if self.post_cluster3_worker_call is None:
            lines.append("- none found")
        else:
            call = self.post_cluster3_worker_call
            hidden_args = (
                ", ".join(
                    f"`{offset}` = `{value}`" for offset, value in call.fork_hidden_stack_args
                )
                if call.fork_hidden_stack_args
                else "none"
            )
            lines.extend(
                [
                    f"- worker: `{call.worker}`",
                    f"- serial line: {call.serial_line}",
                    f"- fork line: {call.fork_line}",
                    f"- fork arg count: {call.fork_arg_count}",
                    "- serial descriptors: "
                    + ", ".join(f"`{descriptor}`" for descriptor in call.serial_descriptors),
                    "- fork descriptors: "
                    + ", ".join(f"`{descriptor}`" for descriptor in call.fork_descriptors),
                    "- serial scalar args: "
                    + ", ".join(f"`{scalar}`" for scalar in call.serial_scalar_args),
                    f"- loop index slot: `{call.loop_index_slot}`",
                    f"- post-call loop increment: `{call.post_call_loop_increment}`",
                    f"- fork hidden stack args: {hidden_args}",
                    "- Rust-like semantic operations: "
                    + (
                        "; ".join(
                            f"`{operation.name}` lines={','.join(str(line) for line in operation.evidence_lines)}"
                            for operation in self.post_cluster3_worker_semantic_operations
                        )
                        if self.post_cluster3_worker_semantic_operations
                        else "none found"
                    ),
                ]
            )
        lines.extend(
            [
                "",
                "## Hadamard Clusters",
                "",
            ]
        )
        if not self.hadamard_clusters:
            lines.append("- none found")
        for index, cluster in enumerate(self.hadamard_clusters, start=1):
            lines.extend(
                [
                    f"### Cluster {index}: lines {cluster.start_line}-{cluster.end_line}",
                    "",
                    "- helpers: " + " -> ".join(f"`{helper}`" for helper in cluster.helpers),
                    "- object slots: " + ", ".join(f"`{slot}`" for slot in cluster.object_slots),
                    "- stack descriptors: "
                    + ", ".join(f"`{name}`" for name in cluster.stack_descriptors),
                    "- literal selectors: "
                    + (
                        ", ".join(f"`{value}`" for value in cluster.literal_selectors)
                        if cluster.literal_selectors
                        else "none"
                    ),
                    "- calls:",
                ]
            )
            for call in cluster.calls:
                hidden_args = (
                    ", ".join(
                        f"`{offset}` = `{value}`" for offset, value in call.hidden_stack_args
                    )
                    if call.hidden_stack_args
                    else "none"
                )
                descriptors = (
                    ", ".join(f"`{value}`" for value in call.explicit_descriptors)
                    if call.explicit_descriptors
                    else "none"
                )
                lines.extend(
                    [
                        f"  - line {call.line} `{call.helper}`",
                        f"    - object expression: `{call.object_expression or 'none'}`",
                        f"    - hidden stack args: {hidden_args}",
                        f"    - explicit descriptors: {descriptors}",
                    ]
                )
            lines.extend(
                [
                    "",
                ]
            )
        return "\n".join(lines)


def strip_ansi(text: str) -> str:
    return ANSI_RE.sub("", text)


def compact(text: str, max_len: int) -> str:
    text = " ".join(strip_ansi(text).split())
    if len(text) <= max_len:
        return text
    return text[: max_len - 3] + "..."


def unique_sorted(values: list[str] | tuple[str, ...]) -> tuple[str, ...]:
    return tuple(sorted(dict.fromkeys(values)))


def unique_sorted_records(values: list[tuple[str, ...]]) -> tuple[tuple[str, ...], ...]:
    return tuple(sorted(dict.fromkeys(values)))


def known_exchange_slots(values: list[str] | tuple[str, ...]) -> tuple[str, ...]:
    return tuple(slot for slot in unique_sorted(values) if slot in EXCHANGE_OBJECT_SLOTS)


def normalize_expr(value: str) -> str:
    return " ".join(value.split())


def offset_sort_key(offset: str) -> int:
    return int(offset, 0)


def extract_hidden_stack_args(context: str) -> tuple[tuple[str, str], ...]:
    latest_by_offset: dict[str, str] = {}
    for offset, value in STACK_ARG_ASSIGN_RE.findall(context):
        value = normalize_expr(value)
        if RETURN_ADDRESS_RE.match(value):
            continue
        latest_by_offset[offset] = value
    return tuple(sorted(latest_by_offset.items(), key=lambda item: offset_sort_key(item[0])))


def extract_daxpy_descriptors(call_text: str, setup_context: str) -> tuple[str, ...]:
    descriptors = list(STACK_DESCRIPTOR_RE.findall(call_text))
    descriptors.extend(DAXPY_DESCRIPTOR_RE.findall(setup_context))
    return unique_sorted(tuple(descriptors))


def extract_scalar_literals(context: str) -> tuple[str, ...]:
    return unique_sorted((*NLITPACK_RE.findall(context), *HEX_FLOAT_RE.findall(context)))


def collect_call_block(lines: list[str], start: int) -> tuple[str, int]:
    block = [lines[start]]
    end = start
    while ";" not in lines[end] and end + 1 < len(lines):
        end += 1
        block.append(lines[end])
    return "\n".join(block), end


def split_call_arguments(call_text: str) -> tuple[str, ...]:
    start = call_text.find("(")
    end = call_text.rfind(")")
    if start < 0 or end <= start:
        return ()
    arguments: list[str] = []
    depth = 0
    argument_start = start + 1
    for index in range(start + 1, end):
        char = call_text[index]
        if char == "(":
            depth += 1
        elif char == ")":
            depth = max(depth - 1, 0)
        elif char == "," and depth == 0:
            arguments.append(normalize_expr(call_text[argument_start:index]))
            argument_start = index + 1
    tail = normalize_expr(call_text[argument_start:end])
    if tail:
        arguments.append(tail)
    return tuple(arguments)


def extract_hadamard_object_expression(
    helper: str,
    call_text: str,
    hidden_stack_args: tuple[tuple[str, str], ...],
) -> str | None:
    hidden_by_offset = dict(hidden_stack_args)
    if helper == "shell_hadamard_add":
        arguments = split_call_arguments(call_text)
        return arguments[0] if arguments else None
    if helper == "atom_hadamard_add":
        return hidden_by_offset.get("-0x30")
    if helper == "onsite_fx_hadamard_add":
        return hidden_by_offset.get("-0x30")
    if helper == "onsite_ri_hadamard_add":
        return hidden_by_offset.get("-0x20")
    return None


def extract_source_setup_events(source: str, context_before: int = 16) -> tuple[KfockSourceSetupEvent, ...]:
    clean = strip_ansi(source)
    lines = clean.splitlines()
    events: list[KfockSourceSetupEvent] = []
    previous_event_end = -1
    index = 0
    while index < len(lines):
        line = lines[index]
        blas_level3_match = BLAS_LEVEL3_RE.search(line)
        blas_level1_match = BLAS_LEVEL1_RE.search(line)
        helper_match = HELPER_RE.search(line)
        worker_match = KFOCK_OUTLINED_WORKER_RE.search(line)
        if blas_level3_match is not None:
            call_text, end = collect_call_block(lines, index)
            setup_start = max(previous_event_end + 1, index - context_before)
            setup_context = "\n".join(lines[setup_start : end + 1])
            events.append(
                KfockSourceSetupEvent(
                    line=index + 1,
                    kind=f"blas_{blas_level3_match.group(1)}",
                    text=call_text,
                    descriptors=unique_sorted(STACK_DESCRIPTOR_RE.findall(call_text)),
                    hidden_stack_args=extract_hidden_stack_args(setup_context),
                    literal_selectors=extract_scalar_literals(call_text),
                )
            )
            previous_event_end = end
            index = end + 1
            continue
        if blas_level1_match is not None:
            call_text, end = collect_call_block(lines, index)
            setup_start = max(previous_event_end + 1, index - max(context_before, 24))
            setup_context = "\n".join(lines[setup_start : end + 1])
            events.append(
                KfockSourceSetupEvent(
                    line=index + 1,
                    kind=f"blas_{blas_level1_match.group(1)}",
                    text=setup_context,
                    descriptors=extract_daxpy_descriptors(call_text, setup_context),
                    hidden_stack_args=extract_hidden_stack_args(setup_context),
                    literal_selectors=extract_scalar_literals(setup_context),
                )
            )
            previous_event_end = end
            index = end + 1
            continue
        if helper_match is not None and helper_match.group(1) == "onsite_fx_symv":
            call_text, end = collect_call_block(lines, index)
            setup_start = max(previous_event_end + 1, index - context_before)
            setup_context = "\n".join(lines[setup_start : end + 1])
            events.append(
                KfockSourceSetupEvent(
                    line=index + 1,
                    kind="onsite_fx_symv",
                    text=call_text,
                    descriptors=unique_sorted(STACK_DESCRIPTOR_RE.findall(setup_context)),
                    hidden_stack_args=extract_hidden_stack_args(setup_context),
                    literal_selectors=unique_sorted(NLITPACK_RE.findall(setup_context)),
                )
            )
            previous_event_end = end
            index = end + 1
            continue
        if is_kfock_elementwise_product(lines, index):
            block = kfock_elementwise_product_context(lines, index)
            events.append(
                KfockSourceSetupEvent(
                    line=index + 1,
                    kind="elementwise_product",
                    text=block,
                    descriptors=unique_sorted(
                        tuple(
                            descriptor
                            for descriptor in (
                                *KFOCK_ELEMENTWISE_PRODUCT_TARGETS,
                                *KFOCK_ELEMENTWISE_PRODUCT_SOURCES,
                            )
                            if descriptor in block
                        )
                    ),
                    hidden_stack_args=(),
                    literal_selectors=unique_sorted(NLITPACK_RE.findall(block)),
                    source_factor_descriptor=infer_kfock_elementwise_product_source_factor(
                        clean,
                        block,
                    ),
                )
            )
            previous_event_end = index + 1
            index += 1
            continue
        if worker_match is not None:
            call_text, end = collect_call_block(lines, index)
            setup_start = max(previous_event_end + 1, index - context_before)
            setup_context = "\n".join(lines[setup_start : end + 1])
            events.append(
                KfockSourceSetupEvent(
                    line=index + 1,
                    kind="outlined_worker",
                    text=call_text,
                    descriptors=unique_sorted(STACK_DESCRIPTOR_RE.findall(setup_context)),
                    hidden_stack_args=extract_hidden_stack_args(setup_context),
                    literal_selectors=unique_sorted(NLITPACK_RE.findall(setup_context)),
                )
            )
            previous_event_end = end
            index = end + 1
            continue
        index += 1
    return tuple(events)


def is_kfock_elementwise_product(lines: list[str], index: int) -> bool:
    line = lines[index]
    if "*(" not in line or "=" not in line:
        return False
    if not any(f"{target} +" in line for target in KFOCK_ELEMENTWISE_PRODUCT_TARGETS):
        return False
    block = kfock_elementwise_product_context(lines, index)
    return (
        any(source in block for source in KFOCK_ELEMENTWISE_PRODUCT_SOURCES)
        and ("vmul" in block or "*" in block)
    )


def infer_kfock_elementwise_product_source_factor(source: str, block: str) -> str | None:
    """Recover the descriptor backing the product source operand.

    The x64 get_kfock product store writes the SI Eq. 153 dense source product
    into iStack_920. The local store block only contains cursor registers such
    as iVar42 or iStack_260; the descriptor ancestry appears earlier in the
    same function as var_4a0h loads. Keep this as a bounded source-factor
    recovery rather than a chemistry-label assignment.
    """

    if "var_4a0h" in block:
        return "var_4a0h"
    if (
        ("iVar42" in block or "iStack_260" in block)
        and "iStack_260 = *(int64_t *)var_4a0h" in source
    ):
        return "var_4a0h"
    return None


def kfock_elementwise_product_context(lines: list[str], index: int) -> str:
    start = max(0, index - 8)
    end = min(len(lines), index + 3)
    return "\n".join(lines[start:end])


def extract_calls(source: str, context_before: int = 24) -> list[KfockCall]:
    lines = strip_ansi(source).splitlines()
    calls: list[KfockCall] = []
    previous_call_end = -1
    for index, line in enumerate(lines):
        match = HELPER_RE.search(line)
        if match is None:
            continue
        helper = match.group(1)
        call_text, end = collect_call_block(lines, index)
        context = "\n".join(lines[max(0, index - context_before) : end + 1])
        setup_start = max(previous_call_end + 1, index - 16)
        setup_context = "\n".join(lines[setup_start : end + 1])
        hidden_stack_args = extract_hidden_stack_args(setup_context)
        calls.append(
            KfockCall(
                line=index + 1,
                helper=helper,
                text=call_text,
                object_expression=extract_hadamard_object_expression(
                    helper,
                    call_text,
                    hidden_stack_args,
                ),
                stack_descriptors=unique_sorted(STACK_DESCRIPTOR_RE.findall(context)),
                object_slots=known_exchange_slots(OBJECT_SLOT_RE.findall(context)),
                literal_selectors=unique_sorted(NLITPACK_RE.findall(context)),
                explicit_descriptors=unique_sorted(STACK_DESCRIPTOR_RE.findall(call_text)),
                hidden_stack_args=hidden_stack_args,
            )
        )
        previous_call_end = end
    return calls


def cluster_hadamard_calls(calls: list[KfockCall], max_line_gap: int = 40) -> tuple[KfockCluster, ...]:
    hadamard_calls = [call for call in calls if call.helper.endswith("hadamard_add")]
    clusters: list[list[KfockCall]] = []
    for call in hadamard_calls:
        if not clusters or call.line - clusters[-1][-1].line > max_line_gap:
            clusters.append([call])
        else:
            clusters[-1].append(call)

    out: list[KfockCluster] = []
    for cluster in clusters:
        stack_descriptors: list[str] = []
        object_slots: list[str] = []
        literal_selectors: list[str] = []
        for call in cluster:
            stack_descriptors.extend(call.stack_descriptors)
            object_slots.extend(call.object_slots)
            literal_selectors.extend(call.literal_selectors)
        out.append(
            KfockCluster(
                start_line=cluster[0].line,
                end_line=cluster[-1].line,
                helpers=tuple(call.helper for call in cluster),
                stack_descriptors=unique_sorted(tuple(stack_descriptors)),
                object_slots=unique_sorted(tuple(object_slots)),
                literal_selectors=unique_sorted(tuple(literal_selectors)),
                calls=tuple(cluster),
            )
        )
    return tuple(out)


def extract_hadamard_source_aliases(source: str) -> tuple[KfockHadamardSourceAlias, ...]:
    lines = strip_ansi(source).splitlines()
    if not lines:
        return ()

    def alias(
        cluster: str,
        descriptors: tuple[str, ...],
        source_base: str,
        pointer_expression: str,
        evidence_lines: tuple[int, ...],
    ) -> KfockHadamardSourceAlias:
        bounded_lines = tuple(line for line in evidence_lines if 1 <= line <= len(lines))
        return KfockHadamardSourceAlias(
            cluster=cluster,
            descriptors=descriptors,
            source_base=source_base,
            pointer_expression=pointer_expression,
            evidence_lines=evidence_lines,
            evidence=line_evidence(lines, bounded_lines) if bounded_lines else "",
        )

    return (
        alias(
            "cluster2",
            ("iStack_bc0", "iStack_b60", "iStack_b00"),
            "iStack_d0",
            "(loop_index - lower_bound) * stride + base",
            (2863, 2907, 2921),
        ),
        alias(
            "cluster3",
            ("iStack_aa0", "iStack_a40", "iStack_9e0"),
            "var_4a8h",
            "(loop_index - 1) * stride + base",
            (3102, 3112, 3144, 3152),
        ),
    )


def extract_shell_scale_arg4_roles(
    clusters: tuple[KfockCluster, ...],
) -> tuple[KfockShellScaleArg4Role, ...]:
    roles: list[KfockShellScaleArg4Role] = []
    for index, cluster in enumerate(clusters, start=1):
        for call in cluster.calls:
            if call.helper != "shell_hadamard_add":
                continue
            arguments = split_call_arguments(call.text)
            if len(arguments) < 5:
                continue
            roles.append(
                KfockShellScaleArg4Role(
                    cluster=f"cluster{index}",
                    source_expression=arguments[3],
                    object_slot="ShellPairScaleDescriptor",
                    source_descriptor=normalize_expr(arguments[4]),
                    evidence_line=call.line,
                    evidence=call.text,
                )
            )
            break
    return tuple(roles)


def extract_post_hadamard_source_updates(
    source: str,
) -> tuple[KfockPostHadamardSourceUpdate, ...]:
    clean = strip_ansi(source)
    lines = clean.splitlines()
    if not lines:
        return ()

    def update(
        kind: str,
        source_name: str,
        target: str,
        pointer_expression: str,
        evidence_lines: tuple[int, ...],
    ) -> KfockPostHadamardSourceUpdate:
        bounded_lines = tuple(line for line in evidence_lines if 1 <= line <= len(lines))
        return KfockPostHadamardSourceUpdate(
            after_cluster="cluster2",
            kind=kind,
            source=source_name,
            target=target,
            pointer_expression=pointer_expression,
            evidence_lines=evidence_lines,
            evidence=line_evidence(lines, bounded_lines) if bounded_lines else "",
        )

    updates: list[KfockPostHadamardSourceUpdate] = []
    has_cluster2_current_offset = all(
        token in clean
        for token in (
            "iVar55 + 0x140",
            "iStack_b00",
            "iVar55 + 0x3f8",
            "iVar55 + 0x420",
            "iVar55 + 0x418",
            "iVar55 + 0x3b0",
            "_intel_fast_memcpy",
            "iStack_920",
        )
    )
    if has_cluster2_current_offset:
        updates.append(
            update(
                "copy",
                "iStack_920",
                "current iStack_d0",
                "(outer_index - lower_bound) * stride + base",
                (2934, 2938, 2940, 2951, 2968, 2986),
            )
        )
    if has_cluster2_current_offset and "_intel_fast_memset" in clean:
        updates.append(
            update(
                "zero",
                "iStack_920",
                "zero",
                "full iStack_920 scratch descriptor",
                (3003, 3013, 3029, 3048, 3061, 3070),
            )
        )
    return tuple(updates)


def extract_post_cluster3_worker_call(source: str) -> KfockPostCluster3WorkerCall | None:
    lines = strip_ansi(source).splitlines()
    if not lines:
        return None

    serial_line: int | None = None
    serial_text = ""
    serial_end = 0
    for index, line in enumerate(lines):
        if KFOCK_POST_CLUSTER3_WORKER_RE.search(line) is None:
            continue
        if "__kmpc_fork_call" in line:
            continue
        serial_text, serial_end = collect_call_block(lines, index)
        serial_line = index + 1
        break
    if serial_line is None:
        return None

    fork_line: int | None = None
    fork_text = ""
    fork_end = 0
    for index in range(serial_end + 1, len(lines)):
        if "__kmpc_fork_call" not in lines[index]:
            continue
        call_text, end = collect_call_block(lines, index)
        if "fcn.0801667b" not in call_text:
            continue
        fork_text = call_text
        fork_line = index + 1
        fork_end = end
        break
    if fork_line is None:
        return None

    increment_line = find_first_line(
        lines,
        lambda line: "var_798h._4_4_" in line and "+ 1" in line,
        start=fork_end + 1,
        end=fork_end + 8,
    )
    serial_args = split_call_arguments(serial_text)
    fork_args = split_call_arguments(fork_text)
    scalar_args = tuple(
        arg for arg in serial_args if STACK_DESCRIPTOR_RE.search(arg) is None
    )
    loop_index_slot = next(
        (
            arg
            for arg in serial_args
            if "var_798h" in arg and "+ 4" in arg
        ),
        "",
    )
    fork_arg_count = 0
    if len(fork_args) > 1 and fork_args[1].isdigit():
        fork_arg_count = int(fork_args[1])

    fork_setup_start = max(serial_end + 1, fork_line - 4)
    fork_setup_context = "\n".join(lines[fork_setup_start : fork_end + 1])
    hidden_args = extract_hidden_stack_args(fork_setup_context)
    if not loop_index_slot:
        loop_index_slot = dict(hidden_args).get("-0x10", "")

    increment_expression = ""
    evidence_lines = [serial_line, fork_line]
    if increment_line is not None:
        increment_expression = normalize_expr(lines[increment_line - 1].strip().rstrip(";"))
        evidence_lines.append(increment_line)

    return KfockPostCluster3WorkerCall(
        worker="fcn.0801667b",
        serial_line=serial_line,
        fork_line=fork_line,
        fork_arg_count=fork_arg_count,
        serial_descriptors=tuple(STACK_DESCRIPTOR_RE.findall(serial_text)),
        fork_descriptors=tuple(STACK_DESCRIPTOR_RE.findall(fork_text)),
        serial_scalar_args=scalar_args,
        loop_index_slot=loop_index_slot,
        post_call_loop_increment=increment_expression,
        fork_hidden_stack_args=hidden_args,
        evidence=line_evidence(lines, tuple(evidence_lines)),
    )


def decode_hex_float(hex_value: str) -> float:
    raw = int(hex_value, 16).to_bytes(8, byteorder="big")
    return struct.unpack(">d", raw)[0]


def label_gons_worker_constant(value: float) -> str:
    if value == 0.5:
        return "positive half"
    if value == -0.5:
        return "negative half"
    return "floating literal"


def extract_zeroed_descriptors(source: str) -> tuple[str, ...]:
    clean = strip_ansi(source)
    descriptors: list[str] = []
    matches = list(GONS_DESCRIPTOR_RE.finditer(clean))
    for index, match in enumerate(matches):
        start = clean.rfind("\n", 0, match.start()) + 1
        if index + 1 < len(matches):
            next_line = clean.rfind("\n", 0, matches[index + 1].start()) + 1
            end = next_line if next_line > start else matches[index + 1].start()
        else:
            end = len(clean)
        section = clean[start:end]
        if MEMORY_ZERO_WRITE_RE.search(section):
            descriptors.append(match.group(1))
    return unique_sorted(tuple(descriptors))


def extract_worker_pointer_bindings(worker_source: str) -> tuple[tuple[str, str, str], ...]:
    clean = strip_ansi(worker_source)
    records = [
        (descriptor, local, " ".join(pointer_type.split()))
        for local, pointer_type, descriptor in GONS_POINTER_BINDING_RE.findall(clean)
    ]
    return unique_sorted_records(records)


def extract_worker_constants(worker_source: str) -> tuple[tuple[str, float, str], ...]:
    clean = strip_ansi(worker_source)
    records: list[tuple[str, float, str]] = []
    for hex_value in HEX_FLOAT_RE.findall(clean):
        value = decode_hex_float(hex_value)
        if abs(value) != 0.5:
            continue
        records.append((hex_value.lower(), value, label_gons_worker_constant(value)))
    return unique_sorted_records(records)


def extract_worker_arithmetic_fragments(
    worker_source: str,
    context_before: int = 6,
    context_after: int = 2,
) -> tuple[GonsArithmeticFragment, ...]:
    lines = strip_ansi(worker_source).splitlines()
    fragments: list[GonsArithmeticFragment] = []
    seen_lines: set[int] = set()
    for index, line in enumerate(lines):
        if GONS_ARITHMETIC_RE.search(line) is None:
            continue
        line_number = index + 1
        if line_number in seen_lines:
            continue
        start = max(0, index - context_before)
        end = min(len(lines), index + context_after + 1)
        block = "\n".join(lines[start:end])
        symbols = unique_sorted(tuple(GONS_ARITHMETIC_SYMBOL_RE.findall(block)))
        fragments.append(
            GonsArithmeticFragment(
                line=line_number,
                symbols=symbols,
                text=block,
            )
        )
        seen_lines.add(line_number)
    return tuple(fragments)


def line_evidence(lines: list[str], line_numbers: tuple[int, ...]) -> str:
    return "\n".join(f"{line}: {lines[line - 1].strip()}" for line in line_numbers)


def find_line_numbers(lines: list[str], predicate) -> tuple[int, ...]:
    return tuple(index + 1 for index, line in enumerate(lines) if predicate(line))


def find_first_line(
    lines: list[str],
    predicate,
    start: int = 0,
    end: int | None = None,
) -> int | None:
    stop = len(lines) if end is None else min(end, len(lines))
    for index in range(max(start, 0), stop):
        if predicate(lines[index]):
            return index + 1
    return None


def find_last_line(
    lines: list[str],
    predicate,
    start: int = 0,
    end: int | None = None,
) -> int | None:
    stop = len(lines) if end is None else min(end, len(lines))
    for index in range(stop - 1, max(start, 0) - 1, -1):
        if predicate(lines[index]):
            return index + 1
    return None


def extract_gons_worker_asm_semantic_operations(
    worker_asm_source: str,
) -> tuple[GonsSemanticOperation, ...]:
    lines = strip_ansi(worker_asm_source).splitlines()
    if not lines:
        return ()

    operations: list[GonsSemanticOperation] = []
    fma_line = find_first_line(
        lines,
        lambda line: "vfnmadd213sd xmm19, xmm14, xmm14" in line,
    )
    if fma_line is not None:
        fma_index = fma_line - 1
        lhs_times_rhs_line = find_first_line(
            lines,
            lambda line: "vmulsd xmm19" in line,
            start=max(0, fma_index - 20),
            end=fma_index,
        )
        half_lhs_line = find_first_line(
            lines,
            lambda line: "vmulsd xmm15, xmm2" in line,
            start=max(0, fma_index - 20),
            end=fma_index,
        )
        auxiliary_load_line = find_first_line(
            lines,
            lambda line: "vmovsd xmm16" in line,
            start=max(0, fma_index - 20),
            end=fma_index,
        )
        half_lhs_auxiliary_line = find_first_line(
            lines,
            lambda line: "vmulsd xmm17, xmm15, xmm16" in line,
            start=max(0, fma_index - 20),
            end=fma_index,
        )
        scaled_auxiliary_line = find_first_line(
            lines,
            lambda line: "vmulsd xmm14, xmm12, xmm16" in line,
            start=max(0, fma_index - 20),
            end=fma_index,
        )
        sign_flip_line = find_first_line(
            lines,
            lambda line: "vxorpd xmm18, xmm17" in line,
            start=max(0, fma_index - 20),
            end=fma_index,
        )
        doubled_negative_line = find_first_line(
            lines,
            lambda line: "vaddsd xmm15, xmm18, xmm18" in line,
            start=fma_index + 1,
            end=fma_index + 6,
        )
        complement_store_line = find_first_line(
            lines,
            lambda line: "vmovsd qword" in line and "xmm19" in line,
            start=fma_index + 1,
            end=fma_index + 8,
        )
        negative_store_line = find_first_line(
            lines,
            lambda line: "vmovsd qword" in line and "xmm15" in line,
            start=fma_index + 1,
            end=fma_index + 8,
        )

        if all(
            line is not None
            for line in (
                lhs_times_rhs_line,
                auxiliary_load_line,
                scaled_auxiliary_line,
                complement_store_line,
            )
        ):
            evidence_lines = (
                lhs_times_rhs_line,
                auxiliary_load_line,
                scaled_auxiliary_line,
                fma_line,
                complement_store_line,
            )
            operations.append(
                GonsSemanticOperation(
                    name="scaled_auxiliary_complement",
                    rust_expression=(
                        "scaled_auxiliary_complement[(row, col)] = "
                        "(-scaled_auxiliary).mul_add("
                        "lhs_times_rhs[(row, col)], scaled_auxiliary);"
                    ),
                    evidence_lines=evidence_lines,
                    evidence=line_evidence(lines, evidence_lines),
                )
            )

        if all(
            line is not None
            for line in (
                half_lhs_line,
                auxiliary_load_line,
                half_lhs_auxiliary_line,
                sign_flip_line,
                doubled_negative_line,
                negative_store_line,
            )
        ):
            evidence_lines = (
                half_lhs_line,
                auxiliary_load_line,
                half_lhs_auxiliary_line,
                sign_flip_line,
                doubled_negative_line,
                negative_store_line,
            )
            operations.append(
                GonsSemanticOperation(
                    name="negative_scaled_lhs_auxiliary",
                    rust_expression=(
                        "negative_scaled_lhs_auxiliary[(row, col)] = "
                        "-2.0 * (lhs_times_positive_half[(row, col)] * "
                        "auxiliary[(row, col)]);"
                    ),
                    evidence_lines=evidence_lines,
                    evidence=line_evidence(lines, evidence_lines),
                )
            )

    angular_divide_line: int | None = None
    for index, line in enumerate(lines):
        if "lea" not in line or "*4 + 2" not in line:
            continue
        convert_index = next(
            (
                probe
                for probe in range(index + 1, min(index + 4, len(lines)))
                if "vcvtsi2sd" in lines[probe]
            ),
            None,
        )
        divide_index = next(
            (
                probe
                for probe in range(index + 1, min(index + 5, len(lines)))
                if "vdivsd" in lines[probe]
            ),
            None,
        )
        if convert_index is None or divide_index is None:
            continue
        angular_divide_line = divide_index + 1
        evidence_lines = (index + 1, convert_index + 1, divide_index + 1)
        operations.append(
            GonsSemanticOperation(
                name="angular_normalization",
                rust_expression=(
                    "let angular_normalization = "
                    "1.0 / (4.0 * angular_momentum as Real + 2.0);"
                ),
                evidence_lines=evidence_lines,
                evidence=line_evidence(lines, evidence_lines),
            )
        )
        break

    if angular_divide_line is not None:
        divide_index = angular_divide_line - 1
        normalized_complement_line = find_first_line(
            lines,
            lambda line: "vmulsd xmm16, xmm19, xmm14" in line,
            start=divide_index + 1,
            end=divide_index + 12,
        )
        normalized_complement_store_line = find_first_line(
            lines,
            lambda line: "vmovsd qword" in line and "xmm16" in line,
            start=divide_index + 1,
            end=divide_index + 16,
        )
        normalized_negative_line = find_first_line(
            lines,
            lambda line: "vmulsd xmm15, xmm14, xmm15" in line,
            start=divide_index + 1,
            end=divide_index + 12,
        )
        normalized_negative_store_line = find_first_line(
            lines,
            lambda line: "vmovsd qword" in line and "xmm15" in line,
            start=divide_index + 1,
            end=divide_index + 16,
        )

        if normalized_complement_line is not None and normalized_complement_store_line is not None:
            evidence_lines = (normalized_complement_line, normalized_complement_store_line)
            operations.append(
                GonsSemanticOperation(
                    name="normalized_scaled_auxiliary_complement",
                    rust_expression=(
                        "normalized_scaled_auxiliary_complement[(row, col)] = "
                        "scaled_auxiliary_complement[(row, col)] * "
                        "angular_normalization;"
                    ),
                    evidence_lines=evidence_lines,
                    evidence=line_evidence(lines, evidence_lines),
                )
            )

        if normalized_negative_line is not None and normalized_negative_store_line is not None:
            evidence_lines = (normalized_negative_line, normalized_negative_store_line)
            operations.append(
                GonsSemanticOperation(
                    name="normalized_negative_scaled_lhs_auxiliary",
                    rust_expression=(
                        "normalized_negative_scaled_lhs_auxiliary[(row, col)] = "
                        "negative_scaled_lhs_auxiliary[(row, col)] * "
                        "angular_normalization;"
                    ),
                    evidence_lines=evidence_lines,
                    evidence=line_evidence(lines, evidence_lines),
                )
            )

    return tuple(operations)


def gons_source_load_from_line(
    name: str,
    lines: list[str],
    line_number: int | None,
) -> GonsSourceLoad | None:
    if line_number is None:
        return None
    line = lines[line_number - 1]
    match = GONS_ASM_LOAD_RE.search(line) or GONS_ASM_MUL_MEMORY_RE.search(line)
    if match is None:
        return None
    register_origins = infer_asm_register_origins(lines, line_number)
    evidence_lines = (line_number,)
    return GonsSourceLoad(
        name=name,
        value_register=match.group("value"),
        base_register=match.group("base"),
        index_register=match.group("index"),
        base_origin=register_origins.get(match.group("base")),
        index_origin=register_origins.get(match.group("index")),
        evidence_lines=evidence_lines,
        evidence=line_evidence(lines, evidence_lines),
    )


def extract_gons_worker_asm_source_loads(
    worker_asm_source: str,
) -> tuple[GonsSourceLoad, ...]:
    lines = strip_ansi(worker_asm_source).splitlines()
    if not lines:
        return ()

    fma_line = find_first_line(
        lines,
        lambda line: "vfnmadd213sd xmm19, xmm14, xmm14" in line,
    )
    if fma_line is None:
        return ()

    fma_index = fma_line - 1
    search_start = max(0, fma_index - 24)
    source_lines = (
        (
            "lhs_source",
            find_last_line(
                lines,
                lambda line: "vmovsd xmm13, qword" in line,
                start=search_start,
                end=fma_index,
            ),
        ),
        (
            "rhs_source",
            find_last_line(
                lines,
                lambda line: "vmulsd xmm19, xmm13, qword" in line,
                start=search_start,
                end=fma_index,
            ),
        ),
        (
            "auxiliary_source",
            find_last_line(
                lines,
                lambda line: "vmovsd xmm16, qword" in line,
                start=search_start,
                end=fma_index,
            ),
        ),
    )
    source_loads: list[GonsSourceLoad] = []
    for name, line_number in source_lines:
        source_load = gons_source_load_from_line(name, lines, line_number)
        if source_load is not None:
            source_loads.append(source_load)
    return tuple(source_loads)


def gons_store_destination_from_line(
    name: str,
    lines: list[str],
    line_number: int | None,
) -> GonsStoreDestination | None:
    if line_number is None:
        return None
    line = lines[line_number - 1]
    match = GONS_ASM_STORE_RE.search(line)
    if match is None:
        return None
    register_origins = infer_asm_register_origins(lines, line_number)
    evidence_lines = (line_number,)
    return GonsStoreDestination(
        name=name,
        value_register=match.group("value"),
        base_register=match.group("base"),
        index_register=match.group("index"),
        base_origin=register_origins.get(match.group("base")),
        index_origin=register_origins.get(match.group("index")),
        evidence_lines=evidence_lines,
        evidence=line_evidence(lines, evidence_lines),
    )


def infer_asm_register_origins(lines: list[str], line_number: int) -> dict[str, str]:
    """Recover the immediate local register origins before an ASM store.

    This is deliberately a local x64 slice parser, not a full data-flow engine:
    it preserves the registers used inside addressing expressions and only
    normalizes the helper-heavy stack temporaries that are visible immediately
    before the reviewed `get_gons` stores.
    """

    start = max(0, line_number - 32)
    origins: dict[str, str] = {}
    for line in lines[start : line_number - 1]:
        if match := ASM_MOV_QWORD_VAR_RE.search(line):
            origins[match.group("dst")] = match.group("var")
            continue
        if match := ASM_MOV_REG_RE.search(line):
            origins[match.group("dst")] = origins.get(match.group("src"), match.group("src"))
            continue
        if match := ASM_LEA_SUM_RE.search(line):
            origins[match.group("dst")] = f"({match.group('lhs')} + {match.group('rhs')})"
            continue
        if match := ASM_ADD_QWORD_VAR_RE.search(line):
            dst = match.group("dst")
            lhs = origins.get(dst, dst)
            origins[dst] = f"({lhs} + {match.group('var')})"
            continue
        if match := ASM_IMUL_QWORD_VAR_RE.search(line):
            dst = match.group("dst")
            lhs = origins.get(dst, dst)
            origins[dst] = f"{lhs} * {match.group('var')}"
            continue
        if match := ASM_IMUL_REG_RE.search(line):
            dst = match.group("dst")
            lhs = origins.get(dst, dst)
            origins[dst] = f"{lhs} * {match.group('src')}"
            continue

    return origins


def extract_gons_worker_asm_store_destinations(
    worker_asm_source: str,
) -> tuple[GonsStoreDestination, ...]:
    lines = strip_ansi(worker_asm_source).splitlines()
    if not lines:
        return ()

    destinations: list[GonsStoreDestination] = []
    fma_line = find_first_line(
        lines,
        lambda line: "vfnmadd213sd xmm19, xmm14, xmm14" in line,
    )
    if fma_line is not None:
        fma_index = fma_line - 1
        complement_store_line = find_first_line(
            lines,
            lambda line: "vmovsd qword" in line and "xmm19" in line,
            start=fma_index + 1,
            end=fma_index + 8,
        )
        negative_store_line = find_first_line(
            lines,
            lambda line: "vmovsd qword" in line and "xmm15" in line,
            start=fma_index + 1,
            end=fma_index + 8,
        )
        for destination in (
            gons_store_destination_from_line(
                "scaled_auxiliary_complement",
                lines,
                complement_store_line,
            ),
            gons_store_destination_from_line(
                "negative_scaled_lhs_auxiliary",
                lines,
                negative_store_line,
            ),
        ):
            if destination is not None:
                destinations.append(destination)

    angular_divide_line: int | None = None
    for index, line in enumerate(lines):
        if "lea" not in line or "*4 + 2" not in line:
            continue
        divide_index = next(
            (
                probe
                for probe in range(index + 1, min(index + 5, len(lines)))
                if "vdivsd" in lines[probe]
            ),
            None,
        )
        if divide_index is not None:
            angular_divide_line = divide_index + 1
            break

    if angular_divide_line is not None:
        divide_index = angular_divide_line - 1
        normalized_complement_store_line = find_first_line(
            lines,
            lambda line: "vmovsd qword" in line and "xmm16" in line,
            start=divide_index + 1,
            end=divide_index + 16,
        )
        normalized_negative_store_line = find_first_line(
            lines,
            lambda line: "vmovsd qword" in line and "xmm15" in line,
            start=divide_index + 1,
            end=divide_index + 16,
        )
        for destination in (
            gons_store_destination_from_line(
                "normalized_scaled_auxiliary_complement",
                lines,
                normalized_complement_store_line,
            ),
            gons_store_destination_from_line(
                "normalized_negative_scaled_lhs_auxiliary",
                lines,
                normalized_negative_store_line,
            ),
        ):
            if destination is not None:
                destinations.append(destination)

    return tuple(destinations)


def extract_kfock_outlined_worker_asm_semantic_operations(
    worker_asm_source: str,
) -> tuple[GonsSemanticOperation, ...]:
    lines = strip_ansi(worker_asm_source).splitlines()
    if not lines:
        return ()

    operations: list[GonsSemanticOperation] = []
    same_secondary_accumulator_line = find_first_line(
        lines,
        lambda line: "vfmadd231sd" in line
        and "%xmm19" in line
        and "%xmm7" in line
        and "%xmm6" in line,
    )
    same_main_accumulator_line = find_first_line(
        lines,
        lambda line: "vfnmadd231sd" in line
        and "%xmm16" in line
        and "%xmm12" in line
        and "%xmm5" in line,
        start=(same_secondary_accumulator_line or 1),
        end=((same_secondary_accumulator_line or 1) + 8),
    )
    if same_secondary_accumulator_line is not None and same_main_accumulator_line is not None:
        evidence_lines = (same_secondary_accumulator_line, same_main_accumulator_line)
        operations.append(
            GonsSemanticOperation(
                name="outlined_worker_same_index_accumulators",
                rust_expression=(
                    "secondary_accumulator = secondary_term.mul_add("
                    "secondary_weight, secondary_accumulator); "
                    "main_accumulator = (-main_term).mul_add("
                    "main_weight, main_accumulator);"
                ),
                evidence_lines=evidence_lines,
                evidence=line_evidence(lines, evidence_lines),
            )
        )

    offdiag_seed_line = find_first_line(
        lines,
        lambda line: "vmulsd" in line and "%xmm1," in line and "%xmm16" in line,
    )
    offdiag_auxiliary_seed_line = find_first_line(
        lines,
        lambda line: "vmulsd" in line and "%xmm0," in line and "%xmm17" in line,
        start=(offdiag_seed_line or 1),
        end=((offdiag_seed_line or 1) + 8),
    )
    offdiag_main_term_line = find_first_line(
        lines,
        lambda line: "vfmadd213sd" in line
        and "%xmm16" in line
        and "%xmm8," in line
        and "%xmm17" in line,
        start=(offdiag_seed_line or 1),
        end=((offdiag_seed_line or 1) + 16),
    )
    offdiag_main_accumulator_line = find_first_line(
        lines,
        lambda line: "vfnmadd231sd" in line
        and "%xmm17" in line
        and "%xmm12," in line
        and "%xmm5" in line,
        start=(offdiag_main_term_line or offdiag_seed_line or 1),
        end=((offdiag_main_term_line or offdiag_seed_line or 1) + 8),
    )
    if (
        offdiag_seed_line is not None
        and offdiag_auxiliary_seed_line is not None
        and offdiag_main_term_line is not None
        and offdiag_main_accumulator_line is not None
    ):
        evidence_lines = (
            offdiag_seed_line,
            offdiag_auxiliary_seed_line,
            offdiag_main_term_line,
            offdiag_main_accumulator_line,
        )
        operations.append(
            GonsSemanticOperation(
                name="outlined_worker_offdiagonal_main_accumulator",
                rust_expression=(
                    "main_accumulator = (-main_term).mul_add("
                    "main_weight, main_accumulator);"
                ),
                evidence_lines=evidence_lines,
                evidence=line_evidence(lines, evidence_lines),
            )
        )

    primary_weight_line = find_first_line(
        lines,
        lambda line: "vmulsd" in line and "%xmm5" in line and "%xmm0" in line,
    )
    if primary_weight_line is None:
        return ()

    primary_index = primary_weight_line - 1
    diagonal_add_line = find_first_line(
        lines,
        lambda line: "vaddsd" in line and "%xmm0" in line and "0x8(%r8,%rcx,8)" in line,
        start=primary_index + 1,
        end=primary_index + 10,
    )
    diagonal_secondary_line = find_first_line(
        lines,
        lambda line: "vfmadd231sd" in line and "%xmm6" in line and "%xmm0" in line,
        start=primary_index + 1,
        end=primary_index + 12,
    )
    diagonal_store_line = find_first_line(
        lines,
        lambda line: "vmovsd" in line and "%xmm0" in line and "0x8(%r8,%rcx,8)" in line,
        start=primary_index + 1,
        end=primary_index + 14,
    )
    if (
        diagonal_add_line is not None
        and diagonal_secondary_line is not None
        and diagonal_store_line is not None
    ):
        evidence_lines = (
            primary_weight_line,
            diagonal_add_line,
            diagonal_secondary_line,
            diagonal_store_line,
        )
        operations.append(
            GonsSemanticOperation(
                name="outlined_worker_diagonal_store",
                rust_expression=(
                    "primary = secondary_accumulator.mul_add("
                    "diagonal_secondary_weight, primary + primary_weight * "
                    "main_accumulator);"
                ),
                evidence_lines=evidence_lines,
                evidence=line_evidence(lines, evidence_lines),
            )
        )

    offdiag_add_line = find_first_line(
        lines,
        lambda line: "vaddsd" in line and "%xmm0" in line and "0x8(%r8,%rcx,8)" in line,
        start=(diagonal_store_line or primary_weight_line),
        end=primary_index + 24,
    )
    offdiag_primary_store_line = find_first_line(
        lines,
        lambda line: "vmovsd" in line and "%xmm0" in line and "0x8(%r8,%rcx,8)" in line,
        start=(offdiag_add_line or primary_weight_line),
        end=primary_index + 26,
    )
    mirror_weight_line = find_first_line(
        lines,
        lambda line: "vmovsd" in line and "%xmm1" in line,
        start=(offdiag_primary_store_line or primary_weight_line),
        end=primary_index + 28,
    )
    mirror_fma_line = find_first_line(
        lines,
        lambda line: "vfmadd213sd" in line and "%xmm1" in line and "%xmm5" in line,
        start=(mirror_weight_line or primary_weight_line),
        end=primary_index + 30,
    )
    mirror_store_line = find_first_line(
        lines,
        lambda line: "vmovsd" in line and "%xmm5" in line and "(%r14)" in line,
        start=(mirror_fma_line or primary_weight_line),
        end=primary_index + 32,
    )
    if (
        offdiag_add_line is not None
        and offdiag_primary_store_line is not None
        and mirror_weight_line is not None
        and mirror_fma_line is not None
        and mirror_store_line is not None
    ):
        evidence_lines = (
            primary_weight_line,
            offdiag_add_line,
            offdiag_primary_store_line,
            mirror_weight_line,
            mirror_fma_line,
            mirror_store_line,
        )
        operations.append(
            GonsSemanticOperation(
                name="outlined_worker_offdiagonal_store",
                rust_expression=(
                    "primary = primary + primary_weight * main_accumulator; "
                    "mirror = main_accumulator.mul_add(mirror_weight, mirror);"
                ),
                evidence_lines=evidence_lines,
                evidence=line_evidence(lines, evidence_lines),
            )
        )

    return tuple(operations)


def extract_kfock_outlined_worker_entry_load_roles(
    worker_asm_source: str,
) -> tuple[KfockOutlinedWorkerEntryLoadRole, ...]:
    lines = strip_ansi(worker_asm_source).splitlines()
    if not lines:
        return ()

    def address_line(address: str) -> int | None:
        bare_address = address.removeprefix("0x")
        return find_first_line(
            lines, lambda line: address in line or bare_address in line
        )

    def role(
        label: str,
        descriptor: str | None,
        source_expression: str,
        loaded_value: str,
        local_stack_slot: str,
        evidence_addresses: tuple[str, ...],
    ) -> KfockOutlinedWorkerEntryLoadRole | None:
        evidence_lines = tuple(
            line
            for address in evidence_addresses
            if (line := address_line(address)) is not None
        )
        if not evidence_lines:
            return None
        return KfockOutlinedWorkerEntryLoadRole(
            label=label,
            descriptor=descriptor,
            source_expression=source_expression,
            loaded_value=loaded_value,
            local_stack_slot=local_stack_slot,
            evidence_addresses=evidence_addresses,
            evidence_lines=evidence_lines,
            evidence=line_evidence(lines, evidence_lines),
        )

    candidates = (
        role(
            "explicit_loop_var_798",
            "var_798h",
            "%rdi",
            "i32 *(%rdi)",
            "none",
            ("0x1bc4c9d",),
        ),
        role(
            "explicit_var_4b0",
            "var_4b0h",
            "%rdx",
            "%r13 = *(%rdx)",
            "none",
            ("0x1bc4c34",),
        ),
        role(
            "explicit_var_4b8",
            "var_4b8h",
            "%rcx",
            "%r12 = *(%rcx)",
            "none",
            ("0x1bc4ca3",),
        ),
        role(
            "explicit_i_stack_d0",
            "iStack_d0",
            "%r8",
            "%r8 = *(%r8)",
            "none",
            ("0x1bc4c3b",),
        ),
        role(
            "explicit_var_4a8",
            "var_4a8h",
            "%r9",
            "%r14 = *(%r9)",
            "none",
            ("0x1bc4ca0",),
        ),
        role(
            "hidden_fan_in_var_760",
            "var_760h",
            "0x10(%rbx)",
            "%rax",
            "-0xb58",
            ("0x1bc4c37", "0x1bc4c53"),
        ),
        role(
            "hidden_fan_in_i_stack_800",
            "iStack_800",
            "0x18(%rbx)",
            "%r10",
            "-0xb48",
            ("0x1bc4c13", "0x1bc4c1e"),
        ),
        role(
            "hidden_fan_in_i_stack_860",
            "iStack_860",
            "0x20(%rbx)",
            "%r11",
            "-0xb50",
            ("0x1bc4c0f", "0x1bc4c17"),
        ),
        role(
            "hidden_fan_in_i_stack_8c0",
            "iStack_8c0",
            "0x28(%rbx)",
            "%r15",
            "-0xb40",
            ("0x1bc4c5a", "0x1bc4c79"),
        ),
        role(
            "hidden_loop_index_var_798",
            "var_798h",
            "0x30(%rbx)",
            "i64 *(%r11)",
            "-0xb78",
            ("0x1bc4c25", "0x1bc4c62", "0x1bc4c87"),
        ),
        role(
            "hidden_scale_var_878",
            "var_878h",
            "0x38(%rbx)",
            "f64 *(%r10)",
            "-0xb80",
            ("0x1bc4c29", "0x1bc4c69", "0x1bc4c95"),
        ),
        role(
            "hidden_output_var_720",
            "var_720h",
            "0x40(%rbx)",
            "%r14",
            "-0xb68",
            ("0x1bc4c5e", "0x1bc4c80"),
        ),
        role(
            "hidden_output_var_760",
            "var_760h",
            "0x48(%rbx)",
            "%rax",
            "-0xb70",
            ("0x1bc4c65", "0x1bc4c8e"),
        ),
    )
    return tuple(candidate for candidate in candidates if candidate is not None)


def extract_kfock_outlined_worker_source_operand_roles(
    worker_asm_source: str,
) -> tuple[KfockOutlinedWorkerSourceOperandRole, ...]:
    lines = strip_ansi(worker_asm_source).splitlines()
    if not lines:
        return ()

    def address_line(address: str) -> int | None:
        bare_address = address.removeprefix("0x")
        return find_first_line(
            lines, lambda line: address in line or bare_address in line
        )

    def role(
        branch: str,
        field: str,
        operand_expression: str,
        evidence_addresses: tuple[str, ...],
    ) -> KfockOutlinedWorkerSourceOperandRole:
        evidence_lines = tuple(
            line
            for address in evidence_addresses
            if (line := address_line(address)) is not None
        )
        return KfockOutlinedWorkerSourceOperandRole(
            branch=branch,
            field=field,
            operand_expression=operand_expression,
            evidence_addresses=evidence_addresses,
            evidence_lines=evidence_lines,
            evidence=line_evidence(lines, evidence_lines) if evidence_lines else "",
        )

    return (
        role("same_index", "primary_source", "(%r9,%rsi,8)", ("0x1bc55f0", "0x1bc55f6")),
        role("same_index", "primary_weight", "0x8(%rdi,%rsi,8)", ("0x1bc55f6",)),
        role("same_index", "left_column_scale", "%xmm3", ("0x1bc558d", "0x1bc560b")),
        role("same_index", "left_source", "(%r11,%rsi,8)", ("0x1bc5605", "0x1bc560b")),
        role("same_index", "right_column_scale", "%xmm15", ("0x1bc5583", "0x1bc5624")),
        role("same_index", "right_source", "(%r10,%rsi,8)", ("0x1bc5624",)),
        role("same_index", "quadratic_column_scale", "%xmm2", ("0x1bc5558", "0x1bc55fe")),
        role("same_index", "quadratic_source", "(%r12,%rsi,8)", ("0x1bc55fe",)),
        role(
            "same_index",
            "diagonal_source",
            "0x8(%rdx)",
            ("0x1bc5611", "0x1bc5618", "0x1bc561e"),
        ),
        role("same_index", "secondary_source", "0x8(%r15,%rsi,8)", ("0x1bc562a",)),
        role("same_index", "curvature_scale", "%xmm8", ("0x1bc561e", "0x1bc5632")),
        role("off_diagonal", "left_column_scale", "%xmm1", ("0x1bc59a4", "0x1bc5a10")),
        role("off_diagonal", "left_source", "(%r11,%rsi,8)", ("0x1bc5a10",)),
        role("off_diagonal", "right_column_scale", "%xmm2", ("0x1bc59ae", "0x1bc5a38")),
        role("off_diagonal", "right_source", "(%r10,%rsi,8)", ("0x1bc5a38",)),
        role("off_diagonal", "mixed_source", "0x8(%r9,%rsi,8)", ("0x1bc5a1e", "0x1bc5a25")),
        role("off_diagonal", "mixed_weight", "(%rdi,%rsi,8)", ("0x1bc5a25",)),
        role("off_diagonal", "quadratic_column_scale", "%xmm0", ("0x1bc5979", "0x1bc5a17")),
        role("off_diagonal", "quadratic_source", "(%r12,%rsi,8)", ("0x1bc5a17",)),
        role("off_diagonal", "diagonal_source", "0x8(%r15)", ("0x1bc5a2c", "0x1bc5a32")),
        role("off_diagonal", "curvature_scale", "%xmm8", ("0x1bc5a3f",)),
    )


def extract_kfock_outlined_worker_source_base_roles(
    worker_asm_source: str,
) -> tuple[KfockOutlinedWorkerSourceBaseRole, ...]:
    lines = strip_ansi(worker_asm_source).splitlines()
    if not lines:
        return ()

    def address_line(address: str) -> int | None:
        bare_address = address.removeprefix("0x")
        return find_first_line(
            lines, lambda line: address in line or bare_address in line
        )

    def role(
        branch: str,
        field: str,
        base_register: str,
        base_expression: str,
        evidence_addresses: tuple[str, ...],
    ) -> KfockOutlinedWorkerSourceBaseRole:
        evidence_lines = tuple(
            line
            for address in evidence_addresses
            if (line := address_line(address)) is not None
        )
        return KfockOutlinedWorkerSourceBaseRole(
            branch=branch,
            field=field,
            base_register=base_register,
            base_expression=base_expression,
            evidence_addresses=evidence_addresses,
            evidence_lines=evidence_lines,
            evidence=line_evidence(lines, evidence_lines) if evidence_lines else "",
        )

    return (
        role(
            "same_index",
            "primary_source",
            "%r9",
            "-0x930 + row offset",
            ("0x1bc559d", "0x1bc55a4", "0x1bc55f0"),
        ),
        role(
            "same_index",
            "primary_weight",
            "%rdi",
            "-0x920 + column offset",
            ("0x1bc5564", "0x1bc5595", "0x1bc55f6"),
        ),
        role(
            "same_index",
            "left_source",
            "%r11",
            "-0x9c8",
            ("0x1bc55d6", "0x1bc5605"),
        ),
        role(
            "same_index",
            "right_source",
            "%r10",
            "-0x9b0",
            ("0x1bc55cf", "0x1bc5624"),
        ),
        role(
            "same_index",
            "quadratic_source",
            "%r12",
            "-0x9d0",
            ("0x1bc55dd", "0x1bc55fe"),
        ),
        role(
            "same_index",
            "diagonal_source",
            "%rdx",
            "-0x900 + outer-source offset",
            ("0x1bc5551", "0x1bc5589", "0x1bc55cc", "0x1bc5611"),
        ),
        role(
            "same_index",
            "secondary_source",
            "%r15",
            "-0x928 + row offset",
            ("0x1bc556f", "0x1bc5599", "0x1bc562a"),
        ),
        role(
            "same_index",
            "left_column_scale",
            "%xmm3",
            "-0x910 outer-source scale * var_878",
            ("0x1bc5579", "0x1bc558d"),
        ),
        role(
            "same_index",
            "right_column_scale",
            "%xmm15",
            "-0x968 outer-source scale * var_878",
            ("0x1bc54b9", "0x1bc5583"),
        ),
        role(
            "same_index",
            "quadratic_column_scale",
            "%xmm2",
            "-0x908 outer-source scale",
            ("0x1bc5543", "0x1bc5558"),
        ),
        role(
            "off_diagonal",
            "left_source",
            "%r11",
            "-0x9c8",
            ("0x1bc59ed", "0x1bc5a10"),
        ),
        role(
            "off_diagonal",
            "right_source",
            "%r10",
            "-0x9b0",
            ("0x1bc59e6", "0x1bc5a38"),
        ),
        role(
            "off_diagonal",
            "left_column_scale",
            "%xmm1",
            "-0x910 outer-source scale * var_878",
            ("0x1bc5972", "0x1bc59a4"),
        ),
        role(
            "off_diagonal",
            "right_column_scale",
            "%xmm2",
            "-0x968 outer-source scale * var_878",
            ("0x1bc54b9", "0x1bc59ae"),
        ),
        role(
            "off_diagonal",
            "mixed_source",
            "%r9",
            "-0x920 + row offset",
            ("0x1bc5990", "0x1bc59b6", "0x1bc5a1e"),
        ),
        role(
            "off_diagonal",
            "mixed_weight",
            "%rdi",
            "-0x930 + column offset",
            ("0x1bc599a", "0x1bc59ba", "0x1bc5a25"),
        ),
        role(
            "off_diagonal",
            "quadratic_source",
            "%r12",
            "-0x9d0",
            ("0x1bc59f4", "0x1bc5a17"),
        ),
        role(
            "off_diagonal",
            "diagonal_source",
            "%r15",
            "-0x900 + outer-source offset",
            ("0x1bc5985", "0x1bc59aa", "0x1bc59ce", "0x1bc5a2c"),
        ),
        role(
            "off_diagonal",
            "quadratic_column_scale",
            "%xmm0",
            "-0x908 outer-source scale",
            ("0x1bc5964", "0x1bc5979"),
        ),
    )


def extract_kfock_outlined_worker_source_base_seed_roles(
    worker_asm_source: str,
) -> tuple[KfockOutlinedWorkerSourceBaseSeedRole, ...]:
    lines = strip_ansi(worker_asm_source).splitlines()
    if not lines:
        return ()

    def address_line(address: str) -> int | None:
        bare_address = address.removeprefix("0x")
        return find_first_line(
            lines, lambda line: address in line or bare_address in line
        )

    def role(
        local_stack_slot: str,
        seed_expression: str,
        source_descriptors: tuple[str, ...],
        evidence_addresses: tuple[str, ...],
    ) -> KfockOutlinedWorkerSourceBaseSeedRole | None:
        evidence_lines = tuple(
            line
            for address in evidence_addresses
            if (line := address_line(address)) is not None
        )
        if not evidence_lines:
            return None
        return KfockOutlinedWorkerSourceBaseSeedRole(
            local_stack_slot=local_stack_slot,
            seed_expression=seed_expression,
            source_descriptors=source_descriptors,
            evidence_addresses=evidence_addresses,
            evidence_lines=evidence_lines,
            evidence=line_evidence(lines, evidence_lines),
        )

    candidates = (
        role(
            "-0x9c8",
            "iStack_8c0 data base (-0xba0) + row offset",
            ("iStack_8c0",),
            ("0x1bc4ecf", "0x1bc4ee7", "0x1bc4f5b", "0x1bc52c3", "0x1bc52e1", "0x1bc52e5"),
        ),
        role(
            "-0x9b0",
            "iStack_800 data base (-0xb98) + row offset",
            ("iStack_800",),
            ("0x1bc4ee0", "0x1bc4f35", "0x1bc4f7e", "0x1bc52a4", "0x1bc52d1", "0x1bc52ef"),
        ),
        role(
            "-0x9d0",
            "iStack_860 data base (-0xb90) + row offset",
            ("iStack_860",),
            ("0x1bc4ed9", "0x1bc4f20", "0x1bc4f38", "0x1bc5337", "0x1bc534f", "0x1bc5353"),
        ),
        role(
            "-0x908",
            "iStack_860 data base (-0xb90) + outer-source offset",
            ("iStack_860",),
            ("0x1bc5337", "0x1bc535a", "0x1bc535e"),
        ),
        role(
            "-0x968",
            "iStack_8c0 data base (-0xba0) + outer-source offset",
            ("iStack_8c0",),
            ("0x1bc52c3", "0x1bc5365", "0x1bc537b"),
        ),
        role(
            "-0x910",
            "iStack_800 data base (-0xb98) + outer-source offset",
            ("iStack_800",),
            ("0x1bc52a4", "0x1bc5382", "0x1bc538d"),
        ),
    )
    return tuple(candidate for candidate in candidates if candidate is not None)


def extract_kfock_outlined_worker_mixed_source_base_seed_roles(
    worker_asm_source: str,
) -> tuple[KfockOutlinedWorkerSourceBaseSeedRole, ...]:
    lines = strip_ansi(worker_asm_source).splitlines()
    if not lines:
        return ()

    def address_line(address: str) -> int | None:
        bare_address = address.removeprefix("0x")
        return find_first_line(
            lines, lambda line: address in line or bare_address in line
        )

    def role(
        local_stack_slot: str,
        seed_expression: str,
        source_descriptors: tuple[str, ...],
        evidence_addresses: tuple[str, ...],
    ) -> KfockOutlinedWorkerSourceBaseSeedRole | None:
        evidence_lines = tuple(
            line
            for address in evidence_addresses
            if (line := address_line(address)) is not None
        )
        if not evidence_lines:
            return None
        return KfockOutlinedWorkerSourceBaseSeedRole(
            local_stack_slot=local_stack_slot,
            seed_expression=seed_expression,
            source_descriptors=source_descriptors,
            evidence_addresses=evidence_addresses,
            evidence_lines=evidence_lines,
            evidence=line_evidence(lines, evidence_lines),
        )

    candidates = (
        role(
            "-0x930",
            "var_4a8 current base (-0xc30) + var_4a8 outer-source stride (-0x8e8) + row offset",
            ("var_4a8h",),
            ("0x1bc4ca0", "0x1bc4d92", "0x1bc4dae", "0x1bc53be", "0x1bc53ff", "0x1bc5406", "0x1bc5440"),
        ),
        role(
            "-0x920",
            "iStack_d0 mixed source base (-0xc18) + iStack_d0 outer-source stride (-0x8f0) + row offset",
            ("iStack_d0",),
            ("0x1bc4c3b", "0x1bc4e1a", "0x1bc4f19", "0x1bc4f2a", "0x1bc5098", "0x1bc541c", "0x1bc5452", "0x1bc546b", "0x1bc5470"),
        ),
        role(
            "-0x928",
            "var_720/var_760 mixed base (-0xbb8) + var_760 outer-source stride (-0x8e0) + row offset",
            ("var_760h", "var_720h"),
            ("0x1bc4c80", "0x1bc4c8e", "0x1bc4e21", "0x1bc4e5d", "0x1bc4e98", "0x1bc4e9b", "0x1bc4e9f", "0x1bc50a6", "0x1bc50c2", "0x1bc5369", "0x1bc5377", "0x1bc5394", "0x1bc5477", "0x1bc547b"),
        ),
        role(
            "-0x900",
            "var_720/var_760 mixed base (-0xbb8) + var_760 row stride (-0x8e0) + outer-source offset",
            ("var_760h", "var_720h"),
            ("0x1bc4c80", "0x1bc4c8e", "0x1bc4e21", "0x1bc4e5d", "0x1bc4e98", "0x1bc4e9b", "0x1bc4e9f", "0x1bc50a6", "0x1bc50c2", "0x1bc5369", "0x1bc5373", "0x1bc5394", "0x1bc53b0", "0x1bc53b4", "0x1bc53b7"),
        ),
    )
    return tuple(candidate for candidate in candidates if candidate is not None)


def extract_kfock_outlined_worker_source_view_descriptor_roles(
    worker_asm_source: str,
) -> tuple[KfockOutlinedWorkerSourceViewDescriptorRole, ...]:
    source_base_roles = extract_kfock_outlined_worker_source_base_roles(
        worker_asm_source
    )
    source_operand_roles = extract_kfock_outlined_worker_source_operand_roles(
        worker_asm_source
    )
    seed_roles = (
        extract_kfock_outlined_worker_source_base_seed_roles(worker_asm_source)
        + extract_kfock_outlined_worker_mixed_source_base_seed_roles(
            worker_asm_source
        )
    )
    if not source_base_roles or not source_operand_roles or not seed_roles:
        return ()

    operand_by_field = {
        (role.branch, role.field): role for role in source_operand_roles
    }
    seed_by_slot = {role.local_stack_slot: role for role in seed_roles}
    local_stack_slot_pattern = re.compile(r"-0x[0-9a-f]+")

    def value_offset_rule(
        role: KfockOutlinedWorkerSourceOperandRole,
    ) -> str:
        if role.field.endswith("_column_scale"):
            return "outer_source_index"
        if role.operand_expression.startswith("0x8("):
            return "source_index + 1"
        return "source_index"

    descriptor_roles: list[KfockOutlinedWorkerSourceViewDescriptorRole] = []
    for base_role in source_base_roles:
        local_stack_slot_match = local_stack_slot_pattern.search(
            base_role.base_expression
        )
        if local_stack_slot_match is None:
            continue
        local_stack_slot = local_stack_slot_match.group(0)
        seed_role = seed_by_slot.get(local_stack_slot)
        operand_role = operand_by_field.get((base_role.branch, base_role.field))
        if seed_role is None or operand_role is None:
            continue
        evidence_lines = tuple(
            sorted(set(base_role.evidence_lines + seed_role.evidence_lines))
        )
        descriptor_roles.append(
            KfockOutlinedWorkerSourceViewDescriptorRole(
                branch=base_role.branch,
                field=base_role.field,
                local_stack_slot=local_stack_slot,
                base_expression=base_role.base_expression,
                source_descriptors=seed_role.source_descriptors,
                value_offset_rule=value_offset_rule(operand_role),
                evidence_addresses=base_role.evidence_addresses
                + seed_role.evidence_addresses,
                evidence_lines=evidence_lines,
                evidence=line_evidence(
                    strip_ansi(worker_asm_source).splitlines(), evidence_lines
                )
                if evidence_lines
                else "",
            )
        )

    return tuple(descriptor_roles)


def extract_kfock_outlined_worker_tail_slot_roles(
    worker_asm_source: str,
) -> tuple[KfockOutlinedWorkerTailSlotRole, ...]:
    lines = strip_ansi(worker_asm_source).splitlines()
    if not lines:
        return ()

    tail_anchor = find_first_line(
        lines,
        lambda line: "movq" in line
        and "-0xa50(%rbp)" in line
        and "%r14" in line
        and line.find("-0xa50(%rbp)") < line.rfind("%r14"),
    )

    def slot_load_line(stack_slot: str, register: str) -> int | None:
        return find_first_line(
            lines,
            lambda line: "movq" in line
            and f"{stack_slot}(%rbp)" in line
            and register in line
            and line.find(f"{stack_slot}(%rbp)") < line.rfind(register),
            start=max((tail_anchor or 1) - 1, 0),
        )

    def first_after(
        start_line: int | None,
        predicate,
        window: int = 36,
    ) -> int | None:
        if start_line is None:
            return None
        return find_first_line(lines, predicate, start=start_line, end=start_line + window)

    def primary_output_consumers(start_line: int | None):
        diagonal_add = first_after(
            start_line,
            lambda candidate: "vaddsd" in candidate and "0x8(%r8,%rcx,8)" in candidate,
        )
        diagonal_store = first_after(
            diagonal_add,
            lambda candidate: "vmovsd" in candidate
            and "%xmm0" in candidate
            and "0x8(%r8,%rcx,8)" in candidate,
        )
        offdiag_add = first_after(
            diagonal_store,
            lambda candidate: "vaddsd" in candidate and "0x8(%r8,%rcx,8)" in candidate,
        )
        offdiag_store = first_after(
            offdiag_add,
            lambda candidate: "vmovsd" in candidate
            and "%xmm0" in candidate
            and "0x8(%r8,%rcx,8)" in candidate,
        )
        return (
            line
            for line in (diagonal_add, diagonal_store, offdiag_add, offdiag_store)
            if line is not None
        )

    roles: list[KfockOutlinedWorkerTailSlotRole] = []

    role_specs = [
        (
            "mirror_output_cursor",
            "-0xa50",
            "%r14",
            lambda start: (
                line
                for line in [
                    first_after(
                        start,
                        lambda candidate: "vfmadd213sd" in candidate and "(%r14)" in candidate,
                    ),
                    first_after(
                        start,
                        lambda candidate: "vmovsd" in candidate and "%xmm5" in candidate and "(%r14)" in candidate,
                    ),
                ]
                if line is not None
            ),
        ),
        (
            "primary_weight_cursor",
            "-0xa38",
            "%r9",
            lambda start: (
                line
                for line in [
                    first_after(
                        start,
                        lambda candidate: "vmulsd" in candidate
                        and "(%r9)" in candidate
                        and "%xmm5" in candidate,
                    )
                ]
                if line is not None
            ),
        ),
        (
            "diagonal_compare_index",
            "-0xa08",
            "%rdi",
            lambda start: (
                line
                for line in [
                    first_after(
                        start,
                        lambda candidate: "cmpq" in candidate
                        and "%rdi" in candidate
                        and "%rcx" in candidate,
                    )
                ]
                if line is not None
            ),
        ),
        (
            "primary_output_base",
            "-0xa30",
            "%r8",
            primary_output_consumers,
        ),
        (
            "primary_index",
            "-0xa00",
            "%rcx",
            lambda start: (
                line
                for line in [
                    first_after(
                        start,
                        lambda candidate: "cmpq" in candidate
                        and "%rdi" in candidate
                        and "%rcx" in candidate,
                    ),
                    first_after(
                        start,
                        lambda candidate: "vaddsd" in candidate
                        and "0x8(%r8,%rcx,8)" in candidate,
                    ),
                ]
                if line is not None
            ),
        ),
        (
            "diagonal_secondary_weight_base",
            "-0xa60",
            "%rsi",
            lambda start: (
                line
                for line in [
                    first_after(
                        start,
                        lambda candidate: "vfmadd231sd" in candidate
                        and "0x8(%rsi,%rcx,8)" in candidate
                        and "%xmm6" in candidate,
                    )
                ]
                if line is not None
            ),
        ),
        (
            "mirror_weight_base",
            "-0xa58",
            "%rsi",
            lambda start: (
                line
                for line in [
                    first_after(
                        start,
                        lambda candidate: "vmovsd" in candidate
                        and "0x8(%rsi,%r10)" in candidate
                        and "%xmm1" in candidate,
                    )
                ]
                if line is not None
            ),
        ),
    ]

    for role, stack_slot, register, consumers in role_specs:
        load_line = slot_load_line(stack_slot, register)
        evidence_lines = (load_line, *tuple(consumers(load_line))) if load_line else ()
        if len(evidence_lines) < 2:
            continue
        roles.append(
            KfockOutlinedWorkerTailSlotRole(
                role=role,
                local_stack_slot=stack_slot,
                register=register,
                evidence_lines=evidence_lines,
                evidence=line_evidence(lines, evidence_lines),
            )
        )

    return tuple(roles)


def extract_kfock_outlined_worker_tail_slot_seed_roles(
    worker_asm_source: str,
) -> tuple[KfockOutlinedWorkerTailSlotSeedRole, ...]:
    lines = strip_ansi(worker_asm_source).splitlines()
    if not lines:
        return ()

    def address_line(address: str) -> int | None:
        bare_address = address.removeprefix("0x")
        return find_first_line(
            lines, lambda line: address in line or bare_address in line
        )

    def role(
        name: str,
        local_stack_slot: str,
        source_expression: str,
        source_descriptors: tuple[str, ...],
        evidence_addresses: tuple[str, ...],
    ) -> KfockOutlinedWorkerTailSlotSeedRole | None:
        evidence_lines = tuple(
            line
            for address in evidence_addresses
            if (line := address_line(address)) is not None
        )
        if not evidence_lines:
            return None
        return KfockOutlinedWorkerTailSlotSeedRole(
            role=name,
            local_stack_slot=local_stack_slot,
            source_expression=source_expression,
            source_descriptors=source_descriptors,
            evidence_addresses=evidence_addresses,
            evidence_lines=evidence_lines,
            evidence=line_evidence(lines, evidence_lines),
        )

    candidates = (
        role(
            "primary_output_base",
            "-0xa30",
            "iStack_d0 current base (-0xb20) + shell index * 8",
            ("iStack_d0",),
            ("0x1bc5103", "0x1bc5121", "0x1bc513e"),
        ),
        role(
            "mirror_output_cursor",
            "-0xa50",
            "primary_output_base + 8",
            ("iStack_d0",),
            ("0x1bc5179", "0x1bc5207", "0x1bc521f"),
        ),
        role(
            "diagonal_secondary_weight_base",
            "-0xa60",
            "iStack_d0 secondary base (-0xb18) + shell index stride",
            ("iStack_d0",),
            ("0x1bc5017", "0x1bc5172", "0x1bc5228"),
        ),
        role(
            "primary_weight_cursor",
            "-0xa38",
            "iStack_d0 mixed weight base 0x8 + -0xab8 + row/column offset",
            ("iStack_d0",),
            ("0x1bc4e1a", "0x1bc4f51", "0x1bc5164", "0x1bc521a", "0x1bc53d7"),
        ),
        role(
            "diagonal_compare_index",
            "-0xa08",
            "current inner primary loop index",
            (),
            ("0x1bc51fe", "0x1bc53de"),
        ),
        role(
            "primary_index",
            "-0xa00",
            "current outer primary loop index",
            (),
            ("0x1bc53e9",),
        ),
        role(
            "mirror_weight_base",
            "-0xa58",
            "iStack_d0 mirror weight base (-0xab0) + row offset",
            ("iStack_d0",),
            ("0x1bc4e1a", "0x1bc510a", "0x1bc5145", "0x1bc51f5", "0x1bc5231"),
        ),
    )
    return tuple(candidate for candidate in candidates if candidate is not None)


def extract_kfock_post_cluster3_worker_asm_semantic_operations(
    worker_asm_source: str,
) -> tuple[GonsSemanticOperation, ...]:
    lines = strip_ansi(worker_asm_source).splitlines()
    if not lines:
        return ()

    operations: list[GonsSemanticOperation] = []
    base_line = find_first_line(
        lines,
        lambda line: "movq" in line and "0x3b0(%r14)" in line,
    )
    second_dim_stride_line = find_first_line(
        lines,
        lambda line: "movq" in line and "0x400(%r14)" in line,
    )
    second_dim_lower_bound_line = find_first_line(
        lines,
        lambda line: "movq" in line and "0x408(%r14)" in line,
    )
    fixed_dim_stride_line = find_first_line(
        lines,
        lambda line: "movq" in line and "0x418(%r14)" in line,
    )
    fixed_dim_lower_bound_line = find_first_line(
        lines,
        lambda line: "movq" in line and "0x420(%r14)" in line,
    )
    diagonal_lower_bound_line = find_first_line(
        lines,
        lambda line: "movq" in line and "0x3f0(%r14)" in line,
    )
    if all(
        line is not None
        for line in (
            base_line,
            second_dim_stride_line,
            second_dim_lower_bound_line,
            fixed_dim_stride_line,
            fixed_dim_lower_bound_line,
            diagonal_lower_bound_line,
        )
    ):
        evidence_lines = (
            second_dim_stride_line,
            second_dim_lower_bound_line,
            fixed_dim_stride_line,
            fixed_dim_lower_bound_line,
            diagonal_lower_bound_line,
            base_line,
        )
        operations.append(
            GonsSemanticOperation(
                name="post_cluster3_worker_current_slice_descriptor_fields",
                rust_expression=(
                    "col_stride = bytes_to_elements(descriptor[0x400]); "
                    "col_lower_bound = descriptor[0x408]; "
                    "fixed_stride = bytes_to_elements(descriptor[0x418]); "
                    "fixed_lower_bound = descriptor[0x420]; "
                    "diagonal_lower_bound = descriptor[0x3f0]; "
                    "data slice base represents descriptor[0x3b0];"
                ),
                evidence_lines=evidence_lines,
                evidence=line_evidence(lines, evidence_lines),
            )
        )

    positive_quarter_line = find_first_line(
        lines,
        lambda line: "vmulsd" in line and "0x4dc1e38" in line,
    )
    negative_half_line = find_first_line(
        lines,
        lambda line: "vmulsd" in line and "0x4dc1e40" in line,
    )
    negative_quarter_line = find_first_line(
        lines,
        lambda line: "vmulsd" in line and "0x4dc1e48" in line,
    )
    if all(
        line is not None
        for line in (positive_quarter_line, negative_half_line, negative_quarter_line)
    ):
        evidence_lines = (positive_quarter_line, negative_half_line, negative_quarter_line)
        operations.append(
            GonsSemanticOperation(
                name="post_cluster3_worker_scale_setup",
                rust_expression=(
                    "let diagonal_scale = -0.5 * worker_scale; "
                    "let symmetric_pair_scale = -0.25 * worker_scale; "
                    "let vector_pair_pre_sign_scale = 0.25 * worker_scale;"
                ),
                evidence_lines=evidence_lines,
                evidence=line_evidence(lines, evidence_lines),
            )
        )

    diagonal_scale_line = find_first_line(
        lines,
        lambda line: "vmulsd" in line and "(%r11,%rsi)" in line and "%xmm1" in line,
    )
    diagonal_store_line = find_first_line(
        lines,
        lambda line: "vmovsd" in line and "%xmm3" in line and "(%r11,%rsi)" in line,
        start=(diagonal_scale_line or 1),
        end=(diagonal_scale_line or 1) + 4,
    )
    if diagonal_scale_line is not None and diagonal_store_line is not None:
        evidence_lines = (diagonal_scale_line, diagonal_store_line)
        operations.append(
            GonsSemanticOperation(
                name="post_cluster3_worker_diagonal_scale",
                rust_expression="diagonal = diagonal * diagonal_scale;",
                evidence_lines=evidence_lines,
                evidence=line_evidence(lines, evidence_lines),
            )
        )

    scalar_load_line = find_first_line(
        lines,
        lambda line: "vmovsd" in line and "0x8(%r9,%r11,8)" in line,
    )
    scalar_add_line = find_first_line(
        lines,
        lambda line: "vaddsd" in line and "(%r15)" in line,
        start=scalar_load_line or 0,
        end=(scalar_load_line or 0) + 4,
    )
    scalar_mul_line = find_first_line(
        lines,
        lambda line: "vmulsd" in line and "%xmm4" in line and "%xmm0" in line,
        start=scalar_add_line or 0,
        end=(scalar_add_line or 0) + 4,
    )
    scalar_left_store_line = find_first_line(
        lines,
        lambda line: "vmovsd" in line and "%xmm5" in line and "0x8(%r9,%r11,8)" in line,
        start=scalar_mul_line or 0,
        end=(scalar_mul_line or 0) + 5,
    )
    scalar_right_store_line = find_first_line(
        lines,
        lambda line: "vmovsd" in line and "%xmm5" in line and "(%r15)" in line,
        start=scalar_left_store_line or 0,
        end=(scalar_left_store_line or 0) + 6,
    )
    if all(
        line is not None
        for line in (
            scalar_load_line,
            scalar_add_line,
            scalar_mul_line,
            scalar_left_store_line,
            scalar_right_store_line,
        )
    ):
        evidence_lines = (
            scalar_load_line,
            scalar_add_line,
            scalar_mul_line,
            scalar_left_store_line,
            scalar_right_store_line,
        )
        operations.append(
            GonsSemanticOperation(
                name="post_cluster3_worker_symmetric_scalar_pair",
                rust_expression=(
                    "pair_value = symmetric_pair_scale * (left + right); "
                    "left = pair_value; right = pair_value;"
                ),
                evidence_lines=evidence_lines,
                evidence=line_evidence(lines, evidence_lines),
            )
        )

    vector_add_line = find_first_line(
        lines,
        lambda line: "vaddpd" in line and "0x8(%r15,%r14,8)" in line,
    )
    vector_mul_line = find_first_line(
        lines,
        lambda line: "vmulpd" in line and "%xmm2" in line,
        start=vector_add_line or 0,
        end=(vector_add_line or 0) + 4,
    )
    vector_sign_line = find_first_line(
        lines,
        lambda line: "vxorpd" in line and "0x4dc1db0" in line,
        start=vector_mul_line or 0,
        end=(vector_mul_line or 0) + 4,
    )
    vector_left_store_line = find_first_line(
        lines,
        lambda line: "vmovupd" in line and "%xmm7" in line and "0x8(%r15,%r14,8)" in line,
        start=vector_sign_line or 0,
        end=(vector_sign_line or 0) + 5,
    )
    vector_right_store_line = find_first_line(
        lines,
        lambda line: "vmovsd" in line and "%xmm7" in line and "(%r13)" in line,
        start=vector_left_store_line or 0,
        end=(vector_left_store_line or 0) + 5,
    )
    vector_right_store_high_line = find_first_line(
        lines,
        lambda line: "vmovhpd" in line and "%xmm7" in line and "(%rcx,%r13)" in line,
        start=vector_right_store_line or 0,
        end=(vector_right_store_line or 0) + 5,
    )
    if all(
        line is not None
        for line in (
            vector_add_line,
            vector_mul_line,
            vector_sign_line,
            vector_left_store_line,
            vector_right_store_line,
            vector_right_store_high_line,
        )
    ):
        evidence_lines = (
            vector_add_line,
            vector_mul_line,
            vector_sign_line,
            vector_left_store_line,
            vector_right_store_line,
            vector_right_store_high_line,
        )
        operations.append(
            GonsSemanticOperation(
                name="post_cluster3_worker_symmetric_vector_pair",
                rust_expression=(
                    "pair_value = -vector_pair_pre_sign_scale * (left + right); "
                    "left = pair_value; right = pair_value;"
                ),
                evidence_lines=evidence_lines,
                evidence=line_evidence(lines, evidence_lines),
            )
        )

    return tuple(operations)


def extract_gons_semantic_operations(
    worker_source: str,
    worker_asm_source: str | None = None,
) -> tuple[GonsSemanticOperation, ...]:
    lines = strip_ansi(worker_source).splitlines()
    if not lines:
        c_operations: tuple[GonsSemanticOperation, ...] = ()
    else:
        positive_half_lines = find_line_numbers(
            lines,
            lambda line: "0x3fe0000000000000" in line and "vmulsd_avx" in line,
        )
        negative_half_lines = find_line_numbers(
            lines,
            lambda line: "0xbfe0000000000000" in line and "vmulsd_avx" in line,
        )

        positive_product_lines: list[int] = []
        source_product_lines: list[int] = []
        saw_lhs_source = False
        saw_rhs_source = False
        for index, line in enumerate(lines):
            if "var_100h" in line and ("*(uint64_t *)" in line or "_0_8_" in line):
                saw_lhs_source = True
            if "var_f8h" in line and ("*(uint64_t *)" in line or "_0_8_" in line):
                saw_rhs_source = True
            if saw_lhs_source and (
                "vmulsd_avx(auVar45, auVar43)" in line
                or "vmulsd_avx(auVar21, auVar43)" in line
            ):
                positive_product_lines.append(index + 1)
            if saw_lhs_source and saw_rhs_source and (
                "vmulsd_avx(auVar45, auVar49)" in line
                or "vmulsd_avx(auVar20, auVar44)" in line
            ):
                source_product_lines.append(index + 1)

        operations: list[GonsSemanticOperation] = []
        if positive_half_lines:
            operations.append(
                GonsSemanticOperation(
                    name="positive_half_scale",
                    rust_expression="let positive_half_scale = 0.5 * scale;",
                    evidence_lines=positive_half_lines,
                    evidence=line_evidence(lines, positive_half_lines),
                )
            )
        if negative_half_lines:
            operations.append(
                GonsSemanticOperation(
                    name="negative_half_scale",
                    rust_expression="let negative_half_scale = -0.5 * scale;",
                    evidence_lines=negative_half_lines,
                    evidence=line_evidence(lines, negative_half_lines),
                )
            )
        if positive_product_lines:
            evidence_lines = tuple(positive_product_lines)
            operations.append(
                GonsSemanticOperation(
                    name="lhs_times_positive_half",
                    rust_expression="lhs_times_positive_half[(row, col)] = lhs[(row, col)] * positive_half_scale;",
                    evidence_lines=evidence_lines,
                    evidence=line_evidence(lines, evidence_lines),
                )
            )
        if source_product_lines:
            evidence_lines = tuple(source_product_lines)
            operations.append(
                GonsSemanticOperation(
                    name="lhs_times_rhs",
                    rust_expression="lhs_times_rhs[(row, col)] = lhs[(row, col)] * rhs[(row, col)];",
                    evidence_lines=evidence_lines,
                    evidence=line_evidence(lines, evidence_lines),
                )
            )
        c_operations = tuple(operations)

    return (
        *c_operations,
        *extract_gons_worker_asm_semantic_operations(worker_asm_source or ""),
    )


def extract_get_gons(
    source: str,
    worker_source: str | None = None,
    worker_asm_source: str | None = None,
) -> GonsReport:
    clean = strip_ansi(source)
    worker_match = GONS_WORKER_RE.search(clean)
    output_descriptors = unique_sorted(GONS_OUTPUT_RE.findall(clean))
    worker_source = worker_source or ""
    return GonsReport(
        worker=worker_match.group(1) if worker_match else None,
        output_descriptors=output_descriptors,
        zeroed_descriptors=extract_zeroed_descriptors(clean),
        worker_pointer_bindings=extract_worker_pointer_bindings(worker_source),
        worker_constants=extract_worker_constants(worker_source),
        worker_arithmetic_fragments=extract_worker_arithmetic_fragments(worker_source),
        worker_semantic_operations=extract_gons_semantic_operations(
            worker_source,
            worker_asm_source,
        ),
        worker_source_loads=extract_gons_worker_asm_source_loads(worker_asm_source or ""),
        worker_store_destinations=extract_gons_worker_asm_store_destinations(
            worker_asm_source or ""
        ),
    )


def build_report(
    get_kfock_source: str,
    get_gons_source: str,
    get_gons_worker_source: str | None = None,
    get_gons_worker_asm_source: str | None = None,
    get_kfock_outlined_worker_asm_source: str | None = None,
    get_kfock_post_cluster3_worker_asm_source: str | None = None,
) -> KfockSliceReport:
    calls = extract_calls(get_kfock_source)
    hadamard_clusters = cluster_hadamard_calls(calls)
    return KfockSliceReport(
        hadamard_clusters=hadamard_clusters,
        hadamard_source_aliases=extract_hadamard_source_aliases(get_kfock_source),
        shell_scale_arg4_roles=extract_shell_scale_arg4_roles(hadamard_clusters),
        post_hadamard_source_updates=extract_post_hadamard_source_updates(get_kfock_source),
        post_cluster3_worker_call=extract_post_cluster3_worker_call(get_kfock_source),
        onsite_fx_symv_lines=tuple(call.line for call in calls if call.helper == "onsite_fx_symv"),
        get_gons=extract_get_gons(
            get_gons_source,
            get_gons_worker_source,
            get_gons_worker_asm_source,
        ),
        source_setup_events=extract_source_setup_events(get_kfock_source),
        outlined_worker_semantic_operations=extract_kfock_outlined_worker_asm_semantic_operations(
            get_kfock_outlined_worker_asm_source or "",
        ),
        outlined_worker_entry_load_roles=extract_kfock_outlined_worker_entry_load_roles(
            get_kfock_outlined_worker_asm_source or "",
        ),
        outlined_worker_source_operand_roles=extract_kfock_outlined_worker_source_operand_roles(
            get_kfock_outlined_worker_asm_source or "",
        ),
        outlined_worker_source_base_roles=extract_kfock_outlined_worker_source_base_roles(
            get_kfock_outlined_worker_asm_source or "",
        ),
        outlined_worker_source_base_seed_roles=(
            extract_kfock_outlined_worker_source_base_seed_roles(
                get_kfock_outlined_worker_asm_source or "",
            )
        ),
        outlined_worker_mixed_source_base_seed_roles=(
            extract_kfock_outlined_worker_mixed_source_base_seed_roles(
                get_kfock_outlined_worker_asm_source or "",
            )
        ),
        outlined_worker_source_view_descriptor_roles=(
            extract_kfock_outlined_worker_source_view_descriptor_roles(
                get_kfock_outlined_worker_asm_source or "",
            )
        ),
        outlined_worker_tail_slots=extract_kfock_outlined_worker_tail_slot_roles(
            get_kfock_outlined_worker_asm_source or "",
        ),
        outlined_worker_tail_slot_seed_roles=(
            extract_kfock_outlined_worker_tail_slot_seed_roles(
                get_kfock_outlined_worker_asm_source or "",
            )
        ),
        post_cluster3_worker_semantic_operations=(
            extract_kfock_post_cluster3_worker_asm_semantic_operations(
                get_kfock_post_cluster3_worker_asm_source or "",
            )
        ),
    )


def write_report(report: KfockSliceReport, out_dir: Path) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "get_kfock_call_slices.json"
    markdown_path = out_dir / "get_kfock_call_slices.md"
    json_path.write_text(json.dumps(report.to_json(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    markdown_path.write_text(report.to_markdown(), encoding="utf-8")
    return json_path, markdown_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--get-kfock-c", type=Path, default=DEFAULT_GET_KFOCK_C)
    parser.add_argument("--get-gons-c", type=Path, default=DEFAULT_GET_GONS_C)
    parser.add_argument("--get-gons-worker-c", type=Path, default=DEFAULT_GET_GONS_WORKER_C)
    parser.add_argument("--get-gons-worker-asm", type=Path, default=DEFAULT_GET_GONS_WORKER_ASM)
    parser.add_argument(
        "--get-kfock-outlined-worker-asm",
        type=Path,
        default=DEFAULT_KFOCK_OUTLINED_WORKER_ASM,
    )
    parser.add_argument(
        "--get-kfock-post-cluster3-worker-asm",
        type=Path,
        default=DEFAULT_KFOCK_POST_CLUSTER3_WORKER_ASM,
    )
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()

    outlined_worker_asm_source = (
        args.get_kfock_outlined_worker_asm.read_text(encoding="utf-8")
        if args.get_kfock_outlined_worker_asm.exists()
        else ""
    )
    post_cluster3_worker_asm_source = (
        args.get_kfock_post_cluster3_worker_asm.read_text(encoding="utf-8")
        if args.get_kfock_post_cluster3_worker_asm.exists()
        else ""
    )
    report = build_report(
        args.get_kfock_c.read_text(encoding="utf-8"),
        args.get_gons_c.read_text(encoding="utf-8"),
        args.get_gons_worker_c.read_text(encoding="utf-8"),
        args.get_gons_worker_asm.read_text(encoding="utf-8"),
        outlined_worker_asm_source,
        post_cluster3_worker_asm_source,
    )
    json_path, markdown_path = write_report(report, args.out_dir)
    print(f"wrote {json_path}")
    print(f"wrote {markdown_path}")


if __name__ == "__main__":
    main()
