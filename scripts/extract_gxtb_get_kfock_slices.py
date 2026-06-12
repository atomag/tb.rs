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
DEFAULT_OUT_DIR = REPO_ROOT / "tmp/decomp/revng/prescf/rizin_exchange/reports"

ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
HELPER_RE = re.compile(
    r"sym\.tblite_exchange_fock_mp_"
    r"(shell_hadamard_add|atom_hadamard_add|onsite_fx_hadamard_add|"
    r"onsite_ri_hadamard_add|onsite_fx_symv)\b"
)
STACK_DESCRIPTOR_RE = re.compile(r"&((?:var|uStack|iStack|pcStack|piStack)_[0-9A-Za-z]+h?)")
OBJECT_SLOT_RE = re.compile(r"\+\s*(0x[0-9a-fA-F]+)")
NLITPACK_RE = re.compile(r"obj\.__NLITPACK_[A-Za-z0-9_.]+")
GONS_WORKER_RE = re.compile(r"\b(fcn\.[0-9a-fA-F]+)\s*\(")
GONS_OUTPUT_RE = re.compile(r"&((?:arg_10h|arg_18h|arg_20h|arg_28h))")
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
    stack_descriptors: tuple[str, ...]
    object_slots: tuple[str, ...]
    literal_selectors: tuple[str, ...]

    def to_json(self) -> dict[str, object]:
        return {
            "line": self.line,
            "helper": self.helper,
            "stack_descriptors": list(self.stack_descriptors),
            "object_slots": list(self.object_slots),
            "literal_selectors": list(self.literal_selectors),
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
class GonsReport:
    worker: str | None
    output_descriptors: tuple[str, ...]

    def to_json(self) -> dict[str, object]:
        return {
            "worker": self.worker,
            "output_descriptors": list(self.output_descriptors),
        }


@dataclass(frozen=True)
class KfockSliceReport:
    hadamard_clusters: tuple[KfockCluster, ...]
    onsite_fx_symv_lines: tuple[int, ...]
    get_gons: GonsReport

    def to_json(self) -> dict[str, object]:
        return {
            "name": "gxtb_get_kfock",
            "hadamard_clusters": [cluster.to_json() for cluster in self.hadamard_clusters],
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
            "",
            "## onsite_fx_symv",
            "",
            "- lines: "
            + (
                ", ".join(str(line) for line in self.onsite_fx_symv_lines)
                if self.onsite_fx_symv_lines
                else "none found"
            ),
            "",
            "## Hadamard Clusters",
            "",
        ]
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


def known_exchange_slots(values: list[str] | tuple[str, ...]) -> tuple[str, ...]:
    return tuple(slot for slot in unique_sorted(values) if slot in EXCHANGE_OBJECT_SLOTS)


def collect_call_block(lines: list[str], start: int) -> tuple[str, int]:
    block = [lines[start]]
    end = start
    while ";" not in lines[end] and end + 1 < len(lines):
        end += 1
        block.append(lines[end])
    return "\n".join(block), end


def extract_calls(source: str, context_before: int = 24) -> list[KfockCall]:
    lines = strip_ansi(source).splitlines()
    calls: list[KfockCall] = []
    for index, line in enumerate(lines):
        match = HELPER_RE.search(line)
        if match is None:
            continue
        helper = match.group(1)
        call_text, end = collect_call_block(lines, index)
        context = "\n".join(lines[max(0, index - context_before) : end + 1])
        calls.append(
            KfockCall(
                line=index + 1,
                helper=helper,
                text=call_text,
                stack_descriptors=unique_sorted(STACK_DESCRIPTOR_RE.findall(context)),
                object_slots=known_exchange_slots(OBJECT_SLOT_RE.findall(context)),
                literal_selectors=unique_sorted(NLITPACK_RE.findall(context)),
            )
        )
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


def extract_get_gons(source: str) -> GonsReport:
    clean = strip_ansi(source)
    worker_match = GONS_WORKER_RE.search(clean)
    output_descriptors = unique_sorted(GONS_OUTPUT_RE.findall(clean))
    return GonsReport(
        worker=worker_match.group(1) if worker_match else None,
        output_descriptors=output_descriptors,
    )


def build_report(get_kfock_source: str, get_gons_source: str) -> KfockSliceReport:
    calls = extract_calls(get_kfock_source)
    return KfockSliceReport(
        hadamard_clusters=cluster_hadamard_calls(calls),
        onsite_fx_symv_lines=tuple(call.line for call in calls if call.helper == "onsite_fx_symv"),
        get_gons=extract_get_gons(get_gons_source),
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
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()

    report = build_report(
        args.get_kfock_c.read_text(encoding="utf-8"),
        args.get_gons_c.read_text(encoding="utf-8"),
    )
    json_path, markdown_path = write_report(report, args.out_dir)
    print(f"wrote {json_path}")
    print(f"wrote {markdown_path}")


if __name__ == "__main__":
    main()
