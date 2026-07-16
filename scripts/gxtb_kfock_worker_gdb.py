#!/usr/bin/env python3
"""Validate the released x86 get_kfock scalar-worker recovery capture."""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import re
from dataclasses import dataclass
from typing import Any


STORE_EVENT = re.compile(
    r"STORE_[0-9A-F]+\n"
    r"\$\d+ = (?P<pc>0x[0-9a-f]+)\n"
    r"\$\d+ = (?P<destination>0x[0-9a-f]+)\n"
    r"\$\d+ = (?P<value>[^\n]+)\n"
    r"\$\d+ = (?P<cache_delta>-?\d+)",
    re.MULTILINE,
)

REQUIRED_DESCRIPTOR_MARKERS = (
    "FINAL_WORKER_ENTRY",
    "PARENT_ARG_RSI_DESC10_DATA",
    "PARENT_ARG_RDI_DESC58_DATA",
    "PARENT_ARG_RDI_DESCE8_DATA",
    "PARENT_ARG_RDI_DESC130_DATA",
    "PARENT_ARG_RCX_OBJECT",
    "CACHE_218_DESCRIPTOR",
    "CACHE_2F0_DESCRIPTOR",
    "CACHE_3B0_DESCRIPTOR",
    "CACHE_428_DESCRIPTOR",
    "CLOSURE_DESCRIPTOR_5",
    "CLOSURE_DESCRIPTOR_6",
    "CLOSURE_DESCRIPTOR_7",
    "CLOSURE_DESCRIPTOR_8",
    "CLOSURE_SCALARS",
)

ELEMENT_DOMAIN_DESCRIPTOR_MARKERS = {
    "cache_218_shape": "CACHE_218_DESCRIPTOR_AND_PREFIX",
    "cache_2f0_shape": "CACHE_2F0_DESCRIPTOR_AND_PREFIX",
    "cache_3b0_shape": "CACHE_3B0_DESCRIPTOR_AND_PREFIX",
    "cache_428_shape": "CACHE_428_DESCRIPTOR_AND_PREFIX",
}


@dataclass(frozen=True)
class StoreEvent:
    pc: str
    destination: int
    value: float
    cache_delta: int


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def parse_store_events(text: str) -> list[StoreEvent]:
    events: list[StoreEvent] = []
    for match in STORE_EVENT.finditer(text):
        events.append(
            StoreEvent(
                pc=match.group("pc"),
                destination=int(match.group("destination"), 16),
                value=float(match.group("value")),
                cache_delta=int(match.group("cache_delta")),
            )
        )
    return events


def _marker_body(text: str, marker: str) -> str:
    start = text.find(marker)
    if start < 0:
        raise ValueError(f"missing element-domain marker {marker}")
    return text[start + len(marker) :]


def _parse_descriptor_shape(text: str, marker: str) -> list[int]:
    body = _marker_body(text, marker)
    words: list[int] = []
    for line in body.splitlines()[1:]:
        match = re.match(r"0x[0-9a-f]+:\s+(.+)", line)
        if match is None:
            if words:
                break
            continue
        fields = match.group(1).split()
        if not fields or not all(field.startswith("0x") for field in fields):
            break
        words.extend(int(field, 16) for field in fields)
        if len(words) >= 14:
            break
    if len(words) < 7:
        raise ValueError(f"incomplete descriptor header after {marker}")
    rank = words[4]
    if rank not in (2, 3):
        raise ValueError(f"unexpected descriptor rank {rank} after {marker}")
    required_words = 7 + 3 * (rank - 1)
    if len(words) < required_words:
        raise ValueError(f"descriptor {marker} is missing dimension words")
    return [words[6 + 3 * dimension] for dimension in range(rank)]


def _parse_integer_prefix(text: str, marker: str, count: int) -> list[int]:
    body = _marker_body(text, marker)
    values: list[int] = []
    for line in body.splitlines()[1:]:
        match = re.match(r"0x[0-9a-f]+:\s+(.+)", line)
        if match is None:
            continue
        fields = match.group(1).split()
        try:
            values.extend(int(field) for field in fields)
        except ValueError:
            continue
        if len(values) >= count:
            return values[:count]
    raise ValueError(f"integer prefix after {marker} has fewer than {count} values")


def validate_element_domain_capture(
    transcript: str,
    case: dict[str, Any],
    *,
    transcript_bytes: bytes | None = None,
) -> None:
    call = re.search(r"ELEMENT_DOMAIN_WORKER_ENTRY\n\$\d+ = (\d+)", transcript)
    if call is None or int(call.group(1)) != int(case["accepted_worker_call"]):
        raise ValueError(
            f"element-domain worker call differs for {case['name']}: "
            f"expected {case['accepted_worker_call']}"
        )

    species_count = len(case["atomic_numbers_by_species"])
    observed_atomic_numbers = _parse_integer_prefix(
        transcript, "SPECIES_ATOMIC_NUMBERS_DESCRIPTOR", species_count
    )
    if observed_atomic_numbers != case["atomic_numbers_by_species"]:
        raise ValueError(
            f"atomic-number species map differs for {case['name']}: "
            f"expected {case['atomic_numbers_by_species']}, observed {observed_atomic_numbers}"
        )
    observed_shell_counts = _parse_integer_prefix(
        transcript, "SPECIES_LOCAL_SHELL_COUNTS_DESCRIPTOR", species_count
    )
    if observed_shell_counts != case["local_shell_counts_by_species"]:
        raise ValueError(
            f"local-shell species map differs for {case['name']}: "
            f"expected {case['local_shell_counts_by_species']}, observed {observed_shell_counts}"
        )

    for field, marker in ELEMENT_DOMAIN_DESCRIPTOR_MARKERS.items():
        observed = _parse_descriptor_shape(transcript, marker)
        if observed != case[field]:
            raise ValueError(
                f"{field} differs for {case['name']}: expected {case[field]}, observed {observed}"
            )


def validate_product_source_capture(
    transcript: str,
    case: dict[str, Any],
    *,
    transcript_bytes: bytes | None = None,
) -> None:
    blocks = transcript.split("PRODUCT_SOURCE_HANDOFF\n")[1:]
    if len(blocks) != int(case["nspin"]):
        raise ValueError(
            f"product-source spin count differs for {case['name']}: "
            f"expected {case['nspin']}, observed {len(blocks)}"
        )
    for spin, block in enumerate(blocks):
        call = re.search(r"\$\d+ = (\d+)", block)
        if call is None or int(call.group(1)) != 1:
            raise ValueError(f"product-source call differs for {case['name']} spin {spin}")
        shape = _parse_descriptor_shape(
            "PRODUCT_SOURCE_HANDOFF\n" + block,
            "PRODUCT_SOURCE_HANDOFF",
        )
        expected_shape = [int(case["nao"]), int(case["nao"])]
        if shape != expected_shape:
            raise ValueError(
                f"product-source shape differs for {case['name']} spin {spin}: "
                f"expected {expected_shape}, observed {shape}"
            )
    if transcript_bytes is not None:
        observed_sha = _sha256(transcript_bytes)
        if observed_sha != case["transcript_sha256"]:
            raise ValueError(
                f"product-source transcript SHA-256 differs for {case['name']}: "
                f"expected {case['transcript_sha256']}, observed {observed_sha}"
            )

    if transcript_bytes is not None:
        observed_sha = _sha256(transcript_bytes)
        if observed_sha != case["transcript_sha256"]:
            raise ValueError(
                f"element-domain transcript SHA-256 differs for {case['name']}: "
                f"expected {case['transcript_sha256']}, observed {observed_sha}"
            )


def validate_capture(
    store_text: str,
    descriptor_text: str,
    fixture: dict[str, Any],
    *,
    store_bytes: bytes | None = None,
    descriptor_bytes: bytes | None = None,
) -> None:
    worker = fixture["worker"]
    sites = worker["store_sites"]
    expected_pcs = [site["pc"] for site in sites]
    accepted_calls = int(worker["accepted_worker_call"])
    events = parse_store_events(store_text)
    observed_pcs = sorted({event.pc for event in events})
    if observed_pcs != sorted(expected_pcs):
        raise ValueError(
            f"released scalar worker store PCs differ: expected {expected_pcs}, "
            f"observed {observed_pcs}"
        )

    for site in sites:
        observed = sum(event.pc == site["pc"] for event in events)
        expected = accepted_calls * int(site["hits_per_worker"])
        if observed != expected:
            raise ValueError(
                f"released scalar worker store PCs have wrong hit count for {site['pc']}: "
                f"expected {expected}, observed {observed}"
            )

    writes_per_worker = sum(int(site["hits_per_worker"]) for site in sites)
    if len(events) != accepted_calls * writes_per_worker:
        raise ValueError(
            f"released scalar worker event count must be {accepted_calls * writes_per_worker}, "
            f"got {len(events)}"
        )
    final_events = events[-writes_per_worker:]
    base = min(event.destination for event in final_events)
    final_values = [0.0] * len(fixture["scalar_output"]["final_values"])
    touched: set[int] = set()
    for event in final_events:
        byte_offset = event.destination - base
        if byte_offset < 0 or byte_offset % 8:
            raise ValueError(f"unaligned final scalar cache destination {event.destination:#x}")
        shell = byte_offset // 8
        if shell >= len(final_values):
            raise ValueError(f"out-of-range final scalar cache shell {shell}")
        final_values[shell] = event.value
        touched.add(shell)
    if touched != set(range(len(final_values))):
        raise ValueError(f"final scalar cache did not write every shell: {sorted(touched)}")
    expected_final = [float(value) for value in fixture["scalar_output"]["final_values"]]
    max_abs = max(abs(actual - expected) for actual, expected in zip(final_values, expected_final))
    if max_abs > 1.0e-12:
        raise ValueError(
            f"final scalar cache differs from fixture by {max_abs:.3e}: "
            f"observed {final_values}, expected {expected_final}"
        )

    for marker in REQUIRED_DESCRIPTOR_MARKERS:
        if marker not in descriptor_text:
            raise ValueError(f"missing descriptor marker {marker}")
    call_match = re.search(r"FINAL_WORKER_ENTRY\n\$\d+ = (?P<call>\d+)", descriptor_text)
    if call_match is None or int(call_match.group("call")) != accepted_calls:
        raise ValueError(
            f"descriptor capture must stop at worker call {accepted_calls}"
        )

    recovery = fixture["recovery_environment"]
    if store_bytes is not None:
        observed = _sha256(store_bytes)
        expected = recovery["store_transcript_sha256"]
        if observed != expected:
            raise ValueError(
                f"store transcript SHA-256 differs: expected {expected}, observed {observed}"
            )
    if descriptor_bytes is not None:
        observed = _sha256(descriptor_bytes)
        expected = recovery["descriptor_transcript_sha256"]
        if observed != expected:
            raise ValueError(
                f"descriptor transcript SHA-256 differs: expected {expected}, observed {observed}"
            )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--store-log", type=pathlib.Path, required=True)
    parser.add_argument("--descriptor-log", type=pathlib.Path, required=True)
    parser.add_argument("--fixture", type=pathlib.Path, required=True)
    args = parser.parse_args()
    store_bytes = args.store_log.read_bytes()
    descriptor_bytes = args.descriptor_log.read_bytes()
    fixture = json.loads(args.fixture.read_text())
    validate_capture(
        store_bytes.decode(),
        descriptor_bytes.decode(),
        fixture,
        store_bytes=store_bytes,
        descriptor_bytes=descriptor_bytes,
    )
    print("validated released get_kfock scalar-worker capture")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
