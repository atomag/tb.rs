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
import json
import math
import shlex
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
DEFAULT_OUT = ROOT / "tmp" / "gxtb_h0_dump" / "lldb" / "water_h0_state.json"
H0_SYMBOL = "___tblite_xtb_h0_MOD_get_hamiltonian"


def parse_h0_symbol_address(nm_output: str) -> int:
    """Return the exact global text address for the public H0 symbol."""
    for line in nm_output.splitlines():
        parts = line.split()
        if len(parts) == 3 and parts[1] == "T" and parts[2] == H0_SYMBOL:
            return int(parts[0], 16)
    raise ValueError(f"could not find global text symbol {H0_SYMBOL}")


def square_matrix_rows(values: list[float], nao: int) -> list[list[float]]:
    if nao <= 0:
        raise ValueError(f"nao must be positive, got {nao}")
    needed = nao * nao
    if len(values) < needed:
        raise ValueError(f"need at least {needed} doubles for a {nao}x{nao} matrix")
    return [values[row * nao : (row + 1) * nao] for row in range(nao)]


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


def _quote(value: Path | str) -> str:
    return shlex.quote(str(value))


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


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Dump raw g-xTB H0 descriptors from the ARM64 parity binary."
    )
    parser.add_argument("--xtb", type=Path, default=DEFAULT_XTB)
    parser.add_argument("--xtb-share", type=Path, default=DEFAULT_XTB_SHARE)
    parser.add_argument("--xyz", type=Path, default=DEFAULT_XYZ)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--nao", type=int, default=6)
    parser.add_argument("--descriptor-words", type=int, default=12)
    parser.add_argument("--stack-slots", type=int, default=4)
    parser.add_argument("--symbol-address", type=lambda value: int(value, 0))
    parser.add_argument("--lldb", default="lldb")
    parser.add_argument("--nm", default="nm")
    parser.add_argument("--timeout", type=float, default=120.0)
    return parser.parse_args(argv)


def _require_path(path: Path, label: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"missing {label}: {path}")


def _find_h0_symbol(nm: str, xtb: Path) -> int:
    proc = subprocess.run(
        [nm, "-gU", str(xtb)],
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    return parse_h0_symbol_address(proc.stdout)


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
    out = args.out.resolve()
    _require_path(xtb, "xtb-gxtb binary")
    _require_path(xtb_share, "xtb-gxtb share directory")
    _require_path(xyz, "input geometry")

    symbol_address = (
        args.symbol_address
        if args.symbol_address is not None
        else _find_h0_symbol(args.nm, xtb)
    )

    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="gxtb-h0-lldb-") as tmp:
        tmp_path = Path(tmp)
        plugin_path = tmp_path / "unused_lldb_plugin.py"
        commands_path = tmp_path / "commands.lldb"
        run_dir = tmp_path / "run"
        run_dir.mkdir()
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

    descriptors = parse_lldb_descriptor_dump(proc.stdout)
    payload = {
        "schema_version": 1,
        "source": {
            "binary": str(xtb),
            "xyz": str(xyz),
            "xtb_share": str(xtb_share),
            "symbol": H0_SYMBOL,
            "symbol_address": hex(symbol_address),
            "capture": "LLDB stop at H0 entry, preserve args, thread step-out, parse tagged memory reads",
        },
        "nao": args.nao,
        "descriptors": descriptors,
    }
    payload["classified"] = classify_square_descriptors(
        payload["descriptors"], payload["nao"]
    )
    _write_json(out, payload)
    return payload


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    payload = run_dump(args)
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


if __name__ == "__main__":
    main()
