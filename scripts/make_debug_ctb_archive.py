#!/usr/bin/env python3
"""Build the debug_ctb source archive from the Git index.

The archive is intentionally source/cache only. It packages the staged tree so
local unrelated working-tree edits do not leak into the debug artifact.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "debug_ctb.zip"
DEFAULT_PREFIX = "debug_ctb"
BINARY_SUFFIXES = {".dylib", ".so", ".a", ".rlib", ".exe"}
FORBIDDEN_PARTS = {
    ".git",
    "target",
    "prebuilt",
    "build",
    "build_local",
}
REQUIRED_ENTRIES = {
    ".cargo/config.toml",
    "Cargo.toml",
    "Cargo.lock",
    "app/src/main.rs",
    "scripts/run_cli_parity_perf_matrix.py",
    "scripts/make_debug_ctb_archive.py",
    ".github/workflows/debug-ctb-package.yml",
    "reports/cli_parity_perf_matrix.md",
    "reports/cli_parity_perf_artifacts/manifest.json",
    "reports/perf_investigation/current_1c_diagnosis.md",
}


def git(args: list[str], *, text: bool = True) -> str | bytes:
    return subprocess.check_output(["git", *args], cwd=ROOT, text=text)


def index_files() -> list[str]:
    payload = git(["ls-files", "--cached", "-z"], text=False)
    return [
        item.decode()
        for item in payload.split(b"\0")
        if item
    ]


def should_skip(path: str, output_name: str) -> bool:
    parts = Path(path).parts
    if path == output_name or path.endswith(".zip"):
        return True
    if ".dSYM" in path:
        return True
    if Path(path).suffix in BINARY_SUFFIXES:
        return True
    if parts[:3] == ("ref", "tblite", "build"):
        return True
    if parts[:3] == ("ref", "tblite", "build_local"):
        return True
    if any(part in {".git", "target", "prebuilt"} for part in parts):
        return True
    return False


def index_blob(path: str) -> bytes:
    return git(["show", f":{path}"], text=False)


def validate_archive(path: Path, prefix: str) -> None:
    with zipfile.ZipFile(path) as archive:
        names = set(archive.namelist())
        stripped = {
            name[len(prefix) + 1 :]
            for name in names
            if name.startswith(f"{prefix}/") and not name.endswith("/")
        }
        missing = sorted(REQUIRED_ENTRIES - stripped)
        if missing:
            raise SystemExit(
                "debug archive is missing required entries: " + ", ".join(missing)
            )
        if not any(name.startswith("vendor/") for name in stripped):
            raise SystemExit("debug archive is missing vendored Cargo dependencies")
        if not any(
            name.startswith("ref/tblite/src/tblite/solvation/data/") and name.endswith(".fh")
            for name in stripped
        ):
            raise SystemExit("debug archive is missing tblite solvation reference data")
        forbidden = []
        for name in names:
            rel = name[len(prefix) + 1 :] if name.startswith(f"{prefix}/") else name
            parts = Path(rel).parts
            if rel.endswith(".zip") or ".dSYM" in rel or Path(rel).suffix in BINARY_SUFFIXES:
                forbidden.append(rel)
            elif parts[:3] in {("ref", "tblite", "build"), ("ref", "tblite", "build_local")}:
                forbidden.append(rel)
            elif any(part in {".git", "target", "prebuilt"} for part in parts):
                forbidden.append(rel)
        if forbidden:
            preview = ", ".join(sorted(forbidden)[:20])
            raise SystemExit(f"debug archive contains forbidden entries: {preview}")


def build_archive(output: Path, prefix: str) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    output_name = output.relative_to(ROOT).as_posix() if output.is_relative_to(ROOT) else output.name
    files = [path for path in index_files() if not should_skip(path, output_name)]
    if output.exists():
        output.unlink()
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for rel in files:
            info = zipfile.ZipInfo(f"{prefix}/{rel}")
            info.compress_type = zipfile.ZIP_DEFLATED
            info.date_time = (2026, 5, 20, 0, 0, 0)
            archive.writestr(info, index_blob(rel))
    validate_archive(output, prefix)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT), help="Archive path to create.")
    parser.add_argument("--prefix", default=DEFAULT_PREFIX, help="Top-level zip directory name.")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Only validate an existing archive instead of rebuilding it.",
    )
    args = parser.parse_args()
    output = Path(args.output)
    if not output.is_absolute():
        output = ROOT / output
    if args.check:
        validate_archive(output, args.prefix)
    else:
        build_archive(output, args.prefix)
        print(output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
