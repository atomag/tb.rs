#!/usr/bin/env python3
"""Build the minimal tb.rs offline-build source archive from the Git index.

The archive packages the staged tree so local unrelated working-tree edits do
not leak into the debug artifact.
"""

from __future__ import annotations

import argparse
import stat
import subprocess
import sys
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "release" / "tb.rs.zip"
DEFAULT_PREFIX = "tb.rs"
MAX_ARCHIVE_BYTES = 12 * 1024 * 1024
BINARY_SUFFIXES = {".dylib", ".so", ".a", ".rlib", ".exe"}
MINIMAL_ROOT_FILES = {
    ".cargo/config.toml",
    "rust-toolchain.toml",
    "Cargo.toml",
    "Cargo.lock",
    "scripts/make_debug_tb_archive.py",
    ".github/workflows/debug-tb-package.yml",
}
MINIMAL_PREFIXES = (
    "vendor/",
    "tests/parity_systems/",
    "ref/tblite/src/tblite/solvation/data/",
)
# Every path workspace member under crates/ must ship Cargo.toml + src/.
PRODUCTION_CRATES = {"algebra", "dftd4", "hdf5-lite", "mctc", "stda", "tb"}
FORBIDDEN_ARCHIVE_PREFIXES = (
    "crates/tb/tests/fixtures/gxtb/",
    "crates/tb/benches/",
    "app/examples/recovery/",
)
REQUIRED_ENTRIES = {
    ".cargo/config.toml",
    "rust-toolchain.toml",
    "Cargo.toml",
    "Cargo.lock",
    "app/Cargo.toml",
    "app/src/main.rs",
    "crates/hdf5-lite/Cargo.toml",
    "crates/hdf5-lite/src/lib.rs",
    "crates/tb/Cargo.toml",
    "crates/tb/src/lib.rs",
    "crates/tb/src/integral/overlap.rs",
    "crates/tb/src/xtb/gxtb/mod.rs",
    "crates/tb/src/xtb/gxtb/exchange/dense_fock.rs",
    "crates/tb/src/xtb/h0.rs",
    "scripts/make_debug_tb_archive.py",
    ".github/workflows/debug-tb-package.yml",
    "tests/parity_systems/NaCoO2_layered.poscar",
    "tests/parity_systems/TiO2_rutile.poscar",
    "tests/parity_systems/CeCl3.xyz",
    "ref/tblite/src/tblite/solvation/data/alpb/param_alpb_water.fh",
}


class ExtraFile:
    def __init__(self, source: Path, archive_path: str) -> None:
        self.source = source
        self.archive_path = archive_path


def git(args: list[str], *, text: bool = True) -> str | bytes:
    return subprocess.check_output(["git", *args], cwd=ROOT, text=text)


def index_files() -> list[str]:
    payload = git(["ls-files", "--cached", "-z"], text=False)
    return [
        item.decode()
        for item in payload.split(b"\0")
        if item
    ]


def has_forbidden_payload(path: str) -> bool:
    parts = Path(path).parts
    if path.endswith(".zip"):
        return True
    if ".dSYM" in path:
        return True
    if Path(path).suffix in BINARY_SUFFIXES:
        return True
    if any(part in {".git", "target", "prebuilt", "build", "build_local"} for part in parts):
        return True
    return False


def is_minimal_source_entry(path: str) -> bool:
    if has_forbidden_payload(path):
        return False
    if path in MINIMAL_ROOT_FILES:
        return True
    if path in {"app/Cargo.toml", "app/src/main.rs"}:
        return True
    parts = Path(path).parts
    if len(parts) >= 3 and parts[0] == "crates" and parts[1] in PRODUCTION_CRATES:
        return parts[2] == "Cargo.toml" or parts[2] == "src"
    return any(path.startswith(prefix) for prefix in MINIMAL_PREFIXES)


def should_skip(path: str, output_name: str) -> bool:
    if path == output_name:
        return True
    return not is_minimal_source_entry(path)


def index_blob(path: str) -> bytes:
    return git(["show", f":{path}"], text=False)


def validate_archive(
    path: Path,
    prefix: str,
    extra_archive_paths: set[str] | None = None,
) -> None:
    size = path.stat().st_size
    if size > MAX_ARCHIVE_BYTES:
        raise SystemExit(
            f"source archive is too large: {size} bytes > {MAX_ARCHIVE_BYTES} byte budget"
        )
    allowed_extra = extra_archive_paths or set()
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
                "source archive is missing required entries: " + ", ".join(missing)
            )
        forbidden = sorted(
            name
            for name in stripped
            if any(name.startswith(prefix) for prefix in FORBIDDEN_ARCHIVE_PREFIXES)
        )
        if forbidden:
            preview = ", ".join(forbidden[:20])
            raise SystemExit(f"source archive contains recovery-only entries: {preview}")
        if not any(name.startswith("vendor/") for name in stripped):
            raise SystemExit("source archive is missing vendored Cargo dependencies")
        if not any(
            name.startswith("ref/tblite/src/tblite/solvation/data/") and name.endswith(".fh")
            for name in stripped
        ):
            raise SystemExit("source archive is missing tblite solvation reference data")
        unexpected = sorted(
            rel
            for rel in stripped
            if rel not in allowed_extra and not is_minimal_source_entry(rel)
        )
        if unexpected:
            preview = ", ".join(unexpected[:20])
            raise SystemExit(f"source archive contains non-minimal entries: {preview}")


def parse_extra_file(value: str) -> ExtraFile:
    source, separator, archive_path = value.partition("=")
    if not separator or not source or not archive_path:
        raise argparse.ArgumentTypeError("expected SOURCE=ARCHIVE_PATH")
    destination = Path(archive_path)
    if destination.is_absolute() or ".." in destination.parts:
        raise argparse.ArgumentTypeError("archive path must be relative and cannot contain '..'")
    source_path = Path(source)
    if not source_path.is_file():
        raise argparse.ArgumentTypeError(f"extra file does not exist: {source}")
    return ExtraFile(source_path, destination.as_posix())


def zip_info(path: str, mode: int = 0o644) -> zipfile.ZipInfo:
    info = zipfile.ZipInfo(path)
    info.compress_type = zipfile.ZIP_DEFLATED
    info.date_time = (2026, 5, 20, 0, 0, 0)
    info.external_attr = (stat.S_IFREG | mode) << 16
    return info


def build_archive(
    output: Path,
    prefix: str,
    extra_files: list[ExtraFile],
) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    output_name = output.relative_to(ROOT).as_posix() if output.is_relative_to(ROOT) else output.name
    files = [path for path in index_files() if not should_skip(path, output_name)]
    if output.exists():
        output.unlink()
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for rel in files:
            archive.writestr(zip_info(f"{prefix}/{rel}"), index_blob(rel))
        for extra in extra_files:
            mode = extra.source.stat().st_mode & 0o777
            archive.writestr(
                zip_info(f"{prefix}/{extra.archive_path}", mode or 0o644),
                extra.source.read_bytes(),
            )
    validate_archive(
        output,
        prefix,
        {extra.archive_path for extra in extra_files},
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT), help="Archive path to create.")
    parser.add_argument("--prefix", default=DEFAULT_PREFIX, help="Top-level zip directory name.")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Only validate an existing archive instead of rebuilding it.",
    )
    parser.add_argument(
        "--extra-file",
        action="append",
        default=[],
        type=parse_extra_file,
        metavar="SOURCE=ARCHIVE_PATH",
        help="Add a generated file to the archive at ARCHIVE_PATH.",
    )
    args = parser.parse_args()
    output = Path(args.output)
    if not output.is_absolute():
        output = ROOT / output
    extra_paths = {extra.archive_path for extra in args.extra_file}
    if args.check:
        validate_archive(output, args.prefix, extra_paths)
    else:
        build_archive(output, args.prefix, args.extra_file)
        print(output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
