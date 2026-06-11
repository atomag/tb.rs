#!/usr/bin/env python3
"""Decompile and preprocess g-xTB pre-SCF binary slices.

Raw objects, rev.ng C, slice reports, and generated Rust references stay under
tmp/. Production Rust ports are separate, safe rewrites built from these
artifacts and tests.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import tarfile
from dataclasses import dataclass
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ARCHIVE = REPO_ROOT / "ref/xtb-gxtb/gxtb_x64/lib/libxtb.a"
DEFAULT_OBJECT_DIR = REPO_ROOT / "tmp/decomp/revng/prescf/objects"
DEFAULT_IMAGE_DIR = REPO_ROOT / "tmp/decomp/revng/prescf/images"
DEFAULT_MANIFEST = REPO_ROOT / "tmp/decomp/revng/prescf/gxtb_x64_prescf_targets.tsv"
DEFAULT_OUT_DIR = REPO_ROOT / "tmp/decomp/revng/prescf/per_function"
DEFAULT_RIZIN_DIR = REPO_ROOT / "tmp/decomp/revng/prescf/rizin"
DEFAULT_SLICE_DIR = REPO_ROOT / "tmp/decomp/revng/prescf/slices"
DEFAULT_RUST_REF_DIR = REPO_ROOT / "tmp/decomp/rust/gxtb_prescf"
DEFAULT_REVNG_BASE = 0x400000

TARGET_RE = re.compile(r"^0x[0-9a-fA-F]+:Code_x86_64$")
NM_RE = re.compile(r"^\s*([0-9a-fA-F]+)\s+([A-Za-z])\s+(.+?)\s*$")


PRE_SCF_SYMBOLS: dict[str, dict[str, list[str]]] = {
    "src_multicharge_charge.f90.o": {
        "eeqbc-entry": [
            "multicharge_charge_mp_get_eeqbc_charges_",
        ],
    },
    "src_multicharge_model_eeqbc.f90.o": {
        "eeqbc": [
            "multicharge_model_eeqbc_mp_update_",
            "multicharge_model_eeqbc_mp_get_xvec_",
            "multicharge_model_eeqbc_mp_get_cmat_0d_",
            "multicharge_model_eeqbc_mp_get_amat_0d_",
            "multicharge_model_eeqbc_mp_get_coulomb_matrix_",
        ],
    },
    "src_multicharge_model_type.F90.o": {
        "eeqbc-solve": [
            "multicharge_model_type_mp_solve_",
        ],
    },
    "src_tblite_basis_q-vszp.f90.o": {
        "qvszp": [
            "tblite_basis_qvszp_mp_get_qeff_",
            "tblite_basis_qvszp_mp_get_qvszp_parameters_",
            "tblite_basis_qvszp_mp_new_qvszp_basis_",
            "tblite_basis_qvszp_mp_new_qvszp_cgto_",
            "tblite_basis_qvszp_mp_basis_update_",
            "tblite_basis_qvszp_mp_get_coeffs_",
            "tblite_basis_qvszp_mp_get_normalization_",
        ],
    },
    "src_tblite_xtb_gxtb.f90.o": {
        "gxtb-build": [
            "tblite_xtb_gxtb_mp_new_gxtb_calculator_",
            "tblite_xtb_gxtb_mp_add_basis_",
            "tblite_xtb_gxtb_mp_add_hamiltonian_",
        ],
        "gxtb-component": [
            "tblite_xtb_gxtb_mp_add_acp_",
            "tblite_xtb_gxtb_mp_add_repulsion_",
        ],
        "cn": [
            "tblite_xtb_gxtb_mp_add_ncoord_",
        ],
        "h0-accessor": [
            "tblite_xtb_gxtb_mp_get_selfenergy_",
            "tblite_xtb_gxtb_mp_get_cnshift_",
            "tblite_xtb_gxtb_mp_get_rad_",
            "tblite_xtb_gxtb_mp_get_shpoly2_",
            "tblite_xtb_gxtb_mp_get_shpoly4_",
            "tblite_xtb_gxtb_mp_get_diat_scale_",
        ],
    },
    "src_tblite_xtb_h0.f90.o": {
        "h0-generic": [
            "tblite_xtb_h0_mp_new_hamiltonian_",
            "tblite_xtb_h0_mp_get_hamiltonian_",
        ],
    },
    "src_tblite_xtb_spec.f90.o": {
        "h0-spec": [
            "tblite_xtb_spec_mp_get_shpoly_",
        ],
    },
}


@dataclass(frozen=True)
class Symbol:
    address: str
    kind: str
    name: str


@dataclass(frozen=True)
class Target:
    group: str
    input_path: Path
    address: str
    name: str


def repo_relative(path: Path) -> Path:
    path = path.resolve()
    try:
        return path.relative_to(REPO_ROOT)
    except ValueError:
        return path


def container_path(path: Path) -> str:
    return f"/work/{repo_relative(path).as_posix()}"


def run(cmd: list[str], cwd: Path | None = None, capture: bool = False) -> str:
    print("+ " + " ".join(str(part) for part in cmd), flush=True)
    result = subprocess.run(
        [str(part) for part in cmd],
        cwd=cwd,
        check=True,
        text=True,
        stdout=subprocess.PIPE if capture else None,
    )
    return result.stdout if capture else ""


def run_to_file(cmd: list[str], out_path: Path, cwd: Path | None = None) -> None:
    print("+ " + " ".join(str(part) for part in cmd) + f" > {out_path}", flush=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    err_path = out_path.with_suffix(out_path.suffix + ".err")
    with out_path.open("w", encoding="utf-8") as stdout, err_path.open(
        "w", encoding="utf-8"
    ) as stderr:
        subprocess.run(
            [str(part) for part in cmd],
            cwd=cwd,
            check=True,
            text=True,
            stdout=stdout,
            stderr=stderr,
        )


def find_ar_tool() -> str:
    candidates = [
        os.environ.get("LLVM_AR"),
        "/opt/homebrew/opt/llvm/bin/llvm-ar",
        "/usr/local/opt/llvm/bin/llvm-ar",
        "llvm-ar",
        "ar",
    ]
    for candidate in candidates:
        if not candidate:
            continue
        path = Path(candidate)
        if path.is_absolute() and path.exists():
            return str(path)
        if not path.is_absolute():
            try:
                subprocess.run(
                    [candidate, "--version"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    check=False,
                )
                return candidate
            except OSError:
                continue
    raise FileNotFoundError("could not find ar or llvm-ar")


def find_nm_tool() -> str:
    candidates = [
        os.environ.get("LLVM_NM"),
        "/opt/homebrew/opt/llvm/bin/llvm-nm",
        "/usr/local/opt/llvm/bin/llvm-nm",
        "llvm-nm",
        "nm",
    ]
    for candidate in candidates:
        if not candidate:
            continue
        path = Path(candidate)
        if path.is_absolute() and path.exists():
            return str(path)
        if not path.is_absolute():
            try:
                subprocess.run(
                    [candidate, "--version"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    check=False,
                )
                return candidate
            except OSError:
                continue
    raise FileNotFoundError("could not find nm or llvm-nm")


def archive_members(archive: Path, ar_tool: str | None = None) -> list[str]:
    tool = ar_tool or find_ar_tool()
    output = run([tool, "t", archive], capture=True)
    return [line.strip() for line in output.splitlines() if line.strip()]


def required_members() -> list[str]:
    return sorted(PRE_SCF_SYMBOLS)


def extract_objects(archive: Path, out_dir: Path, ar_tool: str | None = None) -> list[Path]:
    tool = ar_tool or find_ar_tool()
    members = set(archive_members(archive, tool))
    missing = [member for member in required_members() if member not in members]
    if missing:
        raise ValueError("archive is missing pre-SCF members: " + ", ".join(missing))

    out_dir.mkdir(parents=True, exist_ok=True)
    run([tool, "x", archive, *required_members()], cwd=out_dir)
    return [out_dir / member for member in required_members()]


def image_name_for_member(member: str) -> str:
    if not member.endswith(".o"):
        raise ValueError(f"expected an object member name ending in .o: {member}")
    return f"{member[:-2]}.so"


def link_images(
    object_dir: Path,
    image_dir: Path,
    container: str,
    linker: str,
) -> list[Path]:
    image_dir.mkdir(parents=True, exist_ok=True)
    images: list[Path] = []
    for member in required_members():
        object_path = object_dir / member
        if not object_path.exists():
            raise FileNotFoundError(f"missing extracted object {object_path}")
        image_path = image_dir / image_name_for_member(member)
        run(
            [
                "docker",
                "exec",
                container,
                linker,
                "-shared",
                "--allow-shlib-undefined",
                "-o",
                container_path(image_path),
                container_path(object_path),
            ]
        )
        images.append(image_path)
    return images


def parse_nm_symbols(output: str, revng_base: int = 0) -> list[Symbol]:
    symbols: list[Symbol] = []
    for raw in output.splitlines():
        match = NM_RE.match(raw)
        if match is None:
            continue
        address_hex, kind, name = match.groups()
        if kind not in {"T", "t"}:
            continue
        address = f"{hex(int(address_hex, 16) + revng_base)}:Code_x86_64"
        symbols.append(Symbol(address=address, kind=kind, name=name))
    return symbols


def nm_symbols(input_path: Path, dynamic: bool = False, revng_base: int = 0) -> list[Symbol]:
    tool = find_nm_tool()
    cmd = [tool, "-C"]
    if dynamic:
        cmd.append("-D")
    cmd.append(str(input_path))
    output = run(cmd, capture=True)
    return parse_nm_symbols(output, revng_base=revng_base)


def build_targets(
    input_dir: Path,
    input_kind: str = "image",
    revng_base: int = DEFAULT_REVNG_BASE,
) -> list[Target]:
    targets: list[Target] = []
    for member, groups in PRE_SCF_SYMBOLS.items():
        input_name = image_name_for_member(member) if input_kind == "image" else member
        input_path = input_dir / input_name
        if not input_path.exists():
            raise FileNotFoundError(f"missing pre-SCF input {input_path}")
        symbols_by_name = {
            symbol.name: symbol
            for symbol in nm_symbols(
                input_path,
                dynamic=input_kind == "image",
                revng_base=revng_base if input_kind == "image" else 0,
            )
        }
        for group, names in groups.items():
            for name in names:
                symbol = symbols_by_name.get(name)
                if symbol is None:
                    raise ValueError(f"{input_path}: missing symbol {name}")
                targets.append(
                    Target(
                        group=group,
                        input_path=repo_relative(input_path),
                        address=symbol.address,
                        name=symbol.name,
                    )
                )
    return targets


def write_manifest(path: Path, targets: list[Target]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["# group\tinput\taddress\tname"]
    for target in targets:
        lines.append(
            f"{target.group}\t{target.input_path.as_posix()}\t{target.address}\t{target.name}"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_manifest(path: Path) -> list[Target]:
    targets: list[Target] = []
    for line_no, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split("\t")
        if len(parts) != 4:
            raise ValueError(f"{path}:{line_no}: expected group<TAB>input<TAB>address<TAB>name")
        group, input_path, address, name = parts
        if not TARGET_RE.fullmatch(address):
            raise ValueError(f"{path}:{line_no}: invalid rev.ng target {address!r}")
        targets.append(Target(group=group, input_path=Path(input_path), address=address, name=name))
    return targets


def select_targets(
    targets: list[Target],
    group: str | None = None,
    name_regex: str | None = None,
    address_regex: str | None = None,
) -> list[Target]:
    selected = targets
    if group and group != "all":
        selected = [target for target in selected if target.group == group]
    if name_regex:
        pattern = re.compile(name_regex)
        selected = [target for target in selected if pattern.search(target.name)]
    if address_regex:
        pattern = re.compile(address_regex)
        selected = [target for target in selected if pattern.search(target.address)]
    if not selected:
        raise ValueError("no pre-SCF targets selected")
    return selected


def parse_code_address(address: str) -> int:
    if not TARGET_RE.fullmatch(address):
        raise ValueError(f"invalid code address {address!r}")
    return int(address.split(":", 1)[0], 16)


def rizin_address_for_target(target: Target, revng_base: int = DEFAULT_REVNG_BASE) -> str:
    address = parse_code_address(target.address)
    if address >= revng_base:
        address -= revng_base
    return hex(address)


def select_rizin_variants(target: Target, symbols: list[Symbol]) -> list[Target]:
    prefix = target.name + "."
    variants = [
        Target(
            group=target.group,
            input_path=target.input_path,
            address=symbol.address,
            name=symbol.name,
        )
        for symbol in symbols
        if symbol.name == target.name or symbol.name.startswith(prefix)
    ]
    if not variants:
        variants = [
            Target(
                group=target.group,
                input_path=target.input_path,
                address=rizin_address_for_target(target) + ":Code_x86_64",
                name=target.name,
            )
        ]
    return variants


def rizin_variant_targets(target: Target) -> list[Target]:
    input_path = REPO_ROOT / target.input_path
    symbols = nm_symbols(input_path, dynamic=False, revng_base=0)
    return select_rizin_variants(target, symbols)


def safe_label(group: str, name: str) -> str:
    label = name
    for prefix in (
        "multicharge_model_eeqbc_mp_",
        "multicharge_charge_mp_",
        "multicharge_model_type_mp_",
        "tblite_basis_qvszp_mp_",
        "tblite_xtb_gxtb_mp_",
        "tblite_xtb_h0_mp_",
        "mctc_ncoord_mp_",
    ):
        if label.startswith(prefix):
            label = label[len(prefix) :]
            break
    label = label.rstrip("_")
    label = (
        label.replace(".A", "_cap_a")
        .replace(".V", "_cap_v")
        .replace(".a", "_a")
        .replace(".v", "_v")
    )
    return re.sub(r"[^0-9A-Za-z]+", "_", f"{group}_{label}").strip("_").lower()


def extract_tar(tar_path: Path, out_dir: Path) -> None:
    if out_dir.exists():
        for child in sorted(out_dir.rglob("*"), reverse=True):
            if child.is_file() or child.is_symlink():
                child.unlink()
            elif child.is_dir():
                child.rmdir()
    out_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path, "r:gz") as tar:
        tar.extractall(out_dir)


def decompile_target(
    target: Target,
    out_dir: Path,
    container: str,
    revng_python: str,
    revng_bin: str,
    workers: int,
    artifact: str,
) -> Path:
    label = safe_label(target.group, target.name)
    out_dir.mkdir(parents=True, exist_ok=True)
    tar_path = out_dir / f"{label}.{artifact}.tar.gz"
    extract_dir = out_dir / f"{label}.{artifact}"
    input_path = REPO_ROOT / target.input_path

    run(
        [
            "docker",
            "exec",
            "-e",
            f"OMP_NUM_THREADS={workers}",
            "-e",
            f"REVNG_EXECUTE_CONCURRENCY={workers}",
            container,
            revng_python,
            revng_bin,
            "artifact",
            "--analyze",
            "--debug-info=no",
            f"--execute-concurrency={workers}",
            "--resume",
            f"{container_path(out_dir)}/{label}.resume",
            "-o",
            f"{container_path(tar_path)}",
            artifact,
            f"{container_path(input_path)}",
            target.address,
        ]
    )
    extract_tar(tar_path, extract_dir)
    for ptml in sorted(extract_dir.rglob("*.ptml")):
        out = ptml.with_suffix("").with_suffix(".revng.c")
        run(
            [
                "docker",
                "exec",
                container,
                revng_python,
                revng_bin,
                "ptml",
                "--plain",
                container_path(ptml),
                "-o",
                container_path(out),
            ]
        )
    return extract_dir


def decompile_rizin_target(
    target: Target,
    rizin_dir: Path,
    rizin_bin: str,
    revng_base: int = DEFAULT_REVNG_BASE,
) -> Path:
    label = safe_label(target.group, target.name)
    out_path = rizin_dir / f"{label}.rz-ghidra.c"
    input_path = REPO_ROOT / target.input_path
    address = rizin_address_for_target(target, revng_base=revng_base)
    run_to_file(
        [
            rizin_bin,
            "-q",
            "-e",
            "scr.color=false",
            "-A",
            "-c",
            f"s {address}; af; pdg",
            "-c",
            "q",
            str(input_path),
        ],
        out_path,
    )
    return out_path


def decompile_rizin_targets(
    targets: list[Target],
    rizin_dir: Path,
    rizin_bin: str,
    revng_base: int = DEFAULT_REVNG_BASE,
) -> list[Path]:
    written: list[Path] = []
    for target in targets:
        for variant in rizin_variant_targets(target):
            written.append(
                decompile_rizin_target(
                    target=variant,
                    rizin_dir=rizin_dir,
                    rizin_bin=rizin_bin,
                    revng_base=revng_base,
                )
            )
    return written


def collect_preprocess_sources(*roots: Path) -> list[Path]:
    sources: list[Path] = []
    for root in roots:
        sources.extend(sorted(root.rglob("*.revng.c")))
        sources.extend(sorted(root.rglob("*.rz-ghidra.c")))
    return sorted(dict.fromkeys(sources))


def preprocess_outputs(out_dir: Path, rizin_dir: Path, slice_dir: Path) -> list[Path]:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    from preprocess_revng_gxtb_slice import run_preprocess

    written: list[Path] = []
    for source in collect_preprocess_sources(out_dir, rizin_dir):
        result = run_preprocess(source, slice_report_name(source), slice_dir)
        written.extend([result.markdown_path, result.json_path])
    return written


def slice_report_name(source: Path) -> str | None:
    parent = source.parent.name
    for suffix in (".emit-c", ".decompile"):
        if parent.endswith(suffix):
            return parent[: -len(suffix)]
    return None


def generate_rust_refs(slice_dir: Path, source_dir: Path, rust_ref_dir: Path) -> list[Path]:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    from generate_gxtb_rust_refs import generate_many

    json_paths = sorted(slice_dir.glob("*.slice.json"))
    if not json_paths:
        raise FileNotFoundError(f"no slice JSON reports found under {slice_dir}")
    return generate_many(json_paths, rust_ref_dir, source_dir)


def print_targets(targets: list[Target]) -> None:
    for target in targets:
        print(
            f"{target.group}\t{target.input_path.as_posix()}\t{target.address}\t{target.name}"
        )


def parse_int_auto(value: str) -> int:
    return int(value, 0)


def add_common_args(parser: argparse.ArgumentParser, suppress_defaults: bool = False) -> None:
    def default(value: object) -> object:
        return argparse.SUPPRESS if suppress_defaults else value

    parser.add_argument(
        "--archive",
        type=Path,
        default=default(DEFAULT_ARCHIVE),
        help="x64 libxtb.a archive",
    )
    parser.add_argument("--object-dir", type=Path, default=default(DEFAULT_OBJECT_DIR))
    parser.add_argument("--image-dir", type=Path, default=default(DEFAULT_IMAGE_DIR))
    parser.add_argument("--manifest", type=Path, default=default(DEFAULT_MANIFEST))
    parser.add_argument("--out-dir", type=Path, default=default(DEFAULT_OUT_DIR))
    parser.add_argument("--rizin-dir", type=Path, default=default(DEFAULT_RIZIN_DIR))
    parser.add_argument("--slice-dir", type=Path, default=default(DEFAULT_SLICE_DIR))
    parser.add_argument("--rust-ref-dir", type=Path, default=default(DEFAULT_RUST_REF_DIR))
    parser.add_argument("--container", default=default(os.environ.get("CONTAINER", "ctb-revng")))
    parser.add_argument("--rizin-bin", default=default(os.environ.get("RIZIN_BIN", "rizin")))
    parser.add_argument(
        "--revng-bin",
        default=default(os.environ.get("REVNG_BIN", "/revng-cache/revng/root/bin/revng")),
    )
    parser.add_argument(
        "--revng-python",
        default=default(os.environ.get("REVNG_PYTHON", "/revng-cache/revng/root/bin/python")),
    )
    parser.add_argument("--linker", default=default(os.environ.get("REVNG_LD", "ld")))
    parser.add_argument("--revng-base", type=parse_int_auto, default=default(DEFAULT_REVNG_BASE))
    parser.add_argument(
        "--workers",
        type=int,
        default=default(int(os.environ.get("REVNG_WORKERS", "8"))),
    )
    parser.add_argument("--group", default=default("all"))
    parser.add_argument("--name-regex", default=default(None))
    parser.add_argument("--address-regex", default=default(None))
    parser.add_argument(
        "--artifact",
        default=default("emit-c"),
        choices=["emit-c", "decompile"],
    )


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_args(parser)
    sub = parser.add_subparsers(dest="command", required=True)
    for command in (
        "members",
        "extract-objects",
        "link-images",
        "write-manifest",
        "list",
        "decompile",
        "rizin-decompile",
        "preprocess",
        "generate-rust",
        "all",
    ):
        command_parser = sub.add_parser(command)
        add_common_args(command_parser, suppress_defaults=True)
    return parser.parse_args(argv)


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    if args.command == "members":
        for member in archive_members(args.archive):
            print(member)
        return 0

    if args.command in {"extract-objects", "link-images", "write-manifest", "all"}:
        extract_objects(args.archive, args.object_dir)

    if args.command in {"link-images", "write-manifest", "all"}:
        link_images(args.object_dir, args.image_dir, args.container, args.linker)

    if args.command in {"write-manifest", "all"}:
        targets = build_targets(args.image_dir, input_kind="image", revng_base=args.revng_base)
        write_manifest(args.manifest, targets)
        print(args.manifest)

    if args.command in {"extract-objects", "link-images"}:
        return 0

    if args.command == "list":
        targets = select_targets(
            parse_manifest(args.manifest),
            group=args.group,
            name_regex=args.name_regex,
            address_regex=args.address_regex,
        )
        print_targets(targets)
        return 0

    if args.command in {"decompile", "all"}:
        targets = select_targets(
            parse_manifest(args.manifest),
            group=args.group,
            name_regex=args.name_regex,
            address_regex=args.address_regex,
        )
        for target in targets:
            decompile_target(
                target=target,
                out_dir=args.out_dir,
                container=args.container,
                revng_python=args.revng_python,
                revng_bin=args.revng_bin,
                workers=args.workers,
                artifact=args.artifact,
            )

    if args.command == "rizin-decompile":
        targets = select_targets(
            parse_manifest(args.manifest),
            group=args.group,
            name_regex=args.name_regex,
            address_regex=args.address_regex,
        )
        for path in decompile_rizin_targets(
            targets=targets,
            rizin_dir=args.rizin_dir,
            rizin_bin=args.rizin_bin,
            revng_base=args.revng_base,
        ):
            print(path)

    if args.command in {"preprocess", "all"}:
        for path in preprocess_outputs(args.out_dir, args.rizin_dir, args.slice_dir):
            print(path)

    if args.command in {"generate-rust", "all"}:
        for path in generate_rust_refs(args.slice_dir, args.out_dir, args.rust_ref_dir):
            print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
