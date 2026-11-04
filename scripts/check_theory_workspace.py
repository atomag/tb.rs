#!/usr/bin/env python3
"""Check the numerical workspace dependency graph with Cargo metadata."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import subprocess
import tomllib

ROOT = Path(__file__).resolve().parents[1]
OWNERS = {
    "tb-core": set(),
    "tb-scf": {"tb-core"},
    "tb-gfn2": {"tb-core"},
    "tb-gxtb": set(),
    "tb-revgxtb": {"tb-core"},
    "tb-shaders": set(),
}


def check(cargo_config: list[str]) -> dict:
    command = ["cargo", "metadata", "--offline", "--locked", "--no-deps", "--format-version", "1"]
    for value in cargo_config:
        command.extend(["--config", value])
    metadata = json.loads(subprocess.check_output(command, cwd=ROOT, text=True))
    packages = {package["name"]: package for package in metadata["packages"]}
    errors = []
    edges = {}
    for owner, allowed in OWNERS.items():
        package = packages[owner]
        actual = {dep["name"] for dep in package["dependencies"] if dep["name"].startswith("tb")}
        edges[owner] = sorted(actual)
        if actual != allowed:
            errors.append(f"{owner}: expected internal dependencies {sorted(allowed)}, found {sorted(actual)}")
        forbidden = {dep["name"] for dep in package["dependencies"]
                     if dep["name"] in {"wgpu", "naga", "pollster", "tb-shaders"}}
        if owner != "tb-shaders" and forbidden:
            errors.append(f"{owner}: device/shader dependencies {sorted(forbidden)}")
        if package.get("publish") != []:
            errors.append(f"{owner}: implementation crates must remain unpublished")
    if (ROOT / "crates/tb/build.rs").exists():
        errors.append("tb must not own a shader build script")
    manifest = tomllib.loads((ROOT / "crates/tb/Cargo.toml").read_text())
    if manifest.get("build-dependencies", {}).get("naga"):
        errors.append("CPU integration builds must not pull the shader compiler")
    if not manifest["dependencies"]["tb-shaders"].get("optional"):
        errors.append("the shader owner must be optional")
    return {"passed": not errors, "owner_edges": edges, "errors": errors}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cargo-config", action="append", default=[])
    parser.add_argument("--evidence", type=Path)
    args = parser.parse_args()
    report = check(args.cargo_config)
    text = json.dumps(report, indent=2) + "\n"
    if args.evidence:
        args.evidence.parent.mkdir(parents=True, exist_ok=True)
        args.evidence.write_text(text)
    print(text, end="")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
