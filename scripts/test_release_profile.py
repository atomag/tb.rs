from pathlib import Path
import tomllib


ROOT = Path(__file__).resolve().parents[1]


def load_manifest(path: str) -> dict:
    return tomllib.loads((ROOT / path).read_text())


def test_release_profile_defaults_to_fast_single_core_builds():
    cargo_toml = tomllib.loads(Path("Cargo.toml").read_text())
    release = cargo_toml["profile"]["release"]

    assert release["lto"] is False
    assert release["codegen-units"] > 1
    assert release["debug"] is False


def test_release_lto_profile_is_slim_abort_on_panic_runtime_build():
    cargo_toml = tomllib.loads(Path("Cargo.toml").read_text())
    release_lto = cargo_toml["profile"]["release-lto"]

    assert release_lto["inherits"] == "release"
    assert release_lto["opt-level"] == 3
    assert release_lto["lto"] == "fat"
    assert release_lto["codegen-units"] == 1
    assert release_lto["panic"] == "abort"
    assert release_lto["debug"] is False
    assert release_lto["debug-assertions"] is False
    assert release_lto["overflow-checks"] is False
    assert release_lto["strip"] == "symbols"


def test_unused_logging_dependencies_are_not_declared():
    root = load_manifest("Cargo.toml")
    assert "tracing" not in root["workspace"]["dependencies"]
    assert "log" not in root["workspace"]["dependencies"]

    for manifest_path in [
        "app/Cargo.toml",
        "crates/mctc/Cargo.toml",
        "crates/dispersion/Cargo.toml",
        "crates/tb/Cargo.toml",
    ]:
        manifest = load_manifest(manifest_path)
        assert "tracing" not in manifest.get("dependencies", {})


def test_internal_dependencies_disable_defaults_by_default():
    root = load_manifest("Cargo.toml")
    for dep_name in ["mctc", "dispersion", "tb"]:
        dep = root["workspace"]["dependencies"][dep_name]
        assert dep["default-features"] is False


def test_heavy_dev_tools_are_outside_the_root_build_graph():
    root = load_manifest("Cargo.toml")
    assert "criterion" not in root["workspace"].get("dependencies", {})
    assert "tempfile" not in root["workspace"].get("dependencies", {})

    tblite = load_manifest("crates/tb/Cargo.toml")
    assert tblite["package"]["autobenches"] is False
    assert "criterion" not in tblite.get("dev-dependencies", {})
    assert "tempfile" not in tblite.get("dev-dependencies", {})

    app = load_manifest("app/Cargo.toml")
    assert "tempfile" not in app.get("dev-dependencies", {})
    assert app["features"]["qcschema"] == ["mctc/qcschema"]
