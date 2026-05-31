from pathlib import Path
import tomllib


def test_release_profile_enables_cross_crate_optimization_for_cli_perf():
    cargo_toml = tomllib.loads(Path("Cargo.toml").read_text())
    release = cargo_toml["profile"]["release"]

    assert release["lto"] == "fat"
    assert release["codegen-units"] == 1
