//! First-party naming and compatibility-removal contracts.

use std::fs;
use std::path::{Path, PathBuf};

const RETIRED: &[&str] = &[
    "GxtbModel",
    "GxtbPreScfState",
    "GxtbAtomMap",
    "GxtbDerivativeCapability",
    "GxtbElementRepulsionParameters",
    "GxtbOneElectronHamiltonian",
    "GxtbPreparedPreScfComponents",
    "GxtbRepulsionInput",
    "GxtbRepulsionModel",
    "GxtbModelCache",
    "GxtbDenseExchangeEnergy",
    "GxtbMfxOfxDenseFock",
    "GxtbMfxDenseFock",
    "GxtbMfxKernelParameters",
    "GxtbOfxDenseFock",
    "GxtbSpinPolarization",
    "GxtbPolarization",
    "GxtbShellTbEnergy",
    "GxtbShellTbRuntime",
    "GxtbFirstOrderShellTb",
    "GxtbSecondOrderShellTb",
    "GxtbThirdOrderShellTb",
    "GxtbFourthOrderShellTb",
    "GxtbAesDampingParameters",
    "GxtbAesDampingValues",
    "GxtbAnisotropicElectrostatics",
    "GxtbAesEnergyTerms",
    "GxtbAesRankDerivatives",
    "GxtbAesTermWeights",
    "GxtbFixedDensityComponentFockAssembly",
    "GxtbFixedDensityRecoveredComponentSources",
    "GxtbFixedDensityRecoveredFullFockReplay",
    "GxtbOneElectronResponseReplay",
    "GxtbOneElectronResponseReplaySource",
    "GxtbQvszpH0GeneratorOutput",
    "GxtbKfockPostCluster3WorkerScales",
    "GxtbKfockHadamardSources",
    "ScfGxtbOneElectronPolicy",
    "ScfGxtbScfPolicy",
    "GxtbExecutionPolicy",
    "GxtbAdapterSelector",
    "GXTB_WEBGPU_CROSSOVER_NAO",
    "RecoveredComponentSources",
    "RecoveredFullFockReplay",
    "exchange_recovery",
    "write_legacy_key_values",
    "write_singlepoint_legacy_key_values",
    "write_singlepoint_legacy_key_values_from_file",
    "legacy_env_flag",
    "legacy_env_usize",
    "legacy_env_f64",
    "legacy_scf_execution_policy_from_environment",
];

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn rust_sources(directory: &Path, files: &mut Vec<PathBuf>) {
    for entry in fs::read_dir(directory).expect("read source directory") {
        let entry = entry.expect("read source entry");
        let kind = entry.file_type().expect("read source kind");
        let path = entry.path();
        if kind.is_symlink() {
            continue;
        }
        if kind.is_dir() {
            if !matches!(entry.file_name().to_str(), Some("fixtures" | "target")) {
                rust_sources(&path, files);
            }
        } else if path.extension().is_some_and(|extension| extension == "rs") {
            files.push(path);
        }
    }
}

fn maintained_sources() -> Vec<PathBuf> {
    let mut files = Vec::new();
    for directory in ["crates/tb/src", "crates/tb/tests", "crates/stda", "app"] {
        rust_sources(&root().join(directory), &mut files);
    }
    files
}

#[test]
fn retired_compatibility_names_have_no_first_party_consumers() {
    let mut violations = Vec::new();
    for path in maintained_sources() {
        if matches!(
            path.file_name().and_then(|name| name.to_str()),
            Some("naming.rs" | "gxtb_repo_policy.rs")
        ) {
            continue;
        }
        let source = fs::read_to_string(&path).expect("read Rust source");
        for token in source.split(|ch: char| !ch.is_ascii_alphanumeric() && ch != '_') {
            if RETIRED.contains(&token) {
                violations.push(format!("{} retains {token}", path.display()));
            }
        }
    }
    assert!(violations.is_empty(), "{}", violations.join("\n"));
}

#[test]
fn function_names_describe_behavior_without_recovery_stage_prefixes() {
    for path in maintained_sources() {
        let source = fs::read_to_string(&path).expect("read Rust source");
        for (line, text) in source.lines().enumerate() {
            let text = text.trim_start();
            let Some(name) = text
                .strip_prefix("fn ")
                .or_else(|| text.split_once(" fn ").map(|(_, name)| name))
            else {
                continue;
            };
            let name = name
                .split(|ch: char| !ch.is_ascii_alphanumeric() && ch != '_')
                .next()
                .unwrap_or("");
            let stage = name
                .strip_prefix('o')
                .and_then(|suffix| suffix.split_once('_'));
            assert!(
                !stage.is_some_and(|(number, _)| !number.is_empty()
                    && number.bytes().all(|ch| ch.is_ascii_digit())),
                "{}:{} uses stage-prefixed function {name}",
                path.display(),
                line + 1
            );
        }
    }
}

#[test]
fn audit_acceptance_and_diagnostic_features_remain_distinct() {
    let root = root();
    let library = fs::read_to_string(root.join("crates/tb/Cargo.toml")).unwrap();
    let app = fs::read_to_string(root.join("app/Cargo.toml")).unwrap();
    assert!(library.contains("binary-audit-tests = [\"gxtb-audit\"]"));
    assert!(library.contains("diagnostic-tests = [\"gxtb-audit\"]"));
    assert!(!library.contains("recovery-tests"));
    assert!(app.contains("audit-tools = ["));
    assert!(!app.contains("recovery-tools"));
}

#[test]
fn developer_tools_have_role_specific_paths_without_forwarders() {
    let root = root();
    let manifest = fs::read_to_string(root.join("app/Cargo.toml")).unwrap();
    for path in [
        "examples/audit/gxtb_audit.rs",
        "examples/audit/gxtb_dump_one_electron.rs",
        "examples/audit/gxtb_scf_cycle_replay.rs",
        "examples/parity/parity_properties.rs",
        "examples/bench/gxtb_gpu_lifecycle_bench.rs",
    ] {
        assert!(root.join("app").join(path).is_file(), "missing {path}");
        assert!(manifest.contains(path), "unregistered {path}");
    }
    for path in [
        "gxtb_parity_probe.rs",
        "gxtb_dump_one_electron.rs",
        "gxtb_o9_cycle_replay.rs",
        "parity_properties.rs",
        "gxtb_gpu_lifecycle_bench.rs",
    ] {
        assert!(
            !root.join("app/examples/recovery").join(path).exists(),
            "retired forwarder {path}"
        );
    }
    assert!(!root
        .join("crates/tb/src/xtb/gxtb/audit/exchange_recovery.rs")
        .exists());
    assert!(root
        .join("crates/tb/tests/gxtb_exchange_audit.rs")
        .is_file());
    assert!(!root
        .join("crates/tb/tests/gxtb_exchange_recovery.rs")
        .exists());
}

#[test]
fn method_facades_share_roles_and_keep_gfn2_details_internal() {
    let root = root();
    for (module, prefix) in [("gfn2", "Gfn2"), ("gxtb", "Gxtb")] {
        let directory = root.join("crates/tb/src/xtb").join(module);
        let facade = fs::read_to_string(directory.join("mod.rs")).unwrap();
        for role in ["method", "calculation", "system"] {
            assert!(directory.join(format!("{role}.rs")).is_file());
            assert!(facade.contains(&format!("mod {role};")));
        }
        assert!(facade.contains(&format!("pub use calculation::{prefix}Calculation;")));
        assert!(facade.contains(&format!(
            "pub use method::{{{prefix}, {prefix}Dispersion}};"
        )));
    }
    let facade = fs::read_to_string(root.join("crates/tb/src/xtb/gfn2/mod.rs")).unwrap();
    for internal in ["parameters", "charge", "repulsion", "scf"] {
        assert!(facade.contains(&format!("pub(crate) mod {internal};")));
        assert!(!facade.contains(&format!("pub mod {internal};")));
    }
    assert!(
        facade.lines().count() < 80,
        "method facade must remain a small API boundary"
    );
    let xtb = fs::read_to_string(root.join("crates/tb/src/xtb/mod.rs")).unwrap();
    for retired in [
        "Gfn2Parameters",
        "gfn2_basis_data",
        "gfn2_coulomb_data",
        "gfn2_h0_data",
    ] {
        assert!(!xtb.contains(retired), "retired root export: {retired}");
    }
    assert!(!root.join("crates/tb/src/xtb/gfn2.rs").exists());
    assert!(!root.join("crates/tb/src/xtb/gfn2/adapters.rs").exists());
}
