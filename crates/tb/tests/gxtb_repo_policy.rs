use std::fs;
use std::path::{Path, PathBuf};

use sha2::{Digest, Sha256};

const DENYLIST: &[&str] = &[
    concat!("gxtb_apply_get_kfock_ao_fock_cache_", "fixture_gate"),
    concat!("GxtbKfockAoFockCache", "FixtureGate"),
    concat!("fixture", " correction"),
    concat!("fixture-derived", " correction"),
    concat!("fixture", " repair"),
    concat!("expected-minus-actual", " repair"),
    concat!("expected-minus-actual ", "fixture ", "repair"),
    concat!("GXTB_ONE_CENTER_SCALAR_", "ENTRIES"),
    concat!("compute_gxtb_one_center_", "scalar_correction"),
];

const RECOVERY_RUNTIME_ENV_DENYLIST: &[&str] = &[
    concat!("TB_GXTB_PBC_TB2_", "MODE"),
    concat!("TB_GXTB_H0_SHPOLY_", "MODE"),
    concat!("TB_GXTB_H0_DIAT_SCALE_", "AVG"),
    concat!("TB_GXTB_H0_HSCALE_", "MODE"),
    concat!("TB_GXTB_H0_RAW_SELF_", "IMAGE"),
    concat!("TB_GXTB_H0_SELF_IMAGE_", "HALF"),
    concat!("TB_GXTB_H0_DIAT_VEC_", "SIGN"),
    concat!("TB_GXTB_GRADIENT_", "COMPONENTS"),
    concat!("TB_GXTB_LEGACY_COULOMB_", "FALLBACK"),
    concat!("TB_GXTB_STRICT_COULOMB_", "BOUNDARY"),
    concat!("TB_GXTB_SMALL_GAP_", "EV"),
    concat!("TB_GXTB_AUTO_LEVEL_", "SHIFT"),
];

const TB2_RUNTIME_SELECTOR_DENYLIST: &[&str] = &[
    concat!("GxtbTb2Kernel", "Mode"),
    concat!("from_gxtb_tables_with_translations_and_", "tb2_kernel_mode"),
    concat!("from_gxtb_tables_with_", "kernel_mode"),
    concat!("from_gxtb_", "binary_wired_tables"),
];

const RESIDUAL_MODEL_RUNTIME_DENYLIST: &[&str] = &[
    concat!("GxtbOneCenterLocalShellScalar", "Residual"),
    concat!("gxtb_one_center_local_shell_scalar_", "residual"),
    concat!("OneCenter", "Residual"),
];

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("tb crate should live under workspace/crates/tb")
        .to_path_buf()
}

fn should_scan(path: &Path) -> bool {
    let Some(name) = path.file_name().and_then(|name| name.to_str()) else {
        return false;
    };
    if matches!(
        name,
        ".git" | "target" | "tmp" | "ref" | "node_modules" | ".cache"
    ) {
        return false;
    }
    true
}

fn scan_dir(path: &Path, hits: &mut Vec<String>) {
    if !should_scan(path) {
        return;
    }
    let entries = fs::read_dir(path).unwrap_or_else(|err| {
        panic!("read repo path {}: {err}", path.display());
    });
    for entry in entries {
        let entry = entry.expect("read repo dir entry");
        let path = entry.path();
        if !should_scan(&path) {
            continue;
        }
        if path.is_dir() {
            scan_dir(&path, hits);
            continue;
        }
        let extension = path.extension().and_then(|ext| ext.to_str());
        if !matches!(extension, Some("rs" | "md")) {
            continue;
        }
        let text = fs::read_to_string(&path).unwrap_or_else(|err| {
            panic!("read repo source file {}: {err}", path.display());
        });
        for term in DENYLIST {
            if text.contains(term) {
                hits.push(format!("{} contains banned term {term:?}", path.display()));
            }
        }
    }
}

fn scan_runtime_selectors(path: &Path, hits: &mut Vec<String>) {
    if !should_scan(path) {
        return;
    }
    let entries = fs::read_dir(path).unwrap_or_else(|err| {
        panic!("read runtime source path {}: {err}", path.display());
    });
    for entry in entries {
        let entry = entry.expect("read runtime source entry");
        let path = entry.path();
        if !should_scan(&path) {
            continue;
        }
        if path.is_dir() {
            scan_runtime_selectors(&path, hits);
            continue;
        }
        if path.extension().and_then(|ext| ext.to_str()) != Some("rs") {
            continue;
        }
        let text = fs::read_to_string(&path).unwrap_or_else(|err| {
            panic!("read runtime source file {}: {err}", path.display());
        });
        for term in RECOVERY_RUNTIME_ENV_DENYLIST {
            if text.contains(term) {
                hits.push(format!(
                    "{} contains recovery runtime selector {term:?}",
                    path.display()
                ));
            }
        }
        for term in TB2_RUNTIME_SELECTOR_DENYLIST {
            if text.contains(term) {
                hits.push(format!(
                    "{} contains a selectable g-xTB TB2 runtime path {term:?}",
                    path.display()
                ));
            }
        }
        for term in RESIDUAL_MODEL_RUNTIME_DENYLIST {
            if text.contains(term) {
                hits.push(format!(
                    "{} contains fitted residual model {term:?}",
                    path.display()
                ));
            }
        }
    }
}

fn test_attribute_block<'a>(source: &'a str, test_name: &str) -> &'a str {
    let marker = format!("fn {test_name}(");
    let function_start = source
        .find(&marker)
        .unwrap_or_else(|| panic!("missing policy-tracked test {test_name}"));
    let attribute_start = source[..function_start]
        .rfind("\n\n")
        .map(|index| index + 2)
        .unwrap_or(0);
    &source[attribute_start..function_start]
}

fn function_body<'a>(source: &'a str, function_name: &str) -> &'a str {
    let marker = format!("fn {function_name}");
    let function_start = source
        .find(&marker)
        .unwrap_or_else(|| panic!("missing policy-tracked function {function_name}"));
    let body_start = source[function_start..]
        .find('{')
        .map(|offset| function_start + offset)
        .expect("function body start");
    let mut depth = 0usize;
    for (offset, byte) in source.as_bytes()[body_start..].iter().enumerate() {
        match byte {
            b'{' => depth += 1,
            b'}' => {
                depth -= 1;
                if depth == 0 {
                    return &source[body_start..=body_start + offset];
                }
            }
            _ => {}
        }
    }
    panic!("unterminated policy-tracked function {function_name}");
}

#[test]
fn gxtb_bans_fixture_derived_get_kfock_repairs() {
    let mut hits = Vec::new();
    scan_dir(&workspace_root(), &mut hits);
    assert!(
        hits.is_empty(),
        concat!(
            "g-xTB must recover get_kfock from paper/binary algorithm evidence, not ",
            "expected-minus-actual ",
            "fixture ",
            "repair:\n{}"
        ),
        hits.join("\n")
    );
}

#[test]
fn gxtb_bans_recovery_algorithm_selectors_from_runtime_sources() {
    let root = workspace_root();
    let mut hits = Vec::new();
    scan_runtime_selectors(&root.join("crates/tb/src"), &mut hits);
    scan_runtime_selectors(&root.join("app/src"), &mut hits);
    assert!(
        hits.is_empty(),
        "recovered g-xTB algorithms must have one evidence-bound runtime path; debug trace/dump controls may remain, but environment switches, mode APIs, and fallbacks may not:\n{}",
        hits.join("\n")
    );
}

#[test]
fn long_recovery_sweeps_are_feature_gated_but_closure_capsules_are_live() {
    let source_path = workspace_root().join("crates/tb/tests/gxtb_pbc.rs");
    let source = fs::read_to_string(&source_path)
        .unwrap_or_else(|err| panic!("read {}: {err}", source_path.display()));
    let recovery_gate = "#[cfg(feature = \"diagnostic-tests\")]";

    for test_name in [
        "nacoo2_fused_h0_linear_components_localize_first_mismatch",
        "ce2o3_fused_h0_linear_components_localize_first_mismatch",
        "ce2o3_density_h0_components_localize_first_mismatch",
    ] {
        let attributes = test_attribute_block(&source, test_name);
        assert!(
            attributes.contains("#[test]") && attributes.contains(recovery_gate),
            "multi-pass discovery replay {test_name} must carry {recovery_gate:?}; attributes were {attributes:?}"
        );
    }

    for test_name in [
        "five_cell_energy_force_stress_matches_release",
        "mno2_heavy_open_shell_energy_force_stress_matches_release",
        "ce2o3_heavy_open_shell_energy_force_stress_matches_release",
        "ce2o3_fixed_state_derivative_writers_match_released_x86",
    ] {
        let attributes = test_attribute_block(&source, test_name);
        assert!(
            attributes.contains("#[test]")
                && attributes.contains("#[cfg(feature = \"slow-tests\")]"),
            "long or conditional recovery sweep {test_name} must use the slow-tests feature; attributes were {attributes:?}"
        );
    }

    // The periodic closure capsules that froze the released binary's PBC
    // writers are historical now: that branch violates crystal symmetry
    // (molecular-only anisotropy field, tinfoil AES dipole boundary, disabled
    // periodic TB3, unscreened TB2), and the default path applies the
    // corrected periodic physics guarded by
    // `gxtb_periodic_mgo_scf_is_inversion_symmetric`. Those capsules stay in
    // the tree as opt-in captures instead of live gates:
    // - triclinic_capsule_replay_matches_complete_periodic_writer_ledger
    // - nacoo2_complete_derivative_capsule_matches_released_x86
    // - x86_f_shell_multipole_weighted_pairs_match_rust
    for test_name in [
        "r0_triclinic_derivative_capsule_is_complete_and_non_vacuous",
        "uo2cl2_actinide_fixed_state_h0_derivative_matches_x86",
    ] {
        let attributes = test_attribute_block(&source, test_name);
        assert!(
            attributes.contains("#[test]")
                && !attributes.contains("#[cfg(feature = \"diagnostic-tests\")]")
                && !attributes.contains("#[cfg(feature = \"binary-audit-tests\")]")
                && !attributes.contains("#[cfg(feature = \"slow-tests\")]"),
            "one-pass closure gate {test_name} must remain live; attributes were {attributes:?}"
        );
    }
}

#[test]
fn exhaustive_element_and_derivative_audits_are_opt_in() {
    let root = workspace_root().join("crates/tb/tests");
    for (file, tests) in [
        (
            "gxtb_heavy_final_products.rs",
            &["all_29_f_elements_match_released_final_products"][..],
        ),
        (
            "gxtb_exchange_audit.rs",
            &["gxtb_exchange_source_tables_cover_supported_elements"][..],
        ),
        (
            "gxtb_properties.rs",
            &[
                "mno2_full_product_matches_released_boundary",
                "ce2o3_property_layout_matches_released_boundary_conditionally",
                "public_properties_match_frozen_oracles",
            ][..],
        ),
        (
            "gxtb_qvszp.rs",
            &[
                "all_103_h0_descriptors_have_binary_structural_extent",
                "all_29_f_elements_have_generic_coefficient_and_integral_response",
                "generated_gxtb_qvszp_basis_table_matches_source_for_all_supported_elements",
            ][..],
        ),
        (
            "gxtb_gradient.rs",
            &[
                "repulsion_owners_match_component_central_difference",
                "final_overlap_lagrangian_matches_central_difference",
                "owner_panel_total_matches_once_only_component_sum_and_central_difference",
                "eeqbc_qvszp_geometry_matches_central_difference",
                "h0_acp_matches_component_central_difference",
                "h0_anisotropy_field_writer_matches_central_difference",
                "h0_anisotropy_fixed_field_integral_writer_matches_central_difference",
                "tb_aes_owners_match_component_central_difference",
                "released_exchange_matches_component_central_difference",
                "spin_matches_component_central_difference",
                "d4srev_owners_match_component_central_difference",
            ][..],
        ),
    ] {
        let source_path = root.join(file);
        let source = fs::read_to_string(&source_path)
            .unwrap_or_else(|err| panic!("read {}: {err}", source_path.display()));
        for test_name in tests {
            let attributes = test_attribute_block(&source, test_name);
            assert!(
                attributes.contains("#[test]")
                    && attributes.contains("#[cfg(feature = \"slow-tests\")]"),
                "exhaustive recovery audit {test_name} in {file} must use the slow-tests feature; attributes were {attributes:?}"
            );
        }
    }

    let root = workspace_root().join("crates/tb/src");
    for (file, tests) in [
        (
            "../../tb-scf/src/diis.rs",
            &[
                (
                    "released_mno2_diis_gram_uses_dgetrf_dgetrs_solution",
                    "binary-audit-tests",
                ),
                (
                    "released_tb_cycle55_diis_solution_matches_mkl_small_kernel_bitwise",
                    "binary-audit-tests",
                ),
            ][..],
        ),
        (
            "scf/solver.rs",
            &[
                (
                    "test_cecl3_iter8_saved_pair_matches_reference_for_both_rust_solvers",
                    "binary-audit-tests",
                ),
                (
                    "test_cecl3_branch_window_saved_pairs_match_reference_for_both_rust_solvers",
                    "binary-audit-tests",
                ),
                (
                    "test_cecl3_saved_pair_partial_sygvr_matches_full_density",
                    "binary-audit-tests",
                ),
                (
                    "test_cecl3_saved_pair_partial_sygvd_matches_full_density",
                    "binary-audit-tests",
                ),
            ][..],
        ),
        (
            "scf/driver/tests.rs",
            &[
                (
                    "gxtb_restricted_cycle2_fock_does_not_reuse_stale_mo_triangle",
                    "binary-audit-tests",
                ),
                (
                    "gxtb_water_trah_builds_ao_basis_sigma_response",
                    "diagnostic-tests",
                ),
                (
                    "gxtb_fe3o4_pbc_autotrah_orbital_update_smoke",
                    "diagnostic-tests",
                ),
            ][..],
        ),
        (
            "xtb/gxtb/exchange/tests.rs",
            &[(
                "default_combined_exchange_keeps_diagnostic_kfock_source_refresh_available",
                "diagnostic-tests",
            )][..],
        ),
        (
            "xtb/h0/tests.rs",
            &[
                (
                    "gxtb_h0_qvszp_descriptor_states_reproduce_binary_overlap_source_block",
                    "diagnostic-tests",
                ),
                (
                    "gxtb_h0_basis_set_reproduces_binary_overlap_source_block_from_qeff_state",
                    "diagnostic-tests",
                ),
            ][..],
        ),
        (
            "xtb/singlepoint.rs",
            &[(
                "runtime_qvszp_adjoint_vectors_match_x86_water_writer_sequence",
                "diagnostic-tests",
            )][..],
        ),
    ] {
        let source_path = root.join(file);
        let source = fs::read_to_string(&source_path)
            .unwrap_or_else(|err| panic!("read {}: {err}", source_path.display()));
        for (test_name, feature) in tests {
            let attributes = test_attribute_block(&source, test_name);
            let expected = format!("#[cfg(feature = \"{feature}\")]");
            assert!(
                attributes.contains("#[test]") && attributes.contains(&expected),
                "recovery-only unit test {test_name} in {file} must carry {expected}; attributes were {attributes:?}"
            );
        }
    }
}

#[test]
fn operation_results_have_one_owner_and_no_electronic_state() {
    let root = workspace_root();
    let results = fs::read_to_string(root.join("crates/tb/src/xtb/result.rs"))
        .expect("read concrete operation result owner");
    let singlepoint = fs::read_to_string(root.join("crates/tb/src/xtb/singlepoint.rs"))
        .expect("read internal single-point implementation");
    for result in [
        "EnergyResult",
        "GradientResult",
        "AtomicEnergyResult",
        "ConvergenceReport",
    ] {
        assert_eq!(results.matches(&format!("pub struct {result} ")).count(), 1);
        assert!(!singlepoint.contains(&format!("pub struct {result} ")));
    }
    assert!(results.contains("#![deny(missing_docs)]"));
    assert!(
        !results.contains("ElectronicState"),
        "accepted state belongs to the session"
    );
    assert!(!singlepoint.contains("pub struct SinglepointOutput"));
    assert!(!singlepoint.contains("pub electronic_state:"));
}

#[test]
fn first_party_calculation_consumers_use_the_canonical_facade() {
    let root = workspace_root();
    let banned = [
        concat!("tb::calculator", "::"),
        concat!("tb::xtb::calculator", "::"),
        concat!("use tb::xtb::", "XtbCalculator"),
        concat!("tb::xtb::singlepoint::", "SinglepointResult"),
        concat!("tb::xtb::", "CalculationResult"),
        concat!("tb::", "calculation::"),
        concat!("tb::", "method::"),
        concat!("tb::xtb::", "XtbSystemCore"),
        concat!("tb::", "wavefunction::"),
    ];
    let mut hits = Vec::new();
    for relative in ["app", "crates/stda", "crates/tb/tests"] {
        let path = root.join(relative);
        visit_rust_files(&path, &mut |path, source| {
            if path.file_name().and_then(|name| name.to_str()) == Some("gxtb_repo_policy.rs") {
                return;
            }
            for term in banned {
                if source.contains(term) {
                    hits.push(format!(
                        "{} contains implementation calculation path {term:?}",
                        path.display()
                    ));
                }
            }
        });
    }
    assert!(
        hits.is_empty(),
        "first-party calculation consumers must use concrete tb::xtb owners:\n{}",
        hits.join("\n")
    );
}

#[test]
fn rust_crate_and_offline_archive_use_the_product_tb_layout() {
    let root = workspace_root();
    let workspace = fs::read_to_string(root.join("Cargo.toml")).expect("read workspace manifest");
    assert!(workspace.contains("\"crates/tb\""));
    assert!(!workspace.contains("\"crates/tblite\""));

    let library =
        fs::read_to_string(root.join("crates/tb/Cargo.toml")).expect("read tb library manifest");
    assert!(library.contains("name = \"tb\""));

    let app = fs::read_to_string(root.join("app/Cargo.toml")).expect("read CLI manifest");
    assert!(app.contains("name = \"tb-cli\""));
    assert!(app.contains("name = \"tb\""));
    assert!(app.contains("name = \"tb\"\npath = \"src/main.rs\"\ndoc = false"));
    assert!(!app.contains("[[bin]]\nname = \"gxtb_"));

    let archive = fs::read_to_string(root.join("scripts/make_debug_tb_archive.py"))
        .expect("read offline archive builder");
    for forbidden in [
        "crates/tb/tests/fixtures/gxtb",
        "crates/tb/benches",
        "app/examples",
    ] {
        assert!(
            archive.contains(forbidden),
            "archive builder must explicitly reject {forbidden}"
        );
    }

    let workflow = fs::read_to_string(root.join(".github/workflows/debug-tb-package.yml"))
        .expect("read offline package workflow");
    assert!(
        workflow.contains("cargo +nightly build --workspace --locked --offline"),
        "package workflow must compile the offline archive"
    );
    assert!(
        !workflow.contains("cargo test"),
        "package workflow must not run cargo test"
    );
}

#[test]
fn gxtb_h0_gradient_uses_the_source_staged_gemm_boundary() {
    let root = workspace_root();
    let diat_path = root.join("crates/tb/src/ceh/diat_trafo.rs");
    let diat = fs::read_to_string(&diat_path)
        .unwrap_or_else(|err| panic!("read {}: {err}", diat_path.display()));
    let source_entry = function_body(&diat, "diat_trafo_grad_tblite_source");
    let staged_impl = function_body(&diat, "diat_trafo_grad_tblite_source_impl");
    let staged_gemm = function_body(&diat, "diat_trafo_grad_gemm");
    assert!(
        source_entry.contains("diat_trafo_grad_tblite_source_impl"),
        "checked-in-source gradient entry must route to the staged implementation"
    );
    assert!(
        staged_impl.contains("interm_oso")
            && staged_impl.contains("interm_doso")
            && staged_impl.contains("interm_osdo")
            && staged_impl.contains("interm_odso")
            && staged_impl.contains("diat_trafo_grad_gemm"),
        "staged implementation must preserve all four checked-in Fortran intermediates"
    );
    assert!(
        staged_gemm.contains("gemm2("),
        "staged gradient products must use the existing pure-Rust GEMM boundary"
    );

    let h0_path = root.join("crates/tb/src/xtb/h0.rs");
    let mut h0 = fs::read_to_string(&h0_path)
        .unwrap_or_else(|err| panic!("read {}: {err}", h0_path.display()));
    collect_rs_sources(&root.join("crates/tb/src/xtb/h0"), &mut h0);
    assert!(
        h0.contains("diat_trafo_grad_tblite_source("),
        "g-xTB H0 gradient must call the separately named checked-in-source transform"
    );
    assert!(
        h0.contains("diat_trafo_gxtb_ordered("),
        "g-xTB H0 value path must retain its separately named released accumulation boundary"
    );
}

#[test]
fn gxtb_execution_sources_are_physically_theory_owned() {
    let source_root = workspace_root().join("crates/tb/src");
    let generic_scf = source_root.join("scf");
    let mut violations = Vec::new();
    visit_rust_files(&generic_scf, &mut |path, _| {
        let relative = path
            .strip_prefix(&generic_scf)
            .expect("SCF source path under SCF root")
            .to_string_lossy()
            .replace('\\', "/");
        let file_name = path
            .file_name()
            .and_then(|name| name.to_str())
            .expect("SCF source file has UTF-8 name");
        if file_name.starts_with("gxtb_") || relative == "driver/resident_gpu.rs" {
            violations.push(relative);
        }
    });
    assert!(
        violations.is_empty(),
        "g-xTB execution sources returned to generic SCF ownership:\n{}",
        violations.join("\n")
    );

    for required in [
        "xtb/gxtb/backend/cpu_f32/gxtb_scf.rs",
        "xtb/gxtb/backend/webgpu/gxtb_resident_scf.rs",
        "xtb/gxtb/backend/webgpu/resident_driver.rs",
    ] {
        assert!(
            source_root.join(required).is_file(),
            "missing theory-owned g-xTB backend source {required}"
        );
    }

    let native_root = fs::read_to_string(source_root.join("scf/f32_native/mod.rs"))
        .expect("read native-f32 compatibility root");
    let webgpu_root = fs::read_to_string(source_root.join("scf/f32_native/webgpu.rs"))
        .expect("read WebGPU compatibility root");
    let driver_root =
        fs::read_to_string(source_root.join("scf/driver.rs")).expect("read SCF driver root");
    assert!(native_root.contains("../../xtb/gxtb/backend/cpu_f32/"));
    assert!(webgpu_root.contains("../../xtb/gxtb/backend/webgpu/"));
    assert!(driver_root.contains("../xtb/gxtb/backend/webgpu/resident_driver.rs"));
}

#[test]
fn shared_basis_layout_and_convergence_contracts_have_one_owner() {
    let source_root = workspace_root().join("crates/tb/src");
    let basis = fs::read_to_string(source_root.join("basis/type.rs"))
        .expect("read canonical basis-layout owner");
    let electronic = fs::read_to_string(source_root.join("electronic/integrals.rs"))
        .expect("read method-neutral electronic integral owner");
    let convergence = fs::read_to_string(workspace_root().join("crates/tb-scf/src/convergence.rs"))
        .expect("read canonical SCF convergence owner");
    let generic_driver = fs::read_to_string(source_root.join("scf/driver/state_machine.rs"))
        .expect("read generic SCF state machine");
    let resident_driver =
        fs::read_to_string(source_root.join("xtb/gxtb/backend/webgpu/resident_driver.rs"))
            .expect("read resident g-xTB SCF driver");
    let mut first_party_source = String::new();
    collect_rs_sources(&source_root, &mut first_party_source);

    assert!(basis.contains("pub(crate) struct BasisLayoutRef"));
    assert!(basis.contains("pub(crate) fn layout(&self) -> BasisLayoutRef"));
    assert_eq!(
        first_party_source.matches("struct BasisLayoutRef").count(),
        1
    );
    assert!(electronic.contains("let layout = basis.layout();"));
    assert!(resident_driver.contains("let basis_layout = basis.layout();"));

    assert!(convergence.contains("pub struct ScfConvergenceSpec"));
    first_party_source.push_str(&convergence);
    assert_eq!(
        first_party_source
            .matches("struct ScfConvergenceSpec")
            .count(),
        1
    );
    for driver in [&generic_driver, &resident_driver] {
        assert!(driver.contains("ScfConvergenceSpec::from_criteria_with"));
        assert!(!driver.contains("settings.convergence.max_iter"));
    }
}

#[test]
fn generic_scf_interfaces_use_method_neutral_hooks() {
    let root = workspace_root().join("crates/tb/src");
    let model = fs::read_to_string(root.join("scf/model.rs"))
        .expect("read method-neutral SCF model contract");
    let driver_root =
        fs::read_to_string(root.join("scf/driver.rs")).expect("read generic SCF driver root");
    let state_machine = fs::read_to_string(root.join("scf/driver/state_machine.rs"))
        .expect("read generic SCF state machine owner");
    let driver = format!(
        "{driver_root}
{state_machine}
// __SCF_DRIVER_END__"
    );
    let energy =
        fs::read_to_string(root.join("scf/energy.rs")).expect("read generic SCF energy owner");
    let potential = fs::read_to_string(root.join("scf/scc_potential.rs"))
        .expect("read generic SCF potential owner");
    let gxtb_hooks = fs::read_to_string(root.join("xtb/gxtb/scf/hooks.rs"))
        .expect("read g-xTB SCF hook adapter");
    let resident_driver =
        fs::read_to_string(root.join("xtb/gxtb/backend/webgpu/resident_driver.rs"))
            .expect("read dedicated resident g-xTB SCF driver");
    let resident_graph =
        fs::read_to_string(root.join("xtb/gxtb/backend/webgpu/gxtb_resident_scf.rs"))
            .expect("read canonical resident g-xTB SCF graph");

    for required in [
        "trait ScfMethodHooks",
        "fn add_potential(",
        "fn energy(",
        "fn fork_for_response(",
    ] {
        assert!(
            model.contains(required),
            "method-neutral SCF contract is missing {required:?}"
        );
    }
    assert!(gxtb_hooks.contains("impl ScfMethodHooks for GxtbScfHooks"));
    assert!(gxtb_hooks.contains("impl ScfMethodHooks for OwnedGxtbScfHooks"));

    fn region<'a>(text: &'a str, start: &str, end: &str) -> &'a str {
        let start = text
            .find(start)
            .unwrap_or_else(|| panic!("missing region start {start:?}"));
        let rest = &text[start..];
        let end = rest
            .find(end)
            .unwrap_or_else(|| panic!("missing region end {end:?}"));
        &rest[..end]
    }

    let dispatch = region(
        &driver,
        "fn scf_iterate_with_method_hooks(",
        "fn scf_iterate_with_model<",
    );
    assert!(dispatch.contains("&mut (impl ScfMethodHooks + ?Sized)"));
    for source in [&driver, &energy, &potential] {
        assert!(
            !source.contains("&mut dyn ScfMethodHooks"),
            "coarse SCF evaluation must preserve concrete method dispatch"
        );
    }
    assert!(dispatch.contains("CoreMethod::Gfn2"));
    assert!(dispatch.contains("CoreMethod::Gxtb"));

    let hot_loop = region(
        &driver,
        "fn scf_iterate_with_model<",
        "pub(crate) fn run_prepared_coulomb_scf(",
    );
    for concrete in [
        "Electrostatics",
        "PreparedSystem",
        "RuntimeCache",
        "spin::Polarization",
        "Expansion",
        "GxtbScfHooks",
        "GxtbSinglepointScfRuntime",
    ] {
        assert!(
            !hot_loop.contains(concrete),
            "generic SCF hot loop contains concrete method type {concrete:?}"
        );
    }
    assert!(hot_loop.contains("method_hooks: &mut (impl ScfMethodHooks + ?Sized)"));
    assert!(!driver.contains("fn scf_iterate_with_coulomb_model("));

    let boundary = region(
        &driver,
        "pub(crate) fn run_prepared_coulomb_scf(",
        "// __SCF_DRIVER_END__",
    );
    assert_eq!(
        boundary.matches("GxtbScfHooks::new").count(),
        1,
        "prepared-runtime boundary should construct exactly one g-xTB SCF adapter"
    );
    let resident_dispatch = boundary
        .find("return resident_gpu::run_gxtb_resident_scf(")
        .expect("resident g-xTB policy must return through its dedicated executor");
    let generic_adapter = boundary
        .find("GxtbScfHooks::new")
        .expect("non-resident g-xTB policies require the generic adapter");
    assert!(
        resident_dispatch < generic_adapter,
        "resident dispatch must occur before generic method-hook construction"
    );
    assert!(
        !resident_driver.contains("scf_iterate_with_method_hooks("),
        "dedicated resident executor must not re-enter the generic SCF loop"
    );
    assert!(
        !gxtb_hooks.contains("fn resident_orbital_step(")
            && !gxtb_hooks.contains("fn restore_resident_final_fock(")
            && !gxtb_hooks.contains("begin_resident_fock_channels("),
        "generic g-xTB hooks must not retain the legacy host-synchronized resident route"
    );
    assert!(
        !resident_graph.contains("occupied_subspace"),
        "production resident graph must use canonical diagonalization instead of the unstable occupied-subspace path"
    );

    let production_energy = region(
        &energy,
        "pub(crate) fn compute_scf_energy_with_method_hooks(",
        "#[cfg(test)]\npub(crate) fn compute_scf_energy_fortran(",
    );
    let production_potential = region(
        &potential,
        "pub(crate) fn update_scc_potential_for_fock_with_method_hooks(",
        "#[cfg(test)]\npub(crate) fn update_scc_potential_for_fock(",
    );
    for (owner, source) in [
        ("SCF energy", production_energy),
        ("SCF potential", production_potential),
    ] {
        assert!(source.contains("ScfMethodHooks"));
        for concrete in [
            "Electrostatics",
            "PreparedSystem",
            "RuntimeCache",
            "spin::Polarization",
            "Expansion",
            "Model",
        ] {
            assert!(
                !source.contains(concrete),
                "{owner} production interface contains concrete g-xTB type {concrete:?}"
            );
        }
    }
}

#[test]
fn oversized_orchestrators_are_split_by_owner() {
    let source_root = workspace_root().join("crates/tb/src");
    let singlepoint =
        fs::read_to_string(source_root.join("xtb/singlepoint.rs")).expect("read single-point root");
    let driver =
        fs::read_to_string(source_root.join("scf/driver.rs")).expect("read SCF driver root");
    let h0 = fs::read_to_string(source_root.join("xtb/h0.rs")).expect("read H0 root");

    for owner in [
        "singlepoint/fixed_density.rs",
        "singlepoint/runtime.rs",
        "singlepoint/final_derivatives.rs",
    ] {
        assert!(
            singlepoint.contains(&format!("include!(\"{owner}\")")),
            "single-point root does not include owner {owner}"
        );
    }
    for owner in [
        "driver/iteration_policy.rs",
        "driver/occupations.rs",
        "driver/fock_provider.rs",
        "driver/orbital_control.rs",
        "driver/convergence.rs",
        "driver/state_machine.rs",
    ] {
        assert!(
            driver.contains(&format!("include!(\"{owner}\")")),
            "SCF driver root does not include owner {owner}"
        );
    }
    assert!(driver.contains("#[cfg(test)]\nmod tests;"));
    for owner in [
        "h0/integrals.rs",
        "h0/parameters.rs",
        "h0/anisotropy.rs",
        "h0/diatomic.rs",
        "h0/assembly.rs",
        "h0/derivative_methods.rs",
        "h0/derivatives.rs",
    ] {
        assert!(
            h0.contains(&format!("include!(\"{owner}\")")),
            "H0 root does not include owner {owner}"
        );
    }
    assert!(singlepoint.contains("mod options;"));
    assert!(singlepoint.lines().count() < 10_000);
    assert!(driver.lines().count() < 500);
    assert!(h0.lines().count() < 500);

    let required_owner_files = [
        ("xtb/singlepoint/options.rs", 300usize),
        ("xtb/singlepoint/runtime.rs", 150),
        ("xtb/singlepoint/fixed_density.rs", 500),
        ("xtb/singlepoint/final_derivatives.rs", 500),
        ("scf/driver/iteration_policy.rs", 150),
        ("scf/driver/occupations.rs", 100),
        ("scf/driver/fock_provider.rs", 500),
        ("scf/driver/orbital_control.rs", 400),
        ("scf/driver/convergence.rs", 150),
        ("scf/driver/state_machine.rs", 1_500),
        ("scf/driver/tests.rs", 3_000),
        ("xtb/h0/integrals.rs", 1_000),
        ("xtb/h0/parameters.rs", 100),
        ("xtb/h0/anisotropy.rs", 500),
        ("xtb/h0/diatomic.rs", 100),
        ("xtb/h0/assembly.rs", 1_000),
        ("xtb/h0/derivative_methods.rs", 300),
        ("xtb/h0/derivatives.rs", 2_000),
    ];
    for (path, minimum_lines) in required_owner_files {
        let text = fs::read_to_string(source_root.join(path))
            .unwrap_or_else(|err| panic!("read extracted owner {path}: {err}"));
        assert!(
            text.lines().count() >= minimum_lines,
            "extracted owner {path} is unexpectedly small"
        );
    }

    let mut first_party_source = String::new();
    collect_rs_sources(&source_root, &mut first_party_source);
    for confusing in [
        "SinglepointRuntime",
        "FinalDerivativeResult",
        "ClassicalPrescfResult",
    ] {
        assert!(
            !first_party_source.contains(confusing),
            "legacy ambiguous owner name remains: {confusing}"
        );
    }
    assert!(first_party_source.contains("SinglepointExecutionRuntime"));
    assert!(first_party_source.contains("SinglepointScfOutput"));
    assert_eq!(
        first_party_source.matches("pub struct ScfResult").count(),
        1,
        "only the generic SCF result may retain the ScfResult name"
    );
    for kernel in [
        "fn compute_final_derivatives(",
        "fn scf_iterate_with_model<",
        "fn get_hamiltonian_gradient_into_with_multipole_basis(",
        "fn gxtb_h0_anisotropy_field(",
    ] {
        assert_eq!(
            first_party_source.matches(kernel).count(),
            1,
            "numerical kernel {kernel:?} was duplicated during decomposition"
        );
    }
}

fn collect_rs_sources(directory: &Path, destination: &mut String) {
    for entry in fs::read_dir(directory).expect("read source directory") {
        let entry = entry.expect("read source entry");
        let path = entry.path();
        if path.is_dir() {
            collect_rs_sources(&path, destination);
        } else if path.extension().and_then(|ext| ext.to_str()) == Some("rs") {
            destination.push_str(&fs::read_to_string(&path).expect("read Rust source"));
            destination.push('\n');
        }
    }
}

#[test]
fn audit_recovery_is_feature_gated_and_tool_owned() {
    let root = workspace_root();
    let lib = fs::read_to_string(root.join("crates/tb/src/lib.rs")).expect("read tb lib root");
    let audit =
        fs::read_to_string(root.join("crates/tb/src/audit.rs")).expect("read root audit facade");
    let audit_mod = fs::read_to_string(root.join("crates/tb/src/xtb/gxtb/audit/mod.rs"))
        .expect("read g-xTB audit module");
    let exchange = fs::read_to_string(root.join("crates/tb/src/xtb/gxtb/exchange/mod.rs"))
        .expect("read production exchange module");
    let app_manifest = fs::read_to_string(root.join("app/Cargo.toml")).expect("read app manifest");
    let audit_tool = fs::read_to_string(root.join("app/examples/audit/gxtb_audit.rs"))
        .expect("read explicit audit tool");
    let cycle_replay = fs::read_to_string(root.join("app/examples/audit/gxtb_scf_cycle_replay.rs"))
        .expect("read O9 cycle replay tool");

    assert!(lib.contains("#[cfg(feature = \"gxtb-audit\")]\npub mod audit;"));
    assert!(audit_mod.contains("pub mod exchange;"));
    assert!(audit.contains("pub mod exchange"));
    assert!(audit.contains("pub mod binary"));
    assert!(!exchange.contains("mod recovery;"));
    assert!(!root
        .join("crates/tb/src/xtb/gxtb/exchange/recovery.rs")
        .exists());

    assert!(app_manifest.contains("name = \"gxtb-audit\""));
    assert!(app_manifest.contains("path = \"examples/audit/gxtb_audit.rs\""));
    assert!(app_manifest.contains("required-features = [\"audit-tools\"]"));
    assert!(app_manifest.contains("\"tb/gxtb-audit\""));
    assert!(audit_tool.contains("use tb::audit::"));
    assert!(cycle_replay.contains("use tb::audit::exchange::"));
    assert!(!cycle_replay.contains("tb::xtb::gxtb_exchange::"));
    for legacy in [
        "gxtb_exchange::recovery",
        "gxtb::exchange::recovery",
        "xtb::gxtb::audit::binary",
    ] {
        assert!(
            !audit_tool.contains(legacy),
            "audit tool still bypasses the root audit facade through {legacy:?}"
        );
    }

    let mut legacy_hits = Vec::new();
    for directory in [root.join("app"), root.join("crates/tb/tests")] {
        visit_rust_files(&directory, &mut |path, source| {
            if path.file_name().and_then(|name| name.to_str()) == Some("gxtb_repo_policy.rs") {
                return;
            }
            for legacy in [
                concat!("gxtb_exchange::", "recovery"),
                concat!("gxtb::exchange::", "recovery"),
            ] {
                if source.contains(legacy) {
                    legacy_hits.push(format!("{} uses {legacy:?}", path.display()));
                }
            }
        });
    }
    assert!(
        legacy_hits.is_empty(),
        "first-party audit consumers still use legacy recovery paths:
{}",
        legacy_hits.join(
            "
"
        )
    );
}

#[test]
fn canonical_generic_facility_owners_are_enforced() {
    let source_root = workspace_root().join("crates/tb/src");
    let mut violations = Vec::new();
    visit_rust_files(&source_root, &mut |path, source| {
        let relative = path
            .strip_prefix(&source_root)
            .expect("source path under source root")
            .to_string_lossy()
            .replace('\\', "/");
        let production = source.split("#[cfg(test)]").next().unwrap_or(source);
        for (needle, allowed) in [
            ("algebra::blas", relative.starts_with("blas/")),
            ("algebra::lapack", relative.starts_with("lapack/")),
            ("algebra::threading", relative == "parallel.rs"),
            (
                "dftd4::",
                relative == "disp/d4/mod.rs"
                    || (relative == "scf/f32_native/mod.rs"
                        && !production.replace("dftd4::shaders::", "").contains("dftd4::")),
            ),
            (
                "hdf5_lite",
                relative == "electronic/hdf5.rs"
                    || relative == "electronic/tests.rs"
                    || relative.contains("/tests/")
                    || relative.starts_with("tests/"),
            ),
        ] {
            if production.contains(needle) && !allowed {
                violations.push(format!(
                    "{relative} bypasses the canonical facility owner with {needle:?}"
                ));
            }
        }
    });
    assert!(
        violations.is_empty(),
        "generic facility ownership violations:\n{}",
        violations.join("\n")
    );
}

#[test]
fn lebedev_has_one_canonical_owner() {
    let source_root = workspace_root().join("crates/tb/src");
    let mut owners = Vec::new();
    visit_rust_files(&source_root, &mut |path, _| {
        if path.file_name().and_then(|name| name.to_str()) == Some("lebedev.rs") {
            owners.push(
                path.strip_prefix(&source_root)
                    .expect("Lebedev path under source root")
                    .to_string_lossy()
                    .replace('\\', "/"),
            );
        }
    });
    owners.sort();
    assert_eq!(owners, vec!["solvation/lebedev.rs"]);
    let mesh = fs::read_to_string(source_root.join("mesh/mod.rs")).expect("read mesh module");
    assert!(!mesh.contains("mod lebedev"));
}

#[test]
fn workspace_has_no_orphan_rust_sources() {
    let root = workspace_root();
    let mut violations = Vec::new();

    for package in workspace_packages(&root) {
        let source_root = package.join("src");
        if source_root.exists() {
            verify_source_module_graph(&source_root, &mut violations);
        }
        verify_explicit_target_directory(
            &package,
            "examples",
            "autoexamples = false",
            &mut violations,
        );
        verify_explicit_target_directory(
            &package,
            "benches",
            "autobenches = false",
            &mut violations,
        );

        for entry in fs::read_dir(&package).expect("read package root") {
            let path = entry.expect("read package root entry").path();
            if path.extension().and_then(|ext| ext.to_str()) == Some("rs")
                && path.file_name().and_then(|name| name.to_str()) != Some("build.rs")
            {
                violations.push(format!(
                    "{} is a Rust source outside src/tests/examples/benches",
                    path.display()
                ));
            }
        }
    }

    assert!(
        violations.is_empty(),
        "orphan or implicit Rust sources:\n{}",
        violations.join("\n")
    );
}

fn visit_rust_files(directory: &Path, visitor: &mut dyn FnMut(&Path, &str)) {
    if !directory.exists() {
        return;
    }
    for entry in fs::read_dir(directory).expect("read Rust source directory") {
        let path = entry.expect("read Rust source entry").path();
        if path.is_dir() {
            visit_rust_files(&path, visitor);
        } else if path.extension().and_then(|ext| ext.to_str()) == Some("rs") {
            let source = fs::read_to_string(&path).expect("read Rust source");
            visitor(&path, &source);
        }
    }
}

fn visit_first_party_text_files(directory: &Path, visitor: &mut dyn FnMut(&Path, &str)) {
    if !directory.exists() || !should_scan(directory) {
        return;
    }
    for entry in fs::read_dir(directory).expect("read first-party text directory") {
        let path = entry.expect("read first-party text entry").path();
        if !should_scan(&path) {
            continue;
        }
        if path.is_dir() {
            visit_first_party_text_files(&path, visitor);
            continue;
        }
        let extension = path.extension().and_then(|ext| ext.to_str());
        if !matches!(
            extension,
            Some("rs" | "md" | "toml" | "py" | "json" | "jsonl" | "yml" | "yaml" | "txt")
        ) && path.file_name().and_then(|name| name.to_str()) != Some("Cargo.lock")
        {
            continue;
        }
        let source = fs::read_to_string(&path).expect("read first-party text source");
        visitor(&path, &source);
    }
}

fn workspace_packages(root: &Path) -> Vec<PathBuf> {
    let mut packages = Vec::new();
    let app = root.join("app");
    if app.join("Cargo.toml").exists() {
        packages.push(app);
    }
    let crates = root.join("crates");
    for entry in fs::read_dir(crates).expect("read workspace crates") {
        let path = entry.expect("read workspace crate entry").path();
        if path.join("Cargo.toml").exists() {
            packages.push(path);
        }
    }
    packages.sort();
    packages
}

fn verify_source_module_graph(source_root: &Path, violations: &mut Vec<String>) {
    let mut files = Vec::new();
    visit_rust_files(source_root, &mut |path, source| {
        files.push((path.to_path_buf(), source.to_string()));
    });

    let mut literal_references = std::collections::BTreeSet::new();
    for (owner, source) in &files {
        for (prefix, suffix) in [("include!(\"", "\")"), ("#[path = \"", "\"]")] {
            let mut remainder = source.as_str();
            while let Some(index) = remainder.find(prefix) {
                remainder = &remainder[index + prefix.len()..];
                let Some(end) = remainder.find(suffix) else {
                    break;
                };
                let candidate = owner
                    .parent()
                    .expect("literal source owner has parent")
                    .join(&remainder[..end]);
                if let Ok(candidate) = candidate.canonicalize() {
                    literal_references.insert(candidate);
                }
                remainder = &remainder[end + suffix.len()..];
            }
        }
    }

    for (path, _) in &files {
        let canonical_path = path.canonicalize().unwrap_or_else(|_| path.clone());
        if literal_references.contains(&canonical_path)
            || path == &source_root.join("lib.rs")
            || path == &source_root.join("main.rs")
            || path.starts_with(source_root.join("bin"))
        {
            continue;
        }
        let is_mod_root = path.file_name().and_then(|name| name.to_str()) == Some("mod.rs");
        let module_name = if is_mod_root {
            path.parent()
                .and_then(Path::file_name)
                .and_then(|name| name.to_str())
                .expect("mod.rs parent has UTF-8 name")
        } else {
            path.file_stem()
                .and_then(|name| name.to_str())
                .expect("Rust source has UTF-8 stem")
        };
        let declarations = [
            format!("mod {module_name};"),
            format!("mod r#{module_name};"),
        ];
        let module_directory = path.parent().expect("Rust source has parent");
        let owner_directory = if is_mod_root {
            module_directory
                .parent()
                .expect("module directory has parent")
        } else {
            module_directory
        };
        let mut owners = Vec::new();
        if owner_directory == source_root {
            owners.push(source_root.join("lib.rs"));
            owners.push(source_root.join("main.rs"));
        } else {
            owners.push(owner_directory.join("mod.rs"));
            owners.push(owner_directory.with_extension("rs"));
        }
        let declared = owners.iter().filter(|owner| owner.exists()).any(|owner| {
            let source = fs::read_to_string(owner).expect("read module owner");
            declarations
                .iter()
                .any(|declaration| source.contains(declaration))
        });
        if !declared {
            violations.push(format!(
                "{} has no parent module declaration or literal include/path",
                path.display()
            ));
        }
    }
}

fn verify_explicit_target_directory(
    package: &Path,
    directory: &str,
    disabled_marker: &str,
    violations: &mut Vec<String>,
) {
    let target_root = package.join(directory);
    if !target_root.exists() {
        return;
    }
    let manifest = fs::read_to_string(package.join("Cargo.toml")).expect("read package manifest");
    if !manifest.contains(disabled_marker) {
        return;
    }
    visit_rust_files(&target_root, &mut |path, _| {
        let relative = path
            .strip_prefix(package)
            .expect("target path under package")
            .to_string_lossy()
            .replace('\\', "/");
        if !manifest.contains(&format!("path = \"{relative}\"")) {
            violations.push(format!(
                "{} is not listed as an explicit Cargo target while {disabled_marker}",
                path.display()
            ));
        }
    });
}

#[test]
fn shared_dependencies_are_inherited_from_the_workspace() {
    let root = workspace_root();
    let expectations = [
        (
            "crates/algebra/Cargo.toml",
            &["ndarray.workspace = true", "nalgebra.workspace = true"][..],
        ),
        (
            "crates/mctc/Cargo.toml",
            &[
                "ndarray.workspace = true",
                "nalgebra.workspace = true",
                "libm.workspace = true",
                "serde_json = { workspace = true, optional = true }",
            ][..],
        ),
        (
            "crates/dftd4/Cargo.toml",
            &[
                "mctc.workspace = true",
                "ndarray.workspace = true",
                "nalgebra.workspace = true",
                "libm.workspace = true",
            ][..],
        ),
        (
            "crates/revd4/Cargo.toml",
            &["dftd4.workspace = true", "ndarray.workspace = true"][..],
        ),
        (
            "crates/tb/Cargo.toml",
            &[
                "algebra.workspace = true",
                "mctc.workspace = true",
                "dftd4.workspace = true",
                "ndarray.workspace = true",
                "nalgebra.workspace = true",
                "libm.workspace = true",
                "serde = { workspace = true, optional = true }",
                "serde_json = { workspace = true, optional = true }",
                "toml = { workspace = true, optional = true }",
            ][..],
        ),
    ];

    for (manifest_path, inherited) in expectations {
        let manifest = fs::read_to_string(root.join(manifest_path))
            .unwrap_or_else(|error| panic!("read {manifest_path}: {error}"));
        for declaration in inherited {
            assert!(
                manifest.contains(declaration),
                "{manifest_path} does not inherit canonical declaration {declaration:?}"
            );
        }
        for duplicated in [
            "ndarray = { version =",
            "nalgebra = { version =",
            "libm = \\\"",
        ] {
            assert!(
                !manifest.contains(duplicated),
                "{manifest_path} duplicates workspace dependency ownership with {duplicated:?}"
            );
        }
    }
}

#[test]
fn public_root_modules_have_explicit_stability_classes() {
    use std::collections::BTreeSet;

    let root = workspace_root();
    let lib = fs::read_to_string(root.join("crates/tb/src/lib.rs")).expect("read tb root");
    let stability = fs::read_to_string(root.join("docs/api-stability.md"))
        .expect("read API stability classification");

    // Cutoff/lattice facilities have one shared numerical owner after the D3 split.
    let mctc_root =
        fs::read_to_string(root.join("crates/mctc/src/lib.rs")).expect("read mctc root");
    assert!(mctc_root.contains("pub mod lattice;"));
    assert!(!lib.contains("pub mod cutoff;"));

    let stable = ["context", "electronic", "error", "properties", "xtb"];
    let expert = ["ceh", "io", "param", "post_processing", "solvation"];
    let audit = ["audit"];
    let crate_private = ["experiment", "parallel"];
    let compatibility = [
        "adjlist",
        "basis",
        "blas",
        "classical",
        "container",
        "coulomb",
        "data",
        "disp",
        "external",
        "fit",
        "integral",
        "lapack",
        "localization",
        "mesh",
        "multicharge",
        "ncoord",
        "optimize",
        "output",
        "pairwise",
        "periodic_pair",
        "repulsion",
        "scf",
        "spin",
        "time",
        "wignerseitz",
    ];

    let expected: BTreeSet<_> = stable
        .iter()
        .chain(expert.iter())
        .chain(audit.iter())
        .chain(compatibility.iter())
        .copied()
        .collect();
    let actual: BTreeSet<_> = lib
        .lines()
        .filter_map(|line| {
            let line = line.trim();
            line.strip_prefix("pub mod ")
                .and_then(|tail| tail.strip_suffix(';'))
        })
        .collect();
    assert_eq!(actual, expected, "unclassified public root module");

    let expected_crate_private: BTreeSet<_> = crate_private.into_iter().collect();
    let actual_crate_private: BTreeSet<_> = lib
        .lines()
        .filter_map(|line| {
            let line = line.trim();
            line.strip_prefix("pub(crate) mod ")
                .and_then(|tail| tail.strip_suffix(';'))
        })
        .collect();
    assert_eq!(
        actual_crate_private, expected_crate_private,
        "unclassified crate-private root module"
    );

    fn attribute_block<'a>(source: &'a str, module: &str) -> &'a str {
        let marker = format!("pub mod {module};");
        let end = source
            .find(&marker)
            .unwrap_or_else(|| panic!("missing public root module {module}"));
        let mut start = source[..end]
            .rfind('\n')
            .map(|index| index + 1)
            .unwrap_or(0);
        while start > 0 {
            let previous_end = start - 1;
            let previous_start = source[..previous_end]
                .rfind('\n')
                .map(|index| index + 1)
                .unwrap_or(0);
            let previous = source[previous_start..previous_end].trim();
            if previous.starts_with("#[") {
                start = previous_start;
            } else {
                break;
            }
        }
        &source[start..end]
    }

    for module in compatibility {
        assert!(
            attribute_block(&lib, module).contains("#[doc(hidden)]"),
            "compatibility module {module} is visible in generated root docs"
        );
    }
    for module in stable.into_iter().chain(expert).chain(audit) {
        assert!(
            !attribute_block(&lib, module).contains("#[doc(hidden)]"),
            "maintained module {module} is hidden from generated root docs"
        );
    }

    for heading in [
        "## Stable facade",
        "## Expert public API",
        "## Audit API",
        "## Crate-private infrastructure",
        "## Numerical implementation modules",
        "## Removed compatibility interfaces",
    ] {
        assert!(
            stability.contains(heading),
            "API stability guide is missing {heading}"
        );
    }
}

#[test]
fn removed_compatibility_aliases_stay_removed() {
    let root = workspace_root();
    let h0 = fs::read_to_string(root.join("crates/tb/src/xtb/h0.rs"))
        .expect("read H0 compatibility owner");
    let scf =
        fs::read_to_string(root.join("crates/tb/src/scf/mod.rs")).expect("read SCF module owner");
    let repulsion = fs::read_to_string(root.join("crates/tb/src/repulsion/effective.rs"))
        .expect("read repulsion compatibility owner");
    let gfn2 = fs::read_to_string(root.join("crates/tb/src/xtb/gfn2/mod.rs"))
        .expect("read canonical GFN2 owner");

    assert!(!h0.contains("pub use crate::electronic::integrals::{"));
    assert!(!scf.contains("pub mod shell_coulomb;"));
    assert!(!repulsion.contains("pub use crate::xtb::gfn2::{"));
    for source in [&h0, &scf, &repulsion] {
        assert!(!source.contains("#[deprecated(since = \"0.1.0\""));
    }
    assert!(gfn2.contains("pub(crate) mod charge;"));
    assert!(!gfn2.contains("pub use adapters::"));
    assert!(!gfn2.contains("Gfn2Parameters"));

    let forbidden = [
        "scf::shell_coulomb",
        "xtb::h0::HamiltonianIntegrals",
        "xtb::h0::AoShellBlockSpan",
        "xtb::h0::MultipoleFockRef",
        "xtb::h0::ShellColumnIndex",
        "xtb::h0::SparseMultipoleBlock",
        "repulsion::effective::gfn2_rep_alpha",
        "repulsion::effective::gfn2_rep_zeff",
        "repulsion::effective::gfn2_repulsion_parameters",
    ];
    let mut violations = Vec::new();
    for directory in [
        root.join("app"),
        root.join("crates/stda"),
        root.join("crates/tb/src"),
        root.join("crates/tb/tests"),
    ] {
        visit_rust_files(&directory, &mut |path, source| {
            let relative = path
                .strip_prefix(&root)
                .expect("first-party path under root")
                .to_string_lossy()
                .replace('\\', "/");
            if relative == "crates/tb/tests/gxtb_repo_policy.rs"
                || relative == "crates/tb/src/scf/shell_coulomb.rs"
            {
                return;
            }
            for term in forbidden {
                if source.contains(term) {
                    violations.push(format!("{relative} uses deprecated path {term:?}"));
                }
            }
        });
    }
    assert!(
        violations.is_empty(),
        "first-party deprecated compatibility paths remain:\n{}",
        violations.join("\n")
    );
}

#[test]
fn gfn2_parameter_binding_is_owned_by_physical_components() {
    let root = workspace_root();
    let method = root.join("crates/tb/src/xtb/gfn2");
    for (file, required) in [
        ("basis.rs", "impl BasisSet"),
        ("charge.rs", "impl ChargeCoulomb"),
        ("charge.rs", "impl EffectiveCoulomb"),
        ("charge.rs", "pub(crate) fn shell_hubbard_derivatives"),
        ("charge.rs", "pub(crate) fn third_order_interaction"),
        ("repulsion.rs", "impl EffectiveRepulsion"),
        ("repulsion.rs", "pub(crate) fn parameters"),
        ("scf.rs", "pub(crate) struct Runtime"),
        ("scf.rs", "pub(crate) fn prepare_runtime"),
        ("charge/shell.rs", "pub(crate) fn potential"),
        ("charge/shell.rs", "pub(crate) fn energy"),
    ] {
        let source = fs::read_to_string(method.join(file)).expect("read GFN2 component");
        assert!(source.contains(required), "{file} must own {required}");
    }
    for (file, forbidden) in [
        ("basis/type.rs", "pub fn new_gfn2"),
        ("coulomb/charge.rs", "pub fn from_gfn2()"),
        ("coulomb/effective.rs", "pub fn from_gfn2(structure"),
        ("repulsion/effective.rs", "pub fn from_gfn2_structure"),
        ("scf/geometry.rs", "fn shell_hubbard_derivatives"),
        ("scf/geometry.rs", "fn third_order_interaction"),
        ("scf/geometry.rs", "fn prepare_runtime"),
        ("scf/runtime.rs", "struct PreparedGfn2ScfRuntime"),
    ] {
        let source = fs::read_to_string(root.join("crates/tb/src").join(file)).unwrap();
        assert!(
            !source.contains(forbidden),
            "{file} retains GFN2 binding {forbidden}"
        );
    }
    let numerical = root.join("crates/tb-gfn2/src/parameters");
    for (file, required) in [("mod.rs", "pub struct Parameters"),
                             ("repulsion.rs", "pub const ALPHA"),
                             ("repulsion.rs", "pub const EFFECTIVE_CHARGE")] {
        let source = fs::read_to_string(numerical.join(file)).expect("read GFN2 numerical owner");
        assert!(source.contains(required), "{file} must own {required}");
    }
    let facade = fs::read_to_string(method.join("parameters/mod.rs")).unwrap();
    assert!(facade.contains("pub(crate) use tb_gfn2::parameters::"));
    let mut source = String::new();
    collect_rs_sources(&method, &mut source);
    collect_rs_sources(&numerical, &mut source);
    assert_eq!(source.matches("const ALPHA: [Real; 86]").count(), 1);
    assert_eq!(
        source.matches("const EFFECTIVE_CHARGE: [Real; 86]").count(),
        1
    );
    for path in ["adapters.rs", "shell_coulomb.rs"] {
        assert!(!method.join(path).exists(), "obsolete forwarder {path}");
    }
}

#[test]
fn electronic_integral_contracts_have_one_method_neutral_owner() {
    let root = workspace_root();
    let owner_path = root.join("crates/tb/src/electronic/integrals.rs");
    let owner = fs::read_to_string(&owner_path)
        .unwrap_or_else(|error| panic!("read {}: {error}", owner_path.display()));
    for contract in [
        "pub struct HamiltonianIntegrals",
        "pub(crate) struct SparseIntegralKernelCache",
        "pub(crate) struct MullikenProjectionCache",
    ] {
        assert!(
            owner.contains(contract),
            "neutral owner is missing {contract}"
        );
    }
    assert!(!owner.contains("crate::xtb"));
    assert!(!owner.contains("crate::ceh"));

    let h0_root = fs::read_to_string(root.join("crates/tb/src/xtb/h0.rs"))
        .expect("read xTB H0 numerical owner");
    let h0_algorithms = fs::read_to_string(root.join("crates/tb/src/xtb/h0/integrals.rs"))
        .expect("read xTB H0 integral algorithms");
    assert!(h0_root.contains("use crate::electronic::integrals"));
    assert!(!h0_root.contains("pub use crate::electronic::integrals"));
    assert!(!h0_algorithms.contains("pub struct HamiltonianIntegrals"));
    assert!(!h0_algorithms.contains("pub(crate) struct SparseIntegralKernelCache"));
    assert!(!h0_algorithms.contains("pub(crate) struct MullikenProjectionCache"));

    let forbidden = [
        "xtb::h0::HamiltonianIntegrals",
        "xtb::h0::SparseIntegralKernelCache",
        "xtb::h0::MullikenProjectionCache",
    ];
    let mut violations = Vec::new();
    for directory in [
        root.join("crates/tb/src/scf"),
        root.join("crates/tb/src/electronic"),
    ] {
        visit_rust_files(&directory, &mut |path, source| {
            for term in forbidden {
                if source.contains(term) {
                    violations.push(format!("{} uses compatibility path {term}", path.display()));
                }
            }
        });
    }
    assert!(
        violations.is_empty(),
        "generic electronic consumers bypass the neutral contract owner:\n{}",
        violations.join("\n")
    );
}

#[test]
fn architecture_audit_is_workspace_owned_and_ci_enforced() {
    let root = workspace_root();
    let workspace = fs::read_to_string(root.join("Cargo.toml")).expect("read workspace manifest");
    let manifest = fs::read_to_string(root.join("tools/architecture-audit/Cargo.toml"))
        .expect("read architecture-audit manifest");
    let source = fs::read_to_string(root.join("tools/architecture-audit/src/main.rs"))
        .expect("read architecture-audit source");
    let baseline = fs::read_to_string(root.join("tools/architecture-audit/baseline.txt"))
        .expect("read architecture-audit baseline");
    let report = fs::read_to_string(root.join("docs/architecture-audit.md"))
        .expect("read generated architecture report");
    let ci = fs::read_to_string(root.join(".github/workflows/ci.yml")).expect("read CI workflow");

    assert!(workspace.contains("\"tools/architecture-audit\""));
    assert!(manifest.contains("name = \"architecture-audit\""));
    assert!(!manifest.contains("[dependencies]"));
    assert!(source.contains("strongly_connected_components"));
    assert!(source.contains("FORBIDDEN_REVERSE_EDGES"));
    assert!(baseline.contains("largest_scc_max="));
    assert!(baseline.contains("forbidden_reverse_edges_max=0"));
    assert!(report.contains("## Strongly connected components"));
    assert!(report.contains("## Directed edges"));
    assert!(ci.contains("cargo +nightly run -p architecture-audit --locked --offline -- --check"));
}

#[test]
fn rustdoc_workflow_builds_three_governed_views_and_restricts_pages_deployment() {
    let root = workspace_root();
    let workflow = fs::read_to_string(root.join(".github/workflows/rustdoc.yml"))
        .expect("read Rustdoc workflow");
    let (build, deploy) = workflow
        .split_once("\n  deploy:\n")
        .expect("Rustdoc workflow has a dedicated deploy job");

    for required in [
        "pull_request:",
        "branches:\n      - main",
        "tags:\n      - \"v*\"",
        "workflow_dispatch:",
        "permissions:\n  contents: read",
        "actions/checkout@v7",
        "actions/upload-artifact@v7",
        "actions/upload-pages-artifact@v5",
        "target/rustdoc-public",
        "target/rustdoc-all-features",
        "target/rustdoc-private",
        "cargo +nightly doc --workspace --no-deps --locked --offline",
        "cargo +nightly doc --workspace --all-features --no-deps --locked --offline",
        "cargo +nightly doc -p tb --all-features --document-private-items --no-deps --locked --offline",
        "RUSTDOCFLAGS: -D warnings -Z unstable-options --document-hidden-items",
        "name: rustdoc-public",
        "name: rustdoc-all-features",
        "name: rustdoc-private",
        "tb/index.html",
        "scf/index.html\" not in public",
        "scf/index.html\" in private",
        "name: github-pages",
    ] {
        assert!(
            build.contains(required),
            "Rustdoc build job is missing {required:?}"
        );
    }
    assert!(!build.contains("pages: write"));
    assert!(!build.contains("id-token: write"));
    assert_eq!(
        build
            .matches("if: github.event_name != 'pull_request'")
            .count(),
        1,
        "only the Pages artifact upload should be gated inside the build job"
    );

    for required in [
        "if: github.event_name != 'pull_request'",
        "needs: build",
        "permissions:\n      pages: write\n      id-token: write",
        "environment:\n      name: github-pages",
        "url: ${{ steps.deployment.outputs.page_url }}",
        "group: pages",
        "cancel-in-progress: false",
        "actions/configure-pages@v6",
        "actions/deploy-pages@v5",
        "artifact_name: github-pages",
    ] {
        assert!(
            deploy.contains(required),
            "Rustdoc deploy job is missing {required:?}"
        );
    }
    assert_eq!(workflow.matches("pages: write").count(), 1);
    assert_eq!(workflow.matches("id-token: write").count(), 1);
}

#[test]
fn dispersion_migration_has_no_legacy_api_or_flat_file_paths() {
    let root = workspace_root();
    let forbidden = [
        concat!("Dispersion", "Type"),
        concat!("Scf", "Dispersion"),
        concat!("No", "Dispersion"),
        concat!("scf_iterate_with_cn_", "dispersion"),
        concat!("scf_iterate_with_scf_", "dispersion"),
        concat!("dispersion_contributes_to_", "scf"),
        concat!("contributes_to_", "scf"),
        concat!("as_", "d4("),
        concat!("from_gxtb_binary_", "wired"),
        concat!("crates/tb/src/disp/d3", ".rs"),
        concat!("crates/tb/src/disp/d4", ".rs"),
        concat!("crates/tb/src/disp/none", ".rs"),
        concat!("crates/tb/src/disp/type", ".rs"),
        concat!("disp/correction/compat", ".rs"),
        concat!("disp/correction/scf", ".rs"),
        concat!("disp/d3/runtime", ".rs"),
        concat!("d3_trait_", "integration"),
    ];
    let mut hits = Vec::new();
    for relative in ["app", "crates", "docs", "scripts", "tools"] {
        visit_first_party_text_files(&root.join(relative), &mut |path, source| {
            for term in forbidden {
                if source.contains(term) {
                    hits.push(format!(
                        "{} contains retired dispersion surface {term:?}",
                        path.display()
                    ));
                }
            }
        });
    }
    assert!(
        hits.is_empty(),
        "retired dispersion APIs, aliases, or paths remain:\n{}",
        hits.join("\n")
    );

    for retired in [
        PathBuf::from("crates/tb/src/disp").join(concat!("d3", ".rs")),
        PathBuf::from("crates/tb/src/disp").join(concat!("d4", ".rs")),
        PathBuf::from("crates/tb/src/disp").join(concat!("none", ".rs")),
        PathBuf::from("crates/tb/src/disp").join(concat!("type", ".rs")),
        PathBuf::from("crates/tb/src/disp/correction").join(concat!("compat", ".rs")),
        PathBuf::from("crates/tb/src/disp/correction").join(concat!("scf", ".rs")),
        PathBuf::from("crates/tb/src/disp/d3").join(concat!("runtime", ".rs")),
        PathBuf::from("crates/tb/tests").join(concat!("d3_trait_", "integration.rs")),
    ] {
        assert!(
            !root.join(&retired).exists(),
            "retired dispersion file remains: {}",
            retired.display()
        );
    }
}

#[test]
fn dftd4_is_the_unified_owner_and_revd4_is_a_compatibility_facade() {
    let root = workspace_root();
    let dftd4_manifest =
        fs::read_to_string(root.join("crates/dftd4/Cargo.toml")).expect("read dftd4 manifest");
    let revd4_manifest =
        fs::read_to_string(root.join("crates/revd4/Cargo.toml")).expect("read revd4 manifest");
    let tb_manifest =
        fs::read_to_string(root.join("crates/tb/Cargo.toml")).expect("read tb manifest");

    let has_manifest_line =
        |manifest: &str, expected: &str| manifest.lines().any(|line| line.trim() == expected);
    assert!(has_manifest_line(
        &dftd4_manifest,
        "license = \"LGPL-3.0-or-later\""
    ));
    assert!(has_manifest_line(
        &revd4_manifest,
        "license = \"LGPL-3.0-or-later\""
    ));
    assert!(!has_manifest_line(
        &dftd4_manifest,
        "algebra.workspace = true"
    ));
    assert!(!has_manifest_line(
        &dftd4_manifest,
        "revd4.workspace = true"
    ));
    assert!(has_manifest_line(&revd4_manifest, "dftd4.workspace = true"));
    assert!(!has_manifest_line(&revd4_manifest, "tb.workspace = true"));
    assert!(!has_manifest_line(&tb_manifest, "revd4.workspace = true"));
    assert!(has_manifest_line(&tb_manifest, "dftd4.workspace = true"));

    for package in ["crates/dftd4", "crates/revd4"] {
        assert!(root.join(package).join("README.md").exists());
        assert!(root.join(package).join("COPYING").exists());
        assert!(root.join(package).join("COPYING.LESSER").exists());
    }
    assert!(!root.join("crates/revd4/src/model.rs").exists());
    assert!(!root.join("crates/revd4/src/data.rs").exists());
    assert!(root.join("crates/dftd4/src/model/rev.rs").exists());
    assert!(root.join("crates/dftd4/src/model/rev_data.rs").exists());
    let facade = fs::read_to_string(root.join("crates/revd4/src/lib.rs")).unwrap();
    assert!(facade.contains("pub use dftd4::model::rev as model;"));
    let registry = fs::read_to_string(root.join("crates/tb-shaders/build.rs")).unwrap();
    let facade = fs::read_to_string(root.join("crates/tb/src/scf/f32_native/mod.rs")).unwrap();
    assert!(facade.contains("pub(crate) use tb_shaders::{wgsl_kernels, WgslKernelSource}"));
    assert!(registry.contains("../dftd4/src/shaders"));
    let d4_exports = fs::read_to_string(root.join("crates/dftd4/src/shaders.rs")).unwrap();
    for (source, name) in [
        ("gxtb_response_d4_factors.wgsl", "REFERENCE"),
        ("gxtb_response_d4_geometry.wgsl", "GEOMETRY"),
        ("gxtb_resident_d4_main.wgsl", "RESIDENT"),
    ] {
        assert!(root.join("crates/dftd4/src/shaders").join(source).exists());
        assert!(!root.join("crates/tb/shaders/native_f32/wgsl").join(source).exists());
        assert!(registry.contains(source));
        assert!(d4_exports.contains(&format!("pub const {name}:")));
    }
    assert!(!root.join("crates/dftd4/src/model/d4srev.rs").exists());
    assert!(!root.join("crates/dftd4/src/model/d4srev_data.rs").exists());

    let mut dftd4_source = String::new();
    collect_rs_sources(&root.join("crates/dftd4/src"), &mut dftd4_source);
    let mut revd4_source = String::new();
    collect_rs_sources(&root.join("crates/revd4/src"), &mut revd4_source);
    for removed in [
        "D4QMod::Gxtb",
        "GxtbD4SRevModel",
        "d4srev_data",
        "pub fn get_eeq_hardness",
        "pub fn get_eeq_gamma",
        "pub fn eeq_charges",
        "precompute_c6_fortran",
    ] {
        assert!(
            !dftd4_source.contains(removed),
            "dftd4 retains removed coupling {removed:?}"
        );
    }
    assert_eq!(
        dftd4_source
            .matches("pub fn precompute_reference_c6")
            .count()
            + revd4_source
                .matches("pub fn precompute_reference_c6")
                .count(),
        1,
        "D4-family C6 reference construction must have one owner"
    );
    let model_trait = fs::read_to_string(root.join("crates/dftd4/src/model/type.rs"))
        .expect("read D4 model contract");
    assert!(model_trait.contains("fn reference_polarizability"));
    assert!(model_trait.contains("fn c8_extrapolation_factor"));
    let d4_model =
        fs::read_to_string(root.join("crates/dftd4/src/model/d4.rs")).expect("read D4 model");
    assert!(!d4_model.contains("pub fn weight_references("));
    assert!(!d4_model.contains("pub fn get_atomic_c6("));
}

#[test]
fn workspace_dependency_graph_is_exact_and_layered() {
    use std::collections::{BTreeMap, BTreeSet};

    let root = workspace_root();
    let internal = [
        "algebra",
        "dftd4",
        "hdf5-lite",
        "mctc",
        "revd4",
        "stda",
        "tb",
        "tb-cli",
    ];
    let packages = [
        ("algebra", "crates/algebra/Cargo.toml"),
        ("dftd4", "crates/dftd4/Cargo.toml"),
        ("hdf5-lite", "crates/hdf5-lite/Cargo.toml"),
        ("mctc", "crates/mctc/Cargo.toml"),
        ("revd4", "crates/revd4/Cargo.toml"),
        ("stda", "crates/stda/Cargo.toml"),
        ("tb", "crates/tb/Cargo.toml"),
        ("tb-cli", "app/Cargo.toml"),
    ];
    let expected: BTreeMap<&str, BTreeSet<&str>> = [
        ("algebra", BTreeSet::new()),
        ("dftd4", BTreeSet::from(["mctc"])),
        ("hdf5-lite", BTreeSet::new()),
        ("mctc", BTreeSet::new()),
        ("revd4", BTreeSet::from(["dftd4"])),
        ("stda", BTreeSet::from(["algebra", "mctc", "tb"])),
        (
            "tb",
            BTreeSet::from(["algebra", "dftd4", "hdf5-lite", "mctc"]),
        ),
        ("tb-cli", BTreeSet::from(["mctc", "stda", "tb"])),
    ]
    .into_iter()
    .collect();

    let mut actual = BTreeMap::new();
    for (name, manifest_path) in packages {
        let manifest = fs::read_to_string(root.join(manifest_path))
            .unwrap_or_else(|error| panic!("read {manifest_path}: {error}"));
        actual.insert(name, production_internal_dependencies(&manifest, &internal));
    }
    assert_eq!(
        actual, expected,
        "workspace production dependency graph changed"
    );
}

fn production_internal_dependencies<'a>(
    manifest: &str,
    internal: &'a [&str],
) -> std::collections::BTreeSet<&'a str> {
    let mut dependencies = std::collections::BTreeSet::new();
    let mut in_dependencies = false;
    for raw_line in manifest.lines() {
        let line = raw_line.split('#').next().unwrap_or("").trim();
        if line.starts_with('[') && line.ends_with(']') {
            in_dependencies = line == "[dependencies]";
            continue;
        }
        if !in_dependencies || line.is_empty() {
            continue;
        }
        for &name in internal {
            let direct = format!("{name} =");
            let inherited = format!("{name}.workspace =");
            if line.starts_with(&direct) || line.starts_with(&inherited) {
                dependencies.insert(name);
            }
        }
    }
    dependencies
}

#[test]
fn workspace_packages_declare_enforced_lint_policy() {
    let root = workspace_root();
    let workspace = fs::read_to_string(root.join("Cargo.toml")).expect("read workspace manifest");
    assert!(workspace.contains("[workspace.lints.clippy]"));
    assert!(workspace.contains("[workspace.lints.rustdoc]"));
    for rule in [
        "dbg_macro = \"deny\"",
        "todo = \"deny\"",
        "unimplemented = \"deny\"",
        "broken_intra_doc_links = \"deny\"",
        "private_intra_doc_links = \"deny\"",
    ] {
        assert!(
            workspace.contains(rule),
            "workspace is missing lint rule {rule}"
        );
    }

    for manifest_path in [
        "app/Cargo.toml",
        "crates/algebra/Cargo.toml",
        "crates/dftd4/Cargo.toml",
        "crates/revd4/Cargo.toml",
        "crates/mctc/Cargo.toml",
        "crates/stda/Cargo.toml",
        "crates/tb/Cargo.toml",
    ] {
        let manifest = fs::read_to_string(root.join(manifest_path))
            .unwrap_or_else(|error| panic!("read {manifest_path}: {error}"));
        assert!(
            manifest.contains("[lints]\nworkspace = true"),
            "{manifest_path} does not inherit workspace lints"
        );
    }

    let hdf5 = fs::read_to_string(root.join("crates/hdf5-lite/Cargo.toml"))
        .expect("read hdf5-lite manifest");
    for rule in [
        "dbg_macro = \"deny\"",
        "todo = \"deny\"",
        "unimplemented = \"deny\"",
        "too_many_arguments = \"allow\"",
        "needless_range_loop = \"allow\"",
    ] {
        assert!(hdf5.contains(rule), "hdf5-lite is missing lint rule {rule}");
    }

    let algebra_root = root.join("crates/algebra/src");
    let mut exceptions = Vec::new();
    visit_rust_files(&algebra_root, &mut |path, source| {
        for (index, _) in source.match_indices("#[allow(clippy::mut_from_ref)]") {
            exceptions.push(format!("{}:{index}", path.display()));
        }
    });
    assert_eq!(
        exceptions.len(),
        1,
        "unexpected mut_from_ref lint exceptions"
    );
    assert!(exceptions[0].contains("lapack/dlatrd.rs"));
}

#[test]
fn supported_public_facade_and_governance_are_documented() {
    let root = workspace_root();
    let lib = fs::read_to_string(root.join("crates/tb/src/lib.rs")).expect("read tb crate root");
    let overview = fs::read_to_string(root.join("crates/tb/src/overview.md"))
        .expect("read generated tb crate overview");
    let results = fs::read_to_string(root.join("crates/tb/src/xtb/result.rs"))
        .expect("read operation result owner");
    let dispatch = fs::read_to_string(root.join("crates/tb/src/xtb/dispatch.rs"))
        .expect("read concrete method dispatch");
    let properties = fs::read_to_string(root.join("crates/tb/src/properties.rs"))
        .expect("read documented property facade");
    let error = fs::read_to_string(root.join("crates/tb/src/error.rs"))
        .expect("read documented error facade");
    let context = fs::read_to_string(root.join("crates/tb/src/context/context.rs"))
        .expect("read documented Context owner");
    let diagnostics = fs::read_to_string(root.join("crates/tb/src/diagnostics.rs"))
        .expect("read documented TraceSink owner");
    let xtb = fs::read_to_string(root.join("crates/tb/src/xtb/mod.rs")).expect("read xTB root");
    let gfn2 = fs::read_to_string(root.join("crates/tb/src/xtb/gfn2/calculation.rs"))
        .expect("read concrete GFN2 session");
    let gxtb = fs::read_to_string(root.join("crates/tb/src/xtb/gxtb/calculation.rs"))
        .expect("read concrete g-xTB session");
    let architecture =
        fs::read_to_string(root.join("docs/architecture.md")).expect("read architecture guide");
    let ci = fs::read_to_string(root.join(".github/workflows/ci.yml")).expect("read CI workflow");

    assert!(lib.contains("#![doc = include_str!(\"overview.md\")]"));
    assert!(overview.contains("## Supported public facade"));
    assert!(overview.contains("## Dependency direction"));
    assert!(overview.contains("## Generated documentation contract"));
    for (owner, source) in [
        ("operation results", &results),
        ("properties", &properties),
        ("error", &error),
        ("Context", &context),
        ("TraceSink", &diagnostics),
    ] {
        assert!(
            source.contains("#![deny(missing_docs)]"),
            "supported facade owner {owner} does not deny missing documentation"
        );
    }
    assert!(!root.join("crates/tb/src/calculator.rs").exists());
    assert!(!lib.contains("mod calculator;"));
    for retired in ["calculation", "method", "api", "results", "wavefunction"] {
        assert!(!lib.contains(&format!("pub mod {retired};")));
    }
    assert!(dispatch.contains("pub enum XtbModel"));
    assert!(dispatch.contains("pub enum XtbCalculation"));
    for (source, name) in [(&gfn2, "Gfn2Calculation"), (&gxtb, "GxtbCalculation")] {
        assert!(source.contains(&format!("pub struct {name}")));
        assert!(source.contains("pub fn energy("));
        assert!(source.contains("pub fn gradient("));
        assert!(source.contains("pub fn replace_state("));
        assert!(!source.contains("Box<dyn Calculator>"));
        assert!(!source.contains("structure: Structure,\n    state:"));
    }
    assert!(!dispatch.contains("std::any::Any"));
    assert!(!xtb.contains("GxtbOneElectronResponseReplay"));

    for required in [
        "## Package dependency graph",
        "## Module ownership",
        "## Testing tiers",
        "## Lint policy",
        "## Vendor integrity",
        "## Architecture audit",
        "## Governed Rustdoc publication",
        "Gfn2Calculation",
        "GxtbCalculation",
        "tb::audit",
        "rustdoc-public",
        "rustdoc-all-features",
        "rustdoc-private",
    ] {
        assert!(
            architecture.contains(required),
            "architecture guide is missing {required:?}"
        );
    }
    for required in [
        "cargo +nightly clippy --workspace --all-targets",
        "cargo +nightly check --workspace --all-features --lib --bins --examples",
        "cargo +nightly doc --workspace --no-deps --locked --offline",
        "cargo +nightly doc --workspace --all-features --no-deps --locked --offline",
        "cargo +nightly doc -p tb --all-features --document-private-items --no-deps --locked --offline",
        "RUSTDOCFLAGS: -D warnings",
        "cargo +nightly test --workspace --doc --locked --offline",
        "cargo +nightly run -p architecture-audit --locked --offline -- --check",
        "cargo +nightly test --workspace --locked --offline",
        "gxtb_molecule_charge_parity",
        "gxtb_periodic_workflows",
        "gxtb_aes_per_term_gradient_parity",
    ] {
        assert!(
            ci.contains(required),
            "CI is missing governed command {required:?}"
        );
    }
}

#[test]
fn vendored_packages_match_recorded_checksums() {
    let root = workspace_root();
    let vendor = root.join("vendor");
    let mut checksum_files = Vec::new();
    collect_files_named(&vendor, ".cargo-checksum.json", &mut checksum_files);
    assert!(
        checksum_files.len() >= 70,
        "unexpectedly small vendored package set: {}",
        checksum_files.len()
    );

    let mut verified = 0usize;
    let mut failures = Vec::new();
    for checksum_path in checksum_files {
        let package_root = checksum_path.parent().expect("checksum has package parent");
        let payload: serde_json::Value = serde_json::from_str(
            &fs::read_to_string(&checksum_path).expect("read vendor checksum manifest"),
        )
        .expect("parse vendor checksum manifest");
        let files = payload["files"]
            .as_object()
            .expect("vendor checksum manifest has files object");
        for (relative, expected_value) in files {
            let expected = expected_value
                .as_str()
                .expect("vendor checksum is a string");
            let path = package_root.join(relative);
            if !path.is_file() {
                failures.push(format!("{} is missing", path.display()));
                continue;
            }
            let bytes = fs::read(&path).expect("read vendored source");
            let actual = Sha256::digest(&bytes)
                .iter()
                .map(|byte| format!("{byte:02x}"))
                .collect::<String>();
            if actual != expected {
                failures.push(format!(
                    "{} hash {actual} != recorded {expected}",
                    path.display()
                ));
            }
            verified += 1;
        }
    }
    assert!(verified >= 3_000, "verified only {verified} vendored files");
    assert!(
        failures.is_empty(),
        "vendored source integrity failures:\n{}",
        failures.join("\n")
    );

    let gitignore = fs::read_to_string(root.join(".gitignore")).expect("read gitignore");
    assert!(gitignore.contains("!vendor/**/src/target/"));
    assert!(gitignore.contains("!vendor/**/src/target/**"));
}

fn collect_files_named(directory: &Path, name: &str, destination: &mut Vec<PathBuf>) {
    if !directory.exists() {
        return;
    }
    for entry in fs::read_dir(directory).expect("read directory") {
        let path = entry.expect("read directory entry").path();
        if path.is_dir() {
            collect_files_named(&path, name, destination);
        } else if path.file_name().and_then(|value| value.to_str()) == Some(name) {
            destination.push(path);
        }
    }
}
