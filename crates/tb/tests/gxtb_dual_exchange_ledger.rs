#![cfg_attr(feature = "gxtb-audit", allow(unused_imports, dead_code))]
#![cfg(feature = "gxtb-audit")]

//! Dual exchange ownership ledger contracts.
//!
//! Keeps paper MFX+OFX and released KFOCK exclusive, and documents SO₂ fixture
//! availability for fixed-density residual ranking.

use mctc::env::Real;
use mctc::io::{read_structure, CoordinateUnit, Element, Structure};
use nalgebra::Point3;
use ndarray::{Array1, Array2};
use std::path::PathBuf;
use tb::audit::binary::exchange::{
    gxtb_kfock_global_upstream_element_shell_source_producer_rules,
    gxtb_kfock_parameter_table_from_element_shell_rules, gxtb_kfock_recover_parameter_table,
};
use tb::audit::exchange_recovery::{
    gxtb_apply_exchange_sources_to_fock, gxtb_apply_exchange_sources_to_spin_fock,
    gxtb_atom_hadamard_add, gxtb_get_kfock_spin_scale, gxtb_kfock_default_parameter_table,
    gxtb_kfock_invariant_product_source_from_shell_charges,
    gxtb_kfock_parameter_table_from_ao_gamma, gxtb_kfock_product_source_from_parameter_table,
    gxtb_kfock_product_sources, gxtb_onsite_exchange_cache_from_shell_charges,
    gxtb_onsite_fx_onecenter_tensor_hadamard_add, gxtb_onsite_ri_hadamard_add,
    gxtb_onsite_rotational_shell_scales, gxtb_shell_hadamard_add, GxtbExchangeOwner,
    GxtbExchangeTermWeights, GxtbKfockDenseFock, GxtbKfockLocalCorrectionScales,
    GxtbKfockOnecenterSource, GxtbKfockRuntimeStatus, GxtbMfxDenseFock, GxtbMfxOfxDenseFock,
    GxtbOfxDenseFock,
};
use tb::xtb::gxtb::spin::{gxtb_spin_channel, GxtbSpinPolarization};
use tb::xtb::GxtbModel;
use tb::xtb::{Gxtb, ScfOptions};

fn fixture_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/gxtb")
}

fn so2_structure() -> Structure {
    Structure::new(
        vec![Element::Sulfur, Element::Oxygen, Element::Oxygen],
        vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(1.235975841, 0.0, 0.720799806),
            Point3::new(-1.235975841, 0.0, 0.720799806),
        ],
    )
    .unwrap()
}

fn product_sources_from_x86_transcript(name: &str, nao: usize) -> Vec<Array2<Real>> {
    let transcript = std::fs::read_to_string(
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .join(format!(
                "var/gxtb_recovery/o6_exchange_scalar_cache/o6_4_{name}_product_source.gdb.txt"
            )),
    )
    .unwrap_or_else(|err| panic!("read {name} O6.4 product-source transcript: {err}"));
    let mut matrices = Vec::new();
    for body in transcript.split("PRODUCT_SOURCE_HANDOFF\n").skip(1) {
        let mut values = Vec::with_capacity(nao * nao);
        let mut data_started = false;
        for line in body.lines() {
            if !line.starts_with("0x") {
                if data_started && !values.is_empty() {
                    break;
                }
                continue;
            }
            let Some((_, payload)) = line.split_once(':') else {
                continue;
            };
            let fields = payload.split_whitespace().collect::<Vec<_>>();
            if !data_started && fields.iter().all(|field| field.starts_with("0x")) {
                continue;
            }
            data_started = true;
            for field in fields {
                if values.len() == nao * nao {
                    break;
                }
                values.push(
                    field
                        .parse::<Real>()
                        .unwrap_or_else(|_| panic!("parse {name} product-source value {field}")),
                );
            }
            if values.len() == nao * nao {
                break;
            }
        }
        assert_eq!(values.len(), nao * nao, "{name} product-source extent");
        matrices.push(Array2::from_shape_fn((nao, nao), |(row, col)| {
            values[row + nao * col]
        }));
    }
    assert!(
        !matrices.is_empty(),
        "{name} transcript has no product sources"
    );
    matrices
}

fn matrix_after_x86_marker(path: &str, marker: &str, nao: usize) -> Array2<Real> {
    let transcript = std::fs::read_to_string(
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .join(path),
    )
    .unwrap_or_else(|err| panic!("read {marker} transcript: {err}"));
    let body = transcript
        .split_once(marker)
        .unwrap_or_else(|| panic!("missing {marker} transcript marker"))
        .1;
    let mut values = Vec::with_capacity(nao * nao);
    let mut skipped_descriptor = false;
    for line in body.lines().filter(|line| line.starts_with("0x")) {
        let Some((_, payload)) = line.split_once(':') else {
            continue;
        };
        let fields = payload.split_whitespace().collect::<Vec<_>>();
        if !skipped_descriptor && fields.iter().all(|field| field.starts_with("0x")) {
            continue;
        }
        skipped_descriptor = true;
        for field in fields {
            if values.len() == nao * nao {
                break;
            }
            values.push(
                field
                    .parse::<Real>()
                    .unwrap_or_else(|_| panic!("parse {marker} matrix value {field}")),
            );
        }
        if values.len() == nao * nao {
            break;
        }
    }
    assert_eq!(values.len(), nao * nao, "{marker} matrix extent");
    Array2::from_shape_fn((nao, nao), |(row, col)| values[row + nao * col])
}

fn vector_after_x86_marker(path: &str, marker: &str, len: usize) -> Array1<Real> {
    let transcript = std::fs::read_to_string(
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .join(path),
    )
    .unwrap_or_else(|err| panic!("read {marker} transcript: {err}"));
    let body = transcript
        .split_once(marker)
        .unwrap_or_else(|| panic!("missing {marker} transcript marker"))
        .1;
    let mut values = Vec::with_capacity(len);
    for line in body.lines().filter(|line| line.starts_with("0x")) {
        let Some((_, payload)) = line.split_once(':') else {
            continue;
        };
        for field in payload.split_whitespace() {
            if values.len() == len {
                break;
            }
            values.push(
                field
                    .parse::<Real>()
                    .unwrap_or_else(|_| panic!("parse {marker} vector value {field}")),
            );
        }
        if values.len() == len {
            break;
        }
    }
    assert_eq!(values.len(), len, "{marker} vector extent");
    Array1::from_vec(values)
}

#[test]
fn released_and_paper_exchange_owners_are_exclusive() {
    let released = GxtbExchangeTermWeights::production_defaults();
    assert_eq!(
        released.owner().unwrap(),
        Some(GxtbExchangeOwner::CombinedMfxOfx)
    );
    let paper = GxtbExchangeTermWeights::mfx_ofx_only();
    assert_eq!(
        paper.owner().unwrap(),
        Some(GxtbExchangeOwner::SeparateMfxOfx)
    );

    let mixed = GxtbExchangeTermWeights {
        mfx: 1.0,
        ofx: 0.0,
        combined_exchange: 1.0,
        same_center_mfx: 1.0,
        open_shell_same_center_mfx: 1.0,
    };
    assert!(
        mixed.owner().is_err(),
        "mixed paper+released exchange weights must be rejected"
    );
}

#[test]
fn so2_and_sf6_binary_electronic_and_restarts_are_available_for_ledger() {
    for name in ["so2", "sf6", "water", "methane"] {
        let restart = fixture_root().join(name).join("reference/xtbrestart");
        let stdout = fixture_root().join(name).join("reference/stdout.txt");
        assert!(restart.is_file(), "missing {name} restart");
        assert!(stdout.is_file(), "missing {name} stdout");
        let text = std::fs::read_to_string(&stdout).unwrap();
        assert!(
            text.to_ascii_lowercase().contains("electronic energy"),
            "{name} stdout lacks electronic energy"
        );
    }
}

#[test]
fn dual_exchange_constructors_build_for_so2() {
    let structure = so2_structure();
    let model = GxtbModel::from_gxtb_tables(&structure).unwrap();
    let prepared = model
        .prepare_pre_scf_components_with_gxtb_defaults(&structure, 0.0)
        .unwrap();
    let basis = &prepared.h0_basis;
    let released =
        GxtbMfxOfxDenseFock::from_gxtb_tables_with_gxtb_defaults(&structure, basis).unwrap();
    assert_eq!(
        released.term_weights().owner().unwrap(),
        Some(GxtbExchangeOwner::CombinedMfxOfx)
    );

    // Build paper diagnostic owner from the same table-backed MFX/OFX objects.
    let paper = GxtbMfxOfxDenseFock::with_term_weights(
        released.mfx().clone(),
        released.ofx().clone(),
        GxtbExchangeTermWeights::mfx_ofx_only(),
    )
    .unwrap();
    assert_eq!(
        paper.term_weights().owner().unwrap(),
        Some(GxtbExchangeOwner::SeparateMfxOfx)
    );
    assert_eq!(paper.term_weights().combined_exchange, 0.0);
    assert_eq!(paper.term_weights().mfx, 1.0);
    assert_eq!(paper.term_weights().ofx, 1.0);
}

#[test]
fn owner_panel_released_exchange_scalar_cache_matches_production_source() {
    let mut failures = Vec::new();
    for name in ["water", "methane", "so2", "sf6"] {
        let root = fixture_root().join(name);
        let xyz_name = if name == "water" {
            "water.xyz"
        } else if name == "methane" {
            "methane.xyz"
        } else if name == "so2" {
            "so2.xyz"
        } else {
            "sf6.xyz"
        };
        let mut structure = read_structure(&root.join(xyz_name), None, CoordinateUnit::Angstrom)
            .unwrap_or_else(|err| panic!("read {name} structure: {err}"));
        let chain: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(root.join("scalar_writer_chain.json")).unwrap(),
        )
        .unwrap();
        let solve: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(root.join("solve_fock.json")).unwrap())
                .unwrap();
        structure.total_charge = chain["source"]["charge"].as_f64().unwrap_or(0.0);
        structure.num_unpaired = chain["source"]["unpaired"].as_u64().unwrap_or(0) as usize;

        let model = GxtbModel::from_gxtb_tables(&structure)
            .unwrap_or_else(|err| panic!("construct {name} g-xTB model: {err}"));
        let prepared = model
            .prepare_pre_scf_components_with_gxtb_defaults(&structure, structure.total_charge)
            .unwrap_or_else(|err| panic!("prepare {name} g-xTB state: {err}"));
        let basis = &prepared.acp_basis;
        let nao = solve["nao"].as_u64().unwrap() as usize;
        let nspin = solve["nspin"].as_u64().unwrap() as usize;
        assert_eq!(basis.nao(), nao, "{name} AO extent");
        assert_eq!(
            basis.nsh,
            chain["nsh"].as_u64().unwrap() as usize,
            "{name} shell extent"
        );

        let record = &solve["descriptors"][0];
        let density_values = record["density"].as_array().unwrap();
        let density = (0..nspin)
            .map(|spin| {
                Array2::from_shape_fn((nao, nao), |(row, col)| {
                    density_values[spin * nao * nao + col * nao + row]
                        .as_f64()
                        .unwrap()
                })
            })
            .collect::<Vec<_>>();
        let qsh_values = chain["cycles"][0]["qsh"].as_array().unwrap();
        let charge_qsh = Array1::from_iter(
            qsh_values[..basis.nsh]
                .iter()
                .map(|value| value.as_f64().unwrap()),
        );

        let mut exchange =
            GxtbMfxOfxDenseFock::from_gxtb_tables_with_gxtb_defaults(&structure, basis)
                .unwrap_or_else(|err| panic!("construct {name} exchange owner: {err}"));
        let sources = exchange
            .source_generator_for_density_with_shell_charges(
                &structure,
                basis,
                &prepared.scf_integrals.overlap,
                &density,
                nspin,
                Some(charge_qsh.view()),
            )
            .unwrap_or_else(|err| panic!("generate {name} exchange sources: {err}"));

        let expected = chain["cycles"][0]["writers"][6]["vsh_delta"]
            .as_array()
            .unwrap();
        assert_eq!(
            expected.len(),
            basis.nsh * nspin,
            "{name} fixture vsh extent"
        );

        if name == "water" {
            let step = 1.0e-6;
            let mut energy_derivative = Array1::zeros(basis.nsh);
            for shell in 0..basis.nsh {
                let mut plus_qsh = charge_qsh.clone();
                let mut minus_qsh = charge_qsh.clone();
                plus_qsh[shell] += step;
                minus_qsh[shell] -= step;
                let evaluate = |qsh: &Array1<Real>| {
                    let mfx =
                        GxtbMfxDenseFock::from_gxtb_tables_with_gxtb_defaults(&structure, basis)
                            .unwrap();
                    let parameter_table =
                        gxtb_kfock_parameter_table_from_ao_gamma(basis, mfx.gamma()).unwrap();
                    let kfock = GxtbKfockDenseFock::from_gxtb_tables_with_live_shell_charges(
                        &structure, basis,
                    )
                    .unwrap()
                    .with_parameter_table(parameter_table);
                    let mut owner = GxtbMfxOfxDenseFock::with_kfock_runtime(
                        mfx,
                        GxtbOfxDenseFock::from_gxtb_tables_with_gxtb_defaults(&structure, basis)
                            .unwrap(),
                        kfock,
                        GxtbExchangeTermWeights::production_defaults(),
                    )
                    .unwrap();
                    owner
                        .component_energy_for_density_with_shell_charges(
                            &structure,
                            basis,
                            &prepared.scf_integrals.overlap,
                            &density,
                            nspin,
                            Some(qsh.view()),
                        )
                        .unwrap()
                        .total
                };
                energy_derivative[shell] =
                    (evaluate(&plus_qsh) - evaluate(&minus_qsh)) / (2.0 * step);
            }
            let derivative_error = (0..basis.nsh)
                .map(|shell| (energy_derivative[shell] - expected[shell].as_f64().unwrap()).abs())
                .fold(0.0_f64, f64::max);
            let negative_derivative_error = (0..basis.nsh)
                .map(|shell| (-energy_derivative[shell] - expected[shell].as_f64().unwrap()).abs())
                .fold(0.0_f64, f64::max);
            eprintln!(
                "O6.0d {name}: recovered_energy_dqsh={:?} direct_error={derivative_error:.16e} negative_error={negative_derivative_error:.16e}",
                energy_derivative.to_vec()
            );
        }

        let mut max_abs = 0.0_f64;
        let mut worst = (0_usize, 0_usize, 0.0, 0.0);
        for spin in 0..nspin {
            for shell in 0..basis.nsh {
                let wanted = expected[spin * basis.nsh + shell].as_f64().unwrap();
                let actual = sources.vsh_exchange[[shell, spin]];
                let error = (actual - wanted).abs();
                if error > max_abs {
                    max_abs = error;
                    worst = (shell, spin, wanted, actual);
                }
            }
        }
        eprintln!(
            "O6.0d {name}: scalar_cache_max_abs={max_abs:.16e} worst_shell={} spin={} expected={:.16e} actual={:.16e}",
            worst.0, worst.1, worst.2, worst.3
        );
        if max_abs > 1.0e-12 {
            failures.push(format!(
                "{name} shell {} spin {} expected {:.16e} actual {:.16e} max_abs={max_abs:.16e}",
                worst.0, worst.1, worst.2, worst.3
            ));
        }

        let mut scalar_only = sources.clone();
        for matrix in &mut scalar_only.kao_exchange {
            matrix.fill(0.0);
        }
        let mut scalar_fock = (0..nspin)
            .map(|_| Array2::<Real>::zeros((nao, nao)))
            .collect::<Vec<_>>();
        gxtb_apply_exchange_sources_to_fock(
            basis,
            &prepared.scf_integrals.overlap,
            &scalar_only,
            &mut scalar_fock,
            nspin,
        )
        .unwrap_or_else(|err| panic!("lower {name} scalar exchange source: {err}"));

        let mut ao_max_abs = 0.0_f64;
        for spin in 0..nspin {
            for mu in 0..nao {
                let sh_mu = basis.ao2sh[mu];
                for nu in 0..nao {
                    let sh_nu = basis.ao2sh[nu];
                    let expected_mu = expected[spin * basis.nsh + sh_mu].as_f64().unwrap();
                    let expected_nu = expected[spin * basis.nsh + sh_nu].as_f64().unwrap();
                    let wanted = -0.5
                        * prepared.scf_integrals.overlap[[mu, nu]]
                        * (expected_mu + expected_nu);
                    ao_max_abs = ao_max_abs.max((scalar_fock[spin][[mu, nu]] - wanted).abs());
                }
            }
        }
        if ao_max_abs > 1.0e-10 {
            failures.push(format!(
                "{name} scalar exchange AO lowering max_abs={ao_max_abs:.16e}"
            ));
        }

        let direction = Array2::from_shape_fn((nao, nao), |(mu, nu)| {
            1.0e-3 * (mu + nu + 2) as Real / (nao * nao) as Real
        });
        let mut charge_direction = Array1::<Real>::zeros(basis.nsh);
        for mu in 0..nao {
            let shell = basis.ao2sh[mu];
            for nu in 0..nao {
                charge_direction[shell] -=
                    direction[[mu, nu]] * prepared.scf_integrals.overlap[[mu, nu]];
            }
        }
        let source_dual = sources.vsh_exchange.column(0).dot(&charge_direction);
        let ao_dual = (&scalar_fock[0] * &direction).sum();
        let duality_error = (source_dual - ao_dual).abs();
        if duality_error > 1.0e-10 {
            failures.push(format!(
                "{name} scalar exchange source/AO duality error={duality_error:.16e}"
            ));
        }
        eprintln!(
            "O6.3 {name}: source_max_abs={max_abs:.16e} ao_max_abs={ao_max_abs:.16e} duality_error={duality_error:.16e}"
        );
    }
    assert!(
        failures.is_empty(),
        "released exchange scalar cache mismatches:\n{}",
        failures.join("\n")
    );
}

#[test]
fn o6_4_released_product_source_rejects_current_shared_route_candidate() {
    let mut worst_error = 0.0_f64;
    for (name, xyz_name, charge, unpaired) in [
        ("water", "water.xyz", 0.0, 0usize),
        ("methane", "methane.xyz", 0.0, 0),
        ("water_cation", "water.xyz", 1.0, 1),
        ("hydroxyl_radical", "hydroxyl.xyz", 0.0, 1),
        ("so2", "so2.xyz", 0.0, 0),
        ("sf6", "sf6.xyz", 0.0, 0),
    ] {
        let root = fixture_root().join(name);
        let mut structure = read_structure(&root.join(xyz_name), None, CoordinateUnit::Angstrom)
            .unwrap_or_else(|err| panic!("read {name} structure: {err}"));
        structure.total_charge = charge;
        structure.num_unpaired = unpaired;
        let solve: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(root.join("solve_fock.json")).unwrap())
                .unwrap();
        let nao = solve["nao"].as_u64().unwrap() as usize;
        let density_values = solve["descriptors"][0]["density"].as_array().unwrap();
        let nspin = solve["nspin"].as_u64().unwrap() as usize;
        let route_densities = (0..nspin)
            .map(|spin| {
                Array2::from_shape_fn((nao, nao), |(row, col)| {
                    density_values[spin * nao * nao + col * nao + row]
                        .as_f64()
                        .unwrap()
                })
            })
            .collect::<Vec<_>>();

        let model = GxtbModel::from_gxtb_tables(&structure)
            .unwrap_or_else(|err| panic!("construct {name} model: {err}"));
        let prepared = model
            .prepare_pre_scf_components_with_gxtb_defaults(&structure, charge)
            .unwrap_or_else(|err| panic!("prepare {name} model: {err}"));
        let basis = &prepared.acp_basis;
        assert_eq!(basis.nao(), nao, "{name} AO extent");
        let mfx = GxtbMfxDenseFock::from_gxtb_tables_with_gxtb_defaults(&structure, basis)
            .unwrap_or_else(|err| panic!("construct {name} MFX source: {err}"));
        let ofx = GxtbOfxDenseFock::from_gxtb_tables_with_gxtb_defaults(&structure, basis)
            .unwrap_or_else(|err| panic!("construct {name} OFX source: {err}"));
        let parameter_table = gxtb_kfock_parameter_table_from_ao_gamma(basis, mfx.gamma())
            .unwrap_or_else(|err| panic!("lower {name} AO gamma: {err}"));
        let released_sources = product_sources_from_x86_transcript(name, nao);
        assert_eq!(
            released_sources.len(),
            nspin,
            "{name} product-source spin extent"
        );
        for spin in 0..nspin {
            let source_family = gxtb_kfock_product_sources(
                basis,
                route_densities[spin].view(),
                prepared.scf_integrals.overlap.view(),
            )
            .unwrap_or_else(|err| panic!("build {name} spin {spin} source family: {err}"));
            let candidate = gxtb_kfock_product_source_from_parameter_table(
                basis,
                &source_family,
                &parameter_table,
            )
            .unwrap_or_else(|err| panic!("build {name} spin {spin} product source: {err}"));
            let released = &released_sources[spin];
            let max_abs = candidate
                .iter()
                .zip(released.iter())
                .map(|(actual, expected)| (actual - expected).abs())
                .fold(0.0_f64, f64::max);
            worst_error = worst_error.max(max_abs);
            eprintln!(
                "O6.4 {name} spin {spin}: shared_route_product_source_max_abs={max_abs:.16e}"
            );
            assert!(
                max_abs > 1.0e-8,
                "{name} spin {spin} current shared route unexpectedly became selectable"
            );

            for (label, combined) in [
                ("gamma_plus_lambda", mfx.gamma().to_owned() + ofx.lambda()),
                ("gamma_minus_lambda", mfx.gamma().to_owned() - ofx.lambda()),
            ] {
                let combined_table =
                    gxtb_kfock_parameter_table_from_ao_gamma(basis, combined.view())
                        .unwrap_or_else(|err| panic!("lower {name} {label}: {err}"));
                let combined_candidate = gxtb_kfock_product_source_from_parameter_table(
                    basis,
                    &source_family,
                    &combined_table,
                )
                .unwrap_or_else(|err| panic!("build {name} {label} source: {err}"));
                let combined_error = combined_candidate
                    .iter()
                    .zip(released.iter())
                    .map(|(actual, expected)| (actual - expected).abs())
                    .fold(0.0_f64, f64::max);
                eprintln!("O6.4 {name} spin {spin}: {label}_max_abs={combined_error:.16e}");
            }

            if matches!(name, "water" | "water_cation" | "hydroxyl_radical") {
                let historical_table = gxtb_kfock_parameter_table_from_element_shell_rules(
                    &structure,
                    basis,
                    gxtb_kfock_global_upstream_element_shell_source_producer_rules(),
                )
                .unwrap_or_else(|err| panic!("build {name} historical H/O table: {err}"));
                let historical = gxtb_kfock_product_source_from_parameter_table(
                    basis,
                    &source_family,
                    &historical_table,
                )
                .unwrap_or_else(|err| panic!("build {name} historical product source: {err}"));
                let historical_error = historical
                    .iter()
                    .zip(released.iter())
                    .map(|(actual, expected)| (actual - expected).abs())
                    .fold(0.0_f64, f64::max);
                eprintln!(
                    "O6.4 {name} spin {spin}: historical_element_shell_max_abs={historical_error:.16e}"
                );
            }

            let recovered =
                gxtb_kfock_recover_parameter_table(basis, &source_family, released.view())
                    .unwrap_or_else(|err| {
                        panic!("recover {name} spin {spin} diagnostic source table: {err}")
                    });
            let recomposed =
                gxtb_kfock_product_source_from_parameter_table(basis, &source_family, &recovered)
                    .unwrap_or_else(|err| {
                        panic!("recompose {name} spin {spin} diagnostic product source: {err}")
                    });
            let recovery_error = recomposed
                .iter()
                .zip(released.iter())
                .map(|(actual, expected)| (actual - expected).abs())
                .fold(0.0_f64, f64::max);
            let plane_max = |matrix: &Array2<Real>| {
                matrix
                    .iter()
                    .map(|value| value.abs())
                    .fold(0.0_f64, f64::max)
            };
            eprintln!(
                "O6.4 {name} spin {spin}: recovery={recovery_error:.16e} PS={:.16e} halfSPS={:.16e} P={:.16e}",
                plane_max(&recovered.density_overlap_product),
                plane_max(&recovered.half_overlap_density_overlap_product),
                plane_max(&recovered.density),
            );
            assert!(
                recovery_error <= 1.0e-10,
                "{name} spin {spin} released product source is outside the three-plane owner: {recovery_error:.16e}"
            );
        }
    }
    assert!(worst_error > 1.0e-8);
}

#[test]
#[cfg(feature = "slow-tests")]
// Opt-in: O6.4d recovery diagnostic: exhaustive rejected candidates and overlap inversion are not release gates
fn o6_4_eq153_handoff_candidates_are_exhaustive() {
    let mut evaluated_candidates = 0usize;
    let mut matrix_count = 0usize;
    let mut unexpected_passes = Vec::new();
    for (name, xyz_name, charge, unpaired) in [
        ("water", "water.xyz", 0.0, 0usize),
        ("methane", "methane.xyz", 0.0, 0),
        ("water_cation", "water.xyz", 1.0, 1),
        ("hydroxyl_radical", "hydroxyl.xyz", 0.0, 1),
        ("so2", "so2.xyz", 0.0, 0),
        ("sf6", "sf6.xyz", 0.0, 0),
    ] {
        let root = fixture_root().join(name);
        let mut structure = read_structure(&root.join(xyz_name), None, CoordinateUnit::Angstrom)
            .unwrap_or_else(|err| panic!("read {name} structure: {err}"));
        structure.total_charge = charge;
        structure.num_unpaired = unpaired;
        let solve: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(root.join("solve_fock.json")).unwrap())
                .unwrap();
        let nao = solve["nao"].as_u64().unwrap() as usize;
        let nspin = solve["nspin"].as_u64().unwrap() as usize;
        let density_values = solve["descriptors"][0]["density"].as_array().unwrap();

        let model = GxtbModel::from_gxtb_tables(&structure)
            .unwrap_or_else(|err| panic!("construct {name} model: {err}"));
        let prepared = model
            .prepare_pre_scf_components_with_gxtb_defaults(&structure, charge)
            .unwrap_or_else(|err| panic!("prepare {name} model: {err}"));
        let basis = &prepared.acp_basis;
        let overlap = &prepared.scf_integrals.overlap;
        let overlap_inverse = tb::lapack::invert(overlap)
            .unwrap_or_else(|err| panic!("invert {name} overlap: {err}"));
        let mfx = GxtbMfxDenseFock::from_gxtb_tables_with_gxtb_defaults(&structure, basis)
            .unwrap_or_else(|err| panic!("construct {name} MFX source: {err}"));
        let gamma = mfx.gamma();
        let released_sources = product_sources_from_x86_transcript(name, nao);
        assert_eq!(released_sources.len(), nspin, "{name} spin extent");

        for spin in 0..nspin {
            matrix_count += 1;
            let density = Array2::from_shape_fn((nao, nao), |(row, col)| {
                density_values[spin * nao * nao + col * nao + row]
                    .as_f64()
                    .unwrap()
            });
            let sp = overlap.dot(&density);
            let ps = density.dot(overlap);
            let sps = sp.dot(overlap);
            let hadamard = |rhs: &Array2<Real>| gamma.to_owned() * rhs;
            let gamma_p = hadamard(&density);
            let gamma_sp = hadamard(&sp);
            let gamma_ps = hadamard(&ps);
            let gamma_sps = hadamard(&sps);

            // Rendered SI page 77, Eq.153, before the common -1/8 factor:
            // (gamma∘SP)S + gamma∘SPS + S(gamma∘P)S + S((PS)∘gamma).
            let eq153_bracket = gamma_sp.dot(overlap)
                + &gamma_sps
                + overlap.dot(&gamma_p).dot(overlap)
                + overlap.dot(&gamma_ps);
            let eq153_full_handoff_preimage =
                overlap_inverse.dot(&eq153_bracket).dot(&overlap_inverse);
            let eq153_forward_reconstruction =
                overlap.dot(&eq153_full_handoff_preimage).dot(overlap);
            let eq153_forward_residual = eq153_forward_reconstruction
                .iter()
                .zip(eq153_bracket.iter())
                .map(|(actual, expected)| (actual - expected).abs())
                .fold(0.0_f64, f64::max);
            eprintln!(
                "O6.4d {name} spin {spin}: inverse_candidate_forward_residual={eq153_forward_residual:.16e}"
            );

            let candidates = [
                ("gamma_o_P", gamma_p),
                ("gamma_o_SP", gamma_sp.clone()),
                ("gamma_o_PS", gamma_ps.clone()),
                ("gamma_o_SPS", gamma_sps.clone()),
                ("gamma_o_SP_plus_PS", &gamma_sp + &gamma_ps),
                ("gamma_o_SPS_plus_P", &gamma_sps + hadamard(&density)),
                (
                    "gamma_o_SP_plus_PS_plus_SPS_plus_P",
                    &gamma_sp + &gamma_ps + &gamma_sps + hadamard(&density),
                ),
                ("eq153_full_handoff_preimage", eq153_full_handoff_preimage),
            ];
            let released = &released_sources[spin];
            let mut best_label = "";
            let mut best_error = Real::INFINITY;
            for (label, candidate) in candidates {
                evaluated_candidates += 1;
                let max_abs = candidate
                    .iter()
                    .zip(released.iter())
                    .map(|(actual, expected)| (actual - expected).abs())
                    .fold(0.0_f64, f64::max);
                eprintln!("O6.4d {name} spin {spin}: {label}_max_abs={max_abs:.16e}");
                if max_abs < best_error {
                    best_error = max_abs;
                    best_label = label;
                }
            }
            if best_error <= 1.0e-12 {
                unexpected_passes.push(format!(
                    "{name} spin {spin}: {best_label} unexpectedly passed at {best_error:.16e}"
                ));
            }
            assert_eq!(
                best_label, "gamma_o_P",
                "{name} spin {spin}: line-3220 ownership no longer localizes to the rendered Eq.153 third-term source"
            );
            eprintln!(
                "O6.4d {name} spin {spin}: negative_localization best={best_label} best_max_abs={best_error:.16e}"
            );
        }
    }
    assert_eq!(matrix_count, 10, "O6.4d owner/spin matrix count");
    assert_eq!(
        evaluated_candidates, 80,
        "O6.4d must evaluate eight rendered-Eq.153 candidates on all ten matrices"
    );
    assert!(
        unexpected_passes.is_empty(),
        "an unfitted rendered-Eq.153 candidate became selectable; advance directly to O6.4f:\n{}",
        unexpected_passes.join("\n")
    );
}

#[test]
fn o6_4_writer_sequence_is_exact_on_ten_matrices() {
    let mut failures = Vec::new();
    let mut matrix_count = 0usize;
    for (name, xyz_name, charge, unpaired) in [
        ("water", "water.xyz", 0.0, 0usize),
        ("methane", "methane.xyz", 0.0, 0),
        ("water_cation", "water.xyz", 1.0, 1),
        ("hydroxyl_radical", "hydroxyl.xyz", 0.0, 1),
        ("so2", "so2.xyz", 0.0, 0),
        ("sf6", "sf6.xyz", 0.0, 0),
    ] {
        let root = fixture_root().join(name);
        let mut structure = read_structure(&root.join(xyz_name), None, CoordinateUnit::Angstrom)
            .unwrap_or_else(|err| panic!("read {name} structure: {err}"));
        structure.total_charge = charge;
        structure.num_unpaired = unpaired;
        let solve: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(root.join("solve_fock.json")).unwrap())
                .unwrap();
        let nao = solve["nao"].as_u64().unwrap() as usize;
        let nspin = solve["nspin"].as_u64().unwrap() as usize;
        let density_values = solve["descriptors"][0]["density"].as_array().unwrap();

        let model = GxtbModel::from_gxtb_tables(&structure)
            .unwrap_or_else(|err| panic!("construct {name} model: {err}"));
        let prepared = model
            .prepare_pre_scf_components_with_gxtb_defaults(&structure, charge)
            .unwrap_or_else(|err| panic!("prepare {name} model: {err}"));
        let basis = &prepared.acp_basis;
        let mfx = GxtbMfxDenseFock::from_gxtb_tables_with_gxtb_defaults(&structure, basis)
            .unwrap_or_else(|err| panic!("construct {name} MFX source: {err}"));
        let base_table = gxtb_kfock_parameter_table_from_ao_gamma(basis, mfx.gamma())
            .unwrap_or_else(|err| panic!("lower {name} shell scale: {err}"));
        let released_sources = product_sources_from_x86_transcript(name, nao);
        assert_eq!(released_sources.len(), nspin, "{name} spin extent");

        let densities = (0..nspin)
            .map(|spin| {
                Array2::from_shape_fn((nao, nao), |(row, col)| {
                    density_values[spin * nao * nao + col * nao + row]
                        .as_f64()
                        .unwrap()
                })
            })
            .collect::<Vec<_>>();
        let fixed_wfn = model
            .fixed_density_wavefunction_from_density_channels(
                &structure,
                basis,
                &prepared.scf_integrals,
                &densities,
            )
            .unwrap_or_else(|err| panic!("build {name} fixed-density wavefunction: {err}"));
        let get_gons = gxtb_onsite_exchange_cache_from_shell_charges(
            &structure,
            basis,
            fixed_wfn.qsh[0].view(),
        )
        .unwrap_or_else(|err| panic!("build {name} released get_gons fields: {err}"));
        let ri_shell_scales =
            gxtb_onsite_rotational_shell_scales(basis, get_gons.rotational_same_shell_scale.view())
                .unwrap_or_else(|err| panic!("flatten {name} cache+0x290: {err}"));

        for spin in 0..nspin {
            matrix_count += 1;
            let density = &densities[spin];
            let mut shell_stage = Array2::<Real>::zeros((nao, nao));
            gxtb_shell_hadamard_add(
                &mut shell_stage,
                density.view(),
                basis,
                base_table.density.view(),
                1.0,
            )
            .unwrap_or_else(|err| panic!("build {name} spin {spin} shell stage: {err}"));
            let mut onsite_fx_stage = shell_stage.clone();
            gxtb_onsite_fx_onecenter_tensor_hadamard_add(
                &mut onsite_fx_stage,
                density.view(),
                basis,
                get_gons.charge_scaled_lambda.view(),
                0.5,
            )
            .unwrap_or_else(|err| panic!("build {name} spin {spin} onsite-FX stage: {err}"));
            let mut onsite_ri_stage = onsite_fx_stage.clone();
            gxtb_onsite_ri_hadamard_add(
                &mut onsite_ri_stage,
                density.view(),
                basis,
                ri_shell_scales
                    .as_slice()
                    .expect("owned cache+0x290 shell scales are contiguous"),
                -2.0,
            )
            .unwrap_or_else(|err| panic!("build {name} spin {spin} onsite-RI stage: {err}"));

            let released = &released_sources[spin];
            let max_abs = |candidate: &Array2<Real>| {
                candidate
                    .iter()
                    .zip(released.iter())
                    .map(|(actual, expected)| (actual - expected).abs())
                    .fold(0.0_f64, f64::max)
            };
            let shell_error = max_abs(&shell_stage);
            let onsite_fx_error = max_abs(&onsite_fx_stage);
            let onsite_ri_error = max_abs(&onsite_ri_stage);
            eprintln!(
                "O6.4e {name} spin {spin}: shell={shell_error:.16e} onsite_fx={onsite_fx_error:.16e} onsite_ri={onsite_ri_error:.16e}"
            );
            if onsite_ri_error > 1.0e-12 {
                failures.push(format!(
                    "{name} spin {spin}: three-writer product source misses by {onsite_ri_error:.16e}"
                ));
            }
        }
    }
    assert_eq!(matrix_count, 10, "O6.4e owner/spin matrix count");
    assert!(
        failures.is_empty(),
        "released product-source writer replay mismatches:\n{}",
        failures.join("\n")
    );
}

#[test]
fn o6_4_invariant_product_source_matches_released_handoff() {
    let mut failures = Vec::new();
    let mut matrix_count = 0usize;
    for (name, xyz_name, charge, unpaired) in [
        ("water", "water.xyz", 0.0, 0usize),
        ("methane", "methane.xyz", 0.0, 0),
        ("water_cation", "water.xyz", 1.0, 1),
        ("hydroxyl_radical", "hydroxyl.xyz", 0.0, 1),
        ("so2", "so2.xyz", 0.0, 0),
        ("sf6", "sf6.xyz", 0.0, 0),
    ] {
        let root = fixture_root().join(name);
        let mut structure = read_structure(&root.join(xyz_name), None, CoordinateUnit::Angstrom)
            .unwrap_or_else(|err| panic!("read {name} structure: {err}"));
        structure.total_charge = charge;
        structure.num_unpaired = unpaired;
        let solve: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(root.join("solve_fock.json")).unwrap())
                .unwrap();
        let nao = solve["nao"].as_u64().unwrap() as usize;
        let nspin = solve["nspin"].as_u64().unwrap() as usize;
        let density_values = solve["descriptors"][0]["density"].as_array().unwrap();
        let densities = (0..nspin)
            .map(|spin| {
                Array2::from_shape_fn((nao, nao), |(row, col)| {
                    density_values[spin * nao * nao + col * nao + row]
                        .as_f64()
                        .unwrap()
                })
            })
            .collect::<Vec<_>>();

        let model = GxtbModel::from_gxtb_tables(&structure)
            .unwrap_or_else(|err| panic!("construct {name} model: {err}"));
        let prepared = model
            .prepare_pre_scf_components_with_gxtb_defaults(&structure, charge)
            .unwrap_or_else(|err| panic!("prepare {name} model: {err}"));
        let basis = &prepared.acp_basis;
        let fixed_wfn = model
            .fixed_density_wavefunction_from_density_channels(
                &structure,
                basis,
                &prepared.scf_integrals,
                &densities,
            )
            .unwrap_or_else(|err| panic!("build {name} fixed-density wavefunction: {err}"));
        let released_sources = product_sources_from_x86_transcript(name, nao);
        assert_eq!(released_sources.len(), nspin, "{name} spin extent");

        for spin in 0..nspin {
            matrix_count += 1;
            let candidate = gxtb_kfock_invariant_product_source_from_shell_charges(
                &structure,
                basis,
                densities[spin].view(),
                fixed_wfn.qsh[0].view(),
            )
            .unwrap_or_else(|err| panic!("build {name} spin {spin} invariant source: {err}"));
            let max_abs = candidate
                .iter()
                .zip(released_sources[spin].iter())
                .map(|(actual, expected)| (actual - expected).abs())
                .fold(0.0_f64, f64::max);
            eprintln!("O6.4f {name} spin {spin}: invariant_source_max_abs={max_abs:.16e}");
            if max_abs > 1.0e-12 {
                failures.push(format!(
                    "{name} spin {spin}: invariant product source max_abs={max_abs:.16e}"
                ));
            }
        }
    }
    assert_eq!(matrix_count, 10, "O6.4f owner/spin matrix count");
    assert!(
        failures.is_empty(),
        "invariant product-source mismatches:\n{}",
        failures.join("\n")
    );
}

#[test]
fn o6_5b_normal_runtime_has_one_dense_exchange_owner() {
    let root = fixture_root().join("water");
    let structure = read_structure(&root.join("water.xyz"), None, CoordinateUnit::Angstrom)
        .expect("read water structure");
    let model = GxtbModel::from_gxtb_tables(&structure).expect("construct water model");
    let prepared = model
        .prepare_pre_scf_components_with_gxtb_defaults(&structure, 0.0)
        .expect("prepare water model");
    let contribution =
        GxtbMfxOfxDenseFock::from_gxtb_tables_with_gxtb_defaults(&structure, &prepared.acp_basis)
            .expect("construct normal exchange owner");

    assert_eq!(
        contribution.exchange_owner().expect("exchange owner"),
        Some(GxtbExchangeOwner::CombinedMfxOfx)
    );
    assert_eq!(
        contribution.kfock_runtime_status(),
        GxtbKfockRuntimeStatus {
            enabled: true,
            source: Some(GxtbKfockOnecenterSource::LiveShellCharges),
        }
    );
    assert_eq!(
        contribution.term_weights(),
        GxtbExchangeTermWeights {
            mfx: 0.0,
            ofx: 0.0,
            combined_exchange: 1.0,
            same_center_mfx: 1.0,
            open_shell_same_center_mfx: 1.0,
        }
    );
    assert!(contribution.inactive_exchange_terms().is_empty());
}

#[test]
fn o6_5a_runtime_qsh_is_density_bound_spin_shared_and_fresh() {
    let root = fixture_root().join("water_cation");
    let mut structure = read_structure(&root.join("water.xyz"), None, CoordinateUnit::Angstrom)
        .expect("read water-cation structure");
    structure.total_charge = 1.0;
    structure.num_unpaired = 1;
    let solve: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(root.join("solve_fock.json")).unwrap())
            .unwrap();
    let nao = solve["nao"].as_u64().unwrap() as usize;
    let density_values = solve["descriptors"][0]["density"].as_array().unwrap();
    let densities = (0..2)
        .map(|spin| {
            Array2::from_shape_fn((nao, nao), |(row, col)| {
                density_values[spin * nao * nao + col * nao + row]
                    .as_f64()
                    .unwrap()
            })
        })
        .collect::<Vec<_>>();

    let model = GxtbModel::from_gxtb_tables(&structure).expect("construct water-cation model");
    let prepared = model
        .prepare_pre_scf_components_with_gxtb_defaults(&structure, 1.0)
        .expect("prepare water-cation model");
    let basis = &prepared.acp_basis;
    let overlap = &prepared.scf_integrals.overlap;
    let fixed_wfn = model
        .fixed_density_wavefunction_from_density_channels(
            &structure,
            basis,
            &prepared.scf_integrals,
            &densities,
        )
        .expect("reconstruct accepted-density qsh");

    // Independently contract the exact accepted alpha/beta densities with S,
    // then apply the production charge/spin channel transform.
    let mut direct_qsh = vec![Array1::<Real>::zeros(basis.nsh()); 2];
    for spin in 0..2 {
        for iao in 0..nao {
            let shell = fixed_wfn.ao_to_shell[iao];
            for jao in 0..nao {
                direct_qsh[spin][shell] -= densities[spin][[jao, iao]] * overlap[[jao, iao]];
            }
        }
    }
    for shell in 0..basis.nsh() {
        let alpha = direct_qsh[0][shell];
        let beta = direct_qsh[1][shell];
        direct_qsh[0][shell] = alpha + beta + fixed_wfn.n0sh[shell];
        direct_qsh[1][shell] = alpha - beta;
    }
    for channel in 0..2 {
        let error = direct_qsh[channel]
            .iter()
            .zip(fixed_wfn.qsh[channel].iter())
            .map(|(actual, expected)| (actual - expected).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            error <= 1.0e-12,
            "accepted-density qsh channel {channel} mismatch: {error:.16e}"
        );
    }

    // Both spin products consume the same charge qsh, but each keeps its own P.
    let alpha_source = gxtb_kfock_invariant_product_source_from_shell_charges(
        &structure,
        basis,
        densities[0].view(),
        fixed_wfn.qsh[0].view(),
    )
    .expect("build alpha invariant source");
    let beta_source = gxtb_kfock_invariant_product_source_from_shell_charges(
        &structure,
        basis,
        densities[1].view(),
        fixed_wfn.qsh[0].view(),
    )
    .expect("build beta invariant source");
    let spin_separation = alpha_source
        .iter()
        .zip(beta_source.iter())
        .map(|(alpha, beta)| (alpha - beta).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        spin_separation > 1.0e-8,
        "unrestricted product sources collapsed despite distinct alpha/beta densities"
    );

    let mut contribution =
        GxtbMfxOfxDenseFock::from_gxtb_tables_with_gxtb_defaults(&structure, basis)
            .expect("construct normal exchange owner");
    let missing_qsh = contribution
        .source_generator_for_density_with_shell_charges(
            &structure, basis, overlap, &densities, 2, None,
        )
        .expect_err("normal runtime must reject missing charge qsh");
    assert!(
        missing_qsh
            .to_string()
            .contains("charge-channel shell charges"),
        "missing-qsh error lost ownership context: {missing_qsh}"
    );

    let output_qsh1 = contribution
        .source_generator_for_density_with_shell_charges(
            &structure,
            basis,
            overlap,
            &densities,
            2,
            Some(fixed_wfn.qsh[0].view()),
        )
        .expect("evaluate first accepted-density runtime call");
    let changed_densities = vec![&densities[0] * 0.97, &densities[1] * 1.03];
    let changed_wfn = model
        .fixed_density_wavefunction_from_density_channels(
            &structure,
            basis,
            &prepared.scf_integrals,
            &changed_densities,
        )
        .expect("reconstruct changed accepted-density qsh");
    let output_qsh2 = contribution
        .source_generator_for_density_with_shell_charges(
            &structure,
            basis,
            overlap,
            &changed_densities,
            2,
            Some(changed_wfn.qsh[0].view()),
        )
        .expect("evaluate changed accepted-density runtime call");
    let output_qsh1_again = contribution
        .source_generator_for_density_with_shell_charges(
            &structure,
            basis,
            overlap,
            &densities,
            2,
            Some(fixed_wfn.qsh[0].view()),
        )
        .expect("reevaluate first accepted-density runtime call");
    let max_channel_difference = |lhs: &[Array2<Real>], rhs: &[Array2<Real>]| {
        lhs.iter()
            .zip(rhs)
            .flat_map(|(lhs, rhs)| lhs.iter().zip(rhs.iter()))
            .map(|(lhs, rhs)| (lhs - rhs).abs())
            .fold(0.0_f64, f64::max)
    };
    assert!(
        max_channel_difference(
            &output_qsh1.combined_exchange,
            &output_qsh2.combined_exchange,
        ) > 1.0e-8,
        "changed accepted density/qsh did not change the runtime output"
    );
    assert!(
        max_channel_difference(
            &output_qsh1.combined_exchange,
            &output_qsh1_again.combined_exchange,
        ) <= 1.0e-12,
        "stale qsh survived between normal-runtime calls"
    );

    // Diagnostics stay directly callable, but normal ownership never selects them.
    let fixed_diagnostic = GxtbKfockDenseFock::from_gxtb_tables(&structure, basis)
        .expect("construct fixed diagnostic");
    fixed_diagnostic
        .evaluate_density_with_nspin(&structure, basis, overlap.view(), densities[0].view(), 2)
        .expect("call fixed diagnostic replay");
    let eq156_diagnostic =
        GxtbKfockDenseFock::from_gxtb_tables_with_dual_density_charge_source(&structure, basis)
            .expect("construct Eq.156 diagnostic");
    eq156_diagnostic
        .evaluate_density_with_nspin(&structure, basis, overlap.view(), densities[0].view(), 2)
        .expect("call Eq.156 diagnostic replay");
    assert_eq!(
        contribution.kfock_runtime_status(),
        GxtbKfockRuntimeStatus {
            enabled: true,
            source: Some(GxtbKfockOnecenterSource::LiveShellCharges),
        }
    );
}

#[test]
fn o6_6_owner_panel_isolated_dense_kfock_matches_released() {
    let mut failures = Vec::new();
    let mut matrix_count = 0usize;
    let mut worst_max_abs = 0.0_f64;
    let mut worst_relative = 0.0_f64;
    for (name, xyz_name, charge, unpaired) in [
        ("water", "water.xyz", 0.0, 0usize),
        ("methane", "methane.xyz", 0.0, 0),
        ("water_cation", "water.xyz", 1.0, 1),
        ("hydroxyl_radical", "hydroxyl.xyz", 0.0, 1),
        ("so2", "so2.xyz", 0.0, 0),
        ("sf6", "sf6.xyz", 0.0, 0),
    ] {
        let root = fixture_root().join(name);
        let mut structure = read_structure(&root.join(xyz_name), None, CoordinateUnit::Angstrom)
            .unwrap_or_else(|err| panic!("read {name} structure: {err}"));
        structure.total_charge = charge;
        structure.num_unpaired = unpaired;
        let solve: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(root.join("solve_fock.json")).unwrap())
                .unwrap();
        let nao = solve["nao"].as_u64().unwrap() as usize;
        let nspin = solve["nspin"].as_u64().unwrap() as usize;
        let density_values = solve["descriptors"][0]["density"].as_array().unwrap();
        let densities = (0..nspin)
            .map(|spin| {
                Array2::from_shape_fn((nao, nao), |(row, col)| {
                    density_values[spin * nao * nao + col * nao + row]
                        .as_f64()
                        .unwrap()
                })
            })
            .collect::<Vec<_>>();

        let model = GxtbModel::from_gxtb_tables(&structure)
            .unwrap_or_else(|err| panic!("construct {name} model: {err}"));
        let prepared = model
            .prepare_pre_scf_components_with_gxtb_defaults(&structure, charge)
            .unwrap_or_else(|err| panic!("prepare {name} model: {err}"));
        let basis = &prepared.acp_basis;
        let fixed_wfn = model
            .fixed_density_wavefunction_from_density_channels(
                &structure,
                basis,
                &prepared.scf_integrals,
                &densities,
            )
            .unwrap_or_else(|err| panic!("build {name} fixed-density wavefunction: {err}"));
        let mut contribution =
            GxtbMfxOfxDenseFock::from_gxtb_tables_with_gxtb_defaults(&structure, basis)
                .unwrap_or_else(|err| panic!("construct {name} normal exchange owner: {err}"));
        let sources = contribution
            .source_generator_for_density_with_shell_charges(
                &structure,
                basis,
                &prepared.scf_integrals.overlap,
                &densities,
                nspin,
                Some(fixed_wfn.qsh[0].view()),
            )
            .unwrap_or_else(|err| panic!("generate {name} exchange source: {err}"));

        for spin in 0..nspin {
            matrix_count += 1;
            let filename = if nspin == 1 {
                "kfock.json".to_string()
            } else {
                format!("kfock_spin{spin}.json")
            };
            let fixture: serde_json::Value =
                serde_json::from_str(&std::fs::read_to_string(root.join(filename)).unwrap())
                    .unwrap();
            let rows = fixture["kfock_delta"].as_array().unwrap();
            let released =
                Array2::from_shape_fn((nao, nao), |(row, col)| rows[row][col].as_f64().unwrap());
            let actual = &sources.combined_exchange[spin];
            let mut max_abs = 0.0_f64;
            let mut symmetry = 0.0_f64;
            let mut delta_norm_sq = 0.0_f64;
            let mut reference_norm_sq = 0.0_f64;
            for row in 0..nao {
                for col in 0..nao {
                    let delta = actual[[row, col]] - released[[row, col]];
                    max_abs = max_abs.max(delta.abs());
                    delta_norm_sq += delta * delta;
                    reference_norm_sq += released[[row, col]] * released[[row, col]];
                    symmetry = symmetry.max((actual[[row, col]] - actual[[col, row]]).abs());
                }
            }
            let relative = delta_norm_sq.sqrt() / reference_norm_sq.sqrt().max(1.0e-30);
            worst_max_abs = worst_max_abs.max(max_abs);
            worst_relative = worst_relative.max(relative);
            if relative > 1.0e-10 || max_abs > 1.0e-10 || symmetry > 1.0e-12 {
                failures.push(format!(
                    "{name} spin {spin}: relative={relative:.16e} max_abs={max_abs:.16e} symmetry={symmetry:.16e}"
                ));
            }
        }
    }
    eprintln!(
        "O6.6 ten-matrix release gate: worst_relative={worst_relative:.16e} worst_max_abs={worst_max_abs:.16e}"
    );
    assert_eq!(matrix_count, 10, "O6.6 owner/spin matrix count");
    assert!(
        failures.is_empty(),
        "isolated dense KFOCK mismatches:\n{}",
        failures.join("\n")
    );
}

#[test]
fn o6_7_owner_panel_exchange_assembly_matches_released() {
    let mut failures = Vec::new();
    let mut matrix_count = 0usize;
    let mut worst_binary_assembly = 0.0_f64;
    let mut worst_production_recomposition = 0.0_f64;
    let mut worst_production_dense_delta = 0.0_f64;
    for (name, xyz_name, charge, unpaired) in [
        ("water", "water.xyz", 0.0, 0usize),
        ("methane", "methane.xyz", 0.0, 0),
        ("water_cation", "water.xyz", 1.0, 1),
        ("hydroxyl_radical", "hydroxyl.xyz", 0.0, 1),
        ("so2", "so2.xyz", 0.0, 0),
        ("sf6", "sf6.xyz", 0.0, 0),
    ] {
        let root = fixture_root().join(name);
        let mut structure = read_structure(&root.join(xyz_name), None, CoordinateUnit::Angstrom)
            .unwrap_or_else(|err| panic!("read {name} structure: {err}"));
        structure.total_charge = charge;
        structure.num_unpaired = unpaired;
        let solve: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(root.join("solve_fock.json")).unwrap())
                .unwrap();
        let nao = solve["nao"].as_u64().unwrap() as usize;
        let nspin = solve["nspin"].as_u64().unwrap() as usize;
        let density_values = solve["descriptors"][0]["density"].as_array().unwrap();
        let densities = (0..nspin)
            .map(|spin| {
                Array2::from_shape_fn((nao, nao), |(row, col)| {
                    density_values[spin * nao * nao + col * nao + row]
                        .as_f64()
                        .unwrap()
                })
            })
            .collect::<Vec<_>>();
        let model = GxtbModel::from_gxtb_tables(&structure).unwrap();
        let prepared = model
            .prepare_pre_scf_components_with_gxtb_defaults(&structure, charge)
            .unwrap();
        let wfn = model
            .fixed_density_wavefunction_from_density_channels(
                &structure,
                &prepared.acp_basis,
                &prepared.scf_integrals,
                &densities,
            )
            .unwrap();
        let calc = Gxtb::default().prepare(structure.clone()).unwrap();
        let ledger = calc
            .fixed_density_full_ledger(&wfn, &ScfOptions::default())
            .unwrap();
        let production_final = ledger.matrices.hamiltonian.as_ref().unwrap();
        let mut exchange = GxtbMfxOfxDenseFock::from_gxtb_tables_with_gxtb_defaults(
            &structure,
            &prepared.acp_basis,
        )
        .unwrap();
        let exchange_sources = exchange
            .source_generator_for_density_with_shell_charges(
                &structure,
                &prepared.acp_basis,
                &prepared.scf_integrals.overlap,
                &densities,
                nspin,
                Some(wfn.qsh[0].view()),
            )
            .unwrap();
        let mut production_exchange = (0..nspin)
            .map(|_| Array2::<Real>::zeros((nao, nao)))
            .collect::<Vec<_>>();
        gxtb_apply_exchange_sources_to_spin_fock(
            &prepared.acp_basis,
            &prepared.scf_integrals.overlap,
            &exchange_sources,
            &mut production_exchange,
            nspin,
        )
        .unwrap();

        for spin in 0..nspin {
            matrix_count += 1;
            let filename = if nspin == 1 {
                "kfock.json".to_string()
            } else {
                format!("kfock_spin{spin}.json")
            };
            let fixture: serde_json::Value =
                serde_json::from_str(&std::fs::read_to_string(root.join(filename)).unwrap())
                    .unwrap();
            let binary_pre = Array2::from_shape_fn((nao, nao), |(row, col)| {
                fixture["pre_exchange_fock"][row][col].as_f64().unwrap()
            });
            let binary_final = Array2::from_shape_fn((nao, nao), |(row, col)| {
                fixture["final_solve_fock"][row][col].as_f64().unwrap()
            });
            let kfock = &exchange_sources.combined_exchange[spin];
            let binary_recomposed = &binary_pre + kfock;
            let production_recomposed =
                &ledger.fock_before_dense_exchange[spin] + &production_exchange[spin];
            let production_dense_delta =
                &production_final[spin] - &ledger.fock_before_dense_exchange[spin];
            let max_abs = |actual: &Array2<Real>, expected: &Array2<Real>| {
                actual
                    .iter()
                    .zip(expected.iter())
                    .map(|(actual, expected)| (actual - expected).abs())
                    .fold(0.0_f64, f64::max)
            };
            let binary_error = max_abs(&binary_recomposed, &binary_final);
            let production_recomposition_error =
                max_abs(&production_recomposed, &production_final[spin]);
            let production_dense_delta_error =
                max_abs(&production_dense_delta, &production_exchange[spin]);
            worst_binary_assembly = worst_binary_assembly.max(binary_error);
            worst_production_recomposition =
                worst_production_recomposition.max(production_recomposition_error);
            worst_production_dense_delta =
                worst_production_dense_delta.max(production_dense_delta_error);
            if binary_error > 1.0e-10
                || production_recomposition_error > 1.0e-12
                || production_dense_delta_error > 1.0e-12
            {
                failures.push(format!(
                    "{name} spin {spin}: binary assembly={binary_error:.16e}; production recomposition={production_recomposition_error:.16e}; production dense delta={production_dense_delta_error:.16e}"
                ));
            }
        }
    }
    eprintln!(
        "O6.7 ten-matrix exchange assembly: binary={worst_binary_assembly:.16e} production_recomposition={worst_production_recomposition:.16e} production_dense_delta={worst_production_dense_delta:.16e}"
    );
    assert_eq!(matrix_count, 10, "O6.7 owner/spin matrix count");
    assert!(
        failures.is_empty(),
        "exchange assembly mismatches:\n{}",
        failures.join("\n")
    );
}

#[test]
#[cfg(feature = "recovery-tests")]
// Opt-in: O6.7 closure gate for the scalar-overlap handoff and final dense exchange owner.
fn o6_7_full_preexchange_dependency_diagnostic() {
    let mut failures = Vec::new();
    let mut matrix_count = 0usize;
    let mut worst_raw_pre_max_abs = 0.0_f64;
    let mut worst_scalar_pre_max_abs = 0.0_f64;
    let mut worst_final_max_abs = 0.0_f64;
    for (name, xyz_name, charge, unpaired) in [
        ("water", "water.xyz", 0.0, 0usize),
        ("methane", "methane.xyz", 0.0, 0),
        ("water_cation", "water.xyz", 1.0, 1),
        ("hydroxyl_radical", "hydroxyl.xyz", 0.0, 1),
        ("so2", "so2.xyz", 0.0, 0),
        ("sf6", "sf6.xyz", 0.0, 0),
    ] {
        let root = fixture_root().join(name);
        let mut structure = read_structure(&root.join(xyz_name), None, CoordinateUnit::Angstrom)
            .unwrap_or_else(|err| panic!("read {name} structure: {err}"));
        structure.total_charge = charge;
        structure.num_unpaired = unpaired;
        let solve: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(root.join("solve_fock.json")).unwrap())
                .unwrap();
        let nao = solve["nao"].as_u64().unwrap() as usize;
        let nspin = solve["nspin"].as_u64().unwrap() as usize;
        let density_values = solve["descriptors"][0]["density"].as_array().unwrap();
        let densities = (0..nspin)
            .map(|spin| {
                Array2::from_shape_fn((nao, nao), |(row, col)| {
                    density_values[spin * nao * nao + col * nao + row]
                        .as_f64()
                        .unwrap()
                })
            })
            .collect::<Vec<_>>();
        let model = GxtbModel::from_gxtb_tables(&structure).unwrap();
        let prepared = model
            .prepare_pre_scf_components_with_gxtb_defaults(&structure, charge)
            .unwrap();
        let wfn = model
            .fixed_density_wavefunction_from_density_channels(
                &structure,
                &prepared.acp_basis,
                &prepared.scf_integrals,
                &densities,
            )
            .unwrap();
        let calc = Gxtb::default().prepare(structure.clone()).unwrap();
        let ledger = calc
            .fixed_density_full_ledger(&wfn, &ScfOptions::default())
            .unwrap();
        let final_fock = ledger.matrices.hamiltonian.as_ref().unwrap();
        if root.join("scalar_writer_chain.json").exists() {
            let chain: serde_json::Value = serde_json::from_str(
                &std::fs::read_to_string(root.join("scalar_writer_chain.json")).unwrap(),
            )
            .unwrap();
            let cycle = &chain["cycles"][0];
            let final_vat = cycle["final_vat"].as_array().unwrap();
            let final_vsh = cycle["final_vsh"].as_array().unwrap();
            let mut vat_error = 0.0_f64;
            let mut vsh_error = 0.0_f64;
            let mut raw_vsh_error = 0.0_f64;
            for spin in 0..nspin {
                for atom in 0..structure.natoms {
                    vat_error = vat_error.max(
                        (ledger.scc_potential.vat[[atom, spin]]
                            - final_vat[spin * structure.natoms + atom].as_f64().unwrap())
                        .abs(),
                    );
                }
                for shell in 0..prepared.acp_basis.nsh {
                    let atom = prepared.acp_basis.sh2at[shell];
                    vsh_error = vsh_error.max(
                        (ledger.scc_potential.vsh[[shell, spin]]
                            - final_vsh[spin * prepared.acp_basis.nsh + shell]
                                .as_f64()
                                .unwrap())
                        .abs(),
                    );
                    raw_vsh_error = raw_vsh_error.max(
                        (ledger.scc_potential.vsh[[shell, spin]]
                            - ledger.scc_potential.vat[[atom, spin]]
                            - final_vsh[spin * prepared.acp_basis.nsh + shell]
                                .as_f64()
                                .unwrap())
                        .abs(),
                    );
                }
            }
            eprintln!(
                "O6.7 scalar boundary {name}: vat_max_abs={vat_error:.16e} prepared_vsh_max_abs={vsh_error:.16e} raw_vsh_max_abs={raw_vsh_error:.16e}"
            );
        }
        let mut exchange = GxtbMfxOfxDenseFock::from_gxtb_tables_with_gxtb_defaults(
            &structure,
            &prepared.acp_basis,
        )
        .unwrap();
        let exchange_sources = exchange
            .source_generator_for_density_with_shell_charges(
                &structure,
                &prepared.acp_basis,
                &prepared.scf_integrals.overlap,
                &densities,
                nspin,
                Some(wfn.qsh[0].view()),
            )
            .unwrap();

        for spin in 0..nspin {
            matrix_count += 1;
            let filename = if nspin == 1 {
                "kfock.json".to_string()
            } else {
                format!("kfock_spin{spin}.json")
            };
            let fixture: serde_json::Value =
                serde_json::from_str(&std::fs::read_to_string(root.join(filename)).unwrap())
                    .unwrap();
            let binary_pre = Array2::from_shape_fn((nao, nao), |(row, col)| {
                fixture["pre_exchange_fock"][row][col].as_f64().unwrap()
            });
            let binary_final = Array2::from_shape_fn((nao, nao), |(row, col)| {
                fixture["final_solve_fock"][row][col].as_f64().unwrap()
            });
            let metrics = |actual: &Array2<Real>, expected: &Array2<Real>| {
                let mut max_abs = 0.0_f64;
                let mut delta_norm_sq = 0.0_f64;
                let mut reference_norm_sq = 0.0_f64;
                for (actual, expected) in actual.iter().zip(expected.iter()) {
                    let delta = actual - expected;
                    max_abs = max_abs.max(delta.abs());
                    delta_norm_sq += delta * delta;
                    reference_norm_sq += expected * expected;
                }
                (
                    max_abs,
                    delta_norm_sq.sqrt() / reference_norm_sq.sqrt().max(1.0e-30),
                )
            };
            let (pre_max_abs, pre_relative) =
                metrics(&ledger.fock_before_dense_exchange[spin], &binary_pre);
            let (final_max_abs, final_relative) = metrics(&final_fock[spin], &binary_final);
            let mut scalar_candidate = ledger.fock_before_dense_exchange[spin].clone();
            for mu in 0..nao {
                let sh_mu = prepared.acp_basis.ao2sh[mu];
                for nu in 0..nao {
                    let sh_nu = prepared.acp_basis.ao2sh[nu];
                    scalar_candidate[[mu, nu]] -= 0.5
                        * prepared.scf_integrals.overlap[[mu, nu]]
                        * (exchange_sources.vsh_exchange[[sh_mu, 0]]
                            + exchange_sources.vsh_exchange[[sh_nu, 0]]);
                }
            }
            let (scalar_candidate_max_abs, scalar_candidate_relative) =
                metrics(&scalar_candidate, &binary_pre);
            eprintln!(
                "O6.7 RED {name} spin {spin}: pre max={pre_max_abs:.16e} rel={pre_relative:.16e}; plus_scalar max={scalar_candidate_max_abs:.16e} rel={scalar_candidate_relative:.16e}"
            );
            worst_raw_pre_max_abs = worst_raw_pre_max_abs.max(pre_max_abs);
            worst_scalar_pre_max_abs = worst_scalar_pre_max_abs.max(scalar_candidate_max_abs);
            worst_final_max_abs = worst_final_max_abs.max(final_max_abs);
            if scalar_candidate_max_abs > 1.0e-10
                || scalar_candidate_relative > 1.0e-10
                || final_max_abs > 1.0e-10
                || final_relative > 1.0e-10
            {
                failures.push(format!(
                    "{name} spin {spin}: raw pre max={pre_max_abs:.16e} rel={pre_relative:.16e}; scalar-complete pre max={scalar_candidate_max_abs:.16e} rel={scalar_candidate_relative:.16e}; final max={final_max_abs:.16e} rel={final_relative:.16e}"
                ));
            }
        }
    }
    eprintln!(
        "O6.7 ten-matrix assembly gate: worst_raw_pre_max_abs={worst_raw_pre_max_abs:.16e} worst_scalar_pre_max_abs={worst_scalar_pre_max_abs:.16e} worst_final_max_abs={worst_final_max_abs:.16e}"
    );
    assert_eq!(matrix_count, 10, "O6.7 owner/spin matrix count");
    assert!(
        failures.is_empty(),
        "scalar-complete pre-exchange/final Fock mismatches:\n{}",
        failures.join("\n")
    );
}

#[test]
#[cfg(feature = "binary-audit-tests")]
// Opt-in: O6.6 x86 recovery diagnostic: writer-stage orientation and rejected Eq.153 candidates
fn o6_6_x86_writer_stage_recovery_diagnostic() {
    let mut failures = Vec::new();
    let mut matrix_count = 0usize;
    for (name, xyz_name, charge, unpaired) in [
        ("water", "water.xyz", 0.0, 0usize),
        ("methane", "methane.xyz", 0.0, 0),
        ("water_cation", "water.xyz", 1.0, 1),
        ("hydroxyl_radical", "hydroxyl.xyz", 0.0, 1),
        ("so2", "so2.xyz", 0.0, 0),
        ("sf6", "sf6.xyz", 0.0, 0),
    ] {
        let root = fixture_root().join(name);
        let mut structure = read_structure(&root.join(xyz_name), None, CoordinateUnit::Angstrom)
            .unwrap_or_else(|err| panic!("read {name} structure: {err}"));
        structure.total_charge = charge;
        structure.num_unpaired = unpaired;
        let solve: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(root.join("solve_fock.json")).unwrap())
                .unwrap();
        let nao = solve["nao"].as_u64().unwrap() as usize;
        let nspin = solve["nspin"].as_u64().unwrap() as usize;
        let density_values = solve["descriptors"][0]["density"].as_array().unwrap();
        let densities = (0..nspin)
            .map(|spin| {
                Array2::from_shape_fn((nao, nao), |(row, col)| {
                    density_values[spin * nao * nao + col * nao + row]
                        .as_f64()
                        .unwrap()
                })
            })
            .collect::<Vec<_>>();

        let model = GxtbModel::from_gxtb_tables(&structure)
            .unwrap_or_else(|err| panic!("construct {name} model: {err}"));
        let prepared = model
            .prepare_pre_scf_components_with_gxtb_defaults(&structure, charge)
            .unwrap_or_else(|err| panic!("prepare {name} model: {err}"));
        let basis = &prepared.acp_basis;
        let fixed_wfn = model
            .fixed_density_wavefunction_from_density_channels(
                &structure,
                basis,
                &prepared.scf_integrals,
                &densities,
            )
            .unwrap_or_else(|err| panic!("build {name} fixed-density wavefunction: {err}"));
        let mut contribution =
            GxtbMfxOfxDenseFock::from_gxtb_tables_with_gxtb_defaults(&structure, basis)
                .unwrap_or_else(|err| panic!("construct {name} normal exchange owner: {err}"));
        let sources = contribution
            .source_generator_for_density_with_shell_charges(
                &structure,
                basis,
                &prepared.scf_integrals.overlap,
                &densities,
                nspin,
                Some(fixed_wfn.qsh[0].view()),
            )
            .unwrap_or_else(|err| panic!("generate {name} exchange source: {err}"));

        for spin in 0..nspin {
            matrix_count += 1;
            let filename = if nspin == 1 {
                "kfock.json".to_string()
            } else {
                format!("kfock_spin{spin}.json")
            };
            let fixture: serde_json::Value =
                serde_json::from_str(&std::fs::read_to_string(root.join(filename)).unwrap())
                    .unwrap();
            let rows = fixture["kfock_delta"].as_array().unwrap();
            let released =
                Array2::from_shape_fn((nao, nao), |(row, col)| rows[row][col].as_f64().unwrap());
            let actual = &sources.combined_exchange[spin];
            let assembled_dense_actual = &sources.kao_exchange[spin];
            let density = &densities[spin];
            let sp = prepared.scf_integrals.overlap.dot(density);
            let ps = density.dot(&prepared.scf_integrals.overlap);
            let sps = sp.dot(&prepared.scf_integrals.overlap);
            let c_sp = gxtb_kfock_invariant_product_source_from_shell_charges(
                &structure,
                basis,
                sp.view(),
                fixed_wfn.qsh[0].view(),
            )
            .unwrap_or_else(|err| panic!("build {name} spin {spin} cluster-1 product: {err}"));
            let mut c_sp_with_bo = c_sp.clone();
            let local_correction_scale_fields =
                GxtbKfockLocalCorrectionScales::from_gxtb_tables(&structure, basis)
                    .unwrap_or_else(|err| panic!("build {name} cluster-1 scales: {err}"));
            let parameter_table = gxtb_kfock_default_parameter_table(&structure, basis)
                .unwrap_or_else(|err| panic!("build {name} shell-pair scale table: {err}"));
            let mut cluster1_exact = Array2::<Real>::zeros((nao, nao));
            gxtb_shell_hadamard_add(
                &mut cluster1_exact,
                sp.view(),
                basis,
                parameter_table.density.view(),
                1.0,
            )
            .unwrap_or_else(|err| panic!("replay {name} spin {spin} cluster-1 shell: {err}"));
            gxtb_atom_hadamard_add(
                &mut cluster1_exact,
                sp.view(),
                basis,
                local_correction_scale_fields
                    .atom_bond_order_damping_matrix
                    .view(),
                -4.0,
            )
            .unwrap_or_else(|err| panic!("replay {name} spin {spin} cluster-1 BO: {err}"));
            let get_gons = gxtb_onsite_exchange_cache_from_shell_charges(
                &structure,
                basis,
                fixed_wfn.qsh[0].view(),
            )
            .unwrap_or_else(|err| panic!("build {name} spin {spin} cluster-1 live fields: {err}"));
            gxtb_onsite_fx_onecenter_tensor_hadamard_add(
                &mut cluster1_exact,
                ps.view(),
                basis,
                get_gons.charge_scaled_lambda.view(),
                0.5,
            )
            .unwrap_or_else(|err| panic!("replay {name} spin {spin} cluster-1 onsite-FX: {err}"));
            let cluster1_ri_scales = gxtb_onsite_rotational_shell_scales(
                basis,
                get_gons.rotational_same_shell_scale.view(),
            )
            .unwrap_or_else(|err| panic!("build {name} spin {spin} cluster-1 RI scales: {err}"));
            gxtb_onsite_ri_hadamard_add(
                &mut cluster1_exact,
                ps.view(),
                basis,
                cluster1_ri_scales.as_slice().unwrap(),
                -2.0,
            )
            .unwrap_or_else(|err| panic!("replay {name} spin {spin} cluster-1 onsite-RI: {err}"));
            gxtb_atom_hadamard_add(
                &mut c_sp_with_bo,
                sp.view(),
                basis,
                local_correction_scale_fields
                    .atom_bond_order_damping_matrix
                    .view(),
                -4.0,
            )
            .unwrap_or_else(|err| panic!("apply {name} spin {spin} cluster-1 BO: {err}"));
            let c_sps = gxtb_kfock_invariant_product_source_from_shell_charges(
                &structure,
                basis,
                sps.view(),
                fixed_wfn.qsh[0].view(),
            )
            .unwrap_or_else(|err| panic!("build {name} spin {spin} cluster-2 product: {err}"));
            let c_p = gxtb_kfock_invariant_product_source_from_shell_charges(
                &structure,
                basis,
                density.view(),
                fixed_wfn.qsh[0].view(),
            )
            .unwrap_or_else(|err| panic!("build {name} spin {spin} cluster-3 product: {err}"));
            let c_ps = gxtb_kfock_invariant_product_source_from_shell_charges(
                &structure,
                basis,
                ps.view(),
                fixed_wfn.qsh[0].view(),
            )
            .unwrap_or_else(|err| panic!("build {name} spin {spin} cluster-4 product: {err}"));
            let mut c_ps_with_bo = c_ps.clone();
            gxtb_atom_hadamard_add(
                &mut c_ps_with_bo,
                ps.view(),
                basis,
                local_correction_scale_fields
                    .atom_bond_order_damping_matrix
                    .view(),
                -4.0,
            )
            .unwrap_or_else(|err| {
                panic!("apply {name} spin {spin} transposed cluster-1 BO: {err}")
            });
            let direct_eq153 = (cluster1_exact.dot(&prepared.scf_integrals.overlap)
                + &c_sps
                + prepared
                    .scf_integrals
                    .overlap
                    .dot(&c_p)
                    .dot(&prepared.scf_integrals.overlap)
                + prepared.scf_integrals.overlap.dot(&cluster1_exact.t()))
                * (-0.25 * gxtb_get_kfock_spin_scale(nspin).unwrap());
            let direct_eq153_error = direct_eq153
                .iter()
                .zip(released.iter())
                .map(|(actual, expected)| (actual - expected).abs())
                .fold(0.0_f64, f64::max);
            let spin_scale = gxtb_get_kfock_spin_scale(nspin).unwrap();
            let cluster3_ao = prepared
                .scf_integrals
                .overlap
                .dot(&c_p)
                .dot(&prepared.scf_integrals.overlap);
            let binary_staged = &direct_eq153 + &cluster3_ao * (-0.25 * spin_scale);
            let binary_staged_error = binary_staged
                .iter()
                .zip(released.iter())
                .map(|(actual, expected)| (actual - expected).abs())
                .fold(0.0_f64, f64::max);
            let assembled_dense_error = assembled_dense_actual
                .iter()
                .zip(released.iter())
                .map(|(actual, expected)| (actual - expected).abs())
                .fold(0.0_f64, f64::max);
            if name == "water" && spin == 0 {
                let cluster1_shell_x86 = matrix_after_x86_marker(
                    "var/gxtb_recovery/o6_exchange_scalar_cache/o6_6_water_cluster1_writer_stages.gdb.txt",
                    "O6_6_CLUSTER1_AFTER_SHELL",
                    nao,
                );
                let cluster1_atom_x86 = matrix_after_x86_marker(
                    "var/gxtb_recovery/o6_exchange_scalar_cache/o6_6_water_cluster1_writer_stages.gdb.txt",
                    "O6_6_CLUSTER1_AFTER_ATOM_BO",
                    nao,
                );
                let cluster1_fx_x86 = matrix_after_x86_marker(
                    "var/gxtb_recovery/o6_exchange_scalar_cache/o6_6_water_cluster1_writer_stages.gdb.txt",
                    "O6_6_CLUSTER1_AFTER_ONSITE_FX",
                    nao,
                );
                let cluster1_x86 = matrix_after_x86_marker(
                    "var/gxtb_recovery/o6_exchange_scalar_cache/o6_6_water_cluster12_stages.gdb.txt",
                    "O6_6_CLUSTER1_AFTER_ONSITE_RI",
                    nao,
                );
                let cluster2_x86 = matrix_after_x86_marker(
                    "var/gxtb_recovery/o6_exchange_scalar_cache/o6_6_water_cluster12_stages.gdb.txt",
                    "O6_6_CLUSTER2_AFTER_SHELL",
                    nao,
                );
                let after_dgemm_x86 = matrix_after_x86_marker(
                    "var/gxtb_recovery/o6_exchange_scalar_cache/o6_6_water_blas_accumulation.gdb.txt",
                    "O6_6_AFTER_DGEMM_OUTPUT_CACHE",
                    nao,
                );
                let before_dsymm_x86 = matrix_after_x86_marker(
                    "var/gxtb_recovery/o6_exchange_scalar_cache/o6_6_water_blas_accumulation.gdb.txt",
                    "O6_6_BEFORE_DSYMM_OUTPUT_VAR760",
                    nao,
                );
                let after_dsymm_x86 = matrix_after_x86_marker(
                    "var/gxtb_recovery/o6_exchange_scalar_cache/o6_6_water_blas_accumulation.gdb.txt",
                    "O6_6_AFTER_DSYMM_OUTPUT_VAR760",
                    nao,
                );
                let before_dgemm_x86 = matrix_after_x86_marker(
                    "var/gxtb_recovery/o6_exchange_scalar_cache/o6_6_water_blas_accumulation.gdb.txt",
                    "O6_6_BEFORE_DGEMM_OUTPUT_CACHE",
                    nao,
                );
                let direct_runtime = GxtbKfockDenseFock::from_gxtb_tables_and_shell_charges(
                    &structure,
                    basis,
                    fixed_wfn.qsh[0].view(),
                )
                .unwrap();
                let direct_replay = direct_runtime
                    .evaluate_density_with_nspin(
                        &structure,
                        basis,
                        prepared.scf_integrals.overlap.view(),
                        density.view(),
                        nspin,
                    )
                    .unwrap();
                eprintln!(
                    "O6.6 water source-setup tensor={:?} iStack800 Rust={:?} iStack520 Rust={:?}",
                    direct_runtime
                        .onecenter_shell_tensor()
                        .iter()
                        .take(4)
                        .copied()
                        .collect::<Vec<_>>(),
                    direct_replay
                        .source_stage
                        .onsite_fx_inputs
                        .density_column_source
                        .to_vec(),
                    direct_replay
                        .source_stage
                        .onsite_fx_vectors
                        .onsite_fx_density_column
                        .to_vec()
                );
                let candidate_error = |candidate: &Array2<Real>, expected: &Array2<Real>| {
                    candidate
                        .iter()
                        .zip(expected.iter())
                        .map(|(actual, expected)| (actual - expected).abs())
                        .fold(0.0_f64, f64::max)
                };
                let mut rust_before_dsymm = cluster1_exact.clone();
                tb::audit::exchange_recovery::gxtb_kfock_add_symmetric_onsite_source(
                    &mut rust_before_dsymm,
                    prepared.scf_integrals.overlap.view(),
                    direct_replay
                        .source_stage
                        .onsite_fx_vectors
                        .onsite_fx_density_column
                        .view(),
                )
                .unwrap();
                let dsymm_delta_x86 = &after_dsymm_x86 - &before_dsymm_x86;
                let dgemm_delta_x86 = &after_dgemm_x86 - &before_dgemm_x86;
                let dsymm_left = prepared.scf_integrals.overlap.dot(&c_p);
                let dsymm_right = c_p.dot(&prepared.scf_integrals.overlap);
                let dgemm_left = prepared.scf_integrals.overlap.dot(&after_dsymm_x86);
                let dgemm_right = after_dsymm_x86.dot(&prepared.scf_integrals.overlap);
                let mut cluster1_shell_rust = Array2::<Real>::zeros((nao, nao));
                gxtb_shell_hadamard_add(
                    &mut cluster1_shell_rust,
                    sp.view(),
                    basis,
                    parameter_table.density.view(),
                    1.0,
                )
                .unwrap();
                let mut cluster1_atom_rust = cluster1_shell_rust.clone();
                gxtb_atom_hadamard_add(
                    &mut cluster1_atom_rust,
                    sp.view(),
                    basis,
                    local_correction_scale_fields
                        .atom_bond_order_damping_matrix
                        .view(),
                    -4.0,
                )
                .unwrap();
                let get_gons = gxtb_onsite_exchange_cache_from_shell_charges(
                    &structure,
                    basis,
                    fixed_wfn.qsh[0].view(),
                )
                .unwrap();
                let mut cluster1_fx_rust = cluster1_atom_rust.clone();
                gxtb_onsite_fx_onecenter_tensor_hadamard_add(
                    &mut cluster1_fx_rust,
                    sp.view(),
                    basis,
                    get_gons.charge_scaled_lambda.view(),
                    0.5,
                )
                .unwrap();
                let mut cluster1_fx_transposed_rust = cluster1_atom_rust.clone();
                gxtb_onsite_fx_onecenter_tensor_hadamard_add(
                    &mut cluster1_fx_transposed_rust,
                    ps.view(),
                    basis,
                    get_gons.charge_scaled_lambda.view(),
                    0.5,
                )
                .unwrap();
                let cluster1_ri_scales = gxtb_onsite_rotational_shell_scales(
                    basis,
                    get_gons.rotational_same_shell_scale.view(),
                )
                .unwrap();
                let mut cluster1_ri_rust = cluster1_fx_rust.clone();
                gxtb_onsite_ri_hadamard_add(
                    &mut cluster1_ri_rust,
                    sp.view(),
                    basis,
                    cluster1_ri_scales.as_slice().unwrap(),
                    -2.0,
                )
                .unwrap();
                let mut cluster1_ri_transposed_rust = cluster1_fx_transposed_rust.clone();
                gxtb_onsite_ri_hadamard_add(
                    &mut cluster1_ri_transposed_rust,
                    ps.view(),
                    basis,
                    cluster1_ri_scales.as_slice().unwrap(),
                    -2.0,
                )
                .unwrap();
                eprintln!(
                    "O6.6 water x86 first-boundary: shell={:.16e} shell_plus_BO={:.16e} onsite_FX={:.16e} onsite_FX_transposed={:.16e} onsite_RI={:.16e} onsite_RI_transposed={:.16e} cluster1_exact={:.16e} cluster1_CSP={:.16e} cluster1_CSP_plus_BO={:.16e} cluster1_CPS={:.16e} cluster1_CPS_plus_BO={:.16e} cluster2_CSPS={:.16e} cluster2_half_CSPS={:.16e} before_DSYMM={:.16e} DSYMM_left={:.16e} DSYMM_right={:.16e} DGEMM_left={:.16e} DGEMM_right={:.16e} after_DGEMM={:.16e}",
                    candidate_error(&cluster1_shell_rust, &cluster1_shell_x86),
                    candidate_error(&cluster1_atom_rust, &cluster1_atom_x86),
                    candidate_error(&cluster1_fx_rust, &cluster1_fx_x86),
                    candidate_error(&cluster1_fx_transposed_rust, &cluster1_fx_x86),
                    candidate_error(&cluster1_ri_rust, &cluster1_x86),
                    candidate_error(&cluster1_ri_transposed_rust, &cluster1_x86),
                    candidate_error(&cluster1_exact, &cluster1_x86),
                    candidate_error(&c_sp, &cluster1_x86),
                    candidate_error(&c_sp_with_bo, &cluster1_x86),
                    candidate_error(&c_ps, &cluster1_x86),
                    candidate_error(&c_ps_with_bo, &cluster1_x86),
                    candidate_error(&c_sps, &cluster2_x86),
                    candidate_error(&(&c_sps * 0.5), &cluster2_x86),
                    candidate_error(&rust_before_dsymm, &before_dsymm_x86),
                    candidate_error(&dsymm_left, &dsymm_delta_x86),
                    candidate_error(&dsymm_right, &dsymm_delta_x86),
                    candidate_error(&dgemm_left, &dgemm_delta_x86),
                    candidate_error(&dgemm_right, &dgemm_delta_x86),
                    candidate_error(&direct_replay.dense_exchange_loop_entry, &after_dgemm_x86),
                );
            }
            if name == "so2" && spin == 0 {
                let so2_cluster1_shell = matrix_after_x86_marker(
                    "var/gxtb_recovery/o6_exchange_scalar_cache/o6_6_so2_cluster1_writer_stages.gdb.txt",
                    "O6_6_SO2_CLUSTER1_AFTER_SHELL",
                    nao,
                );
                let so2_cluster1_atom = matrix_after_x86_marker(
                    "var/gxtb_recovery/o6_exchange_scalar_cache/o6_6_so2_cluster1_writer_stages.gdb.txt",
                    "O6_6_SO2_CLUSTER1_AFTER_ATOM_BO",
                    nao,
                );
                let so2_cluster1_fx = matrix_after_x86_marker(
                    "var/gxtb_recovery/o6_exchange_scalar_cache/o6_6_so2_cluster1_writer_stages.gdb.txt",
                    "O6_6_SO2_CLUSTER1_AFTER_ONSITE_FX",
                    nao,
                );
                let so2_cluster1_ri = matrix_after_x86_marker(
                    "var/gxtb_recovery/o6_exchange_scalar_cache/o6_6_so2_cluster1_writer_stages.gdb.txt",
                    "O6_6_SO2_CLUSTER1_AFTER_ONSITE_RI",
                    nao,
                );
                let so2_cluster1 = matrix_after_x86_marker(
                    "var/gxtb_recovery/o6_exchange_scalar_cache/o6_6_so2_first_spin_stages.gdb.txt",
                    "O6_6_SO2_CLUSTER1_AFTER_ONSITE_RI",
                    nao,
                );
                let so2_cluster2 = matrix_after_x86_marker(
                    "var/gxtb_recovery/o6_exchange_scalar_cache/o6_6_so2_first_spin_stages.gdb.txt",
                    "O6_6_SO2_CLUSTER2_AFTER_SHELL",
                    nao,
                );
                let so2_after_dgemm = matrix_after_x86_marker(
                    "var/gxtb_recovery/o6_exchange_scalar_cache/o6_6_so2_first_spin_stages.gdb.txt",
                    "O6_6_SO2_AFTER_DGEMM",
                    nao,
                );
                let so2_before_dsymm = matrix_after_x86_marker(
                    "var/gxtb_recovery/o6_exchange_scalar_cache/o6_6_so2_first_spin_stages.gdb.txt",
                    "O6_6_SO2_BEFORE_DSYMM",
                    nao,
                );
                let so2_i_stack_520 = vector_after_x86_marker(
                    "var/gxtb_recovery/o6_exchange_scalar_cache/o6_6_so2_first_spin_stages.gdb.txt",
                    "O6_6_SO2_ISTACK520",
                    nao,
                );
                let direct_runtime = GxtbKfockDenseFock::from_gxtb_tables_and_shell_charges(
                    &structure,
                    basis,
                    fixed_wfn.qsh[0].view(),
                )
                .unwrap();
                let direct_replay = direct_runtime
                    .evaluate_density_with_nspin(
                        &structure,
                        basis,
                        prepared.scf_integrals.overlap.view(),
                        density.view(),
                        nspin,
                    )
                    .unwrap();
                let candidate_error = |candidate: &Array2<Real>, expected: &Array2<Real>| {
                    candidate
                        .iter()
                        .zip(expected.iter())
                        .map(|(actual, expected)| (actual - expected).abs())
                        .fold(0.0_f64, f64::max)
                };
                let mut cluster1_shell_rust = Array2::<Real>::zeros((nao, nao));
                gxtb_shell_hadamard_add(
                    &mut cluster1_shell_rust,
                    sp.view(),
                    basis,
                    parameter_table.density.view(),
                    1.0,
                )
                .unwrap();
                let mut cluster1_atom_rust = cluster1_shell_rust.clone();
                gxtb_atom_hadamard_add(
                    &mut cluster1_atom_rust,
                    sp.view(),
                    basis,
                    local_correction_scale_fields
                        .atom_bond_order_damping_matrix
                        .view(),
                    -4.0,
                )
                .unwrap();
                let mut cluster1_fx_rust = cluster1_atom_rust.clone();
                gxtb_onsite_fx_onecenter_tensor_hadamard_add(
                    &mut cluster1_fx_rust,
                    ps.view(),
                    basis,
                    get_gons.charge_scaled_lambda.view(),
                    0.5,
                )
                .unwrap();
                let mut cluster1_fx_tensor_t_rust = cluster1_atom_rust.clone();
                gxtb_onsite_fx_onecenter_tensor_hadamard_add(
                    &mut cluster1_fx_tensor_t_rust,
                    ps.view(),
                    basis,
                    get_gons
                        .charge_scaled_lambda
                        .view()
                        .permuted_axes([1, 0, 2]),
                    0.5,
                )
                .unwrap();
                let mut cluster1_ri_rust = cluster1_fx_rust.clone();
                gxtb_onsite_ri_hadamard_add(
                    &mut cluster1_ri_rust,
                    ps.view(),
                    basis,
                    cluster1_ri_scales.as_slice().unwrap(),
                    -2.0,
                )
                .unwrap();
                let mut cluster1_ri_sp_rust = cluster1_fx_rust.clone();
                gxtb_onsite_ri_hadamard_add(
                    &mut cluster1_ri_sp_rust,
                    sp.view(),
                    basis,
                    cluster1_ri_scales.as_slice().unwrap(),
                    -2.0,
                )
                .unwrap();
                let vector_error = direct_replay
                    .source_stage
                    .onsite_fx_vectors
                    .onsite_fx_density_column
                    .iter()
                    .zip(so2_i_stack_520.iter())
                    .map(|(actual, expected)| (actual - expected).abs())
                    .fold(0.0_f64, f64::max);
                let mut rust_before_dsymm = cluster1_exact.clone();
                tb::audit::exchange_recovery::gxtb_kfock_add_symmetric_onsite_source(
                    &mut rust_before_dsymm,
                    prepared.scf_integrals.overlap.view(),
                    direct_replay
                        .source_stage
                        .onsite_fx_vectors
                        .onsite_fx_density_column
                        .view(),
                )
                .unwrap();
                eprintln!(
                    "O6.6 SO2 x86 first-boundary: shell={:.16e} atom={:.16e} fx={:.16e} fx_tensor_t={:.16e} ri_ps={:.16e} ri_sp={:.16e} cluster1={:.16e} cluster2={:.16e} iStack520={vector_error:.16e} before_DSYMM={:.16e} after_DGEMM={:.16e}",
                    candidate_error(&cluster1_shell_rust, &so2_cluster1_shell),
                    candidate_error(&cluster1_atom_rust, &so2_cluster1_atom),
                    candidate_error(&cluster1_fx_rust, &so2_cluster1_fx),
                    candidate_error(&cluster1_fx_tensor_t_rust, &so2_cluster1_fx),
                    candidate_error(&cluster1_ri_rust, &so2_cluster1_ri),
                    candidate_error(&cluster1_ri_sp_rust, &so2_cluster1_ri),
                    candidate_error(&cluster1_exact, &so2_cluster1),
                    candidate_error(&(&c_sps * 0.5), &so2_cluster2),
                    candidate_error(&rust_before_dsymm, &so2_before_dsymm),
                    candidate_error(&direct_replay.dense_exchange_loop_entry, &so2_after_dgemm),
                );
                eprintln!(
                    "O6.6 SO2 iStack520 x86={:?} rust={:?}",
                    so2_i_stack_520.to_vec(),
                    direct_replay
                        .source_stage
                        .onsite_fx_vectors
                        .onsite_fx_density_column
                        .to_vec(),
                );
            }
            let mut max_abs = 0.0_f64;
            let mut symmetry = 0.0_f64;
            let mut delta_norm_sq = 0.0_f64;
            let mut reference_norm_sq = 0.0_f64;
            let mut worst = (0usize, 0usize);
            for row in 0..nao {
                for col in 0..nao {
                    let delta = actual[[row, col]] - released[[row, col]];
                    if delta.abs() > max_abs {
                        max_abs = delta.abs();
                        worst = (row, col);
                    }
                    delta_norm_sq += delta * delta;
                    reference_norm_sq += released[[row, col]] * released[[row, col]];
                    symmetry = symmetry.max((actual[[row, col]] - actual[[col, row]]).abs());
                }
            }
            let relative = delta_norm_sq.sqrt() / reference_norm_sq.sqrt().max(1.0e-30);
            eprintln!(
                "O6.6 {name} spin {spin}: relative={relative:.16e} max_abs={max_abs:.16e} assembled_dense_max_abs={assembled_dense_error:.16e} direct_eq153_max_abs={direct_eq153_error:.16e} binary_staged_max_abs={binary_staged_error:.16e} worst=({},{}) actual={:.16e} released={:.16e} symmetry={symmetry:.16e}",
                worst.0, worst.1, actual[worst], released[worst]
            );
            if relative > 1.0e-10 || max_abs > 1.0e-10 || symmetry > 1.0e-12 {
                failures.push(format!(
                    "{name} spin {spin}: relative={relative:.16e} max_abs={max_abs:.16e} symmetry={symmetry:.16e}"
                ));
            }
        }
    }
    assert_eq!(matrix_count, 10, "O6.6 owner/spin matrix count");
    assert!(
        failures.is_empty(),
        "isolated dense KFOCK mismatches:\n{}",
        failures.join("\n")
    );
}

#[test]
fn o7_1_unrestricted_spin_boundaries_are_o0_bound_complete_and_exact() {
    fn finite_vector(
        value: &serde_json::Value,
        field: &str,
        expected_len: usize,
        owner: &str,
    ) -> Vec<Real> {
        let values = value[field]
            .as_array()
            .unwrap_or_else(|| panic!("{owner}: missing array {field}"));
        assert_eq!(values.len(), expected_len, "{owner}: {field} extent");
        values
            .iter()
            .map(|entry| {
                let number = entry
                    .as_f64()
                    .unwrap_or_else(|| panic!("{owner}: non-numeric {field} entry"));
                assert!(number.is_finite(), "{owner}: non-finite {field} entry");
                number
            })
            .collect()
    }

    for (owner, nat, nsh, nao, charge, restart_hash, xyz_hash) in [
        (
            "water_cation",
            3usize,
            4usize,
            6usize,
            1i64,
            "47dcc7d4f1fc9335a252f35467bc33bb20dce6cbe44162d4f295399a9ad4bfd0",
            "7b36e801f2dec793f586d3a0453bcd002820ecdde7b98906ed9ecb570e082690",
        ),
        (
            "hydroxyl_radical",
            2usize,
            3usize,
            5usize,
            0i64,
            "8ce5b4fa5ddead88f30c558f0f1ef4e799576fb179453b746c75064a85a1176c",
            "497dcd84df56d4d7e98c347ed254199cec99eaba3f5de91a88c1d01e17fbd1ba",
        ),
    ] {
        let root = fixture_root().join(owner);
        let boundary: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(root.join("spin_boundary.json"))
                .unwrap_or_else(|err| panic!("{owner}: read spin_boundary.json: {err}")),
        )
        .unwrap_or_else(|err| panic!("{owner}: parse spin_boundary.json: {err}"));
        let solve: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(root.join("solve_fock.json")).unwrap())
                .unwrap();
        let kfock = [0usize, 1usize].map(|spin| {
            serde_json::from_str::<serde_json::Value>(
                &std::fs::read_to_string(root.join(format!("kfock_spin{spin}.json"))).unwrap(),
            )
            .unwrap()
        });

        assert_eq!(boundary["schema_version"].as_u64(), Some(2));
        assert_eq!(boundary["owner_fixture"].as_str(), Some(owner));
        assert_eq!(boundary["nspin"].as_u64(), Some(2));
        assert_eq!(boundary["nat"].as_u64(), Some(nat as u64));
        assert_eq!(boundary["nsh"].as_u64(), Some(nsh as u64));
        assert_eq!(boundary["nao"].as_u64(), Some(nao as u64));
        assert_eq!(boundary["charge"].as_i64(), Some(charge));
        assert_eq!(boundary["unpaired"].as_u64(), Some(1));
        assert_eq!(
            boundary["source"]["symbol"].as_str(),
            Some("tblite_spin_mp_get_potential_.A")
        );
        assert_eq!(boundary["source"]["call_index"].as_u64(), Some(1));
        assert_eq!(boundary["source"]["address"].as_str(), Some("0x1414db0"));
        for hash_field in [
            "transcript_sha256",
            "baseline_transcript_sha256",
            "mutation_transcript_sha256",
            "conversion_transcript_sha256",
            "tables_transcript_sha256",
            "energy_transcript_sha256",
            "capture_binary_sha256",
        ] {
            assert_eq!(
                boundary["source"][hash_field]
                    .as_str()
                    .unwrap_or_else(|| panic!("{owner}: missing source.{hash_field}"))
                    .len(),
                64,
                "{owner}: source.{hash_field} SHA-256 length"
            );
        }
        assert_eq!(boundary["source_hashes_sha256"]["restart"], restart_hash);
        assert_eq!(boundary["source_hashes_sha256"]["xyz"], xyz_hash);
        assert_eq!(
            boundary["source_hashes_sha256"], solve["source_hashes_sha256"],
            "{owner}: solve/source provenance"
        );
        for spin in 0..2 {
            assert_eq!(
                boundary["accepted_density_sha256"][spin], kfock[spin]["accepted_density_sha256"],
                "{owner}: accepted density spin {spin}"
            );
            assert_eq!(
                boundary["invocation_state_sha256"], kfock[spin]["invocation_state_sha256"],
                "{owner}: invocation state spin {spin}"
            );
        }

        let w0_atoms = boundary["w0_by_atom"]
            .as_array()
            .unwrap_or_else(|| panic!("{owner}: missing w0_by_atom"));
        assert_eq!(w0_atoms.len(), nat, "{owner}: W0 atom count");
        for (atom, record) in w0_atoms.iter().enumerate() {
            let angular = record["shell_angular"]
                .as_array()
                .unwrap_or_else(|| panic!("{owner}: W0 atom {atom} shell angular indices"));
            let shape = record["shape"]
                .as_array()
                .unwrap_or_else(|| panic!("{owner}: W0 atom {atom} shape"));
            assert_eq!(shape.len(), 2, "{owner}: W0 atom {atom} rank");
            let rows = shape[0].as_u64().unwrap() as usize;
            let cols = shape[1].as_u64().unwrap() as usize;
            assert_eq!(rows, angular.len(), "{owner}: W0 atom {atom} rows");
            assert_eq!(cols, angular.len(), "{owner}: W0 atom {atom} cols");
            finite_vector(record, "scaled_values", rows * cols, owner);
            assert_eq!(
                record["table_channels"].as_array().map(Vec::len),
                Some(rows * cols),
                "{owner}: W0 atom {atom} channel extent"
            );
        }

        let qat = finite_vector(&boundary, "qat_entry", nat * 2, owner);
        let qsh = finite_vector(&boundary, "qsh_entry", nsh * 2, owner);
        let vsh_entry = finite_vector(&boundary, "vsh_entry", nsh * 2, owner);
        let vsh_return = finite_vector(&boundary, "vsh_return", nsh * 2, owner);
        let vsh_delta = finite_vector(&boundary, "vsh_delta", nsh * 2, owner);
        let charge_ao = finite_vector(&boundary, "charge_ao_before_conversion", nao * nao, owner);
        let magnet_ao = finite_vector(&boundary, "magnet_ao_before_conversion", nao * nao, owner);
        let alpha_ao = finite_vector(&boundary, "alpha_ao_after_conversion", nao * nao, owner);
        let beta_ao = finite_vector(&boundary, "beta_ao_after_conversion", nao * nao, owner);
        let spin_charge_ao = finite_vector(
            &boundary,
            "spin_charge_ao_before_conversion",
            nao * nao,
            owner,
        );
        let spin_magnet_ao = finite_vector(
            &boundary,
            "spin_magnet_ao_before_conversion",
            nao * nao,
            owner,
        );
        let alpha_delta = finite_vector(&boundary, "alpha_ao_delta", nao * nao, owner);
        let beta_delta = finite_vector(&boundary, "beta_ao_delta", nao * nao, owner);
        for index in 0..vsh_delta.len() {
            assert!(
                (vsh_entry[index] + vsh_delta[index] - vsh_return[index]).abs() <= 1.0e-15,
                "{owner}: vsh writer recomposition index {index}"
            );
        }
        assert!(
            (qat[nat..].iter().sum::<Real>() + 1.0).abs() <= 1.0e-12,
            "{owner}: binary atom magnetization convention must integrate to -1"
        );
        assert!(
            (qsh[nsh..].iter().sum::<Real>() + 1.0).abs() <= 1.0e-12,
            "{owner}: shell magnetization must integrate to -1"
        );
        assert!(spin_charge_ao.iter().all(|value| value.abs() <= 1.0e-15));
        for index in 0..nao * nao {
            assert!((alpha_ao[index] - charge_ao[index] - magnet_ao[index]).abs() <= 1.0e-12);
            assert!((beta_ao[index] - charge_ao[index] + magnet_ao[index]).abs() <= 1.0e-12);
            assert!((alpha_delta[index] - spin_magnet_ao[index]).abs() <= 1.0e-12);
            assert!((beta_delta[index] + spin_magnet_ao[index]).abs() <= 1.0e-12);
        }
        assert!(
            vsh_delta.iter().any(|value| value.abs() > 1.0e-12),
            "{owner}: spin boundary must be non-vacuous"
        );
    }
}

#[test]
fn o7_2_unrestricted_spin_w0_and_shell_potential_match_released() {
    let mut worst_w0 = 0.0_f64;
    let mut worst_potential = 0.0_f64;
    for (owner, xyz_name, charge) in [
        ("water_cation", "water.xyz", 1.0),
        ("hydroxyl_radical", "hydroxyl.xyz", 0.0),
    ] {
        let root = fixture_root().join(owner);
        let mut structure = read_structure(&root.join(xyz_name), None, CoordinateUnit::Angstrom)
            .unwrap_or_else(|err| panic!("read {owner} structure: {err}"));
        structure.total_charge = charge;
        structure.num_unpaired = 1;
        let boundary: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(root.join("spin_boundary.json")).unwrap(),
        )
        .unwrap();
        let model = GxtbModel::from_gxtb_tables(&structure).unwrap();
        let prepared = model
            .prepare_pre_scf_components_with_gxtb_defaults(&structure, charge)
            .unwrap();
        let basis = &prepared.acp_basis;
        assert_eq!(basis.nsh, boundary["nsh"].as_u64().unwrap() as usize);
        let spin = GxtbSpinPolarization::from_gxtb_tables(&structure, basis).unwrap();

        for atom in 0..structure.natoms {
            let record = &boundary["w0_by_atom"][atom];
            assert_eq!(
                record["atomic_number"].as_u64(),
                Some(basis.atomic_numbers[atom] as u64)
            );
            let angular = record["shell_angular"].as_array().unwrap();
            let channels = record["table_channels"].as_array().unwrap();
            let values = record["scaled_values"].as_array().unwrap();
            let wll = spin.atom_wll(atom).unwrap();
            assert_eq!(wll.dim(), (angular.len(), angular.len()));
            for lhs in 0..angular.len() {
                for rhs in 0..angular.len() {
                    let index = lhs * angular.len() + rhs;
                    let lhs_angular = angular[lhs].as_u64().unwrap() as usize;
                    let rhs_angular = angular[rhs].as_u64().unwrap() as usize;
                    assert_eq!(
                        Some(channels[index].as_u64().unwrap() as usize),
                        gxtb_spin_channel(lhs_angular, rhs_angular),
                        "{owner}: W0 channel atom {atom} ({lhs},{rhs})"
                    );
                    worst_w0 =
                        worst_w0.max((wll[[lhs, rhs]] - values[index].as_f64().unwrap()).abs());
                }
            }
        }

        let nsh = basis.nsh;
        let qsh = boundary["qsh_entry"].as_array().unwrap();
        let magnetization = qsh[nsh..]
            .iter()
            .map(|value| value.as_f64().unwrap())
            .collect::<Vec<_>>();
        let actual = spin
            .potential_from_shell_magnetizations(&magnetization)
            .unwrap();
        let delta = boundary["vsh_delta"].as_array().unwrap();
        for shell in 0..nsh {
            assert!(
                delta[shell].as_f64().unwrap().abs() <= 1.0e-15,
                "{owner}: spin writer changed charge vsh shell {shell}"
            );
            worst_potential =
                worst_potential.max((actual[shell] - delta[nsh + shell].as_f64().unwrap()).abs());
        }
    }
    eprintln!(
        "O7.2 unrestricted spin owner panel: worst_w0={worst_w0:.16e} worst_shell_potential={worst_potential:.16e}"
    );
    assert!(worst_w0 <= 1.0e-15, "O7.2 W0 lookup mismatch");
    assert!(worst_potential <= 1.0e-12, "O7.2 shell-potential mismatch");
}

#[test]
fn o7_3_unrestricted_spin_energy_prefactor_and_density_duality_match_released() {
    let mut worst_energy = 0.0_f64;
    let mut worst_duality = 0.0_f64;
    let step = 1.0e-6;
    for (owner, xyz_name, charge) in [
        ("water_cation", "water.xyz", 1.0),
        ("hydroxyl_radical", "hydroxyl.xyz", 0.0),
    ] {
        let root = fixture_root().join(owner);
        let mut structure = read_structure(&root.join(xyz_name), None, CoordinateUnit::Angstrom)
            .unwrap_or_else(|err| panic!("read {owner} structure: {err}"));
        structure.total_charge = charge;
        structure.num_unpaired = 1;
        let boundary: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(root.join("spin_boundary.json")).unwrap(),
        )
        .unwrap();
        let solve: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(root.join("solve_fock.json")).unwrap())
                .unwrap();
        let nao = solve["nao"].as_u64().unwrap() as usize;
        let density_values = solve["descriptors"][0]["density"].as_array().unwrap();
        let densities = (0..2)
            .map(|spin| {
                Array2::from_shape_fn((nao, nao), |(row, col)| {
                    density_values[spin * nao * nao + col * nao + row]
                        .as_f64()
                        .unwrap()
                })
            })
            .collect::<Vec<_>>();
        let released_delta = (0..2)
            .map(|spin| {
                let field = if spin == 0 {
                    "alpha_ao_delta"
                } else {
                    "beta_ao_delta"
                };
                let values = boundary[field].as_array().unwrap();
                Array2::from_shape_fn((nao, nao), |(row, col)| {
                    values[col * nao + row].as_f64().unwrap()
                })
            })
            .collect::<Vec<_>>();
        let model = GxtbModel::from_gxtb_tables(&structure).unwrap();
        let prepared = model
            .prepare_pre_scf_components_with_gxtb_defaults(&structure, charge)
            .unwrap();
        let spin_model =
            GxtbSpinPolarization::from_gxtb_tables(&structure, &prepared.acp_basis).unwrap();
        let energy_for = |trial: &[Array2<Real>]| {
            let wfn = model
                .fixed_density_wavefunction_from_density_channels(
                    &structure,
                    &prepared.acp_basis,
                    &prepared.scf_integrals,
                    trial,
                )
                .unwrap();
            spin_model.energy(&wfn).unwrap()
        };
        let actual_energy = energy_for(&densities);
        let released_energy = boundary["spin_energy_total"].as_f64().unwrap();
        worst_energy = worst_energy.max((actual_energy - released_energy).abs());

        for spin in 0..2 {
            for row in 0..nao {
                for col in row..nao {
                    let mut plus = densities.clone();
                    let mut minus = densities.clone();
                    plus[spin][[row, col]] += step;
                    minus[spin][[row, col]] -= step;
                    if row != col {
                        plus[spin][[col, row]] += step;
                        minus[spin][[col, row]] -= step;
                    }
                    let derivative = (energy_for(&plus) - energy_for(&minus)) / (2.0 * step);
                    let expected = if row == col {
                        released_delta[spin][[row, col]]
                    } else {
                        released_delta[spin][[row, col]] + released_delta[spin][[col, row]]
                    };
                    worst_duality = worst_duality.max((derivative - expected).abs());
                }
            }
        }
    }
    eprintln!(
        "O7.3 unrestricted spin owner panel: worst_energy={worst_energy:.16e} worst_density_duality={worst_duality:.16e}"
    );
    assert!(worst_energy <= 1.0e-12, "O7.3 spin energy mismatch");
    assert!(
        worst_duality <= 1.0e-10,
        "O7.3 spin energy/Fock duality mismatch"
    );
}

#[test]
fn o7_4_unrestricted_runtime_channel_conversion_matches_released_alpha_beta_delta() {
    let mut failures = Vec::new();
    for (owner, xyz_name, charge) in [
        ("water_cation", "water.xyz", 1.0),
        ("hydroxyl_radical", "hydroxyl.xyz", 0.0),
    ] {
        let root = fixture_root().join(owner);
        let mut structure = read_structure(&root.join(xyz_name), None, CoordinateUnit::Angstrom)
            .unwrap_or_else(|err| panic!("read {owner} structure: {err}"));
        structure.total_charge = charge;
        structure.num_unpaired = 1;
        let boundary: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(root.join("spin_boundary.json")).unwrap(),
        )
        .unwrap();
        let solve: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(root.join("solve_fock.json")).unwrap())
                .unwrap();
        let nao = solve["nao"].as_u64().unwrap() as usize;
        let density_values = solve["descriptors"][0]["density"].as_array().unwrap();
        let densities = (0..2)
            .map(|spin| {
                Array2::from_shape_fn((nao, nao), |(row, col)| {
                    density_values[spin * nao * nao + col * nao + row]
                        .as_f64()
                        .unwrap()
                })
            })
            .collect::<Vec<_>>();
        let model = GxtbModel::from_gxtb_tables(&structure).unwrap();
        let prepared = model
            .prepare_pre_scf_components_with_gxtb_defaults(&structure, charge)
            .unwrap();
        let wfn = model
            .fixed_density_wavefunction_from_density_channels(
                &structure,
                &prepared.acp_basis,
                &prepared.scf_integrals,
                &densities,
            )
            .unwrap();
        let mut without_spin = wfn.clone();
        without_spin.qsh[1].fill(0.0);
        without_spin.qat[1].fill(0.0);
        let calc = Gxtb::default().prepare(structure.clone()).unwrap();
        let full = calc
            .fixed_density_electronic_ledger(&wfn, &ScfOptions::default())
            .unwrap();
        let zero = calc
            .fixed_density_electronic_ledger(&without_spin, &ScfOptions::default())
            .unwrap();
        for spin in 0..2 {
            let field = if spin == 0 {
                "alpha_ao_delta"
            } else {
                "beta_ao_delta"
            };
            let released = boundary[field].as_array().unwrap();
            let mut max_abs = 0.0_f64;
            for row in 0..nao {
                for col in 0..nao {
                    let actual = full.fock_before_dense_exchange[spin][[row, col]]
                        - zero.fock_before_dense_exchange[spin][[row, col]];
                    let expected = released[col * nao + row].as_f64().unwrap();
                    max_abs = max_abs.max((actual - expected).abs());
                }
            }
            if max_abs > 1.0e-10 {
                failures.push(format!("{owner} spin {spin}: max_abs={max_abs:.16e}"));
            }
        }
    }
    assert!(
        failures.is_empty(),
        "O7.4 runtime alpha/beta conversion mismatches:\n{}",
        failures.join("\n")
    );
}

#[test]
fn o7_owner_panel_unrestricted_spin_is_exact_and_dual() {
    o7_1_unrestricted_spin_boundaries_are_o0_bound_complete_and_exact();
    o7_2_unrestricted_spin_w0_and_shell_potential_match_released();
    o7_3_unrestricted_spin_energy_prefactor_and_density_duality_match_released();
    o7_4_unrestricted_runtime_channel_conversion_matches_released_alpha_beta_delta();
}
