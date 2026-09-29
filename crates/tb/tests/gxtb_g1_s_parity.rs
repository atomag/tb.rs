//! G1 live SCF-path overlap parity under water geometry / binary export S.
//!
//! Ownership (2026-07):
//! - Geometry: Bohr (Structure internal units); fixture XYZ is Angstrom.
//! - SCF S basis: normal q-vSZP **descriptor** (`acp_basis`), not H0-scaled CGTO.
//! - qeff charge source: closed binary `Eeqbc2025Parameters::gxtb_2025()` table
//!   (not older standalone `ref/g-xtb/parameters/.eeq` / multicharge_2025).
//! - H0-scaled basis remains the EHT/H0 producer only; H0 fixture paths stay green.

use mctc::env::Real;
use mctc::io::{Element, Structure};
use nalgebra::Point3;
use ndarray::Array2;
use std::path::PathBuf;
use tb::scf::build_integral_bundle_for_structure;
use tb::xtb::gxtb;
use tb::xtb::qvszp::gxtb_qvszp_basis_table;

fn fixture_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/gxtb")
}

/// Water geometry matching released fixtures / Molden (AU / Bohr).
/// `Structure::new` stores positions in Bohr — never pass Angstrom XYZ values.
fn water() -> Structure {
    const BOHR: Real = 1.889_726_124_620_440_4;
    Structure::new(
        vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen],
        vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(0.758_602 * BOHR, 0.0, 0.504_284 * BOHR),
            Point3::new(-0.758_602 * BOHR, 0.0, 0.504_284 * BOHR),
        ],
    )
    .unwrap()
}

fn load_binary_s() -> Array2<Real> {
    let fixture: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(fixture_root().join("water/mfx_get_kfock_call2.json")).unwrap(),
    )
    .unwrap();
    let rows = fixture["overlap"].as_array().unwrap();
    let nao = rows.len();
    let mut s = Array2::zeros((nao, nao));
    for i in 0..nao {
        for j in 0..nao {
            s[[i, j]] = rows[i][j].as_f64().unwrap();
        }
    }
    s
}

fn relative_frobenius(a: &Array2<Real>, b: &Array2<Real>) -> Real {
    let mut d2 = 0.0;
    let mut r2 = 0.0;
    for (x, y) in a.iter().zip(b.iter()) {
        let d = x - y;
        d2 += d * d;
        r2 += y * y;
    }
    d2.sqrt() / r2.sqrt()
}

fn max_abs_diff(a: &Array2<Real>, b: &Array2<Real>) -> (Real, usize, usize) {
    let mut best = 0.0;
    let mut bi = 0;
    let mut bj = 0;
    for i in 0..a.nrows() {
        for j in 0..a.ncols() {
            let d = (a[[i, j]] - b[[i, j]]).abs();
            if d > best {
                best = d;
                bi = i;
                bj = j;
            }
        }
    }
    (best, bi, bj)
}

/// G1 hard gate: production descriptor SCF-path S vs frozen binary get_kfock S.
#[test]
fn g1_production_descriptor_scf_s_matches_binary_get_kfock_s() {
    let structure = water();
    let model = gxtb::Model::from_gxtb_tables(&structure).unwrap();
    let prepared = model
        .prepare_pre_scf_components_with_gxtb_defaults(&structure, 0.0)
        .unwrap();
    let s_bin = load_binary_s();

    // Production SCF basis is the normal descriptor (acp) path.
    let scf_integrals =
        build_integral_bundle_for_structure(&prepared.acp_basis, &structure).unwrap();
    let s_scf = &scf_integrals.overlap;
    assert_eq!(s_scf.dim(), s_bin.dim());

    let rel = relative_frobenius(s_scf, &s_bin);
    let (mx, i, j) = max_abs_diff(s_scf, &s_bin);
    eprintln!("g1_S_production_descriptor_vs_binary_relative={rel:.16e}");
    eprintln!(
        "g1_S_max_abs_diff={mx:.16e} at ({i},{j}) prod={} bin={}",
        s_scf[[i, j]],
        s_bin[[i, j]]
    );
    eprintln!(
        "prod_qeff_norm={:?} prod_qeff_h0={:?} eeqbc={:?}",
        prepared.state.qvszp_effective_charges(),
        prepared.state.h0_qvszp_effective_charges(),
        prepared.state.eeqbc_charges()
    );

    // Binary water S is machine-parity once gxtb_2025 qeff + descriptor basis
    // are selected (measured 2e-16). Gate well below residual scale that kills
    // 1e-10 Fock (~1e-3 class).
    assert!(
        rel < 1.0e-12,
        "G1 SCF-path |S| relative must be non-residual-scale: {rel:.3e}"
    );
    assert!(mx < 1.0e-12, "G1 SCF-path max |ΔS| too large: {mx:.3e}");
}

/// H0-scaled path remains a distinct producer; residual vs SCF S is expected.
#[test]
fn g1_h0_basis_s_is_distinct_from_binary_scf_s_but_finite() {
    let structure = water();
    let model = gxtb::Model::from_gxtb_tables(&structure).unwrap();
    let prepared = model
        .prepare_pre_scf_components_with_gxtb_defaults(&structure, 0.0)
        .unwrap();
    let s_bin = load_binary_s();
    let s_h0 = &prepared.integrals.overlap;
    let rel = relative_frobenius(s_h0, &s_bin);
    eprintln!("g1_S_h0_producer_vs_binary_scf_relative={rel:.16e}");
    // H0 CGTO S is intentionally not the SCF S owner (~ few percent class).
    assert!(rel.is_finite());
    assert!(
        rel > 1.0e-6,
        "H0 producer S unexpectedly collapsed onto SCF S: {rel}"
    );
    assert!(rel < 0.1, "H0 producer S exploded: {rel}");
}

#[test]
fn g1_oracle_binary_qeff_descriptor_still_machine_precision() {
    let structure = water();
    let table = gxtb_qvszp_basis_table();
    let qeff_n = [
        -0.07690875892375719,
        0.45338274732884193,
        0.45338274732884193,
    ];
    let basis = table
        .gxtb_descriptor_basis_set(&structure, &qeff_n)
        .unwrap();
    let integrals = build_integral_bundle_for_structure(&basis, &structure).unwrap();
    let s_bin = load_binary_s();
    let rel = relative_frobenius(&integrals.overlap, &s_bin);
    eprintln!("g1_S_oracle_binary_qeff_descriptor={rel:.16e}");
    assert!(rel < 1.0e-14, "oracle path regressed: {rel:.3e}");
}

#[test]
fn g1_water_h0_fixture_molden_path_still_matches_binary_s() {
    let h0: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(fixture_root().join("water/h0_matrix.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(h0["nao"], 6);
    // Molden export S is identical to get_kfock S (same SCF basis).
    let molden_s = load_binary_s(); // same matrix family
    let rows = h0["overlap"].as_array().unwrap();
    let nao = rows.len();
    let mut s_h0_fix = Array2::zeros((nao, nao));
    for i in 0..nao {
        for j in 0..nao {
            s_h0_fix[[i, j]] = rows[i][j].as_f64().unwrap();
        }
    }
    let rel = relative_frobenius(&s_h0_fix, &molden_s);
    assert!(
        rel < 1.0e-14,
        "h0_matrix.json S must match get_kfock S: {rel}"
    );
}

#[test]
fn g1_older_multicharge_eeq_is_not_binary_scf_s_owner() {
    use tb::multicharge::Eeqbc2025Parameters;
    let structure = water();
    let model = gxtb::Model::from_gxtb_tables_with_eeqbc_parameters(
        &structure,
        Eeqbc2025Parameters::multicharge_2025(),
    )
    .unwrap();
    let prepared = model
        .prepare_pre_scf_components_with_gxtb_defaults(&structure, 0.0)
        .unwrap();
    let s_bin = load_binary_s();
    let scf_integrals =
        build_integral_bundle_for_structure(&prepared.acp_basis, &structure).unwrap();
    let rel = relative_frobenius(&scf_integrals.overlap, &s_bin);
    eprintln!("g1_S_older_multicharge_eeq_descriptor_vs_binary={rel:.16e}");
    // Older .eeq / multicharge charges move qeff enough to leave residual-scale |ΔS|.
    assert!(
        rel > 1.0e-6,
        "older multicharge path unexpectedly matches binary S: {rel}"
    );
    assert!(rel < 0.05, "older multicharge residual exploded: {rel}");
}
