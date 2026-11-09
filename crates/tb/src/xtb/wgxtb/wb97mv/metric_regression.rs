//! Regression for one shared S-orthonormal orbital convention in ERIs and RDMs.
//!
//! These fixtures keep a molecular Hamiltonian, frame and retained state fixed.
//! The projection tests enable the physical CC metric and change only the
//! physical-provider periodic tag. A public evaluator test also switches a
//! populated legacy cache to the physical metric. This tests CC projection;
//! it makes no claim about the accuracy of the periodic Coulomb approximation.
//!
//! Metric convention: Lowdin, JCP 18, 365 (1950), DOI 10.1063/1.1747632,
//! Eq. (9) is x^T (I + S_Lowdin) x = I. His S is the overlap correction;
//! the full modern overlap is S_AO = I + S_Lowdin. The AO coefficients here
//! therefore obey C_AO^T S_AO C_AO = I. The primary equation was rendered and
//! inspected; evidence is in target/source-verification/lowdin-1950/.

use super::*;
use crate::xtb::{ElectronicTemperature, Gxtb};
use mctc::Element;
use nalgebra::Point3;

fn hydrogen_pair(unrestricted: bool) -> (GxtbCalculation, ScfOptions) {
    let structure = Structure::new(
        vec![Element::H, Element::H],
        vec![Point3::new(0.0, 0.0, -0.7), Point3::new(0.0, 0.0, 0.7)],
    )
    .unwrap();
    let options = ScfOptions {
        electronic_temperature: ElectronicTemperature::Explicit(0.0),
        energy_threshold: 1e-12,
        density_threshold: 1e-11,
        max_iterations: 100,
        ..Default::default()
    };
    let method = if unrestricted {
        Gxtb::default().with_spin_polarization()
    } else {
        Gxtb::default()
    };
    let mut native = method.prepare(structure).unwrap();
    assert!(native.energy(&options).unwrap().convergence.converged);
    (native, options)
}

fn check_nontrivial_metric(frame: &DMatrix<f64>, overlap: &Array2<f64>) {
    let gram = frame.transpose() * matrix(overlap) * frame;
    let mut error = 0.0_f64;
    for j in 0..gram.ncols() {
        for i in 0..gram.nrows() {
            let expected = if i == j { 1.0 } else { 0.0 };
            error = error.max((gram[(i, j)] - expected).abs());
        }
    }
    assert!(error < 2e-9, "fixture metric error {error:e}");
    let norm_change = (0..frame.ncols())
        .map(|j| (frame.column(j).norm_squared() - 1.0).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        norm_change > 0.05,
        "fixture would not detect Euclidean renormalization"
    );
}

fn same(label: &str, a: &[f64], b: &[f64]) {
    assert_eq!(a.len(), b.len());
    let mut error = 0.0_f64;
    let mut scale = 1.0_f64;
    for (&x, &y) in a.iter().zip(b) {
        assert!(x.is_finite() && y.is_finite(), "{label}: nonfinite value");
        error = error.max((x - y).abs());
        scale = scale.max(x.abs().max(y.abs()));
    }
    assert!(
        error < 2e-12 * scale,
        "{label}: periodic tag changed fixed-Hamiltonian result by {error:e}"
    );
}

#[test]
fn restricted_cc_periodic_tag_preserves_metric_projection() {
    let (native, options) = hydrogen_pair(false);
    let state = native.state().unwrap().unwrap();
    let space = Wb97mVExternalSpace::from_native(&native, &[1.0], 0).unwrap();
    let mut tagged = space.physical.clone();
    tagged.structure.periodic = PeriodicBoundary::Bulk;
    let mut model = MatchedExternalWb97mV::prepare_from_space(&native, &options, state, &space)
        .unwrap()
        .with_physical_cc_metric();
    assert_eq!(model.nspin, 1);
    assert_eq!(model.nocc, 1);
    check_nontrivial_metric(&model.frame, &space.physical.overlap);
    let p = vec![0.0; model.retained_dimension()];
    let retained = model.prepare_retained(&p).unwrap();
    let nq = model.frame.ncols() - model.native_coeff.nrows();
    assert!(nq > 0);
    let q = bipartite_cayley_occ(model.nocc, nq, &vec![0.0; model.nocc * nq]).unwrap();
    let molecular = model
        .evaluate_subspace_ccsd_t_with_frame(
            &model.frame,
            &retained.ref_occ,
            &retained,
            &retained.ref_occ,
            &q,
            &[0],
            &[0],
            &[0],
        )
        .unwrap();
    model.physical = &tagged;
    let periodic_tag = model
        .evaluate_subspace_ccsd_t_with_frame(
            &model.frame,
            &retained.ref_occ,
            &retained,
            &retained.ref_occ,
            &q,
            &[0],
            &[0],
            &[0],
        )
        .unwrap();
    assert!(molecular.0.e_mp2.abs() > 1e-7);
    same(
        "RCC Fock",
        molecular.1.fock.as_slice().unwrap(),
        periodic_tag.1.fock.as_slice().unwrap(),
    );
    same(
        "RCC OVOV",
        molecular.1.ovov.as_slice().unwrap(),
        periodic_tag.1.ovov.as_slice().unwrap(),
    );
    same(
        "RCC energies",
        &[molecular.0.e_mp2, molecular.0.e_corr, molecular.3],
        &[periodic_tag.0.e_mp2, periodic_tag.0.e_corr, periodic_tag.3],
    );
    same(
        "RCC AO density correction",
        molecular.2.as_slice().unwrap(),
        periodic_tag.2.as_slice().unwrap(),
    );
}

#[test]
fn physical_cc_metric_builder_invalidates_legacy_public_cc_cache() {
    let (native, options) = hydrogen_pair(false);
    let space = Wb97mVExternalSpace::from_native(&native, &[1.0], 0).unwrap();
    let mut tagged = space.physical.clone();
    tagged.structure.periodic = PeriodicBoundary::Bulk;
    let mut model = MatchedExternalWb97mV::prepare_from_space(
        &native,
        &options,
        native.state().unwrap().unwrap(),
        &space,
    )
    .unwrap();
    model.physical = &tagged;
    check_nontrivial_metric(&model.frame, &space.physical.overlap);
    let x = vec![0.0; model.dimension()];

    // The public evaluator caches this legacy result at exactly x.
    let legacy = model.evaluate_ccsd_t_at(&x).unwrap();
    let model = model.with_physical_cc_metric();
    let switched = model.evaluate_ccsd_t_at(&x).unwrap();

    let mut fresh = MatchedExternalWb97mV::prepare_from_space(
        &native,
        &options,
        native.state().unwrap().unwrap(),
        &space,
    )
    .unwrap()
    .with_physical_cc_metric();
    fresh.physical = &tagged;
    let expected = fresh.evaluate_ccsd_t_at(&x).unwrap();
    same(
        "metric switch RCC energies",
        &[switched.0.e_mp2, switched.0.e_corr],
        &[expected.0.e_mp2, expected.0.e_corr],
    );
    same(
        "metric switch RCC OVOV",
        switched.1.ovov.as_slice().unwrap(),
        expected.1.ovov.as_slice().unwrap(),
    );
    same(
        "metric switch RCC AO density correction",
        switched.2.as_slice().unwrap(),
        expected.2.as_slice().unwrap(),
    );
    let legacy_change = (legacy.0.e_mp2 - expected.0.e_mp2).abs();
    assert!(
        legacy.0.e_mp2.is_finite() && legacy_change > 1e-7,
        "fixture must distinguish the cached legacy metric: delta MP2 = {legacy_change:e} Ha"
    );
}

#[test]
fn unrestricted_cc_periodic_tag_preserves_metric_projection() {
    let (native, options) = hydrogen_pair(true);
    let state = native.state().unwrap().unwrap();
    let space = Wb97mVExternalSpace::from_native(&native, &[1.0], 0).unwrap();
    let mut tagged = space.physical.clone();
    tagged.structure.periodic = PeriodicBoundary::Bulk;
    let mut model = MatchedExternalWb97mV::prepare_from_space(&native, &options, state, &space)
        .unwrap()
        .with_physical_cc_metric();
    assert_eq!(model.nspin, 2);
    assert_eq!(model.spin_occ, [1, 1]);
    for frame in &model.spin_frame {
        check_nontrivial_metric(frame, &space.physical.overlap);
    }
    let p = vec![0.0; model.retained_dimension()];
    let retained = model.prepare_retained_spin(&p).unwrap();
    let nq = model.spin_frame[0].ncols() - model.native_coeff.nrows();
    assert!(nq > 0);
    let q: [BipartiteCayleyOcc; 2] = std::array::from_fn(|s| {
        bipartite_cayley_occ(model.spin_occ[s], nq, &vec![0.0; model.spin_occ[s] * nq]).unwrap()
    });
    let occupied = [vec![0], vec![0]];
    let retained_virtuals = [vec![0], vec![0]];
    let molecular = model
        .evaluate_subspace_uccsd_t_with_frame(
            &model.spin_frame,
            &retained.ref_occ,
            &retained,
            &retained.ref_occ,
            &q,
            &occupied,
            &retained_virtuals,
            &[0],
        )
        .unwrap();
    model.physical = &tagged;
    let periodic_tag = model
        .evaluate_subspace_uccsd_t_with_frame(
            &model.spin_frame,
            &retained.ref_occ,
            &retained,
            &retained.ref_occ,
            &q,
            &occupied,
            &retained_virtuals,
            &[0],
        )
        .unwrap();
    assert!(molecular.0.e_mp2.abs() > 1e-7);
    same(
        "UCC Fock",
        molecular.1.fock.as_slice().unwrap(),
        periodic_tag.1.fock.as_slice().unwrap(),
    );
    same(
        "UCC OOVV",
        molecular.1.oovv.as_slice().unwrap(),
        periodic_tag.1.oovv.as_slice().unwrap(),
    );
    same(
        "UCC energies",
        &[molecular.0.e_mp2, molecular.0.e_corr, molecular.3],
        &[periodic_tag.0.e_mp2, periodic_tag.0.e_corr, periodic_tag.3],
    );
    for s in 0..2 {
        same(
            "UCC AO density correction",
            molecular.2[s].as_slice().unwrap(),
            periodic_tag.2[s].as_slice().unwrap(),
        );
    }
}
