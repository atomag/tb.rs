//! Convergence reports describe measured core residuals at returned coordinates.
//! The legacy minimizer remains unchanged. A recovery path can return Ok with
//! a large gradient, while the last evaluated trial belongs to another point.

use super::*;
use crate::xtb::{ConvergenceReport, ElectronicTemperature, StateReuse};
use mctc::Element;
use nalgebra::Point3;

fn native_report(converged: bool) -> ConvergenceReport {
    ConvergenceReport {
        converged,
        iterations: 13,
        ..Default::default()
    }
}

fn scalar_evaluation(energy: f64, gradient: f64) -> MatchedExternalEvaluation {
    MatchedExternalEvaluation {
        energy_hartree: energy,
        native_energy_hartree: 0.0,
        external_increment_hartree: energy,
        probe_energy_hartree: 0.0,
        gradient: vec![gradient],
        density: Array2::zeros((0, 0)),
        native_density: Array2::zeros((0, 0)),
    }
}

#[test]
fn failed_recovery_requires_fresh_returned_point_residual() {
    // This cubic has negative initial curvature. Its downhill trial increases
    // |g|, and the legacy secant recovery also fails to reduce |g|.
    let evaluate = |x: &[f64]| {
        let t = x[0];
        scalar_evaluation(-t - 0.5 * t * t - t * t * t, -1.0 - t - 3.0 * t * t)
    };
    let mut last_trial = (f64::NAN, f64::NAN);
    let (x, returned, iterations) = minimize_orbital_chart(
        1,
        &[0.0],
        &[1.0],
        1e-8,
        4,
        |point| {
            let value = evaluate(point);
            last_trial = (point[0], value.gradient[0]);
            Ok(value)
        },
        None,
    )
    .unwrap();
    assert_eq!(x, vec![0.0]);
    assert_eq!(iterations, 0);
    assert!(last_trial.0.abs() > 0.5);
    let fresh = evaluate(&x);
    assert_eq!(returned.gradient, fresh.gradient);
    assert!((last_trial.1 - fresh.gradient[0]).abs() > 0.1);
    let diagnostics = WgxtbConvergenceDiagnostics::from_core_gradient(
        native_report(true),
        iterations,
        1e-8,
        0,
        &fresh.gradient,
    );
    assert_eq!(diagnostics.external_core_gradient_norm, 1.0);
    assert!(!diagnostics.external_converged());
    assert!(!diagnostics.full_core_stationary());
    assert!(!diagnostics.convergence_report().converged);
    assert_eq!(diagnostics.convergence_report().iterations, 0);
}

#[test]
fn stationary_initial_point_reports_zero_external_iterations() {
    let (x, value, iterations) = minimize_orbital_chart(
        1,
        &[0.0],
        &[1.0],
        1e-8,
        4,
        |point| Ok(scalar_evaluation(0.5 * point[0] * point[0], point[0])),
        None,
    )
    .unwrap();
    assert_eq!(x, vec![0.0]);
    let diagnostics = WgxtbConvergenceDiagnostics::from_core_gradient(
        native_report(true),
        iterations,
        1e-8,
        0,
        &value.gradient,
    );
    assert!(diagnostics.convergence_report().converged);
    assert!(diagnostics.full_core_stationary());
    assert_eq!(diagnostics.native_iterations, 13);
    assert_eq!(diagnostics.external_iterations, 0);
    assert!(!diagnostics.post_cc_gradient_included);
}

#[test]
fn constrained_report_keeps_retained_and_native_status_separate() {
    let diagnostics = WgxtbConvergenceDiagnostics::from_core_gradient(
        native_report(true),
        7,
        1e-5,
        1,
        &[3.0, 3e-7, 4e-7],
    );
    assert_eq!(diagnostics.retained_core_gradient_norm, 3.0);
    assert!((diagnostics.external_core_gradient_norm - 5e-7).abs() < 1e-21);
    assert!(diagnostics.convergence_report().converged);
    assert!(!diagnostics.full_core_stationary());
    assert_eq!(diagnostics.convergence_report().iterations, 7);
    let failed_native = WgxtbConvergenceDiagnostics::from_core_gradient(
        native_report(false),
        0,
        1e-5,
        1,
        &[0.0, 0.0],
    );
    assert!(failed_native.external_converged());
    assert!(!failed_native.convergence_report().converged);
    for residual in [f64::NAN, f64::INFINITY, 1e-5] {
        let invalid = WgxtbConvergenceDiagnostics::from_core_gradient(
            native_report(true),
            2,
            1e-5,
            0,
            &[residual],
        );
        assert!(!invalid.external_converged());
        assert!(!invalid.convergence_report().converged);
    }
}

fn hydrogen_pair(distance: f64) -> Structure {
    Structure::new(
        vec![Element::H, Element::H],
        vec![
            Point3::new(0.0, 0.0, -0.5 * distance),
            Point3::new(0.0, 0.0, 0.5 * distance),
        ],
    )
    .unwrap()
}

fn verify_cached_point(calculation: &WgxtbCalculation, options: &ScfOptions) {
    let diagnostics = *calculation.convergence_diagnostics().unwrap();
    let anchor = calculation.native.state().unwrap().unwrap();
    let matched = MatchedExternalWb97mV::prepare_from_space(
        &calculation.native,
        options,
        anchor,
        calculation.space.as_ref().unwrap(),
    )
    .unwrap()
    .with_cc_metric_mode(calculation.model.physical_cc_metric);
    let value = matched
        .evaluate(calculation.orbital_coordinates().unwrap(), None)
        .unwrap();
    let p = matched.retained_dimension();
    let expected = [
        value.gradient.iter().map(|g| g * g).sum::<f64>().sqrt(),
        value.gradient[..p]
            .iter()
            .map(|g| g * g)
            .sum::<f64>()
            .sqrt(),
        value.gradient[p..]
            .iter()
            .map(|g| g * g)
            .sum::<f64>()
            .sqrt(),
    ];
    let actual = [
        diagnostics.full_core_gradient_norm,
        diagnostics.retained_core_gradient_norm,
        diagnostics.external_core_gradient_norm,
    ];
    for (got, want) in actual.into_iter().zip(expected) {
        assert!(got.is_finite() && want.is_finite());
        assert!((got - want).abs() < 1e-10 * want.max(1.0));
    }
}

#[test]
fn matched_stage1_returns_its_own_full_core_gradient() {
    let options = ScfOptions {
        electronic_temperature: ElectronicTemperature::Explicit(0.0),
        energy_threshold: 1e-12,
        density_threshold: 1e-11,
        max_iterations: 100,
        ..Default::default()
    };
    let mut native = crate::xtb::Gxtb::default()
        .prepare(hydrogen_pair(1.4))
        .unwrap();
    assert!(native.energy(&options).unwrap().convergence.converged);
    let anchor = native.state().unwrap().unwrap();
    let space = Wb97mVExternalSpace::from_native(&native, &[1.0], 0).unwrap();
    let matched =
        MatchedExternalWb97mV::prepare_from_space(&native, &options, anchor, &space).unwrap();
    let p = matched.retained_dimension();
    assert!(p > 0 && matched.external_dimension() > 0);
    let initial = vec![0.0; matched.dimension()];
    let (coordinates, returned, _) = matched
        .minimize_core(&initial, None, 1e-5, 40, false)
        .unwrap();
    assert_eq!(&coordinates[..p], &initial[..p]);
    let fresh = matched.evaluate(&coordinates, None).unwrap();
    assert_eq!(returned.gradient.len(), matched.dimension());
    for (&got, &want) in returned.gradient.iter().zip(&fresh.gradient) {
        assert!(got.is_finite() && want.is_finite());
        assert!((got - want).abs() < 1e-12);
    }
    assert!((returned.energy_hartree - fresh.energy_hartree).abs() < 1e-12);
    let corrected = matched.evaluate_corrected(&coordinates).unwrap();
    assert_eq!(corrected.gradient, fresh.gradient);
}

#[test]
fn public_h2_reports_follow_cache_reset_geometry_and_field() {
    let options = ScfOptions {
        electronic_temperature: ElectronicTemperature::Explicit(0.0),
        energy_threshold: 1e-12,
        density_threshold: 1e-11,
        max_iterations: 100,
        ..Default::default()
    };
    let model = WgxtbModel::default().with_orbital_convergence(1e-5, 40);
    let mut calculation = model.prepare(hydrogen_pair(1.4)).unwrap();
    assert!(calculation.convergence_diagnostics().is_none());
    let initial = calculation.energy(&options).unwrap();
    let initial_diagnostics = *calculation.convergence_diagnostics().unwrap();
    assert_eq!(
        initial.convergence,
        initial_diagnostics.convergence_report()
    );
    verify_cached_point(&calculation, &options);
    let cached = calculation.energy(&options).unwrap();
    assert_eq!(cached.total.to_bits(), initial.total.to_bits());
    assert_eq!(cached.convergence, initial.convergence);
    assert_eq!(
        calculation.convergence_diagnostics(),
        Some(&initial_diagnostics)
    );
    let gradient = calculation.gradient(&options).unwrap();
    assert_eq!(gradient.energy.convergence, initial.convergence);

    let field_options = ScfOptions {
        external_electric_field: Some([0.0, 0.0, 1e-3]),
        ..options.clone()
    };
    let field = calculation.energy(&field_options).unwrap();
    let field_diagnostics = *calculation.convergence_diagnostics().unwrap();
    assert_eq!(field.convergence, field_diagnostics.convergence_report());
    assert_eq!(
        calculation.last_field,
        field_options.external_electric_field
    );
    assert!((field.total - initial.total).abs() > 1e-10);
    verify_cached_point(&calculation, &field_options);

    calculation.reset_state();
    assert!(calculation.convergence_diagnostics().is_none());
    assert!(calculation.orbital_coordinates().is_none());
    let restarted = calculation.energy(&options).unwrap();
    assert!((restarted.total - initial.total).abs() < 1e-10);
    verify_cached_point(&calculation, &options);

    let before_polarizability = *calculation.convergence_diagnostics().unwrap();
    calculation.polarizability(&options, 1e-3).unwrap();
    assert_eq!(
        calculation.convergence_diagnostics(),
        Some(&before_polarizability)
    );
    assert_eq!(calculation.last_field, None);

    let previous_coordinates = calculation.orbital_coordinates().unwrap().to_vec();
    calculation
        .replace_structure(hydrogen_pair(1.5), StateReuse::Preserve)
        .unwrap();
    assert!(calculation.convergence_diagnostics().is_none());
    assert_eq!(
        calculation.orbital_coordinates().unwrap(),
        previous_coordinates.as_slice()
    );
    let displaced = calculation.energy(&options).unwrap();
    assert_eq!(
        displaced.convergence,
        calculation
            .convergence_diagnostics()
            .unwrap()
            .convergence_report()
    );
    assert!((displaced.total - initial.total).abs() > 1e-6);
    verify_cached_point(&calculation, &options);
    calculation
        .replace_structure(hydrogen_pair(1.4), StateReuse::Reset)
        .unwrap();
    assert!(calculation.convergence_diagnostics().is_none());
    assert!(calculation.orbital_coordinates().is_none());
}
