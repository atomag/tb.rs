//! Analytic derivative checks for the real-space GTH building blocks.
//!
//! Contracted derivatives on a non-collinear, mixed-angular-momentum basis are
//! checked for translational invariance and against their component sums.

use integral::{Basis, Shell};

const TI_TOL: f64 = 2.0e-12;

fn symmetric_weights(nao: usize) -> Vec<f64> {
    let mut weights = vec![0.0; nao * nao];
    for row in 0..nao {
        for column in 0..=row {
            let value = ((row + 2) * (column + 3)) as f64 / 37.0;
            weights[row * nao + column] = value;
            weights[column * nao + row] = value;
        }
    }
    weights
}

fn rectangular_weights(nrow: usize, ncol: usize) -> Vec<f64> {
    (0..nrow * ncol)
        .map(|index| ((index * 7 + 3) % 19) as f64 / 23.0 - 0.31)
        .collect()
}

fn assert_translationally_invariant(gradient: &[[f64; 3]], label: &str) {
    for axis in 0..3 {
        let residual = gradient.iter().map(|row| row[axis]).sum::<f64>();
        assert!(
            residual.abs() < TI_TOL,
            "{label} axis {axis} translational residual {residual:.3e}"
        );
    }
}

fn local_basis() -> Basis {
    let a = [0.13, -0.21, 0.37];
    let b = [1.07, 0.24, -0.43];
    let c = [-0.46, 0.83, 0.19];
    Basis::new(vec![
        Shell::new_spherical(0, a, vec![1.7, 0.42], vec![0.55, 0.64]).unwrap(),
        Shell::new_spherical(1, a, vec![0.81], vec![1.0]).unwrap(),
        Shell::new_spherical(2, b, vec![0.93], vec![1.0]).unwrap(),
        Shell::new_spherical(1, c, vec![1.21, 0.36], vec![0.48, 0.71]).unwrap(),
    ])
}

#[test]
fn nuclear_erf_contract_invariance() {
    let basis = local_basis();
    let weights = symmetric_weights(basis.nao());
    let charge_atom = basis.atoms()[0];
    let charge = 6.0;
    let omega = 0.73;
    let gradient = basis
        .nuclear_erf_grad_contract(&[(charge_atom, charge, omega)], &weights)
        .unwrap();

    assert_translationally_invariant(&gradient, "finite Gaussian attraction");
}

#[test]
fn radial_moment_contract_invariance() {
    let basis = local_basis();
    let weights = symmetric_weights(basis.nao());
    let operator_atom = basis.atoms()[1];
    let gamma = 0.64;
    let radial_order = 3;
    let gradient = basis
        .gaussian_radial_moment_grad_contract(operator_atom, gamma, radial_order, &weights)
        .unwrap();

    assert_translationally_invariant(&gradient, "Gaussian radial moment");
}

#[test]
fn gaussian_radial_polynomial_matches_separate_value_and_gradient_sums() {
    let basis = local_basis();
    let weights = symmetric_weights(basis.nao());
    let operator_atom = basis.atoms()[1];
    let gamma = 0.64;
    let coefficients = [0.37, -0.18, 0.091, -0.024];

    let combined = basis.gaussian_radial_polynomial(operator_atom, gamma, &coefficients);
    let mut separate = vec![0.0; basis.nao() * basis.nao()];
    for (radial_order, coefficient) in coefficients.iter().copied().enumerate() {
        let moment = basis.gaussian_radial_moment(operator_atom, gamma, radial_order);
        for (target, value) in separate.iter_mut().zip(moment) {
            *target += coefficient * value;
        }
    }
    let value_error = combined
        .iter()
        .zip(&separate)
        .map(|(left, right)| (left - right).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        value_error < 2.0e-13,
        "combined Gaussian radial polynomial value error {value_error:.3e}"
    );

    let combined_gradient = basis
        .gaussian_radial_polynomial_grad_contract(operator_atom, gamma, &coefficients, &weights)
        .unwrap();
    let mut separate_gradient = vec![[0.0; 3]; basis.atoms().len()];
    for (radial_order, coefficient) in coefficients.iter().copied().enumerate() {
        let contribution = basis
            .gaussian_radial_moment_grad_contract(operator_atom, gamma, radial_order, &weights)
            .unwrap();
        for (target, value) in separate_gradient.iter_mut().zip(contribution) {
            for axis in 0..3 {
                target[axis] += coefficient * value[axis];
            }
        }
    }
    let gradient_error = combined_gradient
        .iter()
        .flatten()
        .zip(separate_gradient.iter().flatten())
        .map(|(left, right)| (left - right).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        gradient_error < 2.0e-12,
        "combined Gaussian radial polynomial gradient error {gradient_error:.3e}"
    );
    assert_translationally_invariant(&combined_gradient, "Gaussian radial polynomial");
}

#[test]
fn gaussian_local_potential_matches_separate_erf_and_polynomial_terms() {
    let basis = local_basis();
    let weights = symmetric_weights(basis.nao());
    let operator_atom = basis.atoms()[1];
    let charge = 6.0;
    let omega = 0.71;
    let gamma = 0.64;
    let coefficients = [0.37, -0.18, 0.091, -0.024];

    let combined =
        basis.gaussian_local_potential(operator_atom, charge, omega, gamma, &coefficients);
    let erf = basis.nuclear_erf(&[(operator_atom, charge, omega)]);
    let polynomial = basis.gaussian_radial_polynomial(operator_atom, gamma, &coefficients);
    let value_error = combined
        .iter()
        .zip(erf.iter().zip(&polynomial))
        .map(|(total, (erf, polynomial))| (total - erf - polynomial).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        value_error < 3.0e-13,
        "combined Gaussian local-potential value error {value_error:.3e}"
    );

    let combined_gradient = basis
        .gaussian_local_potential_grad_contract(
            operator_atom,
            charge,
            omega,
            gamma,
            &coefficients,
            &weights,
        )
        .unwrap();
    let erf_gradient = basis
        .nuclear_erf_grad_contract(&[(operator_atom, charge, omega)], &weights)
        .unwrap();
    let polynomial_gradient = basis
        .gaussian_radial_polynomial_grad_contract(operator_atom, gamma, &coefficients, &weights)
        .unwrap();
    let gradient_error = combined_gradient
        .iter()
        .flatten()
        .zip(
            erf_gradient
                .iter()
                .flatten()
                .zip(polynomial_gradient.iter().flatten()),
        )
        .map(|(total, (erf, polynomial))| (total - erf - polynomial).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        gradient_error < 3.0e-12,
        "combined Gaussian local-potential gradient error {gradient_error:.3e}"
    );
    assert_translationally_invariant(&combined_gradient, "Gaussian local potential");
}

#[test]
fn point_charge_plus_short_range_correction_recovers_gth_local_potential() {
    let basis = local_basis();
    let center = basis.atoms()[1];
    let charge = 6.0;
    let omega = 0.71;
    let gamma = 0.64;
    let coefficients = [0.37, -0.18, 0.091, -0.024];

    let full = basis.gaussian_local_potential(center, charge, omega, gamma, &coefficients);
    let point = basis.nuclear(&[(center, charge)]);
    let correction = basis.gaussian_local_correction(center, charge, omega, gamma, &coefficients);
    let max_error = full
        .iter()
        .zip(point.iter().zip(&correction))
        .map(|(full, (point, correction))| (full - point - correction).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        max_error < 2.0e-12,
        "point-charge GTH decomposition error {max_error:.3e}"
    );
}

#[test]
fn cross_radial_contract_invariance() {
    let other = local_basis();
    let projector_atom = other.atoms()[2];
    let projector = Basis::new(vec![Shell::new_spherical(
        2,
        projector_atom,
        vec![0.58],
        vec![1.0],
    )
    .unwrap()]);
    let radial_order = 2;
    let weights = rectangular_weights(projector.nao(), other.nao());
    let gradient = projector
        .cross_radial_moment_grad_other_contract(&other, projector_atom, radial_order, &weights)
        .unwrap();

    assert_translationally_invariant(&gradient, "cross radial moment");
}
