//! Adjoint response for an energy evaluated on implicitly converged states.
//!
//! Let f(R,y)=0 define orbital/amplitude states, J=f_y and E(R,y) the reported
//! energy. Unlike a variational energy, E_y need not vanish. With
//! L=E+lambda^T f, solve J^T lambda=-E_y and J U=-f_R. Then
//! H=L_RR+L_Ry U+U^T L_yR+U^T L_yy U.
//!
//! These equations follow the chain rule and implicit-function theorem. No
//! physical model formula is substituted. In particular CC residual Jacobians
//! need not be symmetric or positive definite. Input derivatives and primal
//! stationarity must be supplied/qualified by their model owners.

use crate::error::{Error, Result};
use mctc::env::Real;
use nalgebra::{DMatrix, DVector};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2};

/// Response of implicitly converged states and its energy adjoint.
#[derive(Debug)]
pub struct ImplicitResponse {
    /// State derivatives U solving `J U = -f_R`, shape `(nstate, nnuclear)`.
    pub state: Array2<Real>,
    /// Multipliers solving `J^T lambda = -E_y`, shape `(nstate,)`.
    pub adjoint: Array1<Real>,
    /// Maximum absolute residual in the original state-response equations.
    pub state_residual_max: Real,
    /// Maximum absolute residual in the original adjoint equations.
    pub adjoint_residual_max: Real,
}

/// Reduced energy Hessian from qualified Lagrangian derivative blocks.
#[derive(Debug)]
pub struct LagrangianHessian {
    /// Raw `L_RR + L_Ry U + U^T L_yR + U^T L_yy U`.
    pub hessian: Array2<Real>,
    /// Raw asymmetry of the reduced Hessian, without symmetrization/projection.
    pub reciprocity_max: Real,
}

/// Solve state response and adjoints using one pivoted LU factorization.
///
/// `jacobian` is `f_y` `(n,n)`, `nuclear_residual` is `f_R` `(n,d)`, and
/// `energy_gradient` is the derivative `E_y` of the COMPLETE reported energy.
/// This does not compute CC residuals, lambda amplitudes or model derivatives
/// for the caller. A nonzero `E_y` is explicitly supported.
///
/// All original-equation residuals must satisfy the finite positive absolute
/// `residual_tolerance`. Singular/nonfinite/unresolved systems are errors; no
/// positive-definiteness assumption, level shift or regularization is applied.
pub fn solve_implicit_response(
    jacobian: ArrayView2<'_, Real>,
    nuclear_residual: ArrayView2<'_, Real>,
    energy_gradient: ArrayView1<'_, Real>,
    residual_tolerance: Real,
) -> Result<ImplicitResponse> {
    let n = jacobian.nrows();
    let d = nuclear_residual.ncols();
    if n == 0
        || d == 0
        || jacobian.ncols() != n
        || nuclear_residual.nrows() != n
        || energy_gradient.len() != n
        || !residual_tolerance.is_finite()
        || residual_tolerance <= 0.
        || jacobian
            .iter()
            .chain(nuclear_residual.iter())
            .chain(energy_gradient.iter())
            .any(|v| !v.is_finite())
    {
        return Err(Error::InvalidInput(
            "invalid implicit-response blocks or tolerance".into(),
        ));
    }
    let factor = DMatrix::from_fn(n, n, |i, j| jacobian[[i, j]]).lu();
    let mut response = DMatrix::from_fn(n, d, |i, j| -nuclear_residual[[i, j]]);
    if !factor.solve_mut(&mut response) {
        return Err(Error::Numerical("singular implicit-state Jacobian".into()));
    }
    // P J = L U, so J^T=U^T L^T P. Reuse the SAME pivoted factors:
    // solve U^T z=-E_y, L^T w=z, then lambda=P^T w.
    let lu = factor.lu_internal();
    let mut adjoint = DVector::from_fn(n, |i, _| -energy_gradient[i]);
    for i in 0..n {
        let mut value = adjoint[i];
        for k in 0..i {
            value -= lu[(k, i)] * adjoint[k];
        }
        adjoint[i] = value / lu[(i, i)];
    }
    for i in (0..n).rev() {
        let mut value = adjoint[i];
        for k in i + 1..n {
            value -= lu[(k, i)] * adjoint[k];
        }
        adjoint[i] = value;
    }
    factor.p().inv_permute_rows(&mut adjoint);
    if response
        .iter()
        .chain(adjoint.iter())
        .any(|v| !v.is_finite())
    {
        return Err(Error::Numerical(
            "nonfinite implicit response or adjoint".into(),
        ));
    }
    let mut state_residual_max = 0.0_f64;
    let mut adjoint_residual_max = 0.0_f64;
    for i in 0..n {
        let mut residual = energy_gradient[i];
        for k in 0..n {
            residual += jacobian[[k, i]] * adjoint[k];
        }
        if !residual.is_finite() {
            return Err(Error::Numerical("nonfinite adjoint residual".into()));
        }
        adjoint_residual_max = adjoint_residual_max.max(residual.abs());
        for j in 0..d {
            let mut residual = nuclear_residual[[i, j]];
            for k in 0..n {
                residual += jacobian[[i, k]] * response[(k, j)];
            }
            if !residual.is_finite() {
                return Err(Error::Numerical("nonfinite implicit-state residual".into()));
            }
            state_residual_max = state_residual_max.max(residual.abs());
        }
    }
    if state_residual_max > residual_tolerance || adjoint_residual_max > residual_tolerance {
        return Err(Error::Convergence(format!("implicit response residuals state={state_residual_max:e}, adjoint={adjoint_residual_max:e} exceed {residual_tolerance:e}")));
    }
    Ok(ImplicitResponse {
        state: Array2::from_shape_fn((n, d), |(i, j)| response[(i, j)]),
        adjoint: Array1::from_iter(adjoint.iter().copied()),
        state_residual_max,
        adjoint_residual_max,
    })
}

impl ImplicitResponse {
    /// Assemble the total first derivative `E_R + f_R^T lambda`.
    ///
    /// `explicit_energy` is the explicit nuclear derivative of the complete
    /// energy; `nuclear_residual` must be the same `f_R` used for this response.
    pub fn gradient(
        &self,
        explicit_energy: ArrayView1<'_, Real>,
        nuclear_residual: ArrayView2<'_, Real>,
    ) -> Result<Array1<Real>> {
        let (n, d) = self.state.dim();
        if explicit_energy.len() != d
            || nuclear_residual.dim() != (n, d)
            || self.adjoint.len() != n
            || explicit_energy
                .iter()
                .chain(nuclear_residual.iter())
                .any(|v| !v.is_finite())
        {
            return Err(Error::InvalidInput(
                "incompatible implicit-energy gradient blocks".into(),
            ));
        }
        let gradient = &explicit_energy + &nuclear_residual.t().dot(&self.adjoint);
        if gradient.iter().any(|v| !v.is_finite()) {
            return Err(Error::Numerical("nonfinite reduced energy gradient".into()));
        }
        Ok(gradient)
    }

    /// Assemble the reduced Hessian using derivatives of `L=E+lambda^T f`.
    ///
    /// Pass `L_yy` `(n,n)`, `L_yR` `(n,d)` and `L_RR` `(d,d)` evaluated with
    /// this response's reference multipliers. Both cross terms are required.
    /// Bare energy blocks do not include the multiplier-weighted residual
    /// curvature. No second-order state solve or inverse Jacobian is formed.
    pub fn hessian(
        &self,
        state_state: ArrayView2<'_, Real>,
        state_nuclear: ArrayView2<'_, Real>,
        nuclear_nuclear: ArrayView2<'_, Real>,
    ) -> Result<LagrangianHessian> {
        let (n, d) = self.state.dim();
        if state_state.dim() != (n, n)
            || state_nuclear.dim() != (n, d)
            || nuclear_nuclear.dim() != (d, d)
            || state_nuclear.iter().any(|v| !v.is_finite())
        {
            return Err(Error::InvalidInput(
                "incompatible Lagrangian Hessian blocks".into(),
            ));
        }
        super::validate_symmetric(state_state, "Lagrangian state Hessian")?;
        super::validate_symmetric(nuclear_nuclear, "Lagrangian nuclear Hessian")?;
        let cross = state_nuclear.t().dot(&self.state);
        let quadratic = self.state.t().dot(&state_state.dot(&self.state));
        let hessian = &nuclear_nuclear + &cross + cross.t() + quadratic;
        if hessian.iter().any(|v| !v.is_finite()) {
            return Err(Error::Numerical(
                "nonfinite reduced Lagrangian Hessian".into(),
            ));
        }
        let mut reciprocity_max = 0.0_f64;
        for i in 0..d {
            for j in 0..i {
                reciprocity_max = reciprocity_max.max((hessian[[i, j]] - hessian[[j, i]]).abs());
            }
        }
        Ok(LagrangianHessian {
            hessian,
            reciprocity_max,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn nonlinear_nonstationary_correction_requires_the_adjoint() {
        // f=y^2-R=0, E=(y-1)^2+0.1 R^2; R=4,y=2.
        // lambda=-1/2, U=1/4, L_yy=1, L_yR=0, L_RR=.2.
        let result = solve_implicit_response(
            array![[4.]].view(),
            array![[-1.]].view(),
            array![2.].view(),
            1e-13,
        )
        .unwrap();
        assert!((result.adjoint[0] + 0.5).abs() < 1e-14);
        assert!((result.state[[0, 0]] - 0.25).abs() < 1e-14);
        let gradient = result
            .gradient(array![0.8].view(), array![[-1.]].view())
            .unwrap();
        assert!((gradient[0] - 1.3).abs() < 1e-14);
        let out = result
            .hessian(
                array![[1.]].view(),
                array![[0.]].view(),
                array![[0.2]].view(),
            )
            .unwrap();
        let energy = |r: f64| (r.sqrt() - 1.).powi(2) + 0.1 * r * r;
        let h = 1e-3;
        let independent = (energy(4. + h) + energy(4. - h) - 2. * energy(4.)) / (h * h);
        assert!((out.hessian[[0, 0]] - 0.2625).abs() < 1e-14);
        assert!((out.hessian[[0, 0]] - independent).abs() < 1e-8);
        let wrong = result
            .hessian(
                array![[2.]].view(),
                array![[0.]].view(),
                array![[0.2]].view(),
            )
            .unwrap();
        assert!((wrong.hessian[[0, 0]] - independent).abs() > 0.05);
    }

    #[test]
    fn nonsymmetric_jacobian_reuses_pivoted_factors_for_the_adjoint() {
        // The leading zero forces a row permutation; J is not a Hessian.
        let j = array![[0., 1.], [2., 3.]];
        let f_r = array![[0., -2.], [-1., 0.]];
        let g = array![0.9, 3.4];
        let result = solve_implicit_response(j.view(), f_r.view(), g.view(), 1e-13).unwrap();
        assert!((&result.state - array![[0.5, -3.], [0., 2.]])
            .iter()
            .all(|v| v.abs() < 1e-14));
        assert!((&result.adjoint - array![-2.05, -0.45])
            .iter()
            .all(|v| v.abs() < 1e-14));
        assert!(result.state_residual_max < 1e-14 && result.adjoint_residual_max < 1e-14);
        let out = result
            .hessian(
                Array2::eye(2).view(),
                Array2::zeros((2, 2)).view(),
                (2. * Array2::<Real>::eye(2)).view(),
            )
            .unwrap();
        assert!((&out.hessian - array![[2.25, -1.5], [-1.5, 15.]])
            .iter()
            .all(|v| v.abs() < 1e-13));
    }

    #[test]
    fn transposed_solve_handles_a_non_self_inverse_pivot_sequence() {
        let j = array![[0., 1., 0.], [0., 0., 2.], [3., 0., 1.]];
        let expected = array![[1., -2.], [3., 4.], [-1., 0.5]];
        let multiplier = array![0.25, -0.5, 2.];
        let rhs = -j.dot(&expected);
        let gradient = -j.t().dot(&multiplier);
        let result = solve_implicit_response(j.view(), rhs.view(), gradient.view(), 1e-13).unwrap();
        assert!((&result.state - expected)
            .iter()
            .all(|value| value.abs() < 1e-13));
        assert!((&result.adjoint - multiplier)
            .iter()
            .all(|value| value.abs() < 1e-13));
    }

    #[test]
    fn variational_case_reduces_to_the_stationary_schur_complement() {
        let a = array![[4., 1.], [1., 3.]];
        let b = array![[1., 2.], [-1., 1.]];
        let c = array![[2., 0.], [0., 3.]];
        let response =
            solve_implicit_response(a.view(), b.view(), array![0., 0.].view(), 1e-13).unwrap();
        let out = response.hessian(a.view(), b.view(), c.view()).unwrap();
        let expected =
            super::super::solve_stationary_response(a.view(), b.view(), c.view(), 1e-13).unwrap();
        assert!((&out.hessian - expected.hessian)
            .iter()
            .all(|v| v.abs() < 1e-13));
    }

    #[test]
    fn both_cross_terms_are_required() {
        // y=2R; E=y^2/2+3Ry+R^2/2 -> E=8.5 R^2, E''=17.
        let response = solve_implicit_response(
            array![[1.]].view(),
            array![[-2.]].view(),
            array![0.].view(),
            1e-13,
        )
        .unwrap();
        let out = response
            .hessian(
                array![[1.]].view(),
                array![[3.]].view(),
                array![[1.]].view(),
            )
            .unwrap();
        assert!((out.hessian[[0, 0]] - 17.).abs() < 1e-14);
    }

    #[test]
    fn rejects_singular_nonfinite_and_mismatched_inputs() {
        assert!(solve_implicit_response(
            array![[0.]].view(),
            array![[1.]].view(),
            array![1.].view(),
            1e-12
        )
        .is_err());
        assert!(solve_implicit_response(
            array![[f64::NAN]].view(),
            array![[1.]].view(),
            array![1.].view(),
            1e-12
        )
        .is_err());
        assert!(solve_implicit_response(
            array![[1.]].view(),
            array![[1., 2.]].view(),
            array![1., 2.].view(),
            1e-12
        )
        .is_err());
        assert!(solve_implicit_response(
            array![[1.]].view(),
            array![[1.]].view(),
            array![1.].view(),
            0.
        )
        .is_err());
    }
}
