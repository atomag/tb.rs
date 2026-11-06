//! Stationary electronic response for molecular Hessian assembly.
//!
//! For independent electronic coordinates x, E_x(R, x*) = 0 gives
//! A U = -B and H = C + B^T U, where A = E_xx, B = E_xR and C = E_RR.
//! The response operator is the same for every nuclear right-hand side.
//! This module solves the supplied blocks; it does not generate derivatives or
//! turn numerical derivative blocks into an analytical Hessian.
//!
//! Reference: PySCF `pyscf/hessian/rhf.py::solve_mo1/gen_vind/hess_elec`
//! and `pyscf/scf/cphf.py`, revision
//! `19ab194b0edef0f11666fc456b66e700dd0cd83f` (Apache-2.0).
//! The formulas below follow differentiation of the stationary energy; no
//! PySCF implementation is copied.

#![deny(missing_docs)]

mod implicit;
pub use implicit::{solve_implicit_response, ImplicitResponse, LagrangianHessian};

use crate::error::{Error, Result};
use mctc::env::Real;
use nalgebra::DMatrix;
use ndarray::{Array2, ArrayView2};

/// Result of eliminating a stable electronic response block.
#[derive(Debug)]
pub struct StationaryResponse {
    /// Electronic-coordinate derivatives U, shape `(nelectronic, nnuclear)`.
    pub electronic: Array2<Real>,
    /// Electronic relaxation B^T U in the caller's nuclear-coordinate units.
    /// Negative semidefinite for a positive-definite electronic Hessian.
    pub relaxation: Array2<Real>,
    /// Raw nuclear Hessian C + B^T U; negative nuclear curvature is retained.
    pub hessian: Array2<Real>,
    /// Largest absolute original-equation residual `A U + B`.
    pub residual_max: Real,
    /// Largest raw asymmetry of the assembled nuclear Hessian.
    pub reciprocity_max: Real,
}

fn validate_symmetric(matrix: ArrayView2<'_, Real>, name: &str) -> Result<()> {
    if matrix.nrows() != matrix.ncols() || matrix.iter().any(|value| !value.is_finite()) {
        return Err(Error::InvalidInput(format!(
            "{name} must be finite and square"
        )));
    }
    let scale = matrix.iter().fold(0.0_f64, |m, value| m.max(value.abs()));
    let tolerance = 64.0 * Real::EPSILON * matrix.nrows().max(1) as Real * scale;
    for i in 0..matrix.nrows() {
        for j in 0..i {
            if (matrix[[i, j]] - matrix[[j, i]]).abs() > tolerance {
                return Err(Error::InvalidInput(format!("{name} is asymmetric")));
            }
        }
    }
    Ok(())
}

/// Solve a dense stable electronic block once for all nuclear perturbations.
///
/// `electronic` is A `(n,n)`, `mixed` is B `(n,d)`, and `nuclear` is C `(d,d)`.
/// All blocks must use the same independent electronic coordinates, including
/// spin/occupation normalization and the connection for a moving AO basis.
/// The caller must qualify stationarity and the derivatives of its full energy.
/// This first dense molecular solver requires positive-definite A; it applies
/// no eigenvalue clipping, level shift, fitted screening, or nuclear projection.
///
/// `residual_tolerance` is a finite positive absolute bound for every element of
/// the ORIGINAL response equations. Failure or nonfinite output returns an error.
/// Inputs remain unchanged. The returned nuclear matrix is not symmetrized.
/// Numerically differentiated blocks are suitable for an independent diagnostic;
/// analytical nuclear Hessians require analytical input blocks.
pub fn solve_stationary_response(
    electronic: ArrayView2<'_, Real>,
    mixed: ArrayView2<'_, Real>,
    nuclear: ArrayView2<'_, Real>,
    residual_tolerance: Real,
) -> Result<StationaryResponse> {
    if !residual_tolerance.is_finite() || residual_tolerance <= 0.0 {
        return Err(Error::InvalidInput(
            "response residual tolerance must be finite and positive".into(),
        ));
    }
    validate_symmetric(electronic, "electronic Hessian")?;
    validate_symmetric(nuclear, "fixed-electronic nuclear Hessian")?;
    let n = electronic.nrows();
    let d = nuclear.nrows();
    if d == 0 || mixed.dim() != (n, d) || mixed.iter().any(|value| !value.is_finite()) {
        return Err(Error::InvalidInput(
            "incompatible or nonfinite mixed derivative block".into(),
        ));
    }
    let mut response = Array2::<Real>::zeros((n, d));
    if n > 0 {
        let a = DMatrix::from_fn(n, n, |i, j| electronic[[i, j]]);
        let rhs = DMatrix::from_fn(n, d, |i, j| -mixed[[i, j]]);
        let factor=a.cholesky().ok_or_else(|| Error::Numerical(
            "electronic response is not positive definite; qualify the root or treat its unresolved modes explicitly".into()))?;
        let solution = factor.solve(&rhs);
        for i in 0..n {
            for j in 0..d {
                response[[i, j]] = solution[(i, j)];
            }
        }
    }
    if response.iter().any(|value| !value.is_finite()) {
        return Err(Error::Numerical(
            "nonfinite electronic response solution".into(),
        ));
    }
    let mut residual_max = 0.0_f64;
    for i in 0..n {
        for j in 0..d {
            let mut residual = mixed[[i, j]];
            for k in 0..n {
                residual += electronic[[i, k]] * response[[k, j]];
            }
            if !residual.is_finite() {
                return Err(Error::Numerical("nonfinite response residual".into()));
            }
            residual_max = residual_max.max(residual.abs());
        }
    }
    if residual_max > residual_tolerance {
        return Err(Error::Convergence(format!(
            "electronic response residual {residual_max:e} exceeds {residual_tolerance:e}"
        )));
    }
    let relaxation = mixed.t().dot(&response);
    let hessian = &nuclear + &relaxation;
    if relaxation
        .iter()
        .chain(hessian.iter())
        .any(|value| !value.is_finite())
    {
        return Err(Error::Numerical("nonfinite relaxed nuclear Hessian".into()));
    }
    let mut reciprocity_max = 0.0_f64;
    for i in 0..d {
        for j in 0..i {
            reciprocity_max = reciprocity_max.max((hessian[[i, j]] - hessian[[j, i]]).abs());
        }
    }
    Ok(StationaryResponse {
        electronic: response,
        relaxation,
        hessian,
        residual_max,
        reciprocity_max,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn exactly_solvable_electronic_relaxation_retains_nuclear_instability() {
        // E(R,x)=1/2 R^T C R + x^T B R + 1/2 x^T A x.
        // Independent minimizers are x0=-R0/2+R1, x1=-R0/2.
        let a = array![[4., 0.], [0., 2.]];
        let b = array![[2., -4.], [1., 0.]];
        let c = array![[1., 0.], [0., 5.]];
        let out = solve_stationary_response(a.view(), b.view(), c.view(), 1e-13).unwrap();
        assert!((&out.electronic - array![[-0.5, 1.], [-0.5, 0.]])
            .iter()
            .all(|value| value.abs() < 1e-14));
        assert!((&out.hessian - array![[-0.5, 2.], [2., 1.]])
            .iter()
            .all(|value| value.abs() < 1e-14));
        assert!(out.residual_max < 1e-14 && out.reciprocity_max < 1e-14);
        let energy = |r0: f64, r1: f64| {
            let x0 = -0.5 * r0 + r1;
            let x1 = -0.5 * r0;
            0.5 * (r0 * r0 + 5. * r1 * r1)
                + x0 * (2. * r0 - 4. * r1)
                + x1 * r0
                + 2. * x0 * x0
                + x1 * x1
        };
        let step = 1e-3;
        let finite_difference =
            (energy(step, 0.) + energy(-step, 0.) - 2. * energy(0., 0.)) / (step * step);
        assert!((out.hessian[[0, 0]] - finite_difference).abs() < 1e-13);
        assert!(out.hessian[[0, 0]] < 0. && out.relaxation[[0, 0]] < 0.);
        assert_eq!(a, array![[4., 0.], [0., 2.]]);
    }

    #[test]
    fn rejects_invalid_unstable_and_nonfinite_blocks() {
        let b = array![[1.], [0.]];
        let c = array![[1.]];
        for a in [
            array![[1., 0.], [0., -1.]],
            array![[1., 0.], [0., 0.]],
            array![[1., 1.], [0., 1.]],
            array![[f64::NAN, 0.], [0., 1.]],
        ] {
            assert!(solve_stationary_response(a.view(), b.view(), c.view(), 1e-12).is_err());
        }
        let a = Array2::eye(2);
        for tolerance in [0., -1., f64::NAN, f64::INFINITY] {
            assert!(solve_stationary_response(a.view(), b.view(), c.view(), tolerance).is_err());
        }
        let bad_b = array![[f64::INFINITY], [0.]];
        assert!(solve_stationary_response(a.view(), bad_b.view(), c.view(), 1e-12).is_err());
        assert!(solve_stationary_response(a.view(), array![[1.]].view(), c.view(), 1e-12).is_err());
        let tiny = array![[1e-200]];
        let huge = array![[1e200]];
        assert!(solve_stationary_response(tiny.view(), huge.view(), c.view(), 1e-12).is_err());
    }

    #[test]
    fn empty_electronic_space_preserves_the_nuclear_block() {
        let a = Array2::zeros((0, 0));
        let b = Array2::zeros((0, 2));
        let c = array![[-1., 0.], [0., 2.]];
        let result = solve_stationary_response(a.view(), b.view(), c.view(), 1e-12).unwrap();
        assert_eq!(result.hessian, c);
        assert_eq!(result.relaxation, Array2::<Real>::zeros((2, 2)));
    }
}
