//! Coordination number calculation
//!
//! Reference: mctc-lib/src/mctc/ncoord/*.f90

use crate::env::Real;

/// ERF coordination number (GFN2 default)
pub mod erf;

/// Exponential coordination number (GFN1)
pub mod exp;

/// D4-specific coordination number
pub mod d4;

/// Tests for all coordination number implementations
#[cfg(test)]
pub mod tests;

/// Coordination number function type
pub type CNFunction = fn(Real, Real, Real) -> Real;

/// Coordination number derivative type
pub type CNDerivative = fn(Real, Real, Real) -> Real;

/// Calculate coordination numbers for all atoms
///
/// # Arguments
/// * `distances` - Distance matrix
/// * `rcov` - Covalent radii for each atom
/// * `cn_func` - Coordination number function
pub fn calculate_cn_matrix(
    distances: &ndarray::Array2<Real>,
    rcov: &[Real],
    cn_func: CNFunction,
) -> ndarray::Array1<Real> {
    let n = distances.shape()[0];
    let mut cn = ndarray::Array1::zeros(n);

    for i in 0..n {
        let mut cni = 0.0;
        for j in 0..n {
            if i != j {
                let r = distances[[i, j]];
                let rc = rcov[i] + rcov[j];
                cni += cn_func(r, rc, 0.0);
            }
        }
        cn[i] = cni;
    }

    cn
}

/// Calculate coordination number derivatives
pub fn calculate_cn_derivatives(
    distances: &ndarray::Array2<Real>,
    rcov: &[Real],
    cn_deriv: CNDerivative,
) -> ndarray::Array3<Real> {
    let n = distances.shape()[0];
    let mut dcn = ndarray::Array3::zeros((n, n, 3));

    // Simplified - full implementation would include distance vectors
    for i in 0..n {
        for j in 0..n {
            if i != j {
                let r = distances[[i, j]];
                let rc = rcov[i] + rcov[j];
                let dcn_dr = cn_deriv(r, rc, 0.0);
                // Store derivative magnitude
                dcn[[i, j, 0]] = dcn_dr;
            }
        }
    }

    dcn
}
