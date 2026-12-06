//! DLASET: Initialize matrix to given values
//!
//! Translated from LAPACK's dlaset.f
//!
//! Initializes the off-diagonal elements to ALPHA and diagonal to BETA.

use crate::Real;
use ndarray::Array2;

/// Matrix part to set
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LasetUplo {
    /// Upper triangular part
    Upper,
    /// Lower triangular part
    Lower,
    /// Full matrix
    Full,
}

/// Initialize matrix to given values
///
/// # Arguments
/// * `uplo` - Which part of matrix to set
/// * `alpha` - Value for off-diagonal elements
/// * `beta` - Value for diagonal elements
/// * `a` - Matrix to initialize (modified in-place)
pub fn dlaset(uplo: LasetUplo, alpha: Real, beta: Real, a: &mut Array2<Real>) {
    let (m, n) = a.dim();
    if m == 0 || n == 0 {
        return;
    }

    match uplo {
        LasetUplo::Upper => {
            // Set strictly upper triangular part to ALPHA
            for j in 1..n {
                for i in 0..j.min(m) {
                    a[[i, j]] = alpha;
                }
            }
        }
        LasetUplo::Lower => {
            // Set strictly lower triangular part to ALPHA
            for j in 0..m.min(n) {
                for i in (j + 1)..m {
                    a[[i, j]] = alpha;
                }
            }
        }
        LasetUplo::Full => {
            // Set entire matrix to ALPHA
            a.fill(alpha);
        }
    }

    // Set diagonal to BETA
    let min_dim = m.min(n);
    for i in 0..min_dim {
        a[[i, i]] = beta;
    }
}

/// Initialize full matrix
pub fn dlaset_full(alpha: Real, beta: Real, a: &mut Array2<Real>) {
    dlaset(LasetUplo::Full, alpha, beta, a);
}

/// Initialize upper triangular part
pub fn dlaset_upper(alpha: Real, beta: Real, a: &mut Array2<Real>) {
    dlaset(LasetUplo::Upper, alpha, beta, a);
}

/// Initialize lower triangular part
pub fn dlaset_lower(alpha: Real, beta: Real, a: &mut Array2<Real>) {
    dlaset(LasetUplo::Lower, alpha, beta, a);
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array2;

    #[test]
    fn test_dlaset_full() {
        let mut a = Array2::zeros((3, 3));
        dlaset_full(1.0, 2.0, &mut a);
        assert_eq!(a[[0, 0]], 2.0);
        assert_eq!(a[[0, 1]], 1.0);
        assert_eq!(a[[1, 0]], 1.0);
        assert_eq!(a[[1, 1]], 2.0);
        assert_eq!(a[[2, 2]], 2.0);
    }

    #[test]
    fn test_dlaset_upper() {
        let mut a = Array2::zeros((3, 3));
        a[[1, 0]] = 99.0; // Should remain unchanged
        dlaset_upper(1.0, 2.0, &mut a);
        assert_eq!(a[[0, 0]], 2.0);
        assert_eq!(a[[0, 1]], 1.0);
        assert_eq!(a[[1, 0]], 99.0); // Unchanged
        assert_eq!(a[[1, 1]], 2.0);
        assert_eq!(a[[1, 2]], 1.0);
    }

    #[test]
    fn test_dlaset_lower() {
        let mut a = Array2::zeros((3, 3));
        a[[0, 1]] = 99.0; // Should remain unchanged
        dlaset_lower(1.0, 2.0, &mut a);
        assert_eq!(a[[0, 0]], 2.0);
        assert_eq!(a[[0, 1]], 99.0); // Unchanged
        assert_eq!(a[[1, 0]], 1.0);
        assert_eq!(a[[1, 1]], 2.0);
        assert_eq!(a[[2, 0]], 1.0);
    }

    #[test]
    fn test_dlaset_empty() {
        let mut a = Array2::zeros((0, 0));
        dlaset_full(1.0, 2.0, &mut a);
        // Should not panic
    }

    #[test]
    fn test_dlaset_rectangular() {
        let mut a = Array2::zeros((2, 3));
        dlaset_full(1.0, 2.0, &mut a);
        assert_eq!(a[[0, 0]], 2.0);
        assert_eq!(a[[1, 1]], 2.0);
        assert_eq!(a[[0, 1]], 1.0);
        assert_eq!(a[[1, 2]], 1.0);
    }
}
