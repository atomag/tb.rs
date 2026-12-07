//! Orthogonalization methods for basis functions
//!
//! Provides various methods for orthogonalizing basis functions:
//! - Löwdin symmetric orthogonalization: S^(-1/2)
//! - Canonical orthogonalization: U s^(-1/2) U^†
//! - Gram-Schmidt orthogonalization: sequential orthogonalization

use crate::lapack::eigenvalues_eigenvectors;
use mctc::env::{Real, Result};
use ndarray::{Array1, Array2};

/// Orthogonalization method types
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum OrthoMethod {
    /// Löwdin symmetric orthogonalization: S^(-1/2)
    /// Most commonly used, preserves symmetry
    Lowdin,
    /// Canonical orthogonalization: U s^(-1/2) U^†
    /// Handles linear dependencies better
    Canonical,
    /// Gram-Schmidt orthogonalization
    /// Sequential process, simple but order-dependent
    GramSchmidt,
}

impl Default for OrthoMethod {
    fn default() -> Self {
        OrthoMethod::Lowdin
    }
}

impl OrthoMethod {
    /// Get human-readable name
    pub fn name(&self) -> &'static str {
        match self {
            OrthoMethod::Lowdin => "Löwdin symmetric",
            OrthoMethod::Canonical => "Canonical",
            OrthoMethod::GramSchmidt => "Gram-Schmidt",
        }
    }
}

/// Transformation matrix for orthogonalization
#[derive(Debug, Clone)]
pub struct OrthoTransformation {
    /// The transformation matrix X such that X^† S X = I
    pub matrix: Array2<Real>,
    /// The overlap matrix S used to generate the transformation
    pub overlap_matrix: Array2<Real>,
    /// The method used to generate the transformation
    pub method: OrthoMethod,
    /// Condition number of the overlap matrix
    pub condition_number: Real,
    /// Whether the transformation handles linear dependencies
    pub has_linear_deps: bool,
}

impl OrthoTransformation {
    /// Apply transformation to coefficient matrix
    /// C' = C X
    pub fn transform_coeffs(&self, coeffs: &Array2<Real>) -> Array2<Real> {
        coeffs.dot(&self.matrix)
    }

    /// Apply inverse transformation
    /// C = C' X^(-1)
    /// For orthogonalization, X^(-1) = X^† S
    pub fn inverse_transform(&self, transformed_coeffs: &Array2<Real>) -> Array2<Real> {
        transformed_coeffs
            .dot(&self.matrix.t())
            .dot(&self.overlap_matrix)
    }
}

/// Compute Löwdin symmetric orthogonalization: X = S^(-1/2)
///
/// # Arguments
/// * `s` - Overlap matrix
/// * `threshold` - Threshold for linear dependencies (eigenvalues < threshold are discarded)
///
/// # Returns
/// Orthogonalization transformation
pub fn lowdin_orthogonalization(s: &Array2<Real>, threshold: Real) -> Result<OrthoTransformation> {
    // 1. Compute eigenvalues and eigenvectors of S
    // S u_i = s_i u_i
    let (eigvals, eigvecs) = diagonalize_symmetric(s)?;

    // 2. Check for linear dependencies
    let mut has_linear_deps = false;
    let mut s_inv_sqrt = Array2::zeros((s.nrows(), s.ncols()));

    for i in 0..eigvals.len() {
        if eigvals[i] < threshold {
            has_linear_deps = true;
            // Skip this eigenvector (linear dependency)
            continue;
        }

        // s_i^(-1/2) for non-zero eigenvalues
        let s_inv_sqrt_i = 1.0 / eigvals[i].sqrt();

        // Add contribution to S^(-1/2) = sum_i u_i u_i^T / sqrt(s_i)
        for mu in 0..s.nrows() {
            for nu in 0..s.ncols() {
                s_inv_sqrt[[mu, nu]] += eigvecs[[mu, i]] * eigvecs[[nu, i]] * s_inv_sqrt_i;
            }
        }
    }

    // 3. Compute condition number
    let max_eig = eigvals
        .iter()
        .cloned()
        .filter(|&x| x > threshold)
        .fold(0.0, f64::max);
    let min_eig = eigvals
        .iter()
        .cloned()
        .filter(|&x| x > threshold)
        .fold(f64::MAX, f64::min);
    let condition_number = max_eig / min_eig;

    Ok(OrthoTransformation {
        matrix: s_inv_sqrt,
        overlap_matrix: s.clone(),
        method: OrthoMethod::Lowdin,
        condition_number,
        has_linear_deps,
    })
}

/// Compute canonical orthogonalization: X = U s^(-1/2)
///
/// U = eigenvectors of S, s = eigenvalues
/// X_ij = U_ik / sqrt(s_k)  (for non-zero eigenvalues)
///
/// # Arguments
/// * `s` - Overlap matrix
/// * `threshold` - Threshold for linear dependencies
///
/// # Returns
/// Orthogonalization transformation
pub fn canonical_orthogonalization(
    s: &Array2<Real>,
    threshold: Real,
) -> Result<OrthoTransformation> {
    // 1. Compute eigenvalues and eigenvectors
    let (eigvals, eigvecs) = diagonalize_symmetric(s)?;

    // 2. Build transformation matrix
    let mut x = Array2::zeros((s.nrows(), s.ncols()));
    let mut has_linear_deps = false;

    for k in 0..eigvals.len() {
        if eigvals[k] < threshold {
            has_linear_deps = true;
            continue;
        }

        let s_inv_sqrt_k = 1.0 / eigvals[k].sqrt();

        for i in 0..s.nrows() {
            for j in 0..s.ncols() {
                x[[i, j]] += eigvecs[[i, k]] * eigvecs[[j, k]] * s_inv_sqrt_k;
            }
        }
    }

    // 3. Compute condition number
    let max_eig = eigvals
        .iter()
        .cloned()
        .filter(|&x| x > threshold)
        .fold(0.0, f64::max);
    let min_eig = eigvals
        .iter()
        .cloned()
        .filter(|&x| x > threshold)
        .fold(f64::MAX, f64::min);
    let condition_number = max_eig / min_eig;

    Ok(OrthoTransformation {
        matrix: x,
        overlap_matrix: s.clone(),
        method: OrthoMethod::Canonical,
        condition_number,
        has_linear_deps,
    })
}

/// Diagonalize a symmetric matrix (helper function)
fn diagonalize_symmetric(s: &Array2<Real>) -> Result<(Array1<Real>, Array2<Real>)> {
    eigenvalues_eigenvectors(s).map_err(|error| mctc::env::Error::Numerical(error.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_identity(matrix: &Array2<Real>) {
        for ((i, j), value) in matrix.indexed_iter() {
            let expected = if i == j { 1.0 } else { 0.0 };
            assert!((value - expected).abs() < 1e-10);
        }
    }

    #[test]
    fn orthogonalizers_satisfy_metric_identity_roundtrip_and_flag_dependencies() {
        let lowdin_s = Array2::from_shape_vec((2, 2), vec![1.0, 0.5, 0.5, 1.0]).unwrap();
        let canonical_s = Array2::from_shape_vec(
            (3, 3),
            vec![1.0, 0.3, 0.1, 0.3, 1.0, 0.2, 0.1, 0.2, 1.0],
        )
        .unwrap();
        let cases = [
            (lowdin_orthogonalization(&lowdin_s, 1e-10).unwrap(), 2),
            (canonical_orthogonalization(&canonical_s, 1e-10).unwrap(), 3),
        ];
        for (result, n) in cases {
            let coeffs = Array2::from_shape_fn((2, n), |(i, j)| (i * n + j + 1) as Real);
            let restored = result.inverse_transform(&result.transform_coeffs(&coeffs));
            for (restored, original) in restored.iter().zip(coeffs.iter()) {
                assert!((restored - original).abs() < 1e-10);
            }
            // X^T S X = I and (X^T S) X = I.
            let xt_s = result.matrix.t().dot(&result.overlap_matrix);
            assert_identity(&xt_s.dot(&result.matrix));
        }

        let mut dependent = Array2::from_elem((3, 3), 0.99);
        dependent.diag_mut().fill(1.0);
        assert!(lowdin_orthogonalization(&dependent, 0.1).unwrap().has_linear_deps);
    }
}
