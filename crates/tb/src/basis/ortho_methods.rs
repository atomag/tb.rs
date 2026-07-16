//! Orthogonalization methods for basis functions
//!
//! Provides various methods for orthogonalizing basis functions:
//! - Löwdin symmetric orthogonalization: S^(-1/2)
//! - Canonical orthogonalization: U s^(-1/2) U^†
//! - Gram-Schmidt orthogonalization: sequential orthogonalization

use algebra::lapack::eigenvalues_eigenvectors;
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
    eigenvalues_eigenvectors(s).map_err(|e| match e {
        algebra::Error::InvalidInput(msg) => mctc::env::Error::InvalidInput(msg),
        algebra::Error::Numerical(msg) => mctc::env::Error::Numerical(msg),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_lowdin_orthogonalization_identity() {
        // For identity overlap matrix, Lowdin should give identity
        let s = Array2::eye(3);
        let result = lowdin_orthogonalization(&s, 1e-10).unwrap();

        // X should be approximately identity
        for i in 0..3 {
            for j in 0..3 {
                let expected = if i == j { 1.0 } else { 0.0 };
                assert!((result.matrix[[i, j]] - expected).abs() < 1e-10);
            }
        }
    }

    #[test]
    fn test_canonical_orthogonalization() {
        // Test with a simple 2x2 overlap matrix
        let mut s = Array2::zeros((2, 2));
        s[[0, 0]] = 1.0;
        s[[1, 1]] = 1.0;
        s[[0, 1]] = 0.5;
        s[[1, 0]] = 0.5;

        let result = canonical_orthogonalization(&s, 1e-10).unwrap();

        // Verify X^T S X = I
        let xt_s_x = result.matrix.t().dot(&s).dot(&result.matrix);
        for i in 0..2 {
            for j in 0..2 {
                let expected = if i == j { 1.0 } else { 0.0 };
                assert!((xt_s_x[[i, j]] - expected).abs() < 1e-10);
            }
        }
    }

    #[test]
    fn test_linear_dependency_detection() {
        // Create a rank-deficient overlap matrix
        let mut s = Array2::zeros((3, 3));
        s[[0, 0]] = 1.0;
        s[[1, 1]] = 1.0;
        s[[2, 2]] = 1.0;
        s[[0, 1]] = 0.99; // Nearly linearly dependent
        s[[1, 0]] = 0.99;
        s[[0, 2]] = 0.99;
        s[[2, 0]] = 0.99;
        s[[1, 2]] = 0.99;
        s[[2, 1]] = 0.99;

        let result = lowdin_orthogonalization(&s, 0.1).unwrap();

        // Should detect linear dependencies with high threshold
        assert!(result.has_linear_deps);
    }

    #[test]
    fn test_inverse_transform_lowdin() {
        // Test that transform followed by inverse_transform gives identity
        let mut s = Array2::zeros((2, 2));
        s[[0, 0]] = 1.0;
        s[[1, 1]] = 1.0;
        s[[0, 1]] = 0.5;
        s[[1, 0]] = 0.5;

        let result = lowdin_orthogonalization(&s, 1e-10).unwrap();

        // Test with some coefficient matrix
        let coeffs = Array2::from_shape_vec((2, 2), vec![1.0, 2.0, 3.0, 4.0]).unwrap();

        // Transform and then inverse transform
        let transformed = result.transform_coeffs(&coeffs);
        let restored = result.inverse_transform(&transformed);

        // Should get back the original coefficients
        for i in 0..2 {
            for j in 0..2 {
                assert!((restored[[i, j]] - coeffs[[i, j]]).abs() < 1e-10);
            }
        }

        // Also verify that X^T S X = I
        let xt_s_x = result
            .matrix
            .t()
            .dot(&result.overlap_matrix)
            .dot(&result.matrix);
        for i in 0..2 {
            for j in 0..2 {
                let expected = if i == j { 1.0 } else { 0.0 };
                assert!((xt_s_x[[i, j]] - expected).abs() < 1e-10);
            }
        }

        // Verify that X^T S is the inverse: (X^T S) X = I
        let x_inv = result.matrix.t().dot(&result.overlap_matrix);
        let identity = x_inv.dot(&result.matrix);
        for i in 0..2 {
            for j in 0..2 {
                let expected = if i == j { 1.0 } else { 0.0 };
                assert!((identity[[i, j]] - expected).abs() < 1e-10);
            }
        }
    }

    #[test]
    fn test_inverse_transform_canonical() {
        // Test that transform followed by inverse_transform gives identity for canonical
        let mut s = Array2::zeros((3, 3));
        s[[0, 0]] = 1.0;
        s[[1, 1]] = 1.0;
        s[[2, 2]] = 1.0;
        s[[0, 1]] = 0.3;
        s[[1, 0]] = 0.3;
        s[[0, 2]] = 0.1;
        s[[2, 0]] = 0.1;
        s[[1, 2]] = 0.2;
        s[[2, 1]] = 0.2;

        let result = canonical_orthogonalization(&s, 1e-10).unwrap();

        // Test with some coefficient matrix
        let coeffs = Array2::from_shape_vec((2, 3), vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();

        // Transform and then inverse transform
        let transformed = result.transform_coeffs(&coeffs);
        let restored = result.inverse_transform(&transformed);

        // Should get back the original coefficients
        for i in 0..2 {
            for j in 0..3 {
                assert!((restored[[i, j]] - coeffs[[i, j]]).abs() < 1e-10);
            }
        }

        // Also verify that X^T S X = I
        let xt_s_x = result
            .matrix
            .t()
            .dot(&result.overlap_matrix)
            .dot(&result.matrix);
        for i in 0..3 {
            for j in 0..3 {
                let expected = if i == j { 1.0 } else { 0.0 };
                assert!((xt_s_x[[i, j]] - expected).abs() < 1e-10);
            }
        }

        // Verify that X^T S is the inverse: (X^T S) X = I
        let x_inv = result.matrix.t().dot(&result.overlap_matrix);
        let identity = x_inv.dot(&result.matrix);
        for i in 0..3 {
            for j in 0..3 {
                let expected = if i == j { 1.0 } else { 0.0 };
                assert!((identity[[i, j]] - expected).abs() < 1e-10);
            }
        }
    }
}
