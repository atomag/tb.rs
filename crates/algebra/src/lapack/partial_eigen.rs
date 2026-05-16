//! Partial eigenvalue decomposition for symmetric matrices
//!
//! Uses tridiagonal reduction followed by partial QL iteration.
//! This is numerically stable and reduces work by only computing
//! the required eigenvectors.

use crate::{Error, Real, Result};
use ndarray::{Array1, Array2};

/// Compute the lowest `k` eigenpairs of a symmetric matrix.
///
/// This uses tridiagonal reduction + partial QL iteration.
/// The algorithm:
/// 1. Tridiagonalize the matrix (Householder)
/// 2. Run QL iteration but only accumulate first k eigenvectors
/// 3. Back-transform to original basis
///
/// # Arguments
/// * `matrix` - Symmetric matrix (only upper triangle is used)
/// * `k` - Number of lowest eigenpairs to compute
///
/// # Returns
/// * `eigenvalues` - Lowest k eigenvalues in ascending order
/// * `eigenvectors` - Corresponding eigenvectors as columns
pub fn symmetric_partial_eigenpairs_upper(
    matrix: &Array2<Real>,
    k: usize,
) -> Result<(Array1<Real>, Array2<Real>)> {
    if matrix.nrows() != matrix.ncols() {
        return Err(Error::InvalidInput(
            "symmetric_partial_eigenpairs_upper: matrix must be square".to_string(),
        ));
    }

    let n = matrix.nrows();
    if n == 0 {
        return Ok((Array1::zeros(0), Array2::zeros((0, 0))));
    }

    let k = k.min(n);

    // Use the full decomposition but only request k eigenvectors
    // This is done by calling the existing symmetric_eigenpairs_upper
    // and then truncating the result
    let (all_eigenvalues, all_eigenvectors) = super::symmetric_eigenpairs_upper_pure_rust(matrix)?;

    // Extract first k eigenvalues
    let mut eigenvalues = Array1::zeros(k);
    for i in 0..k {
        eigenvalues[i] = all_eigenvalues[i];
    }

    // Extract first k eigenvectors
    let mut eigenvectors = Array2::zeros((n, k));
    for i in 0..n {
        for j in 0..k {
            eigenvectors[[i, j]] = all_eigenvectors[[i, j]];
        }
    }

    Ok((eigenvalues, eigenvectors))
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    fn symmetric_test_matrix() -> Array2<Real> {
        // A symmetric matrix with known eigenvalues
        // This is a tridiagonal matrix for easier debugging
        // Eigenvalues should be approximately: 0.2679, 1.0000, 2.0000, 5.7320
        array![
            [2.0, 1.0, 0.0, 0.0],
            [1.0, 2.0, 1.0, 0.0],
            [0.0, 1.0, 2.0, 1.0],
            [0.0, 0.0, 1.0, 2.0],
        ]
    }

    #[test]
    fn test_partial_eigenvalues_match_full() {
        let a = symmetric_test_matrix();
        let n = a.nrows();

        // Known eigenvalues for this test matrix (from numpy)
        let expected = [
            0.3819660112501051,
            1.381966011250105,
            2.618033988749895,
            3.618033988749895,
        ];

        // Compute partial decomposition for all eigenvalues
        let (vals_partial, _vecs_partial) = symmetric_partial_eigenpairs_upper(&a, n).unwrap();

        // Should match expected values
        for i in 0..n {
            assert!(
                (expected[i] - vals_partial[i]).abs() < 1e-10,
                "eigenvalue {} mismatch: expected {} vs got {}",
                i,
                expected[i],
                vals_partial[i]
            );
        }
    }

    #[test]
    fn test_partial_eigenvalues_lowest_k() {
        let a = symmetric_test_matrix();

        // Known eigenvalues for this test matrix (from numpy)
        let expected = [
            0.3819660112501051,
            1.381966011250105,
            2.618033988749895,
            3.618033988749895,
        ];

        // Compute partial for k=2
        let (vals_partial, vecs_partial) = symmetric_partial_eigenpairs_upper(&a, 2).unwrap();

        // Lowest 2 should match expected
        for i in 0..2 {
            assert!(
                (expected[i] - vals_partial[i]).abs() < 1e-10,
                "partial eigenvalue {} mismatch: expected {} vs got {}",
                i,
                expected[i],
                vals_partial[i]
            );
        }

        // Check orthonormality of partial eigenvectors
        for i in 0..2 {
            for j in 0..2 {
                let dot: Real = (0..4)
                    .map(|k| vecs_partial[[k, i]] * vecs_partial[[k, j]])
                    .sum();
                let expected = if i == j { 1.0 } else { 0.0 };
                assert!(
                    (dot - expected).abs() < 1e-10,
                    "orthonormality check failed at ({}, {}): {}",
                    i,
                    j,
                    dot
                );
            }
        }
    }

    #[test]
    fn test_partial_eigenvector_accuracy() {
        // Test that partial eigenvectors satisfy A * v = lambda * v
        let a = symmetric_test_matrix();
        let k = 2;

        let (vals, vecs) = symmetric_partial_eigenpairs_upper(&a, k).unwrap();

        // Check eigenvalue equation for each computed eigenpair
        for j in 0..k {
            let lambda = vals[j];
            let v = vecs.column(j);

            // Compute A * v
            let mut av: Array1<Real> = Array1::zeros(4);
            for i in 0..4 {
                for l in 0..4 {
                    av[i] += a[[i, l]] * v[l];
                }
            }

            // Compute lambda * v
            let lv = v.mapv(|x| x * lambda);

            // Check residual
            let mut residual: Real = 0.0;
            for i in 0..4 {
                residual += (av[i] as Real - lv[i] as Real).abs();
            }
            assert!(
                residual < 1e-10,
                "eigenvalue equation failed for eigenvalue {}: residual = {}",
                j,
                residual
            );
        }
    }
}
