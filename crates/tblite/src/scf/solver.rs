use ndarray::{Array1, Array2};
use ndarray_linalg::UPLO;
use thiserror::Error;

#[derive(Error, Debug)]
pub enum Error {
    #[error("Numerical error: {0}")]
    Numerical(String),
    #[error("Linalg error: {0}")]
    Linalg(#[from] ndarray_linalg::error::LinalgError),
}

pub type Result<T> = std::result::Result<T, Error>;

/// Solve generalized eigenvalue problem H*C = S*C*E
///
/// Returns: (eigenvalues, eigenvectors)
/// - eigenvalues: sorted in ascending order
/// - eigenvectors: columns are eigenvectors, normalized such that C^T * S * C = I
pub fn solve_generalized_eigenvalue(
    hamiltonian: &Array2<f64>,
    overlap: &Array2<f64>,
) -> Result<(Array1<f64>, Array2<f64>)> {
    // Use LAPACK's dsygv or dsygvd
    // dsygv: Generalized symmetric-definite eigenvalue problem

    // In Rust with ndarray-linalg:
    use ndarray_linalg::eigh::Eigh;

    // Convert to column-major for LAPACK
    let (eigenvalues, (_, eigenvectors)) = (hamiltonian, overlap)
        .eigh(UPLO::Upper)?;

    // Sort by eigenvalue
    let mut indices: Vec<usize> = (0..eigenvalues.len()).collect();
    indices.sort_by(|&i, &j| eigenvalues[i].partial_cmp(&eigenvalues[j]).unwrap());

    let sorted_eigenvalues = Array1::from_vec(
        indices.iter().map(|&i| eigenvalues[i]).collect()
    );

    let mut sorted_eigenvectors = Array2::zeros(eigenvectors.raw_dim());
    for (new_i, &old_i) in indices.iter().enumerate() {
        sorted_eigenvectors.column_mut(new_i).assign(&eigenvectors.column(old_i));
    }

    Ok((sorted_eigenvalues, sorted_eigenvectors))
}

/// Check orthonormality of MO coefficients
/// C^T * S * C should be identity
pub fn check_orthonormality(
    coeffs: &Array2<f64>,
    overlap: &Array2<f64>,
) -> f64 {
    let ct_s_c = coeffs.t().dot(overlap).dot(coeffs);
    let identity = Array2::eye(ct_s_c.nrows());
    (ct_s_c - identity).mapv(|x| x.abs()).sum()
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn test_solve_generalized_eigenvalue() {
        // Simple 2x2 test case
        let h = array![[1.0, 0.5], [0.5, 2.0]];
        let s = array![[1.0, 0.2], [0.2, 1.0]];

        let (eigvals, eigvecs) = solve_generalized_eigenvalue(&h, &s).unwrap();

        // Check eigenvalues are sorted
        assert!(eigvals[0] < eigvals[1]);

        // Check orthonormality
        let ortho = check_orthonormality(&eigvecs, &s);
        assert!(ortho < 1e-10, "Orthonormality check failed: {}", ortho);
    }

    #[test]
    fn test_orthonormality() {
        // Test with identity overlap (should be orthonormal)
        let coeffs = array![[1.0, 0.0], [0.0, 1.0]];
        let s = Array2::eye(2);

        let ortho = check_orthonormality(&coeffs, &s);
        assert!(ortho < 1e-10);
    }
}
