use crate::error::Error;
use nalgebra::{DMatrix, SymmetricEigen};
use ndarray::{Array1, Array2};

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
    // Fortran diagonalizers operate on symmetric inputs; enforce this numerically.
    let h_sym = symmetrize(hamiltonian);
    let s_sym = symmetrize(overlap);

    match crate::lapack::solve_generalized_eigenvalue(&h_sym, &s_sym) {
        Ok((eigs, coeffs)) => {
            let mut coeffs_norm = coeffs.clone();
            if normalize_s_orthonormal(&mut coeffs_norm, &s_sym).is_ok() {
                let ortho_err = check_orthonormality(&coeffs_norm, &s_sym);
                if ortho_err.is_finite() && ortho_err < 1.0e-6 {
                    return Ok((eigs, coeffs_norm));
                }
            }
            solve_with_robust_overlap(&h_sym, &s_sym)
        }
        Err(_primary_error) => solve_with_robust_overlap(&h_sym, &s_sym),
    }
}

fn solve_with_robust_overlap(
    hamiltonian: &Array2<f64>,
    overlap: &Array2<f64>,
) -> Result<(Array1<f64>, Array2<f64>)> {
    if hamiltonian.nrows() != hamiltonian.ncols() || overlap.nrows() != overlap.ncols() {
        return Err(Error::Numerical(
            "generalized_eigenvalue: input matrices must be square".to_string(),
        ));
    }
    if hamiltonian.nrows() != overlap.nrows() {
        return Err(Error::Numerical(
            "generalized_eigenvalue: Hamiltonian and overlap dimensions mismatch".to_string(),
        ));
    }

    let n = overlap.nrows();
    let h_sym = symmetrize(hamiltonian);
    let s_sym = symmetrize(overlap);

    let s_matrix = to_dmatrix(&s_sym);
    let s_eig = SymmetricEigen::new(s_matrix);

    let max_overlap_eig = s_eig
        .eigenvalues
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    if !max_overlap_eig.is_finite() {
        return Err(Error::Numerical(
            "generalized_eigenvalue: overlap eigendecomposition failed".to_string(),
        ));
    }

    let min_allowed = (n as f64 * f64::EPSILON * max_overlap_eig.abs()).max(1.0e-12);
    let reg_inv_sqrt = DMatrix::from_diagonal(
        &s_eig
            .eigenvalues
            .map(|lambda| 1.0 / lambda.max(min_allowed).sqrt()),
    );
    let x = &s_eig.eigenvectors * reg_inv_sqrt;

    let h_matrix = to_dmatrix(&h_sym);
    let h_ortho = x.transpose() * h_matrix * &x;
    let h_ortho_sym = (&h_ortho + h_ortho.transpose()) * 0.5;
    let h_eig = SymmetricEigen::new(h_ortho_sym);

    let coeffs = x * h_eig.eigenvectors;
    let coeffs_array = to_array2(&coeffs);
    let mut eigenvalues = Array1::from_vec(h_eig.eigenvalues.iter().copied().collect());
    let mut eigenvectors = Array2::zeros((n, n));

    let mut indices: Vec<usize> = (0..n).collect();
    indices.sort_by(|&i, &j| eigenvalues[i].total_cmp(&eigenvalues[j]));
    let sorted_values: Vec<f64> = indices.iter().map(|&i| eigenvalues[i]).collect();
    eigenvalues = Array1::from_vec(sorted_values);

    for (new_i, &old_i) in indices.iter().enumerate() {
        eigenvectors
            .column_mut(new_i)
            .assign(&coeffs_array.column(old_i));
    }

    normalize_s_orthonormal(&mut eigenvectors, &s_sym)?;
    Ok((eigenvalues, eigenvectors))
}

fn symmetrize(matrix: &Array2<f64>) -> Array2<f64> {
    (matrix + &matrix.t()) * 0.5
}

fn normalize_s_orthonormal(coeffs: &mut Array2<f64>, overlap: &Array2<f64>) -> Result<()> {
    let n = coeffs.ncols();
    for col in 0..n {
        let c = coeffs.column(col).to_owned();
        let sc = overlap.dot(&c);
        let norm2 = c.dot(&sc);
        if !norm2.is_finite() {
            return Err(Error::Numerical(
                "generalized_eigenvalue: invalid normalization encountered".to_string(),
            ));
        }
        let scale = norm2.abs().max(1.0e-16).sqrt();
        coeffs.column_mut(col).mapv_inplace(|x| x / scale);
    }
    Ok(())
}

fn to_dmatrix(array: &Array2<f64>) -> DMatrix<f64> {
    let (rows, cols) = array.dim();
    let mut data = Vec::with_capacity(rows * cols);
    for i in 0..rows {
        for j in 0..cols {
            data.push(array[[i, j]]);
        }
    }
    DMatrix::from_row_slice(rows, cols, &data)
}

fn to_array2(matrix: &DMatrix<f64>) -> Array2<f64> {
    let (rows, cols) = (matrix.nrows(), matrix.ncols());
    let mut array = Array2::zeros((rows, cols));
    for i in 0..rows {
        for j in 0..cols {
            array[[i, j]] = matrix[(i, j)];
        }
    }
    array
}

/// Check orthonormality of MO coefficients
/// C^T * S * C should be identity
pub fn check_orthonormality(coeffs: &Array2<f64>, overlap: &Array2<f64>) -> f64 {
    let ct_s_c = coeffs.t().dot(overlap).dot(coeffs);
    let identity: Array2<f64> = Array2::eye(ct_s_c.nrows());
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
    fn test_solve_generalized_eigenvalue_regularizes_indefinite_overlap() {
        let h = array![[0.9, 0.2], [0.2, 1.4]];
        let s = array![[1.0, 1.000000000001], [1.000000000001, 1.0]];

        let (eigvals, eigvecs) = solve_generalized_eigenvalue(&h, &s).unwrap();

        assert_eq!(eigvals.len(), 2);
        assert_eq!(eigvecs.dim(), (2, 2));
        assert!(eigvals.iter().all(|v| v.is_finite()));
        assert!(eigvecs.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn test_solve_generalized_eigenvalue_symmetrizes_inputs() {
        let h = array![[1.0, 0.5], [0.50000001, 2.0]];
        let s = array![[1.0, 0.2], [0.19999999, 1.0]];

        let (eigvals, eigvecs) = solve_generalized_eigenvalue(&h, &s).unwrap();
        assert!(eigvals[0] < eigvals[1]);

        let s_sym = (s.clone() + s.t()) * 0.5;
        let ortho = check_orthonormality(&eigvecs, &s_sym);
        assert!(
            ortho < 1e-8,
            "symmetrized orthonormality check failed: {}",
            ortho
        );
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
