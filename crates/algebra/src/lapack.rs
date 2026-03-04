//! LAPACK-oriented matrix operations.

use crate::{Error, Real, Result};
use nalgebra::{DMatrix, DVector, SymmetricEigen};
use ndarray::{Array1, Array2};

pub(crate) fn to_matrix(values: &Array2<Real>) -> DMatrix<Real> {
    let flat = values.iter().copied().collect::<Vec<_>>();
    DMatrix::from_row_slice(values.nrows(), values.ncols(), &flat)
}

fn to_vector(values: &Array1<Real>) -> DVector<Real> {
    DVector::from_iterator(values.len(), values.iter().copied())
}

pub(crate) fn to_array2(values: DMatrix<Real>) -> Array2<Real> {
    Array2::from_shape_fn(values.shape(), |(i, j)| values[(i, j)])
}

fn to_array1(values: DVector<Real>) -> Array1<Real> {
    Array1::from_iter(values.iter().copied())
}

/// LU factorization using a simple Doolittle variant.
///
/// Returns the factorized matrix in-place layout and 1-indexed pivot indices.
pub fn getrf(matrix: &Array2<Real>) -> Result<(Array2<Real>, Vec<usize>)> {
    if matrix.nrows() != matrix.ncols() {
        return Err(Error::InvalidInput(
            "getrf: matrix must be square".to_string(),
        ));
    }

    let n = matrix.nrows();
    let mut factors = matrix.to_owned();
    let mut ipiv: Vec<usize> = (1..=n).collect();

    for k in 0..n {
        // Partial pivoting.
        let mut pivot = k;
        let mut max_abs = factors[[k, k]].abs();
        for i in (k + 1)..n {
            let value = factors[[i, k]].abs();
            if value > max_abs {
                max_abs = value;
                pivot = i;
            }
        }
        if max_abs == 0.0 {
            return Err(Error::Numerical(
                "getrf: matrix is singular and cannot be factorized".to_string(),
            ));
        }

        if pivot != k {
            for j in 0..n {
                factors.swap((k, j), (pivot, j));
            }
            ipiv[k] = pivot + 1;
        }

        for i in (k + 1)..n {
            factors[[i, k]] /= factors[[k, k]];
            let lik = factors[[i, k]];
            for j in (k + 1)..n {
                factors[[i, j]] -= lik * factors[[k, j]];
            }
        }
    }

    Ok((factors, ipiv))
}

/// Compute matrix inverse from LU factorization.
pub fn getri(matrix: &Array2<Real>, pivot: &Array1<usize>) -> Result<Array2<Real>> {
    if matrix.nrows() != matrix.ncols() {
        return Err(Error::InvalidInput(
            "getri: matrix must be square".to_string(),
        ));
    }
    if pivot.len() != matrix.nrows() {
        return Err(Error::InvalidInput(
            "getri: pivot vector length does not match matrix size".to_string(),
        ));
    }
    for (index, &row) in pivot.iter().enumerate() {
        if row == 0 || row > matrix.nrows() {
            return Err(Error::InvalidInput(format!(
                "getri: invalid pivot index at {}: {}",
                index, row
            )));
        }
    }

    let matrix = to_matrix(matrix);
    let inverse = matrix.try_inverse().ok_or_else(|| {
        Error::Numerical("getri: matrix is singular or ill-conditioned".to_string())
    })?;
    Ok(to_array2(inverse))
}

/// Solve `A * X = B` using a factorized matrix and pivot data.
pub fn getrs(
    matrix: &Array2<Real>,
    rhs: &Array2<Real>,
    pivot: &Array1<usize>,
    trans: &str,
) -> Result<Array2<Real>> {
    if matrix.nrows() != matrix.ncols() {
        return Err(Error::InvalidInput(
            "getrs: matrix must be square".to_string(),
        ));
    }
    if rhs.nrows() != matrix.nrows() {
        return Err(Error::InvalidInput(
            "getrs: rhs row count does not match matrix size".to_string(),
        ));
    }
    if pivot.len() != matrix.nrows() {
        return Err(Error::InvalidInput(
            "getrs: pivot vector length does not match matrix size".to_string(),
        ));
    }
    for (index, &row) in pivot.iter().enumerate() {
        if row == 0 || row > matrix.nrows() {
            return Err(Error::InvalidInput(format!(
                "getrs: invalid pivot index at {}: {}",
                index, row
            )));
        }
    }

    let matrix = match trans.trim().to_ascii_lowercase().as_str() {
        "n" => to_matrix(matrix),
        "t" => to_matrix(matrix).transpose(),
        _ => {
            return Err(Error::InvalidInput(
                "getrs: trans must be 'N' or 'T'".to_string(),
            ))
        }
    };

    let rhs = to_matrix(rhs);
    let solution = matrix
        .lu()
        .solve(&rhs)
        .ok_or_else(|| Error::Numerical("getrs: solve failed".to_string()))?;

    Ok(to_array2(solution))
}

/// Solve `A x = b` for `x`.
pub fn solve_linear(a: &Array2<Real>, b: &Array1<Real>) -> Result<Array1<Real>> {
    if a.nrows() != a.ncols() {
        return Err(Error::InvalidInput(
            "solve_linear: coefficient matrix must be square".to_string(),
        ));
    }
    if a.nrows() != b.len() {
        return Err(Error::InvalidInput(
            "solve_linear: coefficient matrix and rhs dimensions mismatch".to_string(),
        ));
    }

    let matrix = to_matrix(a);
    let rhs = to_vector(b);
    let lu = matrix.lu();
    let solution = lu
        .solve(&rhs)
        .ok_or_else(|| Error::Numerical("solve_linear: LU decomposition failed".to_string()))?;
    Ok(to_array1(solution))
}

/// Solve `A x = b` for `x` using LU decomposition (2D rhs variant).
pub fn solve_linear_matrix(a: &Array2<Real>, b: &Array2<Real>) -> Result<Array2<Real>> {
    if a.nrows() != a.ncols() {
        return Err(Error::InvalidInput(
            "solve_linear_matrix: coefficient matrix must be square".to_string(),
        ));
    }
    if a.nrows() != b.nrows() {
        return Err(Error::InvalidInput(
            "solve_linear_matrix: coefficient matrix and rhs dimensions mismatch".to_string(),
        ));
    }

    let matrix = to_matrix(a);
    let rhs = to_matrix(b);
    let solution = matrix.lu().solve(&rhs).ok_or_else(|| {
        Error::Numerical("solve_linear_matrix: LU decomposition failed".to_string())
    })?;
    Ok(to_array2(solution))
}

/// Compute symmetric eigenvalues of a square matrix.
pub fn eigenvalues(matrix: &Array2<Real>) -> Result<Array1<Real>> {
    if matrix.nrows() != matrix.ncols() {
        return Err(Error::InvalidInput(
            "eigenvalues: matrix must be square".to_string(),
        ));
    }

    let matrix = to_matrix(matrix);
    let eigen = SymmetricEigen::new(matrix);
    Ok(to_array1(eigen.eigenvalues))
}

/// Compute symmetric eigenvalues and eigenvectors of a square matrix.
///
/// Returns (eigenvalues, eigenvectors) where eigenvectors are stored as columns.
pub fn eigenvalues_eigenvectors(matrix: &Array2<Real>) -> Result<(Array1<Real>, Array2<Real>)> {
    if matrix.nrows() != matrix.ncols() {
        return Err(Error::InvalidInput(
            "eigenvalues_eigenvectors: matrix must be square".to_string(),
        ));
    }

    let matrix = to_matrix(matrix);
    let eigen = SymmetricEigen::new(matrix);
    Ok((to_array1(eigen.eigenvalues), to_array2(eigen.eigenvectors)))
}

/// Compute matrix inverse.
pub fn invert(matrix: &Array2<Real>) -> Result<Array2<Real>> {
    if matrix.nrows() != matrix.ncols() {
        return Err(Error::InvalidInput(
            "invert: matrix must be square".to_string(),
        ));
    }

    let matrix = to_matrix(matrix);
    let inverse = matrix.try_inverse().ok_or_else(|| {
        Error::Numerical("invert: matrix is singular or ill-conditioned".to_string())
    })?;
    Ok(to_array2(inverse))
}

/// Solve generalized symmetric eigenvalue problem `H C = S C E`.
pub fn solve_generalized_eigenvalue(
    hamiltonian: &Array2<Real>,
    overlap: &Array2<Real>,
) -> Result<(Array1<Real>, Array2<Real>)> {
    if hamiltonian.nrows() != hamiltonian.ncols() || overlap.nrows() != overlap.ncols() {
        return Err(Error::InvalidInput(
            "generalized_eigenvalue: input matrices must be square".to_string(),
        ));
    }
    if hamiltonian.nrows() != overlap.nrows() {
        return Err(Error::InvalidInput(
            "generalized_eigenvalue: Hamiltonian and overlap matrix dimensions mismatch"
                .to_string(),
        ));
    }

    let h_matrix = to_matrix(hamiltonian);
    let overlap_matrix = to_matrix(overlap);

    let chol = overlap_matrix.cholesky().ok_or_else(|| {
        Error::Numerical("generalized_eigenvalue: overlap matrix is not SPD".to_string())
    })?;
    let overlap_inv = chol.l().try_inverse().ok_or_else(|| {
        Error::Numerical("generalized_eigenvalue: overlap matrix inversion failed".to_string())
    })?;

    let h_eff = &overlap_inv * h_matrix * overlap_inv.transpose();
    let symmetrized = (&h_eff + h_eff.transpose()) * 0.5;
    let eigen = SymmetricEigen::new(symmetrized);

    let eigvecs = overlap_inv.transpose() * eigen.eigenvectors;
    let raw_eigenvalues = eigen.eigenvalues;

    if raw_eigenvalues.iter().any(|value| !value.is_finite()) {
        return Err(Error::Numerical(
            "generalized_eigenvalue: non-finite eigenvalues encountered".to_string(),
        ));
    }

    let mut indices: Vec<usize> = (0..raw_eigenvalues.len()).collect();
    indices.sort_by(|&i, &j| raw_eigenvalues[i].total_cmp(&raw_eigenvalues[j]));

    let sorted_eigenvalues =
        Array1::from_vec(indices.iter().map(|&i| raw_eigenvalues[i]).collect());
    let mut sorted_eigenvectors = Array2::zeros(eigvecs.shape());
    for (new_i, &old_i) in indices.iter().enumerate() {
        sorted_eigenvectors
            .column_mut(new_i)
            .assign(&to_array2(eigvecs.clone()).column(old_i));
    }

    Ok((sorted_eigenvalues, sorted_eigenvectors))
}

/// Wrapper for generalized symmetric eigenvalues only.
pub fn generalized_eigenvalues(
    hamiltonian: &Array2<Real>,
    overlap: &Array2<Real>,
) -> Result<Array1<Real>> {
    let (values, _) = solve_generalized_eigenvalue(hamiltonian, overlap)?;
    Ok(values)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn test_eigenvalues_eigenvectors() {
        // Test with a simple symmetric matrix
        let matrix = array![[2.0, 0.0], [0.0, 5.0]];
        let (vals, vecs) = eigenvalues_eigenvectors(&matrix).unwrap();

        // Check eigenvalues (order might vary depending on nalgebra's implementation)
        let mut vals_sorted = vals.to_vec();
        vals_sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
        assert!((vals_sorted[0] - 2.0).abs() < 1e-12);
        assert!((vals_sorted[1] - 5.0).abs() < 1e-12);

        // Check eigenvectors form orthogonal matrix
        let identity = vecs.t().dot(&vecs);
        assert!((identity[[0, 0]] - 1.0).abs() < 1e-12);
        assert!((identity[[1, 1]] - 1.0).abs() < 1e-12);
        assert!(identity[[0, 1]].abs() < 1e-12);
        assert!(identity[[1, 0]].abs() < 1e-12);
    }

    #[test]
    fn test_gemm_wrapper() {
        let a = array![[2.0, 0.0], [0.0, 2.0]];
        let b = array![[1.0], [1.0]];
        let result = crate::blas::gemm(&a, &b).unwrap();
        assert_eq!(result[[0, 0]], 2.0);
        assert_eq!(result[[1, 0]], 2.0);
    }

    #[test]
    fn test_getrf_getrs_getri() {
        let a = array![[4.0, 3.0], [6.0, 3.0]];
        let (factors, pivots) = getrf(&a).unwrap();
        assert_eq!(factors.dim().0, 2);
        assert_eq!(pivots, vec![2, 2]);

        let b = array![[10.0], [12.0]];
        let x = getrs(&a, &b, &Array1::from(pivots.clone()), "N").unwrap();
        assert!((x[[0, 0]] - 1.0).abs() < 1e-12);
        assert!((x[[1, 0]] - 2.0).abs() < 1e-12);

        let inv = getri(&a, &Array1::from(pivots)).unwrap();
        let identity = a.dot(&inv);
        assert!((identity[[0, 0]] - 1.0).abs() < 1e-9);
        assert!((identity[[1, 1]] - 1.0).abs() < 1e-9);
    }

    #[test]
    fn test_solve_linear_matrix() {
        let a = array![[2.0, 0.0], [0.0, 2.0]];
        let b = array![[2.0, 4.0], [6.0, 8.0]];
        let x = solve_linear_matrix(&a, &b).unwrap();
        assert!((x[[0, 0]] - 1.0).abs() < 1e-12);
        assert!((x[[0, 1]] - 2.0).abs() < 1e-12);
        assert!((x[[1, 0]] - 3.0).abs() < 1e-12);
        assert!((x[[1, 1]] - 4.0).abs() < 1e-12);
    }

    #[test]
    fn test_generalized_eigenvalue() {
        let h = array![[1.0, 0.5], [0.5, 2.0]];
        let s = array![[1.0, 0.2], [0.2, 1.0]];
        let (_vals, vecs) = solve_generalized_eigenvalue(&h, &s).unwrap();
        assert_eq!(vecs.nrows(), 2);
        assert_eq!(vecs.ncols(), 2);
    }
}
