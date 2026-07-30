use crate::{Error, Real, Result};
use ndarray::{Array1, Array2};
use num_complex::Complex64;

use nalgebra::DMatrix;

pub(crate) fn complex_hermitian_eigenvalues_eigenvectors(
    matrix: &Array2<Complex64>,
) -> Result<(Array1<Real>, Array2<Complex64>)> {
    validate_complex_hermitian_matrix(matrix)?;

    schur_hermitian_eigh(matrix)
}

fn validate_complex_hermitian_matrix(matrix: &Array2<Complex64>) -> Result<()> {
    let n = matrix.nrows();
    if n != matrix.ncols() {
        return Err(Error::InvalidInput(format!(
            "complex_hermitian_eigenvalues_eigenvectors: matrix must be square, got {n}x{}",
            matrix.ncols()
        )));
    }
    for row in 0..n {
        for col in 0..row {
            let lhs = matrix[[row, col]];
            let rhs = matrix[[col, row]].conj();
            if (lhs - rhs).norm() > 1.0e-8 {
                return Err(Error::InvalidInput(format!(
                    "complex_hermitian_eigenvalues_eigenvectors: matrix is not Hermitian at ({row},{col})"
                )));
            }
        }
        if matrix[[row, row]].im.abs() > 1.0e-8 {
            return Err(Error::InvalidInput(format!(
                "complex_hermitian_eigenvalues_eigenvectors: diagonal entry {row} has imaginary part {}",
                matrix[[row, row]].im
            )));
        }
    }
    Ok(())
}

fn schur_hermitian_eigh(matrix: &Array2<Complex64>) -> Result<(Array1<Real>, Array2<Complex64>)> {
    let n = matrix.nrows();
    let data = matrix.iter().copied().collect::<Vec<_>>();
    let mat = DMatrix::from_row_slice(n, n, &data);
    let schur =
        nalgebra::linalg::Schur::try_new(mat, Real::EPSILON.sqrt(), 0).ok_or_else(|| {
            Error::Numerical(
                "complex_hermitian_eigenvalues_eigenvectors: complex Schur fallback failed"
                    .to_string(),
            )
        })?;
    let (q, t) = schur.unpack();
    let mut order = (0..n)
        .map(|idx| (idx, t[(idx, idx)].re))
        .collect::<Vec<_>>();
    order.sort_by(|lhs, rhs| lhs.1.total_cmp(&rhs.1));

    let mut eigenvalues = Array1::<Real>::zeros(n);
    let mut eigenvectors = Array2::<Complex64>::zeros((n, n));
    for (out_col, (src_col, eigenvalue)) in order.into_iter().enumerate() {
        eigenvalues[out_col] = eigenvalue;
        for row in 0..n {
            eigenvectors[[row, out_col]] = q[(row, src_col)];
        }
    }
    Ok((eigenvalues, eigenvectors))
}
