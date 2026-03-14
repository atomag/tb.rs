//! Lightweight BLAS-style wrappers.

use crate::{Error, Real, Result};
use ndarray::{Array1, Array2};

fn index_pair(matrix: &Array2<Real>, i: usize, j: usize, uplo: &str) -> Real {
    let uplo = uplo.to_ascii_lowercase();
    match uplo.as_str() {
        "u" | "upper" => {
            if j >= i {
                matrix[[i, j]]
            } else {
                matrix[[j, i]]
            }
        }
        "l" | "lower" => {
            if i >= j {
                matrix[[i, j]]
            } else {
                matrix[[j, i]]
            }
        }
        _ => {
            // Default behavior: use full matrix as provided.
            matrix[[i, j]]
        }
    }
}

/// Matrix-vector multiply (`y = A x`).
pub fn gemv(matrix: &Array2<Real>, vector: &Array1<Real>) -> Result<Array1<Real>> {
    if matrix.ncols() != vector.len() {
        return Err(Error::InvalidInput(
            "gemv: matrix and vector dimensions are inconsistent".to_string(),
        ));
    }
    let mut y = Array1::zeros(matrix.nrows());
    for (i, row) in matrix.outer_iter().enumerate() {
        let mut sum = 0.0;
        for (a, b) in row.iter().zip(vector.iter()) {
            sum += a * b;
        }
        y[i] = sum;
    }
    Ok(y)
}

/// Symmetric matrix-vector multiply with BLAS-like signature:
/// `y = alpha * A * x + beta * y`.
pub fn symv(
    matrix: &Array2<Real>,
    x: &Array1<Real>,
    y: &Array1<Real>,
    uplo: &str,
    alpha: Option<Real>,
    beta: Option<Real>,
) -> Result<Array1<Real>> {
    if matrix.nrows() != matrix.ncols() {
        return Err(Error::InvalidInput(
            "symv: matrix must be square".to_string(),
        ));
    }
    if matrix.nrows() != x.len() || matrix.nrows() != y.len() {
        return Err(Error::InvalidInput(
            "symv: dimensions of matrix, vector, and y are inconsistent".to_string(),
        ));
    }

    let alpha = alpha.unwrap_or(1.0);
    let beta = beta.unwrap_or(0.0);
    let mut result = Array1::zeros(matrix.nrows());
    for (i, item) in result.iter_mut().enumerate() {
        *item = beta * y[i];
    }

    for i in 0..matrix.nrows() {
        let mut sum = 0.0;
        for j in 0..matrix.ncols() {
            sum += index_pair(matrix, i, j, uplo) * x[j];
        }
        result[i] += alpha * sum;
    }
    Ok(result)
}

/// Solve triangular systems (dense fallback).
///
/// This implements a BLAS-like interface for `trsm`:
///
/// * `side`: left (`'L'`) or right (`'R'`) application of the triangular matrix.
/// * `transa`: `'N'` (no transpose) or `'T'` transpose.
/// * `diag`: `'N'` (non-unit diagonal) or `'U'` (unit diagonal).
pub fn trsm(
    matrix: &Array2<Real>,
    rhs: &Array2<Real>,
    side: &str,
    uplo: &str,
    transa: &str,
    diag: &str,
    alpha: Real,
) -> Result<Array2<Real>> {
    if matrix.nrows() != matrix.ncols() {
        return Err(Error::InvalidInput(
            "trsm: triangular matrix must be square".to_string(),
        ));
    }

    let n = matrix.nrows();
    let side_norm = side.trim().to_ascii_lowercase();
    let transa_norm = transa.trim().to_ascii_lowercase();
    let diag_norm = diag.trim().to_ascii_lowercase();

    match side_norm.as_str() {
        "l" | "r" => {}
        _ => {
            return Err(Error::InvalidInput(
                "trsm: side must be 'L' or 'R'".to_string(),
            ))
        }
    }

    match transa_norm.as_str() {
        "n" | "t" => {}
        _ => {
            return Err(Error::InvalidInput(
                "trsm: transa must be 'N' or 'T'".to_string(),
            ))
        }
    }

    match diag_norm.as_str() {
        "n" | "u" => {}
        _ => {
            return Err(Error::InvalidInput(
                "trsm: diag must be 'N' or 'U'".to_string(),
            ))
        }
    }

    if side_norm == "l" && rhs.nrows() != n {
        return Err(Error::InvalidInput(
            "trsm: rhs row count must match triangular matrix size when side='L'".to_string(),
        ));
    }
    if side_norm == "r" && rhs.ncols() != n {
        return Err(Error::InvalidInput(
            "trsm: rhs col count must match triangular matrix size when side='R'".to_string(),
        ));
    }

    if side_norm == "l" {
        solve_left_triangular(
            matrix,
            rhs,
            uplo,
            transa_norm == "t",
            diag_norm == "u",
            alpha,
        )
    } else {
        let rhs_t = rhs.t().to_owned();
        let solved_t = solve_left_triangular(
            matrix,
            &rhs_t,
            uplo,
            transa_norm != "t",
            diag_norm == "u",
            alpha,
        )?;
        Ok(solved_t.t().to_owned())
    }
}

fn parse_uplo(uplo: &str) -> Result<bool> {
    match uplo.trim().to_ascii_lowercase().as_str() {
        "u" | "upper" => Ok(true),
        "l" | "lower" => Ok(false),
        _ => Err(Error::InvalidInput(
            "trsm: uplo must be 'U' or 'L'".to_string(),
        )),
    }
}

fn triangular_op_entry(
    matrix: &Array2<Real>,
    row: usize,
    col: usize,
    upper: bool,
    transposed: bool,
    unit_diag: bool,
) -> Real {
    if row == col && unit_diag {
        return 1.0;
    }

    let (src_row, src_col) = if transposed { (col, row) } else { (row, col) };
    if upper {
        if src_row <= src_col {
            matrix[[src_row, src_col]]
        } else {
            0.0
        }
    } else if src_row >= src_col {
        matrix[[src_row, src_col]]
    } else {
        0.0
    }
}

fn solve_left_triangular(
    matrix: &Array2<Real>,
    rhs: &Array2<Real>,
    uplo: &str,
    transposed: bool,
    unit_diag: bool,
    alpha: Real,
) -> Result<Array2<Real>> {
    let upper = parse_uplo(uplo)?;
    let n = matrix.nrows();
    let nrhs = rhs.ncols();
    let mut out = rhs.mapv(|value| value * alpha);
    let op_upper = if transposed { !upper } else { upper };

    if op_upper {
        for row_rev in 0..n {
            let row = n - 1 - row_rev;
            let diag = triangular_op_entry(matrix, row, row, upper, transposed, unit_diag);
            if diag == 0.0 {
                return Err(Error::Numerical(
                    "trsm: singular triangular matrix".to_string(),
                ));
            }
            for col in 0..nrhs {
                let mut value = out[[row, col]];
                for k in (row + 1)..n {
                    value -= triangular_op_entry(matrix, row, k, upper, transposed, unit_diag)
                        * out[[k, col]];
                }
                out[[row, col]] = value / diag;
            }
        }
    } else {
        for row in 0..n {
            let diag = triangular_op_entry(matrix, row, row, upper, transposed, unit_diag);
            if diag == 0.0 {
                return Err(Error::Numerical(
                    "trsm: singular triangular matrix".to_string(),
                ));
            }
            for col in 0..nrhs {
                let mut value = out[[row, col]];
                for k in 0..row {
                    value -= triangular_op_entry(matrix, row, k, upper, transposed, unit_diag)
                        * out[[k, col]];
                }
                out[[row, col]] = value / diag;
            }
        }
    }

    Ok(out)
}

/// Matrix-matrix multiply (`C = A B`).
pub fn gemm(a: &Array2<Real>, b: &Array2<Real>) -> Result<Array2<Real>> {
    if a.ncols() != b.nrows() {
        return Err(Error::InvalidInput(
            "gemm: matrix dimensions are inconsistent".to_string(),
        ));
    }
    let mut c = Array2::<Real>::zeros((a.nrows(), b.ncols()));
    for i in 0..a.nrows() {
        for k in 0..a.ncols() {
            let aik = a[[i, k]];
            for j in 0..b.ncols() {
                c[[i, j]] += aik * b[[k, j]];
            }
        }
    }
    Ok(c)
}

/// Dot product of two vectors.
pub fn dot(a: &Array1<Real>, b: &Array1<Real>) -> Result<Real> {
    if a.len() != b.len() {
        return Err(Error::InvalidInput(
            "dot: vector dimensions are inconsistent".to_string(),
        ));
    }
    let mut sum = 0.0;
    for (av, bv) in a.iter().zip(b.iter()) {
        sum += av * bv;
    }
    Ok(sum)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn test_symv_upper() {
        let a = array![[2.0, 1.0], [1.0, 3.0]];
        let x = array![1.0, 2.0];
        let y = array![0.5, 1.0];
        let result = symv(&a, &x, &y, "U", Some(1.5), Some(2.0)).unwrap();
        assert!((result[0] - 7.0).abs() < 1e-12);
        assert!((result[1] - 12.5).abs() < 1e-12);
    }

    #[test]
    fn test_trsm_left() {
        let a = array![[2.0, 0.0], [0.0, 3.0]];
        let b = array![[4.0, 6.0], [3.0, 15.0]];
        let x = trsm(&a, &b, "L", "U", "N", "N", 1.0).unwrap();
        assert!((x[[0, 0]] - 2.0).abs() < 1e-12);
        assert!((x[[0, 1]] - 3.0).abs() < 1e-12);
        assert!((x[[1, 0]] - 1.0).abs() < 1e-12);
        assert!((x[[1, 1]] - 5.0).abs() < 1e-12);
    }

    #[test]
    fn test_trsm_right_transposed_upper() {
        let a = array![[2.0, 1.0], [0.0, 4.0]];
        let x_expected = array![[2.0, -1.0], [1.5, 0.5]];
        let b = x_expected.dot(&a.t().to_owned());
        let x = trsm(&a, &b, "R", "U", "T", "N", 1.0).unwrap();

        for row in 0..x.nrows() {
            for col in 0..x.ncols() {
                assert!((x[[row, col]] - x_expected[[row, col]]).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn test_trsm_left_unit_lower() {
        let a = array![[1.0, 0.0, 0.0], [2.0, 1.0, 0.0], [-1.0, 3.0, 1.0]];
        let x_expected = array![[1.0], [2.0], [-1.0]];
        let b = a.dot(&x_expected);
        let x = trsm(&a, &b, "L", "L", "N", "U", 1.0).unwrap();

        for row in 0..x.nrows() {
            assert!((x[[row, 0]] - x_expected[[row, 0]]).abs() < 1e-12);
        }
    }
}
