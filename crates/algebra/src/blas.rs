//! Lightweight BLAS-style wrappers.

use crate::{Error, Real, Result};
use ndarray::{Array1, Array2, ArrayView2, ArrayViewMut2};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SymmetricStorage {
    Upper,
    Lower,
    Full,
}

impl SymmetricStorage {
    fn parse(uplo: &str) -> Self {
        let uplo = uplo.trim();
        if uplo.eq_ignore_ascii_case("u") || uplo.eq_ignore_ascii_case("upper") {
            Self::Upper
        } else if uplo.eq_ignore_ascii_case("l") || uplo.eq_ignore_ascii_case("lower") {
            Self::Lower
        } else {
            Self::Full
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
    gemv2(matrix, vector, &mut y, 1.0, 0.0, "N")?;
    Ok(y)
}

/// Matrix-vector multiply with BLAS transpose and alpha/beta controls:
/// `y = alpha * op(A) * x + beta * y`.
pub fn gemv2(
    matrix: &Array2<Real>,
    x: &Array1<Real>,
    y: &mut Array1<Real>,
    alpha: Real,
    beta: Real,
    trans: &str,
) -> Result<()> {
    let transposed = parse_trans(trans, "gemv2")?;
    let x = x
        .as_slice()
        .ok_or_else(|| Error::InvalidInput("gemv2: x vector must be contiguous".to_string()))?;
    let y_slice = y
        .as_slice_mut()
        .ok_or_else(|| Error::InvalidInput("gemv2: y vector must be contiguous".to_string()))?;

    if transposed {
        crate::blas_backend::gemv_trans(alpha, matrix.view(), x, beta, y_slice)
    } else {
        crate::blas_backend::gemv(alpha, matrix.view(), x, beta, y_slice)
    }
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
    let upper = parse_uplo(uplo, "symv")?;
    let mut result = y.clone();
    crate::blas_backend::symv(
        upper,
        alpha,
        matrix.view(),
        x.as_slice()
            .ok_or_else(|| Error::InvalidInput("symv: x vector must be contiguous".to_string()))?,
        beta,
        result
            .as_slice_mut()
            .ok_or_else(|| Error::InvalidInput("symv: y vector must be contiguous".to_string()))?,
    )?;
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
    let side_left = parse_side(side, "trsm")?;
    let transposed = parse_trans(transa, "trsm")?;
    let unit_diag = parse_diag(diag, "trsm")?;

    if side_left && rhs.nrows() != n {
        return Err(Error::InvalidInput(
            "trsm: rhs row count must match triangular matrix size when side='L'".to_string(),
        ));
    }
    if !side_left && rhs.ncols() != n {
        return Err(Error::InvalidInput(
            "trsm: rhs col count must match triangular matrix size when side='R'".to_string(),
        ));
    }

    if side_left {
        solve_left_triangular(matrix, rhs, uplo, transposed, unit_diag, alpha)
    } else {
        let rhs_t = rhs.t().to_owned();
        let solved_t = solve_left_triangular(matrix, &rhs_t, uplo, !transposed, unit_diag, alpha)?;
        Ok(solved_t.t().to_owned())
    }
}

fn parse_uplo(uplo: &str, op: &str) -> Result<bool> {
    match SymmetricStorage::parse(uplo) {
        SymmetricStorage::Upper => Ok(true),
        SymmetricStorage::Lower => Ok(false),
        SymmetricStorage::Full => Err(Error::InvalidInput(format!(
            "{op}: uplo must be 'U' or 'L'"
        ))),
    }
}

fn parse_side(side: &str, op: &str) -> Result<bool> {
    match side
        .trim()
        .as_bytes()
        .first()
        .map(|byte| byte.to_ascii_uppercase())
    {
        Some(b'L') => Ok(true),
        Some(b'R') => Ok(false),
        _ => Err(Error::InvalidInput(format!(
            "{op}: side must be 'L' or 'R'"
        ))),
    }
}

fn parse_trans(trans: &str, op: &str) -> Result<bool> {
    match trans
        .trim()
        .as_bytes()
        .first()
        .map(|byte| byte.to_ascii_uppercase())
    {
        Some(b'N') => Ok(false),
        Some(b'T') | Some(b'C') => Ok(true),
        _ => Err(Error::InvalidInput(format!(
            "{op}: trans must be 'N', 'T', or 'C'"
        ))),
    }
}

fn parse_diag(diag: &str, op: &str) -> Result<bool> {
    match diag
        .trim()
        .as_bytes()
        .first()
        .map(|byte| byte.to_ascii_uppercase())
    {
        Some(b'N') => Ok(false),
        Some(b'U') => Ok(true),
        _ => Err(Error::InvalidInput(format!(
            "{op}: diag must be 'N' or 'U'"
        ))),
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
    let upper = parse_uplo(uplo, "trsm")?;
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
    gemm_into(a.view(), b.view(), c.view_mut())?;
    Ok(c)
}

/// Matrix-matrix multiply into an existing view (`C = A B`).
pub fn gemm_into(
    a: ArrayView2<'_, Real>,
    b: ArrayView2<'_, Real>,
    c: ArrayViewMut2<'_, Real>,
) -> Result<()> {
    gemm_update_into(a, b, c, 1.0, 0.0)
}

/// Matrix-matrix multiply accumulated into an existing view:
/// `C = alpha * A * B + beta * C`.
///
/// Unlike [`gemm2`], this accepts strided ndarray views.  It is intended for
/// block algorithms that update a submatrix in place without allocating an
/// owned product or a scaled temporary.
pub fn gemm_update_into(
    a: ArrayView2<'_, Real>,
    b: ArrayView2<'_, Real>,
    c: ArrayViewMut2<'_, Real>,
    alpha: Real,
    beta: Real,
) -> Result<()> {
    crate::blas_backend::dgemm(alpha, a, b, beta, c)
}

/// Matrix-matrix multiply into the lower triangle of an existing square view.
///
/// For `C = A B`, elements `C[i, j]` with `j <= i` are written. The strictly
/// upper triangle is unspecified and must not be read by the caller.
pub fn gemm_lower_into(
    a: ArrayView2<'_, Real>,
    b: ArrayView2<'_, Real>,
    c: ArrayViewMut2<'_, Real>,
) -> Result<()> {
    crate::blas_backend::dgemm_lower(a, b, c)
}

/// Matrix-matrix multiply with BLAS transpose and alpha/beta controls:
/// `C = alpha * op(A) * op(B) + beta * C`.
pub fn gemm2(
    a: &Array2<Real>,
    b: &Array2<Real>,
    c: &mut Array2<Real>,
    alpha: Real,
    beta: Real,
    transa: &str,
    transb: &str,
) -> Result<()> {
    let transa = parse_trans(transa, "gemm2")?;
    let transb = parse_trans(transb, "gemm2")?;
    let a_view = if transa { a.t() } else { a.view() };
    let b_view = if transb { b.t() } else { b.view() };
    crate::blas_backend::dgemm(alpha, a_view, b_view, beta, c.view_mut())
}

/// Symmetric rank-k update:
/// `C = alpha * op(A) * op(A)^T + beta * C`.
pub fn syrk(
    a: &Array2<Real>,
    c: &mut Array2<Real>,
    uplo: &str,
    trans: &str,
    alpha: Real,
    beta: Real,
) -> Result<()> {
    crate::blas_backend::syrk(
        parse_uplo(uplo, "syrk")?,
        parse_trans(trans, "syrk")?,
        alpha,
        a.view(),
        beta,
        c.view_mut(),
    )
}

/// Symmetric rank-k update over caller-owned matrix views.
///
/// This is the non-owning counterpart of [`syrk`]. It is used by local
/// eigensolvers whose selected eigenvectors occupy only a prefix view of a
/// larger destructive-solve buffer.
pub fn syrk_view(
    a: ArrayView2<'_, Real>,
    c: ArrayViewMut2<'_, Real>,
    uplo: &str,
    trans: &str,
    alpha: Real,
    beta: Real,
) -> Result<()> {
    crate::blas_backend::syrk(
        parse_uplo(uplo, "syrk_view")?,
        parse_trans(trans, "syrk_view")?,
        alpha,
        a,
        beta,
        c,
    )
}

/// Symmetric rank-2k update:
/// `C = alpha * op(A) * op(B)^T + alpha * op(B) * op(A)^T + beta * C`.
pub fn syr2k(
    a: &Array2<Real>,
    b: &Array2<Real>,
    c: &mut Array2<Real>,
    uplo: &str,
    trans: &str,
    alpha: Real,
    beta: Real,
) -> Result<()> {
    crate::blas_backend::syr2k(
        parse_uplo(uplo, "syr2k")?,
        parse_trans(trans, "syr2k")?,
        alpha,
        a.view(),
        b.view(),
        beta,
        c.view_mut(),
    )
}

/// Triangular matrix-matrix multiply:
/// `B = alpha * op(A) * B` or `B = alpha * B * op(A)`.
pub fn trmm(
    a: &Array2<Real>,
    b: &Array2<Real>,
    side: &str,
    uplo: &str,
    transa: &str,
    diag: &str,
    alpha: Real,
) -> Result<Array2<Real>> {
    crate::blas_backend::trmm(
        parse_side(side, "trmm")?,
        parse_uplo(uplo, "trmm")?,
        parse_trans(transa, "trmm")?,
        parse_diag(diag, "trmm")?,
        alpha,
        a.view(),
        b.view(),
    )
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
    use ndarray::{array, s};

    fn assert_matrix_close(actual: &Array2<Real>, expected: &Array2<Real>) {
        assert_eq!(actual.dim(), expected.dim());
        for ((row, col), actual_value) in actual.indexed_iter() {
            let expected_value = expected[[row, col]];
            assert!(
                (actual_value - expected_value).abs() < 1.0e-10,
                "mismatch at ({row}, {col}): got {actual_value}, expected {expected_value}",
            );
        }
    }

    #[test]
    fn backend_dgemm_matches_ndarray_for_transposed_views_and_beta() {
        let a = Array2::from_shape_fn((5, 3), |(row, col)| (row * 3 + col) as Real - 4.0);
        let b = Array2::from_shape_fn((4, 5), |(row, col)| (row as Real + 1.0) * 0.5 - col as Real);
        let mut c = Array2::from_shape_fn((3, 4), |(row, col)| 0.25 * (row + col) as Real);
        let mut expected = c.clone();

        ndarray::linalg::general_mat_mul(1.25, &a.t(), &b.t(), -0.5, &mut expected);
        crate::blas_backend::dgemm(1.25, a.t(), b.t(), -0.5, c.view_mut()).unwrap();

        assert_matrix_close(&c, &expected);
    }

    #[test]
    fn backend_dgemm_writes_strided_output_view() {
        let a = Array2::from_shape_fn((3, 5), |(row, col)| (row + 2 * col) as Real - 3.0);
        let b = Array2::from_shape_fn((5, 4), |(row, col)| (row as Real - col as Real) * 0.75);
        let mut c = Array2::<Real>::from_elem((5, 7), -9.0);
        let mut expected = c.clone();

        {
            let mut expected_view = expected.slice_mut(s![1..4, 2..6]);
            ndarray::linalg::general_mat_mul(0.75, &a.view(), &b.view(), 0.25, &mut expected_view);
        }
        crate::blas_backend::dgemm(0.75, a.view(), b.view(), 0.25, c.slice_mut(s![1..4, 2..6]))
            .unwrap();

        assert_matrix_close(&c, &expected);
    }

    #[test]
    fn gemm_into_supports_sliced_inputs_and_destination() {
        let a_storage = Array2::from_shape_fn((5, 6), |(row, col)| (row * 6 + col) as Real - 7.0);
        let b_storage = Array2::from_shape_fn((6, 5), |(row, col)| (2 * row + col) as Real - 5.0);
        let a = a_storage.slice(s![1..4, 2..6]);
        let b = b_storage.slice(s![1..5, 1..4]);
        let expected = a.dot(&b);
        let mut destination = Array2::<Real>::from_elem((6, 7), -1234.0);

        gemm_into(a, b, destination.slice_mut(s![2..5, 3..6])).unwrap();

        assert_matrix_close(&destination.slice(s![2..5, 3..6]).to_owned(), &expected);
        for ((row, col), value) in destination.indexed_iter() {
            if !(2..5).contains(&row) || !(3..6).contains(&col) {
                assert_eq!(*value, -1234.0, "destination changed at ({row}, {col})");
            }
        }
    }

    #[test]
    fn gemm_update_into_accumulates_into_strided_destination() {
        let a = Array2::from_shape_fn((3, 4), |(row, col)| (row * 5 + col) as Real - 2.0);
        let b = Array2::from_shape_fn((4, 2), |(row, col)| (2 * row + col) as Real / 3.0);
        let mut destination = Array2::<Real>::from_elem((5, 6), 7.0);
        let mut expected = destination.clone();

        {
            let mut expected_view = expected.slice_mut(s![1..4, 2..4]);
            ndarray::linalg::general_mat_mul(0.5, &a.view(), &b.view(), -0.25, &mut expected_view);
        }
        gemm_update_into(
            a.view(),
            b.view(),
            destination.slice_mut(s![1..4, 2..4]),
            0.5,
            -0.25,
        )
        .unwrap();

        assert_matrix_close(&destination, &expected);
    }

    #[test]
    fn gemm_lower_into_matches_full_product_lower_triangle() {
        // 137 crosses several row bands and leaves a short tail. The sliced
        // operands also prove that the lower kernel accepts non-standard
        // ndarray layouts instead of working only for owned contiguous arrays.
        let n = 137usize;
        let k = 131usize;
        let a_storage = Array2::from_shape_fn((n + 2, k + 3), |(row, col)| {
            ((row * 17 + col * 11) % 101) as Real / 19.0 - 2.0
        });
        let b_storage = Array2::from_shape_fn((k + 3, n + 4), |(row, col)| {
            ((row * 13 + col * 7) % 103) as Real / 23.0 - 1.5
        });
        let a = a_storage.slice(s![1..n + 1, 2..k + 2]);
        let b = b_storage.slice(s![2..k + 2, 1..n + 1]);
        let expected = a.dot(&b);
        let mut actual = Array2::<Real>::from_elem((n, n), -1234.5);

        gemm_lower_into(a, b, actual.view_mut()).unwrap();

        for row in 0..n {
            for col in 0..=row {
                assert_eq!(
                    actual[[row, col]].to_bits(),
                    expected[[row, col]].to_bits(),
                    "lower product mismatch at ({row}, {col})"
                );
            }
        }
    }

    #[test]
    fn syrk_updates_requested_triangle_only() {
        let a = array![[1.0, 2.0], [3.0, -1.0], [0.5, 4.0]];
        let mut c = array![[1.0, 20.0, 30.0], [40.0, 2.0, 50.0], [60.0, 70.0, 3.0]];

        syrk(&a, &mut c, "U", "N", 0.5, 2.0).unwrap();

        assert_matrix_close(
            &c,
            &array![[4.5, 40.5, 64.25], [40.0, 9.0, 98.75], [60.0, 70.0, 14.125],],
        );
    }

    #[test]
    fn syr2k_updates_lower_triangle() {
        let a = array![[1.0, 2.0], [3.0, -1.0], [0.5, 4.0]];
        let b = array![[2.0, -1.0], [0.0, 1.5], [3.0, 0.25]];
        let mut c = Array2::<Real>::from_elem((3, 3), 1.0);

        syr2k(&a, &b, &mut c, "L", "N", 0.25, -1.0).unwrap();

        assert_matrix_close(
            &c,
            &array![[-1.0, 1.0, 1.0], [1.5, -1.75, 1.0], [-0.875, 2.6875, 0.25],],
        );
    }

    #[test]
    fn trmm_matches_dense_right_upper_transpose() {
        let a = array![[2.0, -1.0, 0.5], [0.0, 3.0, 2.0], [0.0, 0.0, -4.0]];
        let b = array![[1.0, 2.0, 3.0], [-1.0, 0.5, 2.0]];
        let actual = trmm(&a, &b, "R", "U", "T", "N", -0.5).unwrap();
        let op_a = a.t().to_owned();
        let expected = -0.5 * b.dot(&op_a);

        assert_matrix_close(&actual, &expected);
    }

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
    fn test_symv_lower_word_uses_mirrored_lower_storage() {
        let a = array![[2.0, 100.0], [1.5, 3.0]];
        let x = array![2.0, -1.0];
        let y = array![0.0, 0.0];
        let result = symv(&a, &x, &y, "lower", None, None).unwrap();
        assert!((result[0] - 2.5).abs() < 1e-12);
        assert!((result[1] - 0.0).abs() < 1e-12);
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
