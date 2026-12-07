//! Lightweight BLAS-style wrappers.

use crate::{Error, Real, Result};
use ndarray::{Array1, Array2, ArrayView2, ArrayViewMut2};
use num_complex::Complex64;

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

/// Elementwise single-precision exponential.
///
/// Default macOS builds use Accelerate vForce. Non-Apple, system-OpenBLAS,
/// and `portable-math` builds use the in-tree SIMD implementation.
pub fn exp_f32_slice(input: &[f32], output: &mut [f32]) -> Result<()> {
    crate::blas_backend::exp_f32_slice(input, output)
}

/// Elementwise double-precision exponential.
///
/// Default macOS builds use Accelerate vForce. Non-Apple, system-OpenBLAS,
/// and `portable-math` builds use the in-tree SIMD implementation.
pub fn exp_f64_slice(input: &[f64], output: &mut [f64]) -> Result<()> {
    crate::blas_backend::exp_f64_slice(input, output)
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

/// Compute `C = A B` on the calling thread.
///
/// The caller owns parallel scheduling. This function does not use global
/// thread settings or start nested workers. Strided inputs are supported.
///
/// # Errors
/// Reject inconsistent matrix dimensions.
pub fn gemm_sequential(
    a: ArrayView2<'_, Real>,
    b: ArrayView2<'_, Real>,
    mut c: ArrayViewMut2<'_, Real>,
) -> Result<()> {
    if a.ncols() != b.nrows() || c.dim() != (a.nrows(), b.ncols()) {
        return Err(Error::InvalidInput(
            "gemm_sequential: matrix dimensions are inconsistent".to_owned(),
        ));
    }
    // SAFETY: ndarray validates input addresses and unique output elements.
    // faer completes the product before these borrowed views expire.
    unsafe {
        faer::linalg::matmul::matmul(
            faer::MatMut::from_raw_parts_mut(
                c.as_mut_ptr(),
                c.nrows(),
                c.ncols(),
                c.strides()[0],
                c.strides()[1],
            ),
            faer::Accum::Replace,
            faer::MatRef::from_raw_parts(
                a.as_ptr(),
                a.nrows(),
                a.ncols(),
                a.strides()[0],
                a.strides()[1],
            ),
            faer::MatRef::from_raw_parts(
                b.as_ptr(),
                b.nrows(),
                b.ncols(),
                b.strides()[0],
                b.strides()[1],
            ),
            1.0,
            faer::Par::Seq,
        );
    }
    Ok(())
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

/// Allocate and return a matrix-matrix product over arbitrary ndarray views.
pub fn gemm_views(a: ArrayView2<'_, Real>, b: ArrayView2<'_, Real>) -> Result<Array2<Real>> {
    if a.ncols() != b.nrows() {
        return Err(Error::InvalidInput(
            "gemm: matrix dimensions are inconsistent".to_string(),
        ));
    }
    let mut c = Array2::<Real>::zeros((a.nrows(), b.ncols()));
    crate::blas_backend::dgemm(1.0, a, b, 0.0, c.view_mut())?;
    Ok(c)
}

/// Allocate and return a complex matrix-matrix product over ndarray views.
pub fn zgemm_views(
    a: ArrayView2<'_, Complex64>,
    b: ArrayView2<'_, Complex64>,
) -> Result<Array2<Complex64>> {
    if a.ncols() != b.nrows() {
        return Err(Error::InvalidInput(
            "zgemm: matrix dimensions are inconsistent".to_string(),
        ));
    }
    let mut c = Array2::<Complex64>::zeros((a.nrows(), b.ncols()));
    crate::blas_backend::zgemm(
        Complex64::new(1.0, 0.0),
        a,
        b,
        Complex64::new(0.0, 0.0),
        c.view_mut(),
    )?;
    Ok(c)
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

/// Matrix-matrix multiply over ndarray views.
pub fn gemm_view(
    alpha: Real,
    a: ArrayView2<'_, Real>,
    b: ArrayView2<'_, Real>,
    beta: Real,
    c: ArrayViewMut2<'_, Real>,
) -> Result<()> {
    crate::blas_backend::dgemm(alpha, a, b, beta, c)
}

/// Compute the lower triangle of `A * diag(weights) * A^T`.
///
/// The upper triangle is unspecified. `scratch` has the same shape as `A`.
pub fn weighted_gram_lower_view(
    a: ArrayView2<'_, Real>,
    weights: &[Real],
    packed_columns: &mut [usize],
    packed_scales: &mut [Real],
    scratch: ArrayViewMut2<'_, Real>,
    c: ArrayViewMut2<'_, Real>,
) -> Result<()> {
    crate::blas_backend::weighted_gram_lower(
        a,
        weights,
        packed_columns,
        packed_scales,
        scratch,
        c,
        false,
    )
}

/// Add signed, prescaled Gram columns to the lower triangle of `C`.
///
/// The first `positive_columns` add; remaining columns subtract.
/// The upper triangle remains unchanged. No weighted copy is required.
pub fn signed_gram_lower_add_view(
    packed: ArrayView2<'_, Real>,
    positive_columns: usize,
    c: ArrayViewMut2<'_, Real>,
) -> Result<()> {
    crate::blas_backend::signed_gram_lower_add(packed, positive_columns, c)
}

/// Return the scalar products in one exact lower weighted Gram product.
pub fn weighted_gram_lower_product_count(order: usize, columns: usize) -> Result<usize> {
    crate::blas_backend::weighted_gram_lower_product_count(order, columns)
}

/// Complex matrix-matrix multiply over ndarray views.
pub fn zgemm_view(
    alpha: Complex64,
    a: ArrayView2<'_, Complex64>,
    b: ArrayView2<'_, Complex64>,
    beta: Complex64,
    c: ArrayViewMut2<'_, Complex64>,
) -> Result<()> {
    crate::blas_backend::zgemm(alpha, a, b, beta, c)
}

/// Complex matrix product `C = alpha * Aᴴ * B + beta * C`.
///
/// Native CBLAS backends apply the conjugate transpose as a GEMM operand
/// flag, so callers do not need to materialize `A.conj().T`.
pub fn zgemm_conj_trans_a_view(
    alpha: Complex64,
    a: ArrayView2<'_, Complex64>,
    b: ArrayView2<'_, Complex64>,
    beta: Complex64,
    c: ArrayViewMut2<'_, Complex64>,
) -> Result<()> {
    crate::blas_backend::zgemm_conj_trans_a(alpha, a, b, beta, c)
}

/// Single-precision matrix-matrix multiply over ndarray views.
pub fn sgemm_view(
    alpha: f32,
    a: ArrayView2<'_, f32>,
    b: ArrayView2<'_, f32>,
    beta: f32,
    c: ArrayViewMut2<'_, f32>,
) -> Result<()> {
    crate::blas_backend::sgemm(alpha, a, b, beta, c)
}

/// Dense matrix backend selected at compile time for this build.
pub const fn dense_backend_name() -> &'static str {
    crate::blas_backend::ACTIVE_DENSE_BACKEND
}

/// Whether this build's dense backend wants one whole-batch [`sgemm_view`] call
/// rather than the caller splitting the rows across its own rayon tasks.
///
/// `true` for faer, which parallelizes internally through the global rayon pool
/// and therefore starves when a caller invokes it from inside rayon workers;
/// `false` for Accelerate and system OpenBLAS, where the caller-side row split
/// measured faster. See the constant's comment in `blas_backend.rs` for the
/// measured justification (SKALA 2x-mGGA plan, decision D8, mango 2026-08-20:
/// `fwd_nl_concat_gemm` running ~13x below the Zen2 f32 roofline under the
/// nested-rayon split, versus a 13-19% whole-batch regression on Accelerate).
///
/// The choice is a scheduling policy only: on faer the whole-batch product is
/// bitwise identical to the row-partitioned product.
pub const fn dense_backend_prefers_whole_batch_sgemm() -> bool {
    crate::blas_backend::DENSE_BACKEND_PREFERS_WHOLE_BATCH_SGEMM
}

/// Whether this build's dense backend wants a complex GEMM decomposed into real
/// DGEMM calls on split (re/im) planes rather than issued as one ZGEMM.
///
/// `true` for Accelerate, whose ZGEMM costs 1.87-3.06x the equivalent DGEMMs on
/// the periodic AO contraction shapes; `false` for faer and system OpenBLAS,
/// where the same decomposition measured 0.5-0.8x, i.e. slower. See the
/// constant's comment in `blas_backend.rs` for the measured justification.
///
/// Unlike [`dense_backend_prefers_whole_batch_sgemm`], this is **not**
/// bitwise-neutral: the split form reassociates the complex product. A caller
/// needing identical results across backends must not switch on it.
pub const fn dense_backend_prefers_split_complex_gemm() -> bool {
    crate::blas_backend::DENSE_BACKEND_PREFERS_SPLIT_COMPLEX_GEMM
}

/// Whether this build's dense backend wants a `GEMM -> bias -> elementwise
/// activation` sequence fused into one dispatch per row span, rather than three
/// separate parallel passes over the whole batch.
///
/// `true` for Accelerate, where the fused span keeps the GEMM result in cache
/// for the activation (-8.9% SKALA `model_forward`); `false` for faer and
/// system OpenBLAS, where the same fusion measured a regression. See the
/// constant's comment in `blas_backend.rs` for the measured justification
/// (SKALA 2x-mGGA plan, decision D8).
///
/// The choice is a scheduling policy only: the fused route is bitwise identical
/// to the unfused one.
pub const fn dense_backend_prefers_fused_silu() -> bool {
    crate::blas_backend::DENSE_BACKEND_PREFERS_FUSED_SILU
}

/// Vector exponential backend selected at compile time for this build.
pub const fn exp_backend_name() -> &'static str {
    crate::blas_backend::ACTIVE_EXP_BACKEND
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
    use ndarray::linalg::general_mat_mul;
    use ndarray::{array, s, Array3, Axis, ShapeBuilder};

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

    fn assert_f32_close(actual: &Array2<f32>, expected: &Array2<f32>) {
        assert_eq!(actual.dim(), expected.dim());
        for ((row, col), value) in actual.indexed_iter() {
            assert!(
                (*value - expected[[row, col]]).abs() < 2.0e-4,
                "mismatch at ({row}, {col}): got {value}, expected {}",
                expected[[row, col]],
            );
        }
    }

    fn matrix(rows: usize, cols: usize, seed: usize) -> Array2<Real> {
        Array2::from_shape_fn((rows, cols), |(row, col)| {
            (((row * 7 + col * 13 + seed * 5) % 23) as Real - 11.0) * 0.125
        })
    }

    /// Every real GEMM entry point: transposed operands, alpha/beta including
    /// the alpha = 0 and empty-depth scaling paths, strided and component-
    /// strided views, interleaved rows of one buffer, overlapping and
    /// broadcast inputs, and the lower-triangle product.
    #[test]
    fn dgemm_entry_points_match_ndarray_reference() {
        let a = Array2::from_shape_fn((11, 8), |(row, col)| (row * 8 + col) as Real * 0.125 - 4.0);
        let b = Array2::from_shape_fn((9, 11), |(row, col)| (row as Real + 1.0) * 0.5 - col as Real * 0.25);
        let c0 = Array2::from_shape_fn((8, 9), |(row, col)| 0.25 * (row + col) as Real);
        for (alpha, beta) in [(1.25, -0.5), (1.0, 0.0), (0.0, 2.0), (0.0, 1.0)] {
            let mut expected = c0.clone();
            general_mat_mul(alpha, &a.t(), &b.t(), beta, &mut expected);
            let mut actual = c0.clone();
            gemm_view(alpha, a.t(), b.t(), beta, actual.view_mut()).unwrap();
            assert_matrix_close(&actual, &expected);
            let mut actual = c0.clone();
            gemm_update_into(a.t(), b.t(), actual.view_mut(), alpha, beta).unwrap();
            assert_matrix_close(&actual, &expected);
        }
        let mut actual = c0.clone();
        gemm_view(0.5, Array2::zeros((8, 0)).view(), Array2::zeros((0, 9)).view(), -2.0, actual.view_mut()).unwrap();
        assert_matrix_close(&actual, &(-2.0 * &c0));

        for (transa, transb) in [("N", "N"), ("T", "N"), ("N", "T"), ("C", "T")] {
            let op_a = matrix(6, 5, 1);
            let op_b = matrix(5, 7, 2);
            let a = if transa == "N" { op_a.clone() } else { op_a.t().to_owned() };
            let b = if transb == "N" { op_b.clone() } else { op_b.t().to_owned() };
            let mut expected = matrix(6, 7, 3);
            let mut actual = expected.clone();
            general_mat_mul(-0.75, &op_a, &op_b, 1.5, &mut expected);
            gemm2(&a, &b, &mut actual, -0.75, 1.5, transa, transb).unwrap();
            assert_matrix_close(&actual, &expected);
        }

        let a = Array2::from_shape_fn((7, 5), |(row, col)| (row + 2 * col) as Real - 3.0);
        let b = Array2::from_shape_fn((4, 7), |(row, col)| (row as Real - col as Real) * 0.75);
        let expected = a.t().dot(&b.t());
        assert_matrix_close(&gemm_views(a.t(), b.t()).unwrap(), &expected);
        assert_matrix_close(&gemm(&a.t().to_owned(), &b.t().to_owned()).unwrap(), &expected);
        let mut into = Array2::from_elem((5, 4), 99.0);
        gemm_into(a.t(), b.t(), into.view_mut()).unwrap();
        assert_matrix_close(&into, &expected);
        let mut sequential = Array2::from_elem((5, 4).f(), 99.0);
        gemm_sequential(a.t(), b.t(), sequential.view_mut()).unwrap();
        assert_matrix_close(&sequential, &expected);
        assert!(gemm(&a, &a).is_err());

        // Strided output window: everything outside it is untouched.
        let a = Array2::from_shape_fn((3, 5), |(row, col)| (row + 2 * col) as Real - 3.0);
        let b = Array2::from_shape_fn((5, 4), |(row, col)| (row as Real - col as Real) * 0.75);
        let mut c = Array2::<Real>::from_elem((5, 7), -9.0);
        let mut expected = c.clone();
        general_mat_mul(0.75, &a, &b, 0.25, &mut expected.slice_mut(s![1..4, 2..6]));
        gemm_view(0.75, a.view(), b.view(), 0.25, c.slice_mut(s![1..4, 2..6])).unwrap();
        assert_matrix_close(&c, &expected);

        // One component of an interleaved (row, component, col) array.
        let packed = Array3::from_shape_fn((8, 4, 9), |(row, component, col)| {
            row as Real * 0.25 + component as Real * 0.5 - col as Real * 0.125
        });
        let a = packed.index_axis(Axis(1), 2);
        let b = Array2::from_shape_fn((9, 7), |(row, col)| row as Real * 0.2 - col as Real * 0.3);
        let mut expected = Array2::<Real>::zeros((8, 7));
        let mut actual = Array2::<Real>::zeros((8, 7));
        general_mat_mul(1.0, &a, &b, 0.0, &mut expected);
        gemm_view(1.0, a, b.view(), 0.0, actual.view_mut()).unwrap();
        assert_matrix_close(&actual, &expected);

        // Input and output are alternating rows of one buffer.
        let mut backing = Array2::from_shape_fn((12, 6), |(row, col)| (row * 10 + col + 1) as Real);
        let identity = Array2::<Real>::eye(6);
        let (a, c) = backing.multi_slice_mut((s![..;2, ..], s![1..;2, ..]));
        let original = a.to_owned();
        gemm_view(2.0, a.view(), identity.view(), 0.0, c).unwrap();
        assert!(backing.slice(s![..;2, ..]) == original);
        assert_matrix_close(&backing.slice(s![1..;2, ..]).to_owned(), &(2.0 * &original));

        // Overlapping (non-injective) and broadcast inputs.
        let overlapping_data = (0..11).map(|value| value as Real).collect::<Vec<_>>();
        let overlapping = ArrayView2::from_shape((6, 6).strides((1, 1)), &overlapping_data).unwrap();
        let broadcast_source = Array2::<Real>::ones((1, 6));
        let broadcast = broadcast_source.broadcast((6, 6)).unwrap();
        for input in [overlapping, broadcast] {
            let mut output = Array2::<Real>::zeros((6, 6));
            gemm_view(1.0, input, identity.view(), 0.0, output.view_mut()).unwrap();
            assert_matrix_close(&output, &input.to_owned());
        }

        let a = matrix(7, 4, 5);
        let b = matrix(4, 7, 6);
        let expected = a.dot(&b);
        let mut lower = Array2::from_elem((7, 7), Real::NAN);
        gemm_lower_into(a.view(), b.view(), lower.view_mut()).unwrap();
        for row in 0..7 {
            for col in 0..=row {
                assert!((lower[[row, col]] - expected[[row, col]]).abs() < 1.0e-10);
            }
        }
    }

    #[test]
    fn zgemm_entry_points_match_ndarray_reference() {
        let a = Array2::from_shape_fn((7, 5), |(row, col)| {
            Complex64::new((row + 2 * col) as Real - 3.0, row as Real * 0.25)
        });
        let b = Array2::from_shape_fn((4, 7), |(row, col)| {
            Complex64::new((row as Real - col as Real) * 0.75, (row + col) as Real * -0.125)
        });
        let expected = a.t().dot(&b.t());
        let actual = zgemm_views(a.t(), b.t()).unwrap();
        for ((row, col), value) in actual.indexed_iter() {
            assert!((*value - expected[[row, col]]).norm() < 1.0e-10, "zgemm_views ({row}, {col})");
        }

        let a = Array2::from_shape_fn((7, 5), |(row, col)| {
            Complex64::new((row + 2 * col) as Real * 0.2 - 0.4, (row as Real - col as Real) * 0.1)
        });
        let b = Array2::from_shape_fn((7, 4), |(row, col)| {
            Complex64::new((2 * row + col) as Real * -0.15 + 0.7, (row + col) as Real * 0.08)
        });
        let alpha = Complex64::new(1.25, -0.5);
        let beta = Complex64::new(-0.2, 0.3);
        let mut expected = Array2::from_elem((5, 4), Complex64::new(0.3, -0.2));
        general_mat_mul(alpha, &a.t().mapv(|value| value.conj()), &b, beta, &mut expected);
        let mut actual = Array2::from_elem((5, 4), Complex64::new(0.3, -0.2));
        zgemm_conj_trans_a_view(alpha, a.view(), b.view(), beta, actual.view_mut()).unwrap();
        for ((row, col), value) in actual.indexed_iter() {
            assert!((*value - expected[[row, col]]).norm() < 1.0e-10, "zgemm_conj_trans_a ({row}, {col})");
        }

        let a = a.slice(s![..5, ..3]).to_owned();
        let b = b.slice(s![..3, ..]).to_owned();
        let beta = Complex64::new(-0.25, 0.75);
        let mut expected = Array2::from_elem((5, 4), Complex64::new(0.3, -0.2));
        general_mat_mul(alpha, &a, &b, beta, &mut expected);
        let mut storage = Array2::from_elem((7, 8), Complex64::new(0.3, -0.2));
        zgemm_view(alpha, a.view(), b.view(), beta, storage.slice_mut(s![1..6, 2..6])).unwrap();
        for row in 0..5 {
            for col in 0..4 {
                assert!(
                    (storage[[row + 1, col + 2]] - expected[[row, col]]).norm() < 1.0e-10,
                    "zgemm_view ({row}, {col})"
                );
            }
        }
    }

    #[test]
    fn sgemm_view_matches_ndarray_for_strided_views() {
        let a = Array2::from_shape_fn((11, 8), |(row, col)| (row * 8 + col) as f32 * 0.125 - 4.0);
        let b = Array2::from_shape_fn((9, 11), |(row, col)| (row as f32 + 1.0) * 0.5 - col as f32 * 0.25);
        let mut actual = Array2::from_shape_fn((8, 9), |(row, col)| 0.25 * (row + col) as f32);
        let mut expected = actual.clone();
        general_mat_mul(1.25, &a.t(), &b.t(), -0.5, &mut expected);
        sgemm_view(1.25, a.t(), b.t(), -0.5, actual.view_mut()).unwrap();
        assert_f32_close(&actual, &expected);

        let packed = Array3::from_shape_fn((8, 4, 9), |(row, component, col)| {
            row as f32 * 0.25 + component as f32 * 0.5 - col as f32 * 0.125
        });
        let a = packed.index_axis(Axis(1), 2);
        let b = Array2::from_shape_fn((9, 7), |(row, col)| row as f32 * 0.2 - col as f32 * 0.3);
        let mut actual = Array2::<f32>::from_elem((10, 11), -9.0);
        let mut expected = actual.clone();
        general_mat_mul(0.75, &a, &b, 0.25, &mut expected.slice_mut(s![1..9, 2..9]));
        sgemm_view(0.75, a, b.view(), 0.25, actual.slice_mut(s![1..9, 2..9])).unwrap();
        assert_f32_close(&actual, &expected);

        let mut backing = Array2::from_shape_fn((12, 6), |(row, col)| (row * 10 + col + 1) as f32);
        let identity = Array2::<f32>::eye(6);
        let (a, c) = backing.multi_slice_mut((s![..;2, ..], s![1..;2, ..]));
        let original = a.to_owned();
        sgemm_view(2.0, a.view(), identity.view(), 0.0, c).unwrap();
        assert!(backing.slice(s![..;2, ..]) == original);
        assert_f32_close(&backing.slice(s![1..;2, ..]).to_owned(), &original.mapv(|value| 2.0 * value));

        let overlapping_data = (0..11).map(|value| value as f32).collect::<Vec<_>>();
        let overlapping = ArrayView2::from_shape((6, 6).strides((1, 1)), &overlapping_data).unwrap();
        let broadcast_source = Array2::<f32>::ones((1, 6));
        let broadcast = broadcast_source.broadcast((6, 6)).unwrap();
        for input in [overlapping, broadcast] {
            let mut output = Array2::<f32>::zeros((6, 6));
            sgemm_view(1.0, input, identity.view(), 0.0, output.view_mut()).unwrap();
            assert_f32_close(&output, &input.to_owned());
        }
    }

    /// `op(A)` as a dense matrix for a triangular `A`.
    fn triangular_op(a: &Array2<Real>, upper: bool, transposed: bool, unit: bool) -> Array2<Real> {
        let n = a.nrows();
        let dense = Array2::from_shape_fn((n, n), |(i, j)| {
            if i == j && unit {
                1.0
            } else if (upper && i <= j) || (!upper && i >= j) {
                a[[i, j]]
            } else {
                0.0
            }
        });
        if transposed {
            dense.t().to_owned()
        } else {
            dense
        }
    }

    /// SYRK/SYR2K for both triangles and transposes (the other triangle is
    /// untouched), and TRMM for every side/uplo/trans/diag combination.
    #[test]
    fn rank_updates_and_triangular_products_match_dense_reference() {
        let n = 7;
        let a = matrix(n, 5, 1);
        let b = matrix(n, 5, 2);
        for uplo in ["U", "L", "upper", "lower"] {
            let upper = uplo.starts_with(['U', 'u']);
            for trans in ["N", "T"] {
                let c0 = matrix(n, n, 3);
                let operand_a = if trans == "N" { a.clone() } else { a.t().to_owned() };
                let operand_b = if trans == "N" { b.clone() } else { b.t().to_owned() };
                let rank_k = 0.5 * &a.dot(&a.t()) + 2.0 * &c0;
                let rank_2k = 0.25 * &(a.dot(&b.t()) + b.dot(&a.t())) - &c0;
                let mut syrk_c = c0.clone();
                syrk(&operand_a, &mut syrk_c, uplo, trans, 0.5, 2.0).unwrap();
                let mut syrk_view_c = c0.clone();
                syrk_view(operand_a.view(), syrk_view_c.view_mut(), uplo, trans, 0.5, 2.0).unwrap();
                let mut syr2k_c = c0.clone();
                syr2k(&operand_a, &operand_b, &mut syr2k_c, uplo, trans, 0.25, -1.0).unwrap();
                for i in 0..n {
                    for j in 0..n {
                        let requested = if upper { i <= j } else { i >= j };
                        let (k_expected, k2_expected) = if requested {
                            (rank_k[[i, j]], rank_2k[[i, j]])
                        } else {
                            (c0[[i, j]], c0[[i, j]])
                        };
                        assert!((syrk_c[[i, j]] - k_expected).abs() < 1.0e-10, "syrk {uplo}{trans} ({i},{j})");
                        assert!((syrk_view_c[[i, j]] - k_expected).abs() < 1.0e-10, "syrk_view {uplo}{trans}");
                        assert!((syr2k_c[[i, j]] - k2_expected).abs() < 1.0e-10, "syr2k {uplo}{trans} ({i},{j})");
                    }
                }
            }
        }

        let t = matrix(n, n, 4) + 3.0 * Array2::<Real>::eye(n);
        for side in ["L", "R"] {
            let rhs = if side == "L" { matrix(n, 9, 5) } else { matrix(9, n, 5) };
            for uplo in ["U", "L"] {
                for trans in ["N", "T"] {
                    for diag in ["N", "U"] {
                        let op = triangular_op(&t, uplo == "U", trans == "T", diag == "U");
                        let expected = if side == "L" { -0.5 * &op.dot(&rhs) } else { -0.5 * &rhs.dot(&op) };
                        let actual = trmm(&t, &rhs, side, uplo, trans, diag, -0.5).unwrap();
                        assert_matrix_close(&actual, &expected);
                    }
                }
            }
        }
    }

    #[test]
    fn trsm_solves_every_side_uplo_trans_diag_variant() {
        let n = 6;
        let t = matrix(n, n, 7) * 0.5 + 2.5 * Array2::<Real>::eye(n);
        for side in ["L", "R"] {
            let expected = if side == "L" { matrix(n, 3, 8) } else { matrix(3, n, 8) };
            for uplo in ["U", "L"] {
                for trans in ["N", "T"] {
                    for diag in ["N", "U"] {
                        let op = triangular_op(&t, uplo == "U", trans == "T", diag == "U");
                        let rhs = if side == "L" { op.dot(&expected) } else { expected.dot(&op) } / 1.5;
                        let solved = trsm(&t, &rhs, side, uplo, trans, diag, 1.5).unwrap();
                        let error = (&solved - &expected).iter().fold(0.0_f64, |m, v| m.max(v.abs()));
                        assert!(error < 1e-12, "trsm {side}{uplo}{trans}{diag}: error {error:e}");
                    }
                }
            }
        }
        let singular = array![[1.0, 2.0], [0.0, 0.0]];
        assert!(trsm(&singular, &Array2::ones((2, 1)), "L", "U", "N", "N", 1.0).is_err());
    }

    #[test]
    fn gemv_and_symv_match_dense_reference() {
        let a = matrix(7, 9, 9);
        let x9 = Array1::from_shape_fn(9, |i| 0.3 * i as Real - 1.0);
        let x7 = Array1::from_shape_fn(7, |i| 1.0 - 0.2 * i as Real);
        assert!((&gemv(&a, &x9).unwrap() - &a.dot(&x9)).iter().all(|v| v.abs() < 1e-12));
        for (trans, x, mut y) in [("N", &x9, x7.clone()), ("T", &x7, x9.clone()), ("C", &x7, x9.clone())] {
            let product = if trans == "N" { a.dot(x) } else { a.t().dot(x) };
            let expected = 1.5 * &product - 0.5 * &y;
            gemv2(&a, x, &mut y, 1.5, -0.5, trans).unwrap();
            assert!((&y - &expected).iter().all(|v| v.abs() < 1e-12), "gemv2 {trans}");
        }

        let full = matrix(7, 7, 10);
        let full = &full + &full.t();
        let y = Array1::from_shape_fn(7, |i| (i % 3) as Real - 1.0);
        for uplo in ["U", "L", "upper", "lower"] {
            let upper = uplo.starts_with(['U', 'u']);
            let stored = Array2::from_shape_fn((7, 7), |(i, j)| {
                if (upper && i <= j) || (!upper && i >= j) {
                    full[[i, j]]
                } else {
                    100.0
                }
            });
            let result = symv(&stored, &x7, &y, uplo, Some(1.5), Some(2.0)).unwrap();
            let expected = 1.5 * &full.dot(&x7) + 2.0 * &y;
            assert!((&result - &expected).iter().all(|v| v.abs() < 1e-12), "symv {uplo}");
            let result = symv(&stored, &x7, &y, uplo, None, None).unwrap();
            assert!((&result - &full.dot(&x7)).iter().all(|v| v.abs() < 1e-12), "symv {uplo} defaults");
        }
    }

    #[test]
    fn gram_lower_kernels_match_reference() {
        let input = array![
            [1.0, 2.0, -1.0, 0.5],
            [3.0, -2.0, 4.0, 1.5],
            [-0.5, 1.0, 2.0, -3.0],
        ];
        for weights in [
            [2.0, -0.5, 0.0, 1.25],
            [-2.0, -0.5, -1.5, -1.25],
            [0.0, 0.0, 0.0, 0.0],
        ] {
            let mut scratch_storage = Array2::<Real>::zeros((3, 6));
            let mut actual_storage = Array2::<Real>::from_elem((3, 5), 91.0);
            let mut packed_columns = vec![usize::MAX; weights.len()];
            let mut packed_scales = vec![Real::NAN; weights.len()];

            weighted_gram_lower_view(
                input.view(),
                &weights,
                &mut packed_columns,
                &mut packed_scales,
                scratch_storage.slice_mut(s![.., ..4]),
                actual_storage.slice_mut(s![.., ..3]),
            )
            .unwrap();

            for row in 0..3 {
                for column in 0..=row {
                    let expected = (0..4)
                        .map(|grid| input[[row, grid]] * weights[grid] * input[[column, grid]])
                        .sum::<Real>();
                    assert!((actual_storage[[row, column]] - expected).abs() < 1.0e-12);
                }
                for column in row + 1..3 {
                    assert_eq!(actual_storage[[row, column]], 91.0);
                }
            }
        }

        let storage = array![[1.0, 2.0, -1.0, 99.0], [3.0, -2.0, 4.0, 99.0]];
        let input = storage.slice(s![.., ..3]);
        for positive in [0, 1, 3] {
            let mut actual = Array2::from_shape_fn((2, 4), |(i, j)| (i + j) as Real + 7.0);
            let before = actual.clone();
            signed_gram_lower_add_view(input, positive, actual.slice_mut(s![.., ..2])).unwrap();
            for i in 0..2 {
                for j in 0..4 {
                    let update = if j <= i {
                        (0..3)
                            .map(|g| input[[i, g]] * input[[j, g]] * if g < positive { 1.0 } else { -1.0 })
                            .sum::<Real>()
                    } else {
                        0.0
                    };
                    assert!((actual[[i, j]] - before[[i, j]] - update).abs() < 1e-12);
                }
            }
        }
    }

    #[test]
    fn exp_slices_match_scalar_exponential() {
        let input = [-12.0_f64, -2.5, -0.0, 0.125, 1.0, 3.25, 7.0, 12.0];
        let mut actual = [0.0_f64; 8];
        exp_f64_slice(&input, &mut actual).unwrap();
        for (value, argument) in actual.into_iter().zip(input) {
            let expected = argument.exp();
            assert!(
                (value - expected).abs() <= 2.0e-15 * expected.max(1.0),
                "exp({argument}) mismatch: got {value}, expected {expected}"
            );
        }

        let input = [-100.0_f32, -3.5, -1.0, 0.0, 1.0, 3.5, 100.0];
        let mut output = [0.0_f32; 7];
        exp_f32_slice(&input, &mut output).unwrap();
        for (value, expected) in output.iter().zip(input.map(f32::exp)) {
            if expected.is_finite() {
                let scale = expected.abs().max(1.0);
                assert!((*value - expected).abs() <= 2.0e-6 * scale);
            } else {
                assert_eq!(*value, expected);
            }
        }
    }
}
