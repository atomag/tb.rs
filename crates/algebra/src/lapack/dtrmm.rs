//! DTRMM: Triangular matrix multiply.
//!
//! Translated from LAPACK's `dtrmm.f`.
//!
//! Computes one of:
//! - `B := alpha * op(A) * B`, or
//! - `B := alpha * B * op(A)`,
//! where `op(A)` is either `A` or `A^T` and `A` is triangular.

use crate::parallel::{parallel_for, thread_count_from_env};
use crate::{Error, Real, Result};
use ndarray::{Array2, ArrayView2, ArrayViewMut2, ShapeBuilder};

use super::support::{lsame, xerbla};

const ONE: Real = 1.0;
const ZERO: Real = 0.0;

const DTRMM_MIN_WORK_PER_THREAD: usize = 32_000_000;

#[allow(clippy::many_single_char_names)]
pub(crate) fn dtrmm(
    side: char,
    uplo: char,
    transa: char,
    diag: char,
    m: usize,
    n: usize,
    alpha: Real,
    a: &Array2<Real>,
    b: &mut Array2<Real>,
) -> Result<()> {
    dtrmm_view(
        side,
        uplo,
        transa,
        diag,
        m,
        n,
        alpha,
        a.view(),
        b.view_mut(),
    )
}

#[allow(clippy::many_single_char_names)]
pub(crate) fn dtrmm_view(
    side: char,
    uplo: char,
    transa: char,
    diag: char,
    m: usize,
    n: usize,
    alpha: Real,
    a: ArrayView2<'_, Real>,
    mut b: ArrayViewMut2<'_, Real>,
) -> Result<()> {
    let (lda, ncols_a) = a.dim();
    let (ldb, ncols_b) = b.dim();

    let lside = lsame(side, 'L');
    let nrowa = if lside { m } else { n };
    let nounit = lsame(diag, 'N');
    let upper = lsame(uplo, 'U');

    let mut info = 0i32;
    if !lside && !lsame(side, 'R') {
        info = 1;
    } else if !upper && !lsame(uplo, 'L') {
        info = 2;
    } else if !lsame(transa, 'N') && !lsame(transa, 'T') && !lsame(transa, 'C') {
        info = 3;
    } else if !lsame(diag, 'U') && !lsame(diag, 'N') {
        info = 4;
    } else if lda < nrowa.max(1) {
        info = 9;
    } else if ldb < m.max(1) {
        info = 11;
    }
    if info != 0 {
        return Err(xerbla("DTRMM", info));
    }

    if (nrowa > 0) && (ncols_a < nrowa) {
        return Err(Error::InvalidInput(
            "dtrmm: triangular matrix A has insufficient columns".to_string(),
        ));
    }
    if (n > 0) && (ncols_b < n) {
        return Err(Error::InvalidInput(
            "dtrmm: matrix B has insufficient columns".to_string(),
        ));
    }

    if (m == 0) || (n == 0) {
        return Ok(());
    }

    if alpha == ZERO {
        for j in 0..n {
            for i in 0..m {
                b[[i, j]] = ZERO;
            }
        }
        return Ok(());
    }

    if !lside {
        let total_work = m.saturating_mul(n).saturating_mul(n.max(1)) / 2;
        let thread_count =
            thread_count_from_env("TB_DTRMM_THREADS", m, total_work, DTRMM_MIN_WORK_PER_THREAD);

        if thread_count > 1 {
            let a_row_stride_signed = a.strides()[0];
            let a_col_stride_signed = a.strides()[1];
            let b_row_stride_signed = b.strides()[0];
            let b_col_stride_signed = b.strides()[1];
            if a_row_stride_signed >= 0
                && a_col_stride_signed >= 0
                && b_row_stride_signed >= 0
                && b_col_stride_signed >= 0
            {
                let rows_per_worker = m.div_ceil(thread_count).max(1);
                let a_ptr = a.as_ptr() as usize;
                let b_ptr = b.as_mut_ptr() as usize;
                let a_row_stride = a_row_stride_signed as usize;
                let a_col_stride = a_col_stride_signed as usize;
                let b_row_stride = b_row_stride_signed as usize;
                let b_col_stride = b_col_stride_signed as usize;

                parallel_for(thread_count, |worker| {
                    let row_start = worker * rows_per_worker;
                    if row_start >= m {
                        return;
                    }
                    let row_end = (row_start + rows_per_worker).min(m);
                    let rows = row_end - row_start;
                    unsafe {
                        let a_view = ArrayView2::from_shape_ptr(
                            (nrowa, nrowa).strides((a_row_stride, a_col_stride)),
                            a_ptr as *const Real,
                        );
                        let b_chunk_ptr = (b_ptr as *mut Real).add(row_start * b_row_stride);
                        let b_chunk = ArrayViewMut2::from_shape_ptr(
                            (rows, n).strides((b_row_stride, b_col_stride)),
                            b_chunk_ptr,
                        );
                        dtrmm_view(side, uplo, transa, diag, rows, n, alpha, a_view, b_chunk)
                            .expect("validated DTRMM row partition");
                    }
                });
                return Ok(());
            }
        }
    }

    if lside {
        if lsame(transa, 'N') {
            if upper {
                for j in 0..n {
                    for k in 0..m {
                        if b[[k, j]] != ZERO {
                            let mut temp = alpha * b[[k, j]];
                            for i in 0..k {
                                b[[i, j]] = b[[i, j]] + temp * a[[i, k]];
                            }
                            if nounit {
                                temp *= a[[k, k]];
                            }
                            b[[k, j]] = temp;
                        }
                    }
                }
            } else {
                for j in 0..n {
                    for k in (0..m).rev() {
                        if b[[k, j]] != ZERO {
                            let temp = alpha * b[[k, j]];
                            b[[k, j]] = temp;
                            if nounit {
                                b[[k, j]] = b[[k, j]] * a[[k, k]];
                            }
                            for i in (k + 1)..m {
                                b[[i, j]] = b[[i, j]] + temp * a[[i, k]];
                            }
                        }
                    }
                }
            }
        } else {
            if upper {
                for j in 0..n {
                    for i in (0..m).rev() {
                        let mut temp = b[[i, j]];
                        if nounit {
                            temp *= a[[i, i]];
                        }
                        for k in 0..i {
                            temp = temp + a[[k, i]] * b[[k, j]];
                        }
                        b[[i, j]] = alpha * temp;
                    }
                }
            } else {
                for j in 0..n {
                    for i in 0..m {
                        let mut temp = b[[i, j]];
                        if nounit {
                            temp *= a[[i, i]];
                        }
                        for k in (i + 1)..m {
                            temp = temp + a[[k, i]] * b[[k, j]];
                        }
                        b[[i, j]] = alpha * temp;
                    }
                }
            }
        }
    } else if lsame(transa, 'N') {
        if upper {
            for j in (0..n).rev() {
                let mut temp = alpha;
                if nounit {
                    temp *= a[[j, j]];
                }
                for i in 0..m {
                    b[[i, j]] = temp * b[[i, j]];
                }
                for k in 0..j {
                    if a[[k, j]] != ZERO {
                        temp = alpha * a[[k, j]];
                        for i in 0..m {
                            b[[i, j]] = b[[i, j]] + temp * b[[i, k]];
                        }
                    }
                }
            }
        } else {
            for j in 0..n {
                let mut temp = alpha;
                if nounit {
                    temp *= a[[j, j]];
                }
                for i in 0..m {
                    b[[i, j]] = temp * b[[i, j]];
                }
                for k in (j + 1)..n {
                    if a[[k, j]] != ZERO {
                        temp = alpha * a[[k, j]];
                        for i in 0..m {
                            b[[i, j]] = b[[i, j]] + temp * b[[i, k]];
                        }
                    }
                }
            }
        }
    } else if upper {
        for k in 0..n {
            for j in 0..k {
                if a[[j, k]] != ZERO {
                    let temp = alpha * a[[j, k]];
                    for i in 0..m {
                        b[[i, j]] = b[[i, j]] + temp * b[[i, k]];
                    }
                }
            }
            let mut temp = alpha;
            if nounit {
                temp *= a[[k, k]];
            }
            if temp != ONE {
                for i in 0..m {
                    b[[i, k]] = temp * b[[i, k]];
                }
            }
        }
    } else {
        for k in (0..n).rev() {
            for j in (k + 1)..n {
                if a[[j, k]] != ZERO {
                    let temp = alpha * a[[j, k]];
                    for i in 0..m {
                        b[[i, j]] = b[[i, j]] + temp * b[[i, k]];
                    }
                }
            }
            let mut temp = alpha;
            if nounit {
                temp *= a[[k, k]];
            }
            if temp != ONE {
                for i in 0..m {
                    b[[i, k]] = temp * b[[i, k]];
                }
            }
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    fn triangular_op_matrix(
        a: &Array2<Real>,
        uplo: char,
        transa: char,
        diag: char,
    ) -> Array2<Real> {
        let n = a.nrows();
        let mut triangular = Array2::zeros((n, n));
        let upper = lsame(uplo, 'U');
        for j in 0..n {
            if upper {
                for i in 0..=j {
                    if i == j {
                        triangular[[i, j]] = if lsame(diag, 'U') { ONE } else { a[[i, j]] };
                    } else {
                        triangular[[i, j]] = a[[i, j]];
                    }
                }
            } else {
                for i in j..n {
                    if i == j {
                        triangular[[i, j]] = if lsame(diag, 'U') { ONE } else { a[[i, j]] };
                    } else {
                        triangular[[i, j]] = a[[i, j]];
                    }
                }
            }
        }
        if lsame(transa, 'N') {
            triangular
        } else {
            triangular.t().to_owned()
        }
    }

    fn assert_dtrmm_matches(
        side: char,
        uplo: char,
        transa: char,
        diag: char,
        alpha: Real,
        a: &Array2<Real>,
        b: &Array2<Real>,
    ) -> Result<Array2<Real>> {
        let (m, n) = b.dim();
        let mut got = b.to_owned();
        dtrmm(side, uplo, transa, diag, m, n, alpha, a, &mut got)?;

        let op_a = triangular_op_matrix(a, uplo, transa, diag);
        let expected = if lsame(side, 'L') {
            alpha * op_a.dot(b)
        } else {
            alpha * b.dot(&op_a)
        };
        assert!(
            got.iter()
                .zip(expected.iter())
                .all(|(g, e)| (g - e).abs() <= 1e-12),
            "got={got:?}, expected={expected:?}"
        );
        Ok(got)
    }

    #[test]
    fn test_dtrmm_left_upper_no_trans_nonunit() -> Result<()> {
        let a = array![[2.0, 1.0, 3.0], [0.0, 4.0, 5.0], [0.0, 0.0, 6.0]];
        let b = array![[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]];
        assert_dtrmm_matches('L', 'U', 'N', 'N', 1.5, &a, &b)?;
        Ok(())
    }

    #[test]
    fn test_dtrmm_left_lower_transpose_unit() -> Result<()> {
        let a = array![[7.0, 8.0, 9.0], [4.0, 5.0, 6.0], [1.0, 2.0, 3.0]];
        let b = array![[2.0, 1.0], [0.5, -1.0], [3.0, 2.0]];
        assert_dtrmm_matches('L', 'L', 'T', 'U', -0.75, &a, &b)?;
        Ok(())
    }

    #[test]
    fn test_dtrmm_right_upper_no_trans_nonunit() -> Result<()> {
        let a = array![[2.0, 1.0], [0.0, 4.0]];
        let b = array![[1.0, 2.0], [3.0, 4.0]];
        assert_dtrmm_matches('R', 'U', 'N', 'N', 0.5, &a, &b)?;
        Ok(())
    }

    #[test]
    fn test_dtrmm_right_lower_transpose_nonunit() -> Result<()> {
        let a = array![[4.0, 6.0], [1.0, 3.0]];
        let b = array![[2.0, 1.0], [3.0, -1.0]];
        assert_dtrmm_matches('R', 'L', 'C', 'N', 1.25, &a, &b)?;
        Ok(())
    }

    #[test]
    fn test_dtrmm_alpha_zero() -> Result<()> {
        let a = array![[2.0, 0.0], [0.0, 3.0]];
        let b = array![[1.0, 2.0], [3.0, 4.0]];
        let mut got = b.to_owned();
        dtrmm('L', 'U', 'N', 'N', 2, 2, 0.0, &a, &mut got)?;
        assert!(got.iter().all(|x| *x == 0.0));
        Ok(())
    }

    #[test]
    fn test_dtrmm_invalid_argument() {
        let a = array![[1.0, 2.0], [3.0, 4.0]];
        let mut b = array![[1.0, 2.0], [3.0, 4.0]];
        assert!(dtrmm('X', 'U', 'N', 'N', 2, 2, 1.0, &a, &mut b).is_err());
        assert!(dtrmm('L', 'U', 'N', 'B', 2, 2, 1.0, &a, &mut b).is_err());
    }

    #[test]
    fn test_dtrmm_dimension_error() {
        let a = array![[1.0, 2.0], [3.0, 4.0]];
        let b = array![[1.0, 2.0], [3.0, 4.0]];
        let small_a = array![[1.0]];
        let mut b_for_small_a = b.clone();
        let mut small_b = array![[1.0], [2.0], [3.0]];
        assert!(dtrmm('L', 'U', 'N', 'N', 2, 2, 1.0, &small_a, &mut b_for_small_a).is_err());
        assert!(dtrmm('L', 'U', 'N', 'N', 2, 2, 1.0, &a, &mut small_b).is_err());
    }
}
