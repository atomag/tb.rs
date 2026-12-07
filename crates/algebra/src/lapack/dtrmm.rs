//! DTRMM: Triangular matrix multiply.
//!
//! Translated from LAPACK's `dtrmm.f`.
//!
//! Computes one of:
//! - `B := alpha * op(A) * B`, or
//! - `B := alpha * B * op(A)`,
//!   where `op(A)` is either `A` or `A^T` and `A` is triangular.

use crate::parallel::{parallel_for, thread_count};
use crate::{Error, Real, Result};
use ndarray::{ArrayView2, ArrayViewMut2, ShapeBuilder};

use super::support::{lsame, xerbla};

const ONE: Real = 1.0;
const ZERO: Real = 0.0;

const DTRMM_MIN_WORK_PER_THREAD: usize = 32_000_000;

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
        let thread_count = thread_count(m, total_work, DTRMM_MIN_WORK_PER_THREAD);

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
                                b[[i, j]] += temp * a[[i, k]];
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
                                b[[k, j]] *= a[[k, k]];
                            }
                            for i in (k + 1)..m {
                                b[[i, j]] += temp * a[[i, k]];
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
                            temp += a[[k, i]] * b[[k, j]];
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
                            temp += a[[k, i]] * b[[k, j]];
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
                    b[[i, j]] *= temp;
                }
                for k in 0..j {
                    if a[[k, j]] != ZERO {
                        temp = alpha * a[[k, j]];
                        for i in 0..m {
                            b[[i, j]] += temp * b[[i, k]];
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
                    b[[i, j]] *= temp;
                }
                for k in (j + 1)..n {
                    if a[[k, j]] != ZERO {
                        temp = alpha * a[[k, j]];
                        for i in 0..m {
                            b[[i, j]] += temp * b[[i, k]];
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
                        b[[i, j]] += temp * b[[i, k]];
                    }
                }
            }
            let mut temp = alpha;
            if nounit {
                temp *= a[[k, k]];
            }
            if temp != ONE {
                for i in 0..m {
                    b[[i, k]] *= temp;
                }
            }
        }
    } else {
        for k in (0..n).rev() {
            for j in (k + 1)..n {
                if a[[j, k]] != ZERO {
                    let temp = alpha * a[[j, k]];
                    for i in 0..m {
                        b[[i, j]] += temp * b[[i, k]];
                    }
                }
            }
            let mut temp = alpha;
            if nounit {
                temp *= a[[k, k]];
            }
            if temp != ONE {
                for i in 0..m {
                    b[[i, k]] *= temp;
                }
            }
        }
    }

    Ok(())
}
