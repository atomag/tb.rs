//! DGEMM: General matrix-matrix multiply.
//!
//! Translated from LAPACK's `dgemm.f`.
//!
//! Computes one of:
//! - `C := alpha*op(A)*op(B) + beta*C`, where op(X)=X or X**T.

use crate::{Error, Real, Result};
use ndarray::{ArrayView2, ArrayViewMut2};

use super::support::{lsame, xerbla};

const ONE: Real = 1.0;
const ZERO: Real = 0.0;

#[allow(clippy::many_single_char_names)]
pub(crate) fn dgemm_view(
    transa: char,
    transb: char,
    m: usize,
    n: usize,
    k: usize,
    alpha: Real,
    a: ArrayView2<'_, Real>,
    b: ArrayView2<'_, Real>,
    beta: Real,
    mut c: ArrayViewMut2<'_, Real>,
) -> Result<()> {
    let (lda, ncols_a) = a.dim();
    let (ldb, ncols_b) = b.dim();
    let (ldc, ncols_c) = c.dim();

    // Set NOTA and NOTB and determine leading dimensions required by A and B.
    let nota = lsame(transa, 'N');
    let notb = lsame(transb, 'N');

    let nrowa = if nota { m } else { k };
    let nrowb = if notb { k } else { n };

    // Mirror the reference BLAS checks and then return through XERBLA on failure.
    let mut info = 0i32;
    if !(nota || lsame(transa, 'C') || lsame(transa, 'T')) {
        info = 1;
    } else if !(notb || lsame(transb, 'C') || lsame(transb, 'T')) {
        info = 2;
    } else if lda < nrowa.max(1) {
        info = 8;
    } else if ldb < nrowb.max(1) {
        info = 10;
    } else if ldc < m.max(1) {
        info = 13;
    } else if (nota && (k > 0) && (ncols_a < k)) || (!nota && (m > 0) && (ncols_a < m)) {
        // Not present in the original BLAS signature, but required to avoid
        // panics with fixed-size Rust containers.
        return Err(Error::InvalidInput(
            "DGEMM: A has insufficient columns for the requested transpose mode".to_string(),
        ));
    } else if (notb && (n > 0) && (ncols_b < n)) || (!notb && (k > 0) && (ncols_b < k)) {
        return Err(Error::InvalidInput(
            "DGEMM: B has insufficient columns for the requested transpose mode".to_string(),
        ));
    } else if (n > 0) && (ncols_c < n) {
        // Not present in the original BLAS signature.
        return Err(Error::InvalidInput(
            "DGEMM: C has insufficient columns for N".to_string(),
        ));
    }

    if info != 0 {
        return Err(xerbla("DGEMM", info));
    }

    // Quick return.
    if (m == 0) || (n == 0) || (((alpha == ZERO) || (k == 0)) && (beta == ONE)) {
        return Ok(());
    }

    // And if alpha.eq.zero.
    if alpha == ZERO {
        if beta == ZERO {
            for j in 0..n {
                for i in 0..m {
                    c[[i, j]] = ZERO;
                }
            }
        } else {
            for j in 0..n {
                for i in 0..m {
                    c[[i, j]] *= beta;
                }
            }
        }
        return Ok(());
    }

    let a_op = if nota { a } else { a.reversed_axes() };
    let b_op = if notb { b } else { b.reversed_axes() };
    dgemm_mat_mul(alpha, a_op, b_op, beta, c)
}

#[allow(clippy::many_single_char_names)]
#[inline(always)]
pub(crate) fn dgemm_mat_mul(
    alpha: Real,
    a: ArrayView2<'_, Real>,
    b: ArrayView2<'_, Real>,
    beta: Real,
    c: ArrayViewMut2<'_, Real>,
) -> Result<()> {
    debug_assert_eq!(a.ncols(), b.nrows());
    debug_assert_eq!(a.nrows(), c.nrows());
    debug_assert_eq!(b.ncols(), c.ncols());

    crate::blas_backend::dgemm(alpha, a, b, beta, c)
}
