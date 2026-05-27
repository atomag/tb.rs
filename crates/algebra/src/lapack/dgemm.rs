//! DGEMM: General matrix-matrix multiply.
//!
//! Translated from LAPACK's `dgemm.f`.
//!
//! Computes one of:
//! - `C := alpha*op(A)*op(B) + beta*C`, where op(X)=X or X**T.

use crate::{Error, Real, Result};
use ndarray::{Array2, ArrayView2, ArrayViewMut2};

use super::support::{lsame, xerbla};

const ONE: Real = 1.0;
const ZERO: Real = 0.0;

#[allow(clippy::many_single_char_names)]
pub(crate) fn dgemm(
    transa: char,
    transb: char,
    m: usize,
    n: usize,
    k: usize,
    alpha: Real,
    a: &Array2<Real>,
    b: &Array2<Real>,
    beta: Real,
    c: &mut Array2<Real>,
) -> Result<()> {
    dgemm_view(
        transa,
        transb,
        m,
        n,
        k,
        alpha,
        a.view(),
        b.view(),
        beta,
        c.view_mut(),
    )
}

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
    } else if nota && (k > 0) && (ncols_a < k) {
        // Not present in the original BLAS signature, but required to avoid
        // panics with fixed-size Rust containers.
        return Err(Error::InvalidInput(
            "DGEMM: A has insufficient columns for the requested transpose mode".to_string(),
        ));
    } else if !nota && (m > 0) && (ncols_a < m) {
        return Err(Error::InvalidInput(
            "DGEMM: A has insufficient columns for the requested transpose mode".to_string(),
        ));
    } else if notb && (n > 0) && (ncols_b < n) {
        return Err(Error::InvalidInput(
            "DGEMM: B has insufficient columns for the requested transpose mode".to_string(),
        ));
    } else if !notb && (k > 0) && (ncols_b < k) {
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

    // Start the operations.
    if notb {
        // B is not transposed.
        if nota {
            // NN: C := alpha*A*B + beta*C.
            for j in 0..n {
                if beta == ZERO {
                    for i in 0..m {
                        c[[i, j]] = ZERO;
                    }
                } else if beta != ONE {
                    for i in 0..m {
                        c[[i, j]] *= beta;
                    }
                }
                for l in 0..k {
                    let temp = alpha * b[[l, j]];
                    for i in 0..m {
                        c[[i, j]] += temp * a[[i, l]];
                    }
                }
            }
        } else {
            // TN: C := alpha*A**T*B + beta*C.
            for j in 0..n {
                for i in 0..m {
                    let mut temp = ZERO;
                    for l in 0..k {
                        temp += a[[l, i]] * b[[l, j]];
                    }
                    if beta == ZERO {
                        c[[i, j]] = alpha * temp;
                    } else {
                        c[[i, j]] = alpha * temp + beta * c[[i, j]];
                    }
                }
            }
        }
    } else if nota {
        // NT: C := alpha*A*B**T + beta*C.
        for j in 0..n {
            if beta == ZERO {
                for i in 0..m {
                    c[[i, j]] = ZERO;
                }
            } else if beta != ONE {
                for i in 0..m {
                    c[[i, j]] *= beta;
                }
            }
            for l in 0..k {
                let temp = alpha * b[[j, l]];
                for i in 0..m {
                    c[[i, j]] += temp * a[[i, l]];
                }
            }
        }
    } else {
        // TT: C := alpha*A**T*B**T + beta*C.
        for j in 0..n {
            for i in 0..m {
                let mut temp = ZERO;
                for l in 0..k {
                    temp += a[[l, i]] * b[[j, l]];
                }
                if beta == ZERO {
                    c[[i, j]] = alpha * temp;
                } else {
                    c[[i, j]] = alpha * temp + beta * c[[i, j]];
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

    #[test]
    fn test_dgemm_nn() {
        let a = array![[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]];
        let b = array![[7.0, 8.0], [9.0, 10.0], [11.0, 12.0]];
        let mut c = array![[1.0, -1.0], [2.0, 3.0]];

        dgemm('N', 'N', 2, 2, 3, 2.0, &a, &b, 0.5, &mut c).unwrap();

        assert_eq!(c[[0, 0]], 116.5);
        assert_eq!(c[[0, 1]], 127.5);
        assert_eq!(c[[1, 0]], 279.0);
        assert_eq!(c[[1, 1]], 309.5);
    }

    #[test]
    fn test_dgemm_tn() {
        let a = array![[1.0, 4.0], [2.0, 5.0], [3.0, 6.0]];
        let b = array![[7.0, 8.0], [9.0, 10.0], [11.0, 12.0]];
        let mut c = array![[1.0, -1.0], [2.0, 3.0]];

        dgemm('T', 'N', 2, 2, 3, 2.0, &a, &b, 0.5, &mut c).unwrap();

        assert_eq!(c[[0, 0]], 116.5);
        assert_eq!(c[[0, 1]], 127.5);
        assert_eq!(c[[1, 0]], 279.0);
        assert_eq!(c[[1, 1]], 309.5);
    }

    #[test]
    fn test_dgemm_nt() {
        let a = array![[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]];
        let b = array![[7.0, 9.0, 11.0], [8.0, 10.0, 12.0]];
        let mut c = array![[1.0, -1.0], [2.0, 3.0]];

        dgemm('N', 'T', 2, 2, 3, 2.0, &a, &b, 0.5, &mut c).unwrap();

        assert_eq!(c[[0, 0]], 116.5);
        assert_eq!(c[[0, 1]], 127.5);
        assert_eq!(c[[1, 0]], 279.0);
        assert_eq!(c[[1, 1]], 309.5);
    }

    #[test]
    fn test_dgemm_tt() {
        let a = array![[1.0, 4.0], [2.0, 5.0], [3.0, 6.0]];
        let b = array![[7.0, 9.0, 11.0], [8.0, 10.0, 12.0]];
        let mut c = array![[1.0, -1.0], [2.0, 3.0]];

        dgemm('T', 'T', 2, 2, 3, 2.0, &a, &b, 0.5, &mut c).unwrap();

        assert_eq!(c[[0, 0]], 116.5);
        assert_eq!(c[[0, 1]], 127.5);
        assert_eq!(c[[1, 0]], 279.0);
        assert_eq!(c[[1, 1]], 309.5);
    }

    #[test]
    fn test_dgemm_alpha_zero_beta_zero() {
        let a = array![[f64::NAN], [2.0]];
        let b = array![[f64::INFINITY, 1.0]];
        let mut c = array![[f64::NAN, 4.0], [f64::INFINITY, f64::NAN]];

        dgemm('N', 'N', 2, 2, 1, 0.0, &a, &b, 0.0, &mut c).unwrap();

        assert_eq!(c[[0, 0]], 0.0);
        assert_eq!(c[[0, 1]], 0.0);
        assert_eq!(c[[1, 0]], 0.0);
        assert_eq!(c[[1, 1]], 0.0);
    }

    #[test]
    fn test_dgemm_alpha_zero_beta_scaling() {
        let a = array![[f64::NAN], [2.0]];
        let b = array![[f64::INFINITY, 1.0]];
        let mut c = array![[1.0, 2.0], [3.0, 4.0]];

        dgemm('N', 'N', 2, 2, 1, 0.0, &a, &b, 2.5, &mut c).unwrap();

        assert_eq!(c[[0, 0]], 2.5);
        assert_eq!(c[[0, 1]], 5.0);
        assert_eq!(c[[1, 0]], 7.5);
        assert_eq!(c[[1, 1]], 10.0);
    }

    #[test]
    fn test_dgemm_beta_zero_ignores_c_nans() {
        let a = array![[1.0, 2.0], [3.0, 4.0]];
        let b = array![[5.0, 6.0], [7.0, 8.0]];
        let mut c = array![[f64::NAN, 2.0], [f64::NAN, f64::NAN]];

        dgemm('N', 'N', 2, 2, 2, 1.0, &a, &b, 0.0, &mut c).unwrap();

        assert_eq!(c[[0, 0]], 19.0);
        assert_eq!(c[[0, 1]], 22.0);
        assert_eq!(c[[1, 0]], 43.0);
        assert_eq!(c[[1, 1]], 50.0);
    }

    #[test]
    fn test_dgemm_view_writes_strided_submatrix() {
        let a = array![
            [99.0, 99.0, 99.0, 99.0],
            [99.0, 1.0, 2.0, 99.0],
            [99.0, 3.0, 4.0, 99.0],
            [99.0, 99.0, 99.0, 99.0],
        ];
        let b = array![
            [99.0, 99.0, 99.0, 99.0],
            [99.0, 5.0, 6.0, 99.0],
            [99.0, 7.0, 8.0, 99.0],
            [99.0, 99.0, 99.0, 99.0],
        ];
        let mut c = Array2::<Real>::from_elem((4, 4), -1.0);

        dgemm_view(
            'N',
            'N',
            2,
            2,
            2,
            1.0,
            a.slice(ndarray::s![1..3, 1..3]),
            b.slice(ndarray::s![1..3, 1..3]),
            0.0,
            c.slice_mut(ndarray::s![1..3, 1..3]),
        )
        .unwrap();

        assert_eq!(c[[1, 1]], 19.0);
        assert_eq!(c[[1, 2]], 22.0);
        assert_eq!(c[[2, 1]], 43.0);
        assert_eq!(c[[2, 2]], 50.0);
        assert_eq!(c[[0, 0]], -1.0);
        assert_eq!(c[[3, 3]], -1.0);
    }

    #[test]
    fn test_dgemm_invalid_transpose() {
        let a = array![[1.0, 2.0], [3.0, 4.0]];
        let b = array![[1.0, 2.0], [3.0, 4.0]];
        let mut c = array![[1.0, 2.0], [3.0, 4.0]];

        let err = dgemm('X', 'N', 2, 2, 2, 1.0, &a, &b, 1.0, &mut c).unwrap_err();
        assert!(err.to_string().contains("parameter number  1"));
    }

    #[test]
    fn test_dgemm_invalid_dimensions() {
        let a = array![[1.0, 2.0], [3.0, 4.0]];
        let b = array![[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]];
        let mut c = array![[1.0, 2.0]];

        let err = dgemm('N', 'N', 2, 1, 3, 1.0, &a, &b, 1.0, &mut c);
        assert!(err.is_err());
    }
}
