//! DSYR2K: symmetric rank-2k update.
//!
//! Translated from LAPACK's `dsyr2k.f`.
//!
//! Performs one of:
//! - `C := alpha*A*B**T + alpha*B*A**T + beta*C`
//! - `C := alpha*A**T*B + alpha*B**T*A + beta*C`
//!   depending on `TRANS`.

use crate::{Real, Result};
use ndarray::Array2;

use super::support::{lsame, xerbla};

const ZERO: Real = 0.0;
const ONE: Real = 1.0;

#[allow(clippy::many_single_char_names)]
pub(crate) fn dsyr2k(
    uplo: char,
    trans: char,
    n: usize,
    k: usize,
    alpha: Real,
    a: &Array2<Real>,
    b: &Array2<Real>,
    beta: Real,
    c: &mut Array2<Real>,
) -> Result<()> {
    let (lda, ncol_a) = a.dim();
    let (ldb, ncol_b) = b.dim();
    let (ldc, ncol_c) = c.dim();

    let nrowa = if lsame(trans, 'N') { n } else { k };
    let upper = lsame(uplo, 'U');

    let mut info = 0i32;
    if !(upper || lsame(uplo, 'L')) {
        info = 1;
    } else if !lsame(trans, 'N') && !lsame(trans, 'T') && !lsame(trans, 'C') {
        info = 2;
    } else if lda < nrowa.max(1) {
        info = 7;
    } else if ldb < nrowa.max(1) {
        info = 9;
    } else if ldc < n.max(1) {
        info = 12;
    } else if ncol_c < n.max(1) {
        info = 12;
    } else if n > 0 {
        if lsame(trans, 'N') {
            if ncol_a < k {
                info = 7;
            } else if ncol_b < k {
                info = 9;
            }
        } else if ncol_a < n {
            info = 7;
        } else if ncol_b < n {
            info = 9;
        }
    }
    if info != 0 {
        return Err(xerbla("DSYR2K", info));
    }

    if (n == 0) || (((alpha == ZERO) || (k == 0)) && (beta == ONE)) {
        return Ok(());
    }

    if alpha == ZERO {
        if upper {
            if beta == ZERO {
                for j in 0..n {
                    for i in 0..=j {
                        c[[i, j]] = ZERO;
                    }
                }
            } else {
                for j in 0..n {
                    for i in 0..=j {
                        c[[i, j]] *= beta;
                    }
                }
            }
        } else {
            if beta == ZERO {
                for j in 0..n {
                    for i in j..n {
                        c[[i, j]] = ZERO;
                    }
                }
            } else {
                for j in 0..n {
                    for i in j..n {
                        c[[i, j]] *= beta;
                    }
                }
            }
        }
        return Ok(());
    }

    if lsame(trans, 'N') {
        if upper {
            for j in 0..n {
                if beta == ZERO {
                    for i in 0..=j {
                        c[[i, j]] = ZERO;
                    }
                } else if beta != ONE {
                    for i in 0..=j {
                        c[[i, j]] *= beta;
                    }
                }
                for l in 0..k {
                    if (a[[j, l]] != ZERO) || (b[[j, l]] != ZERO) {
                        let temp1 = alpha * b[[j, l]];
                        let temp2 = alpha * a[[j, l]];
                        for i in 0..=j {
                            c[[i, j]] = c[[i, j]] + a[[i, l]] * temp1 + b[[i, l]] * temp2;
                        }
                    }
                }
            }
        } else {
            for j in 0..n {
                if beta == ZERO {
                    for i in j..n {
                        c[[i, j]] = ZERO;
                    }
                } else if beta != ONE {
                    for i in j..n {
                        c[[i, j]] *= beta;
                    }
                }
                for l in 0..k {
                    if (a[[j, l]] != ZERO) || (b[[j, l]] != ZERO) {
                        let temp1 = alpha * b[[j, l]];
                        let temp2 = alpha * a[[j, l]];
                        for i in j..n {
                            c[[i, j]] = c[[i, j]] + a[[i, l]] * temp1 + b[[i, l]] * temp2;
                        }
                    }
                }
            }
        }
    } else {
        if upper {
            for j in 0..n {
                for i in 0..=j {
                    let mut temp1 = ZERO;
                    let mut temp2 = ZERO;
                    for l in 0..k {
                        temp1 += a[[l, i]] * b[[l, j]];
                        temp2 += b[[l, i]] * a[[l, j]];
                    }
                    if beta == ZERO {
                        c[[i, j]] = alpha * temp1 + alpha * temp2;
                    } else {
                        c[[i, j]] = beta * c[[i, j]] + alpha * temp1 + alpha * temp2;
                    }
                }
            }
        } else {
            for j in 0..n {
                for i in j..n {
                    let mut temp1 = ZERO;
                    let mut temp2 = ZERO;
                    for l in 0..k {
                        temp1 += a[[l, i]] * b[[l, j]];
                        temp2 += b[[l, i]] * a[[l, j]];
                    }
                    if beta == ZERO {
                        c[[i, j]] = alpha * temp1 + alpha * temp2;
                    } else {
                        c[[i, j]] = beta * c[[i, j]] + alpha * temp1 + alpha * temp2;
                    }
                }
            }
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::dsyr2k;
    use ndarray::array;

    #[test]
    fn test_dsyr2k_upper_no_transpose() {
        let a = array![[1.0, 2.0], [3.0, 4.0]];
        let b = array![[5.0, 6.0], [7.0, 8.0]];
        let mut c = array![[1.0, 2.0], [3.0, 4.0]];

        dsyr2k('U', 'N', 2, 2, 1.0, &a, &b, 1.0, &mut c).unwrap();

        assert_eq!(c[[0, 0]], 35.0);
        assert_eq!(c[[0, 1]], 64.0);
        assert_eq!(c[[1, 1]], 110.0);
        assert_eq!(c[[1, 0]], 3.0);
    }

    #[test]
    fn test_dsyr2k_lower_no_transpose() {
        let a = array![[1.0, 2.0], [3.0, 4.0]];
        let b = array![[5.0, 6.0], [7.0, 8.0]];
        let mut c = array![[1.0, 2.0], [3.0, 4.0]];

        dsyr2k('L', 'N', 2, 2, 1.0, &a, &b, 1.0, &mut c).unwrap();

        assert_eq!(c[[1, 0]], 65.0);
        assert_eq!(c[[1, 1]], 110.0);
        assert_eq!(c[[0, 0]], 35.0);
        assert_eq!(c[[0, 1]], 2.0);
    }

    #[test]
    fn test_dsyr2k_upper_transpose() {
        let a = array![[1.0, 2.0], [3.0, 4.0]];
        let b = array![[1.0, 2.0], [3.0, 4.0]];
        let mut c = array![[1.0, 2.0], [3.0, 4.0]];

        dsyr2k('U', 'T', 2, 2, 1.0, &a, &b, 1.0, &mut c).unwrap();

        assert_eq!(c[[0, 0]], 21.0);
        assert_eq!(c[[0, 1]], 30.0);
        assert_eq!(c[[1, 1]], 44.0);
        assert_eq!(c[[1, 0]], 3.0);
    }

    #[test]
    fn test_dsyr2k_lower_transpose() {
        let a = array![[1.0, 2.0], [3.0, 4.0]];
        let b = array![[1.0, 2.0], [3.0, 4.0]];
        let mut c = array![[1.0, 2.0], [3.0, 4.0]];

        dsyr2k('L', 'C', 2, 2, 1.0, &a, &b, 1.0, &mut c).unwrap();

        assert_eq!(c[[1, 0]], 31.0);
        assert_eq!(c[[1, 1]], 44.0);
        assert_eq!(c[[0, 0]], 21.0);
        assert_eq!(c[[0, 1]], 2.0);
    }

    #[test]
    fn test_dsyr2k_beta_scaling_only() {
        let a = array![[1.0, 2.0], [3.0, 4.0]];
        let b = array![[5.0, 6.0], [7.0, 8.0]];
        let mut c = array![[1.0, 2.0], [3.0, 4.0]];

        dsyr2k('U', 'N', 2, 2, 0.0, &a, &b, 2.0, &mut c).unwrap();

        assert_eq!(c[[0, 0]], 2.0);
        assert_eq!(c[[0, 1]], 4.0);
        assert_eq!(c[[1, 1]], 8.0);
        assert_eq!(c[[1, 0]], 3.0);
    }

    #[test]
    fn test_dsyr2k_invalid_uplo() {
        let a = array![[1.0, 2.0], [3.0, 4.0]];
        let b = array![[1.0, 2.0], [3.0, 4.0]];
        let mut c = array![[1.0, 2.0], [3.0, 4.0]];

        let err = dsyr2k('X', 'N', 2, 2, 1.0, &a, &b, 1.0, &mut c).unwrap_err();
        assert!(err.to_string().contains("parameter number  1"));
    }

    #[test]
    fn test_dsyr2k_invalid_trans() {
        let a = array![[1.0, 2.0], [3.0, 4.0]];
        let b = array![[1.0, 2.0], [3.0, 4.0]];
        let mut c = array![[1.0, 2.0], [3.0, 4.0]];

        let err = dsyr2k('U', 'X', 2, 2, 1.0, &a, &b, 1.0, &mut c).unwrap_err();
        assert!(err.to_string().contains("parameter number  2"));
    }
}
