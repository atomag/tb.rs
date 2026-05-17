//! DTRMV: Triangular matrix-vector multiplication.
//!
//! Translated from LAPACK's `dtrmv.f`.
//!
//! Computes either
//! - `x := A*x`, or
//! - `x := A**T*x`
//! where `A` is upper/lower triangular.

use crate::{Error, Real, Result};
use ndarray::Array2;

use super::support::{lsame, xerbla};

const ZERO: Real = 0.0;

fn abs_stride(inc: isize) -> i128 {
    if inc < 0 {
        -(inc as i128)
    } else {
        inc as i128
    }
}

fn required_length(n: usize, incx: isize) -> Result<usize> {
    if n == 0 {
        return Ok(1);
    }

    let n_i = n as i128 - 1;
    let inc_i = abs_stride(incx);
    let required = n_i
        .checked_mul(inc_i)
        .and_then(|value| value.checked_add(1))
        .ok_or_else(|| Error::InvalidInput("DTRMV: vector length overflow".to_string()))?;

    usize::try_from(required).map_err(|_| {
        Error::InvalidInput("DTRMV: required vector length does not fit in usize".to_string())
    })
}

#[allow(clippy::many_single_char_names)]
pub(crate) fn dtrmv(
    uplo: char,
    trans: char,
    diag: char,
    n: usize,
    a: &Array2<Real>,
    x: &mut [Real],
    incx: isize,
) -> Result<()> {
    let (lda, ncols) = a.dim();

    let mut info = 0i32;
    if !lsame(uplo, 'U') && !lsame(uplo, 'L') {
        info = 1;
    } else if !lsame(trans, 'N') && !lsame(trans, 'T') && !lsame(trans, 'C') {
        info = 2;
    } else if !lsame(diag, 'U') && !lsame(diag, 'N') {
        info = 3;
    } else if lda < n.max(1) {
        info = 6;
    } else if incx == 0 {
        info = 8;
    }
    if info != 0 {
        return Err(xerbla("DTRMV ", info));
    }

    if ncols < n {
        return Err(Error::InvalidInput(
            "dtrmv: triangular matrix A has insufficient columns".to_string(),
        ));
    }

    if n == 0 {
        return Ok(());
    }

    let nx = required_length(n, incx)?;
    if x.len() < nx {
        return Err(Error::InvalidInput(format!(
            "DTRMV: X vector length {0} is less than required {1}",
            x.len(),
            nx
        )));
    }

    let upper = lsame(uplo, 'U');
    let nounit = lsame(diag, 'N');
    let n_minus_one = n as isize - 1;

    let mut kx = 0isize;
    if incx <= 0 {
        kx = -n_minus_one * incx;
    } else if incx != 1 {
        kx = 0;
    }

    if lsame(trans, 'N') {
        if upper {
            if incx == 1 {
                for j in 0..n {
                    let temp = x[j];
                    if temp != ZERO {
                        for i in 0..j {
                            x[i] = x[i] + temp * a[[i, j]];
                        }
                        if nounit {
                            x[j] = temp * a[[j, j]];
                        }
                    }
                }
            } else {
                let mut jx = kx;
                for j in 0..n {
                    let temp = x[jx as usize];
                    if temp != ZERO {
                        let mut ix = kx;
                        for i in 0..j {
                            x[ix as usize] = x[ix as usize] + temp * a[[i, j]];
                            ix += incx;
                        }
                        if nounit {
                            x[jx as usize] = temp * a[[j, j]];
                        }
                    }
                    jx += incx;
                }
            }
        } else if incx == 1 {
            for j in (0..n).rev() {
                let temp = x[j];
                if temp != ZERO {
                    for i in ((j + 1)..n).rev() {
                        x[i] = x[i] + temp * a[[i, j]];
                    }
                    if nounit {
                        x[j] = temp * a[[j, j]];
                    }
                }
            }
        } else {
            let mut jx = kx + n_minus_one * incx;
            let base_ix = kx + n_minus_one * incx;
            for j in (0..n).rev() {
                let temp = x[jx as usize];
                if temp != ZERO {
                    let mut ix = base_ix;
                    for i in ((j + 1)..n).rev() {
                        x[ix as usize] = x[ix as usize] + temp * a[[i, j]];
                        ix -= incx;
                    }
                    if nounit {
                        x[jx as usize] = temp * a[[j, j]];
                    }
                }
                jx -= incx;
            }
        }
    } else if upper {
        if incx == 1 {
            for j in (0..n).rev() {
                let mut temp = x[j];
                if nounit {
                    temp *= a[[j, j]];
                }
                for i in (0..j).rev() {
                    temp = temp + a[[i, j]] * x[i];
                }
                x[j] = temp;
            }
        } else {
            let mut jx = kx + n_minus_one * incx;
            for j in (0..n).rev() {
                let mut temp = x[jx as usize];
                let mut ix = jx;
                if nounit {
                    temp *= a[[j, j]];
                }
                for i in (0..j).rev() {
                    ix -= incx;
                    temp = temp + a[[i, j]] * x[ix as usize];
                }
                x[jx as usize] = temp;
                jx -= incx;
            }
        }
    } else if incx == 1 {
        for j in 0..n {
            let mut temp = x[j];
            if nounit {
                temp *= a[[j, j]];
            }
            for i in (j + 1)..n {
                temp = temp + a[[i, j]] * x[i];
            }
            x[j] = temp;
        }
    } else {
        let mut jx = kx;
        for j in 0..n {
            let mut temp = x[jx as usize];
            let mut ix = jx;
            if nounit {
                temp *= a[[j, j]];
            }
            for i in (j + 1)..n {
                ix += incx;
                temp = temp + a[[i, j]] * x[ix as usize];
            }
            x[jx as usize] = temp;
            jx += incx;
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn test_dtrmv_upper_no_trans_nonunit() {
        let a = array![[2.0, 1.0, 0.0], [0.0, 3.0, 4.0], [0.0, 0.0, 5.0]];
        let mut x = [1.0, 2.0, 3.0];

        dtrmv('U', 'N', 'N', 3, &a, &mut x, 1).unwrap();

        assert_eq!(x, [4.0, 18.0, 15.0]);
    }

    #[test]
    fn test_dtrmv_lower_no_trans_nonunit() {
        let a = array![[2.0, 0.0, 0.0], [1.0, 3.0, 0.0], [4.0, 1.0, 7.0]];
        let mut x = [1.0, 2.0, 3.0];

        dtrmv('L', 'N', 'N', 3, &a, &mut x, 1).unwrap();

        assert_eq!(x, [2.0, 7.0, 27.0]);
    }

    #[test]
    fn test_dtrmv_upper_trans_nonunit() {
        let a = array![[2.0, 1.0, 0.0], [0.0, 3.0, 4.0], [0.0, 0.0, 5.0]];
        let mut x = [1.0, 2.0, 3.0];

        dtrmv('U', 'T', 'N', 3, &a, &mut x, 1).unwrap();

        assert_eq!(x, [2.0, 7.0, 23.0]);
    }

    #[test]
    fn test_dtrmv_lower_trans_unit() {
        let a = array![[5.0, 0.0, 0.0], [1.0, 6.0, 0.0], [2.0, 3.0, 7.0]];
        let mut x = [1.0, 1.0, 1.0];

        dtrmv('L', 'T', 'U', 3, &a, &mut x, 1).unwrap();

        assert_eq!(x, [4.0, 4.0, 1.0]);
    }

    #[test]
    fn test_dtrmv_positive_strided_nonunit() {
        let a = array![[2.0, 1.0, 0.0], [0.0, 3.0, 4.0], [0.0, 0.0, 5.0]];
        let mut x = [1.0, 9.0, 2.0, 8.0, 3.0];

        dtrmv('U', 'N', 'N', 3, &a, &mut x, 2).unwrap();

        assert_eq!(x, [4.0, 9.0, 18.0, 8.0, 15.0]);
    }

    #[test]
    fn test_dtrmv_negative_strided_nonunit() {
        let a = array![[2.0, 3.0], [0.0, 4.0]];
        let mut x = [1.0, 2.0];

        dtrmv('U', 'T', 'N', 2, &a, &mut x, -1).unwrap();

        assert_eq!(x, [10.0, 4.0]);
    }

    #[test]
    fn test_dtrmv_invalid_args() {
        let a = array![[1.0, 0.0], [0.0, 1.0]];
        let mut x = [1.0, 2.0];

        assert!(dtrmv('X', 'N', 'N', 2, &a, &mut x, 1).is_err());
        assert!(dtrmv('U', 'X', 'N', 2, &a, &mut x, 1).is_err());
        assert!(dtrmv('U', 'N', 'X', 2, &a, &mut x, 1).is_err());
        assert!(dtrmv('U', 'N', 'N', 2, &a, &mut x, 0).is_err());
    }

    #[test]
    fn test_dtrmv_dimension_and_length_errors() {
        let mut x2 = [1.0, 2.0, 3.0];
        let a_small_cols = array![[1.0, 0.0], [0.0, 1.0]];
        let a_nonsquare = array![[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]];
        let a_nonsquare_vec = array![[2.0, 0.0, 0.0], [0.0, 2.0, 3.0], [0.0, 0.0, 4.0]];

        assert!(dtrmv('U', 'N', 'N', 3, &a_small_cols, &mut x2, 1).is_err());
        assert!(dtrmv('U', 'N', 'N', 3, &a_nonsquare, &mut x2, 1).is_err());
        assert!(dtrmv('U', 'N', 'N', 3, &a_nonsquare_vec, &mut x2, 2).is_err());
    }
}
