//! DGEMV: Matrix-vector multiply.
//!
//! Translated from LAPACK's `dgemv.f`.
//!
//! Computes either:
//! - `y := alpha*A*x + beta*y`, or
//! - `y := alpha*A^T*x + beta*y`.

use crate::{Error, Real, Result};
use ndarray::{s, Array2};

use super::support::{lsame, xerbla};

const ONE: Real = 1.0;
const ZERO: Real = 0.0;

fn abs_stride(inc: isize) -> i128 {
    if inc < 0 {
        -(inc as i128)
    } else {
        inc as i128
    }
}

fn required_length(n: usize, inc: isize) -> Result<usize> {
    if n == 0 {
        return Ok(1);
    }

    let n_i = n as i128 - 1;
    let inc_i = abs_stride(inc);
    let required = n_i
        .checked_mul(inc_i)
        .and_then(|value| value.checked_add(1))
        .ok_or_else(|| Error::InvalidInput("DGEMV: vector length overflow".to_string()))?;

    usize::try_from(required).map_err(|_| {
        Error::InvalidInput("DGEMV: required vector length does not fit in usize".to_string())
    })
}

#[allow(clippy::many_single_char_names)]
pub(crate) fn dgemv(
    trans: char,
    m: usize,
    n: usize,
    alpha: Real,
    a: &Array2<Real>,
    x: &[Real],
    incx: isize,
    beta: Real,
    y: &mut [Real],
    incy: isize,
) -> Result<()> {
    let (lda, ncols) = a.dim();

    let mut info = 0i32;
    if !(lsame(trans, 'N') || lsame(trans, 'T') || lsame(trans, 'C')) {
        info = 1;
    } else if lda < m.max(1) {
        info = 6;
    } else if ncols < n {
        info = 6;
    } else if incx == 0 {
        info = 8;
    } else if incy == 0 {
        info = 11;
    }
    if info != 0 {
        return Err(xerbla("DGEMV", info));
    }

    if (m == 0) || (n == 0) || ((alpha == ZERO) && (beta == ONE)) {
        return Ok(());
    }

    let lenx = if lsame(trans, 'N') { n } else { m };
    let leny = if lsame(trans, 'N') { m } else { n };

    let kx = if incx > 0 {
        0isize
    } else {
        -((lenx as isize - 1) * incx)
    };

    let ky = if incy > 0 {
        0isize
    } else {
        -((leny as isize - 1) * incy)
    };

    let nx = required_length(lenx, incx)?;
    if x.len() < nx {
        return Err(Error::InvalidInput(format!(
            "DGEMV: X vector length {0} is less than required {1}",
            x.len(),
            nx
        )));
    }

    let ny = required_length(leny, incy)?;
    if y.len() < ny {
        return Err(Error::InvalidInput(format!(
            "DGEMV: Y vector length {0} is less than required {1}",
            y.len(),
            ny
        )));
    }

    if incx == 1 && incy == 1 {
        let a_view = a.slice(s![0..m, 0..n]);
        if lsame(trans, 'N') {
            return crate::blas_backend::gemv(alpha, a_view, x, beta, y);
        }
        return crate::blas_backend::gemv_trans(alpha, a_view, x, beta, y);
    }

    if beta != ONE {
        if incy == 1 {
            if beta == ZERO {
                for i in 0..leny {
                    y[i] = ZERO;
                }
            } else {
                for i in 0..leny {
                    y[i] = beta * y[i];
                }
            }
        } else {
            let mut iy = ky;
            if beta == ZERO {
                for _ in 0..leny {
                    y[iy as usize] = ZERO;
                    iy += incy;
                }
            } else {
                for _ in 0..leny {
                    y[iy as usize] = beta * y[iy as usize];
                    iy += incy;
                }
            }
        }
    }

    if alpha == ZERO {
        return Ok(());
    }

    if lsame(trans, 'N') {
        if incx == 1 && incy == 1 {
            for j in 0..n {
                let temp = alpha * x[j];
                for i in 0..m {
                    y[i] = y[i] + temp * a[[i, j]];
                }
            }
        } else {
            let mut jx = kx;
            for j in 0..n {
                let temp = alpha * x[jx as usize];
                let mut iy = ky;
                for i in 0..m {
                    y[iy as usize] = y[iy as usize] + temp * a[[i, j]];
                    iy += incy;
                }
                jx += incx;
            }
        }
    } else if incx == 1 {
        let mut jy = ky;
        for j in 0..n {
            let mut temp = ZERO;
            for i in 0..m {
                temp = temp + a[[i, j]] * x[i];
            }
            y[jy as usize] = y[jy as usize] + alpha * temp;
            jy += incy;
        }
    } else {
        let mut jy = ky;
        for j in 0..n {
            let mut temp = ZERO;
            let mut ix = kx;
            for i in 0..m {
                temp = temp + a[[i, j]] * x[ix as usize];
                ix += incx;
            }
            y[jy as usize] = y[jy as usize] + alpha * temp;
            jy += incy;
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn test_dgemv_no_transpose() {
        let a = array![[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]];
        let x = [1.0, 2.0];
        let mut y = [1.0, 1.0, 1.0];

        dgemv('N', 3, 2, 2.0, &a, &x, 1, 0.5, &mut y, 1).unwrap();

        assert_eq!(y, [10.5, 22.5, 34.5]);
    }

    #[test]
    fn test_dgemv_transpose() {
        let a = array![[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]];
        let x = [1.0, 2.0, 3.0];
        let mut y = [1.0, 1.0];

        dgemv('T', 3, 2, 1.5, &a, &x, 1, 0.5, &mut y, 1).unwrap();

        assert_eq!(y, [33.5, 42.5]);
    }

    #[test]
    fn test_dgemv_alpha_zero_beta_quick_return() {
        let a = array![[1.0, 2.0], [3.0, 4.0]];
        let x = [9.0, 10.0];
        let mut y = [5.0, 6.0];

        dgemv('N', 2, 2, 0.0, &a, &x, 1, 1.0, &mut y, 1).unwrap();

        assert_eq!(y, [5.0, 6.0]);
    }

    #[test]
    fn test_dgemv_alpha_zero_beta_scaling() {
        let a = array![[2.0, 3.0], [4.0, 5.0], [6.0, 7.0]];
        let x = [1.0, 1.0];
        let mut y = [1.0, 2.0, 3.0];

        dgemv('N', 3, 2, 0.0, &a, &x, 1, 0.0, &mut y, -1).unwrap();

        assert_eq!(y, [0.0, 0.0, 0.0]);
    }

    #[test]
    fn test_dgemv_strided_increments() {
        let a = array![[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]];
        let x = [1.0, 0.0, 2.0, 0.0, 3.0];
        let mut y = [9.0, 8.0, 10.0];

        dgemv('N', 2, 3, 1.0, &a, &x, 2, 0.0, &mut y, 2).unwrap();

        assert_eq!(y, [14.0, 8.0, 32.0]);
    }

    #[test]
    fn test_dgemv_negative_strides() {
        let a = array![[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]];
        let x = [1.0, 2.0];
        let mut y = [0.0, 0.0, 0.0];

        dgemv('N', 3, 2, 1.0, &a, &x, -1, 0.0, &mut y, -1).unwrap();

        assert_eq!(y, [16.0, 10.0, 4.0]);
    }

    #[test]
    fn test_dgemv_invalid_trans() {
        let a = array![[1.0, 2.0], [3.0, 4.0]];
        let x = [1.0, 2.0];
        let mut y = [1.0, 1.0];

        let result = dgemv('X', 2, 2, 1.0, &a, &x, 1, 1.0, &mut y, 1);

        assert!(result.is_err());
    }

    #[test]
    fn test_dgemv_invalid_increments() {
        let a = array![[1.0, 2.0], [3.0, 4.0]];
        let x = [1.0, 2.0];
        let mut y = [1.0, 1.0];

        let err = dgemv('N', 2, 2, 1.0, &a, &x, 0, 1.0, &mut y, 1);
        assert!(err.is_err());

        let err = dgemv('N', 2, 2, 1.0, &a, &x, 1, 1.0, &mut y, 0);
        assert!(err.is_err());
    }

    #[test]
    fn test_dgemv_invalid_matrix_leading_dimension() {
        let a = array![[1.0, 2.0], [3.0, 4.0]];
        let x = [1.0, 2.0, 3.0];
        let mut y = [1.0, 1.0, 1.0];

        let err = dgemv('N', 3, 2, 1.0, &a, &x, 1, 1.0, &mut y, 1);
        assert!(err.is_err());
    }
}
