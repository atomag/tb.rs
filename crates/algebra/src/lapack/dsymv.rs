//! DSYMV: Symmetric matrix-vector multiply.
//!
//! Translated from LAPACK's `dsymv.f`.
//!
//! Computes
//! `y := alpha*A*x + beta*y`
//! where `A` is symmetric and only one triangle is referenced.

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
        .ok_or_else(|| Error::InvalidInput("DSYMV: vector length overflow".to_string()))?;

    usize::try_from(required).map_err(|_| {
        Error::InvalidInput("DSYMV: required vector length does not fit in usize".to_string())
    })
}

/// Matrix-vector multiplication for symmetric matrices in packed triangle form.
#[allow(clippy::many_single_char_names)]
pub(crate) fn dsymv(
    uplo: char,
    n: usize,
    alpha: Real,
    a: &Array2<Real>,
    x: &[Real],
    incx: isize,
    beta: Real,
    y: &mut [Real],
    incy: isize,
) -> Result<()> {
    let (nrows, ncols) = a.dim();

    let mut info = 0i32;
    if !(lsame(uplo, 'U') || lsame(uplo, 'L')) {
        info = 1;
    } else if nrows < n.max(1) {
        info = 5;
    } else if ncols < n {
        info = 5;
    } else if incx == 0 {
        info = 7;
    } else if incy == 0 {
        info = 10;
    }
    if info != 0 {
        return Err(xerbla("DSYMV", info));
    }

    if (n == 0) || ((alpha == ZERO) && (beta == ONE)) {
        return Ok(());
    }

    let nx = required_length(n, incx)?;
    let ny = required_length(n, incy)?;
    if x.len() < nx {
        return Err(Error::InvalidInput(format!(
            "DSYMV: X vector length {0} is less than required {1}",
            x.len(),
            nx
        )));
    }
    if y.len() < ny {
        return Err(Error::InvalidInput(format!(
            "DSYMV: Y vector length {0} is less than required {1}",
            y.len(),
            ny
        )));
    }

    if incx == 1 && incy == 1 {
        return crate::blas_backend::symv(
            lsame(uplo, 'U'),
            alpha,
            a.slice(s![0..n, 0..n]),
            x,
            beta,
            y,
        );
    }

    let kx = if incx > 0 {
        0isize
    } else {
        -((n as isize - 1) * incx)
    };
    let ky = if incy > 0 {
        0isize
    } else {
        -((n as isize - 1) * incy)
    };

    if beta != ONE {
        if incy == 1 {
            if beta == ZERO {
                for i in 0..n {
                    y[i] = ZERO;
                }
            } else {
                for i in 0..n {
                    y[i] = beta * y[i];
                }
            }
        } else {
            let mut iy = ky;
            if beta == ZERO {
                for _ in 0..n {
                    y[iy as usize] = ZERO;
                    iy += incy;
                }
            } else {
                for _ in 0..n {
                    y[iy as usize] = beta * y[iy as usize];
                    iy += incy;
                }
            }
        }
    }

    if alpha == ZERO {
        return Ok(());
    }

    if lsame(uplo, 'U') {
        if (incx == 1) && (incy == 1) {
            for j in 0..n {
                let temp1 = alpha * x[j];
                let mut temp2 = ZERO;
                for i in 0..j {
                    y[i] += temp1 * a[[i, j]];
                    temp2 += a[[i, j]] * x[i];
                }
                y[j] += temp1 * a[[j, j]] + alpha * temp2;
            }
        } else {
            let mut jx = kx;
            let mut jy = ky;
            for j in 0..n {
                let temp1 = alpha * x[jx as usize];
                let mut temp2 = ZERO;
                let mut ix = kx;
                let mut iy = ky;
                for i in 0..j {
                    y[iy as usize] += temp1 * a[[i, j]];
                    temp2 += a[[i, j]] * x[ix as usize];
                    ix += incx;
                    iy += incy;
                }
                y[jy as usize] += temp1 * a[[j, j]] + alpha * temp2;
                jx += incx;
                jy += incy;
            }
        }
    } else {
        if (incx == 1) && (incy == 1) {
            for j in 0..n {
                let temp1 = alpha * x[j];
                let mut temp2 = ZERO;
                y[j] += temp1 * a[[j, j]];
                for i in (j + 1)..n {
                    y[i] += temp1 * a[[i, j]];
                    temp2 += a[[i, j]] * x[i];
                }
                y[j] += alpha * temp2;
            }
        } else {
            let mut jx = kx;
            let mut jy = ky;
            for j in 0..n {
                let temp1 = alpha * x[jx as usize];
                let mut temp2 = ZERO;
                y[jy as usize] += temp1 * a[[j, j]];
                let mut ix = jx;
                let mut iy = jy;
                for i in (j + 1)..n {
                    ix += incx;
                    iy += incy;
                    y[iy as usize] += temp1 * a[[i, j]];
                    temp2 += a[[i, j]] * x[ix as usize];
                }
                y[jy as usize] += alpha * temp2;
                jx += incx;
                jy += incy;
            }
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dsymv_upper_path() {
        let a = Array2::from_shape_vec((3, 3), vec![1.0, 2.0, 3.0, 9.0, 4.0, 5.0, 8.0, 7.0, 6.0])
            .expect("3x3 matrix");
        let x = [1.0, 2.0, 3.0];
        let mut y = [1.0, 1.0, 1.0];

        dsymv('U', 3, 2.0, &a, &x, 1, 0.5, &mut y, 1).unwrap();

        assert_eq!(y, [28.5, 50.5, 62.5]);
    }

    #[test]
    fn test_dsymv_lower_path() {
        let a = Array2::from_shape_vec((3, 3), vec![1.0, 2.0, 3.0, 9.0, 4.0, 5.0, 8.0, 7.0, 6.0])
            .expect("3x3 matrix");
        let x = [1.0, 2.0, 3.0];
        let mut y = [1.0, 1.0, 1.0];

        dsymv('L', 3, 2.0, &a, &x, 1, 0.5, &mut y, 1).unwrap();

        assert_eq!(y, [86.5, 76.5, 80.5]);
    }

    #[test]
    fn test_dsymv_positive_stride_paths() {
        let a = Array2::from_shape_vec((3, 3), vec![2.0, 1.0, 0.0, 9.0, 3.0, 4.0, 5.0, 7.0, 5.0])
            .expect("3x3 matrix");
        let x = [1.0, 99.0, 2.0, 100.0, 3.0];
        let mut y = [1.0, 10.0, 2.0, 20.0, 3.0];

        dsymv('U', 3, 1.0, &a, &x, 2, 0.0, &mut y, 2).unwrap();

        assert_eq!(y, [4.0, 10.0, 19.0, 20.0, 23.0]);
    }

    #[test]
    fn test_dsymv_negative_strides() {
        let a = Array2::from_shape_vec((3, 3), vec![2.0, 1.0, 0.0, 0.0, 3.0, 4.0, 0.0, 7.0, 5.0])
            .expect("3x3 matrix");
        let x = [1.0, 2.0, 3.0];
        let mut y = [1.0, 2.0, 3.0];

        dsymv('U', 3, 1.0, &a, &x, -1, 0.0, &mut y, -1).unwrap();

        assert_eq!(y, [13.0, 13.0, 8.0]);
    }

    #[test]
    fn test_dsymv_beta_scaling_only() {
        let a = Array2::zeros((2, 2));
        let x = [1.0, 2.0];
        let mut y = [3.0, 4.0];

        dsymv('U', 2, 0.0, &a, &x, 1, 2.0, &mut y, 1).unwrap();

        assert_eq!(y, [6.0, 8.0]);
    }

    #[test]
    fn test_dsymv_invalid_uplo() {
        let a = Array2::zeros((1, 1));
        let x = [1.0];
        let mut y = [1.0];

        let err = dsymv('X', 1, 1.0, &a, &x, 1, 1.0, &mut y, 1).unwrap_err();
        assert!(err.to_string().contains("parameter number  1"));
    }

    #[test]
    fn test_dsymv_invalid_incx() {
        let a = Array2::zeros((2, 2));
        let x = [1.0, 2.0];
        let mut y = [1.0, 1.0];

        let err = dsymv('U', 2, 1.0, &a, &x, 0, 1.0, &mut y, 1).unwrap_err();
        assert!(err.to_string().contains("parameter number  7"));
    }

    #[test]
    fn test_dsymv_invalid_incy() {
        let a = Array2::zeros((2, 2));
        let x = [1.0, 2.0];
        let mut y = [1.0, 1.0];

        let err = dsymv('U', 2, 1.0, &a, &x, 1, 1.0, &mut y, 0).unwrap_err();
        assert!(err.to_string().contains("parameter number 10"));
    }
}
