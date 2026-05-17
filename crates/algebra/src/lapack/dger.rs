//! DGER: general rank-1 update.
//!
//! Translated from LAPACK's `dger.f`.
//! Updates `A := alpha * x * y^T + A`.

use crate::{Error, Real, Result};
use ndarray::Array2;

use super::support::xerbla;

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
        .ok_or_else(|| Error::InvalidInput("DGER: vector length overflow".to_string()))?;

    usize::try_from(required).map_err(|_| {
        Error::InvalidInput("DGER: required vector length does not fit in usize".to_string())
    })
}

#[allow(clippy::many_single_char_names)]
pub(crate) fn dger(
    m: usize,
    n: usize,
    alpha: Real,
    x: &[Real],
    incx: isize,
    y: &[Real],
    incy: isize,
    a: &mut Array2<Real>,
) -> Result<()> {
    let (lda, ncols) = a.dim();

    let mut info = 0i32;
    if incx == 0 {
        info = 5;
    } else if incy == 0 {
        info = 7;
    } else if lda < m.max(1) || ncols < n {
        info = 9;
    }
    if info != 0 {
        return Err(xerbla("DGER", info));
    }

    if (m == 0) || (n == 0) || (alpha == ZERO) {
        return Ok(());
    }

    let nx = required_length(m, incx)?;
    if x.len() < nx {
        return Err(Error::InvalidInput(format!(
            "DGER: X vector length {0} is less than required {1}",
            x.len(),
            nx
        )));
    }

    let ny = required_length(n, incy)?;
    if y.len() < ny {
        return Err(Error::InvalidInput(format!(
            "DGER: Y vector length {0} is less than required {1}",
            y.len(),
            ny
        )));
    }

    let mut jy = if incy > 0 {
        0isize
    } else {
        -((n as isize - 1) * incy)
    };

    if incx == 1 {
        for j in 0..n {
            let jy_u = jy as usize;
            if y[jy_u] != ZERO {
                let temp = alpha * y[jy_u];
                for i in 0..m {
                    a[[i, j]] = a[[i, j]] + x[i] * temp;
                }
            }
            jy += incy;
        }
    } else {
        let kx = if incx > 0 {
            0isize
        } else {
            -((m as isize - 1) * incx)
        };

        for j in 0..n {
            let jy_u = jy as usize;
            if y[jy_u] != ZERO {
                let temp = alpha * y[jy_u];
                let mut ix = kx;
                for i in 0..m {
                    let ix_u = ix as usize;
                    a[[i, j]] = a[[i, j]] + x[ix_u] * temp;
                    ix += incx;
                }
            }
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
    fn test_dger_simple_update() {
        let mut a = array![[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]];
        let x = [1.0, 1.0, 1.0];
        let y = [2.0, 3.0];

        dger(3, 2, 2.0, &x, 1, &y, 1, &mut a).unwrap();

        assert_eq!(a, array![[5.0, 8.0], [7.0, 10.0], [9.0, 12.0]]);
    }

    #[test]
    fn test_dger_strided_increments() {
        let mut a = array![[0.0, 0.0], [0.0, 0.0], [0.0, 0.0]];
        let x = [1.0, 9.0, 2.0, 8.0, 3.0];
        let y = [4.0, 0.0, 5.0];
        let m = 3;
        let n = 2;

        dger(m, n, 1.0, &x, 2, &y, 2, &mut a).unwrap();

        assert_eq!(a, array![[4.0, 5.0], [8.0, 10.0], [12.0, 15.0]]);
    }

    #[test]
    fn test_dger_negative_strides() {
        let mut a = array![[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]];
        let x = [1.0, 2.0, 3.0];
        let y = [10.0, 20.0, 30.0];

        dger(3, 3, 1.0, &x, -1, &y, -1, &mut a).unwrap();

        assert_eq!(
            a,
            array![[90.0, 60.0, 30.0], [60.0, 40.0, 20.0], [30.0, 20.0, 10.0]]
        );
    }

    #[test]
    fn test_dger_alpha_zero_no_change() {
        let mut a = array![[1.0, 2.0], [3.0, 4.0]];
        let x = [9.0, 10.0];
        let y = [5.0, 6.0];
        let expected = a.clone();

        dger(2, 2, 0.0, &x, 1, &y, 1, &mut a).unwrap();

        assert_eq!(a, expected);
    }

    #[test]
    fn test_dger_invalid_increments() {
        let mut a = ndarray::Array2::<Real>::zeros((2, 2));
        let result = dger(2, 2, 1.0, &[1.0, 2.0], 0, &[3.0, 4.0], 1, &mut a);
        assert!(result.is_err());
        let result = dger(2, 2, 1.0, &[1.0, 2.0], 1, &[3.0, 4.0], 0, &mut a);
        assert!(result.is_err());
    }

    #[test]
    fn test_dger_insufficient_vector_lengths() {
        let mut a = array![[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]];
        let err = dger(3, 1, 1.0, &[1.0, 2.0], 2, &[3.0], 1, &mut a);
        assert!(err.is_err());

        let err = dger(1, 3, 1.0, &[1.0], 1, &[3.0, 4.0], 1, &mut a);
        assert!(err.is_err());
    }
}
