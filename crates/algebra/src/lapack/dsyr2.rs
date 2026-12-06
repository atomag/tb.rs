//! DSYR2: symmetric rank-2 update.
//!
//! Translated from LAPACK's `dsyr2.f`.
//!
//! Performs `A := alpha*x*y^T + alpha*y*x^T + A` for the selected triangle.
//! Mirrors the reference BLAS control flow and argument handling.

use crate::{Error, Real, Result};
use ndarray::Array2;

use super::support::{lsame, xerbla};

const ZERO: Real = 0.0;

fn required_length(n: usize, inc: isize) -> Result<usize> {
    if n == 0 {
        return Ok(1);
    }

    let n_i = n as i128 - 1;
    let inc_i = if inc < 0 { -(inc as i128) } else { inc as i128 };

    let required = n_i
        .checked_mul(inc_i)
        .and_then(|value| value.checked_add(1))
        .ok_or_else(|| Error::InvalidInput("DSYR2: vector length overflow".to_string()))?;

    usize::try_from(required).map_err(|_| {
        Error::InvalidInput("DSYR2: required vector length does not fit in usize".to_string())
    })
}

#[allow(clippy::many_single_char_names)]
pub(crate) fn dsyr2(
    uplo: char,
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
    if !(lsame(uplo, 'U') || lsame(uplo, 'L')) {
        info = 1;
    } else if incx == 0 {
        info = 5;
    } else if incy == 0 {
        info = 7;
    } else if lda < n.max(1) || ncols < n {
        info = 9;
    }
    if info != 0 {
        return Err(xerbla("DSYR2", info));
    }

    if n == 0 || alpha == ZERO {
        return Ok(());
    }

    let nx = required_length(n, incx)?;
    if x.len() < nx {
        return Err(Error::InvalidInput(format!(
            "DSYR2: X vector length {0} is less than required {1}",
            x.len(),
            nx
        )));
    }

    let ny = required_length(n, incy)?;
    if y.len() < ny {
        return Err(Error::InvalidInput(format!(
            "DSYR2: Y vector length {0} is less than required {1}",
            y.len(),
            ny
        )));
    }

    let mut kx = 0isize;
    let mut ky = 0isize;
    let (mut jx, mut jy);

    if (incx != 1) || (incy != 1) {
        if incx > 0 {
            kx = 0;
        } else {
            kx = (-(n as isize) + 1) * incx;
        }
        if incy > 0 {
            ky = 0;
        } else {
            ky = (-(n as isize) + 1) * incy;
        }
        jx = kx;
        jy = ky;
    } else {
        jx = 0;
        jy = 0;
    }

    if lsame(uplo, 'U') {
        if (incx == 1) && (incy == 1) {
            for j in 0..n {
                if (x[j] != ZERO) || (y[j] != ZERO) {
                    let temp1 = alpha * y[j];
                    let temp2 = alpha * x[j];
                    for i in 0..=j {
                        a[[i, j]] = a[[i, j]] + x[i] * temp1 + y[i] * temp2;
                    }
                }
            }
        } else {
            for j in 0..n {
                let jxu = jx as usize;
                let jyu = jy as usize;
                if (x[jxu] != ZERO) || (y[jyu] != ZERO) {
                    let temp1 = alpha * y[jyu];
                    let temp2 = alpha * x[jxu];
                    let mut ix = kx;
                    let mut iy = ky;
                    for i in 0..=j {
                        let ixu = ix as usize;
                        let iyu = iy as usize;
                        a[[i, j]] = a[[i, j]] + x[ixu] * temp1 + y[iyu] * temp2;
                        ix += incx;
                        iy += incy;
                    }
                }
                jx += incx;
                jy += incy;
            }
        }
    } else if (incx == 1) && (incy == 1) {
        for j in 0..n {
            if (x[j] != ZERO) || (y[j] != ZERO) {
                let temp1 = alpha * y[j];
                let temp2 = alpha * x[j];
                for i in j..n {
                    a[[i, j]] = a[[i, j]] + x[i] * temp1 + y[i] * temp2;
                }
            }
        }
    } else {
        for j in 0..n {
            let jxu = jx as usize;
            let jyu = jy as usize;
            if (x[jxu] != ZERO) || (y[jyu] != ZERO) {
                let temp1 = alpha * y[jyu];
                let temp2 = alpha * x[jxu];
                let mut ix = jx;
                let mut iy = jy;
                for i in j..n {
                    let ixu = ix as usize;
                    let iyu = iy as usize;
                    a[[i, j]] = a[[i, j]] + x[ixu] * temp1 + y[iyu] * temp2;
                    ix += incx;
                    iy += incy;
                }
            }
            jx += incx;
            jy += incy;
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::dsyr2;
    use crate::Real;
    use ndarray::array;

    #[test]
    fn test_dsyr2_upper_path() {
        let mut a = array![[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]];
        let x = [1.0, 2.0, 3.0];
        let y = [4.0, 5.0, 6.0];

        dsyr2('U', 3, 1.0, &x, 1, &y, 1, &mut a).unwrap();

        assert_eq!(a[[0, 0]], 9.0);
        assert_eq!(a[[0, 1]], 15.0);
        assert_eq!(a[[0, 2]], 21.0);
        assert_eq!(a[[1, 1]], 25.0);
        assert_eq!(a[[1, 2]], 33.0);
        assert_eq!(a[[2, 2]], 45.0);
        assert_eq!(a[[1, 0]], 4.0);
        assert_eq!(a[[2, 0]], 7.0);
        assert_eq!(a[[2, 1]], 8.0);
    }

    #[test]
    fn test_dsyr2_lower_path() {
        let mut a = array![[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]];
        let x = [1.0, 2.0, 3.0];
        let y = [4.0, 5.0, 6.0];

        dsyr2('L', 3, 1.0, &x, 1, &y, 1, &mut a).unwrap();

        assert_eq!(a[[0, 0]], 9.0);
        assert_eq!(a[[1, 0]], 17.0);
        assert_eq!(a[[2, 0]], 25.0);
        assert_eq!(a[[1, 1]], 25.0);
        assert_eq!(a[[2, 1]], 35.0);
        assert_eq!(a[[2, 2]], 45.0);
        assert_eq!(a[[0, 1]], 2.0);
        assert_eq!(a[[0, 2]], 3.0);
        assert_eq!(a[[1, 2]], 6.0);
    }

    #[test]
    fn test_dsyr2_positive_strides() {
        let mut a = array![[1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0]];
        let x = [1.0, 99.0, 2.0, 98.0, 3.0];
        let y = [4.0, 97.0, 5.0, 96.0, 6.0];

        dsyr2('U', 3, 1.0, &x, 2, &y, 2, &mut a).unwrap();

        assert_eq!(a[[0, 0]], 9.0);
        assert_eq!(a[[0, 1]], 14.0);
        assert_eq!(a[[0, 2]], 19.0);
        assert_eq!(a[[1, 1]], 21.0);
        assert_eq!(a[[1, 2]], 28.0);
        assert_eq!(a[[2, 2]], 37.0);
    }

    #[test]
    fn test_dsyr2_negative_strides() {
        let mut a = array![[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]];
        let x = [1.0, 2.0, 3.0];
        let y = [4.0, 5.0, 6.0];

        dsyr2('U', 3, 1.0, &x, -1, &y, -1, &mut a).unwrap();

        assert_eq!(a[[0, 0]], 36.0);
        assert_eq!(a[[0, 1]], 27.0);
        assert_eq!(a[[0, 2]], 18.0);
        assert_eq!(a[[1, 1]], 20.0);
        assert_eq!(a[[1, 2]], 13.0);
        assert_eq!(a[[2, 2]], 8.0);
    }

    #[test]
    fn test_dsyr2_alpha_quick_return() {
        let mut a = array![[1.0, 2.0], [3.0, 4.0]];
        let original = a.clone();

        dsyr2('U', 2, 0.0, &[10.0, 20.0], 1, &[30.0, 40.0], 1, &mut a).unwrap();

        assert_eq!(a, original);
    }

    #[test]
    fn test_dsyr2_invalid_uplo() {
        let mut a = ndarray::Array2::<Real>::zeros((2, 2));
        let result = dsyr2('X', 2, 1.0, &[1.0, 2.0], 1, &[3.0, 4.0], 1, &mut a);
        assert!(result.is_err());
    }

    #[test]
    fn test_dsyr2_invalid_increments() {
        let mut a = ndarray::Array2::<Real>::zeros((2, 2));
        let err = dsyr2('U', 2, 1.0, &[1.0, 2.0], 0, &[3.0, 4.0], 1, &mut a);
        assert!(err.is_err());
        let err = dsyr2('U', 2, 1.0, &[1.0, 2.0], 1, &[3.0, 4.0], 0, &mut a);
        assert!(err.is_err());
    }
}
