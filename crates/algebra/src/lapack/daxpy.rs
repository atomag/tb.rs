//! DAXPY: constant times vector plus vector.
//!
//! Translated from LAPACK's daxpy.f
//!
//! `DY <- DY + DA * DX` with stride support.

use crate::Real;

/// Constant times vector plus vector.
///
/// Mirrors BLAS `DAXPY` behavior.
///
/// - `n` is the number of elements to process.
/// - `dx` must contain at least `1 + (n - 1) * abs(incx)` elements when `incx != 0`.
/// - `dy` must contain at least `1 + (n - 1) * abs(incy)` elements when `incy != 0`.
pub(crate) fn daxpy(n: usize, da: Real, dx: &[Real], incx: isize, dy: &mut [Real], incy: isize) {
    if n == 0 {
        return;
    }
    if da == 0.0 {
        return;
    }

    // code for both increments equal to 1
    if incx == 1 && incy == 1 {
        // clean-up loop
        let m = n % 4;
        if m != 0 {
            let mut i = 0;
            while i < m {
                dy[i] += da * dx[i];
                i += 1;
            }
        }

        if n < 4 {
            return;
        }

        let mp1 = m;
        let mut i = mp1;
        while i < n {
            dy[i] += da * dx[i];
            dy[i + 1] += da * dx[i + 1];
            dy[i + 2] += da * dx[i + 2];
            dy[i + 3] += da * dx[i + 3];
            i += 4;
        }
        return;
    }

    // code for unequal increments or equal increments not equal to 1
    let mut ix: isize = 0;
    let mut iy: isize = 0;
    let n_i = n as isize;
    if incx < 0 {
        ix = (1 - n_i) * incx;
    }
    if incy < 0 {
        iy = (1 - n_i) * incy;
    }

    for _ in 0..n {
        let ixu = ix as usize;
        let iyu = iy as usize;
        dy[iyu] += da * dx[ixu];
        ix += incx;
        iy += incy;
    }
}

#[cfg(test)]
mod tests {
    use super::daxpy;

    #[test]
    fn test_daxpy_incx_inc1_cleanup_and_unrolled() {
        let dx = [1.0, 2.0, 3.0, 4.0, 5.0];
        let mut dy = [10.0, 20.0, 30.0, 40.0, 50.0];
        daxpy(5, 2.0, &dx, 1, &mut dy, 1);
        assert_eq!(dy, [12.0, 24.0, 36.0, 48.0, 60.0]);
    }

    #[test]
    fn test_daxpy_incx_inc1_full_unrolled() {
        let dx = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let mut dy = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0];
        daxpy(4, -1.0, &dx, 1, &mut dy, 1);
        assert_eq!(dy, [0.0, -1.0, -2.0, -3.0, 1.0, 1.0]);
    }

    #[test]
    fn test_daxpy_positive_strided_increments() {
        let dx = [1.0, 9.0, 2.0, 10.0, 3.0];
        let mut dy = [100.0, 0.0, 200.0, 0.0, 300.0];
        daxpy(3, 2.0, &dx, 2, &mut dy, 2);
        assert_eq!(dy, [102.0, 0.0, 204.0, 0.0, 306.0]);
    }

    #[test]
    fn test_daxpy_negative_increments() {
        let dx = [2.0, 3.0, 4.0, 5.0];
        let mut dy = [20.0, 30.0, 40.0, 50.0];
        daxpy(4, 1.5, &dx, -1, &mut dy, -1);
        assert_eq!(dy, [23.0, 34.5, 46.0, 57.5]);
    }

    #[test]
    fn test_daxpy_zero_alpha_returns_immediately() {
        let dx = [1.0, 2.0, 3.0, 4.0];
        let mut dy = [5.0, 6.0, 7.0, 8.0];
        daxpy(4, 0.0, &dx, 1, &mut dy, 1);
        assert_eq!(dy, [5.0, 6.0, 7.0, 8.0]);
    }
}
