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
