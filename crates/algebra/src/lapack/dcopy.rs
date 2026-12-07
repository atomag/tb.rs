//! DCOPY: Copy a vector.
//!
//! Translated from LAPACK's `dcopy.f`.

use crate::Real;

/// Copy a vector `dx` into `dy` with optional increments.
///
/// This is a direct translation of BLAS `DCOPY`.
///
/// # Arguments
/// * `n` - Number of elements to copy.
/// * `dx` - Source vector storage with required length of
///   `1 + (n - 1) * abs(incx)` for `incx != 0`.
/// * `incx` - Source storage increment.
/// * `dy` - Destination vector storage with required length of
///   `1 + (n - 1) * abs(incy)` for `incy != 0`.
/// * `incy` - Destination storage increment.
pub(crate) fn dcopy(n: usize, dx: &[Real], incx: isize, dy: &mut [Real], incy: isize) {
    // IF (N.LE.0) RETURN
    if n == 0 {
        return;
    }

    // IF (INCX.EQ.1 .AND. INCY.EQ.1) THEN
    if incx == 1 && incy == 1 {
        // code for both increments equal to 1
        // clean-up loop
        let m = n % 7;
        if m != 0 {
            dy[..m].copy_from_slice(&dx[..m]);
            // IF (N.LT.7) RETURN
            if n < 7 {
                return;
            }
        }

        // DO I = MP1,N,7
        let mut i = m;
        while i < n {
            dy[i] = dx[i];
            dy[i + 1] = dx[i + 1];
            dy[i + 2] = dx[i + 2];
            dy[i + 3] = dx[i + 3];
            dy[i + 4] = dx[i + 4];
            dy[i + 5] = dx[i + 5];
            dy[i + 6] = dx[i + 6];
            i += 7;
        }
    } else {
        // code for unequal increments or equal increments
        // not equal to 1
        let mut ix: isize = 0;
        let mut iy: isize = 0;
        if incx < 0 {
            ix = (-(n as isize) + 1) * incx;
        }
        if incy < 0 {
            iy = (-(n as isize) + 1) * incy;
        }

        for _ in 0..n {
            dy[iy as usize] = dx[ix as usize];
            ix += incx;
            iy += incy;
        }
    }
}
