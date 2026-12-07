//! DSCAL: Scale a vector by a constant.
//!
//! Translated from LAPACK's `dscal.f`.

use crate::Real;

const ONE: Real = 1.0;

/// Scales a vector by a constant.
///
/// This is a direct translation of BLAS `DSCAL`.
///
/// # Arguments
/// * `n` - Number of elements to scale.
/// * `dx` - Vector storage with required length of `1 + (n - 1) * incx` for `incx > 0`.
/// * `incx` - Storage increment between elements.
pub(crate) fn dscal(n: usize, da: Real, dx: &mut [Real], incx: isize) {
    // IF (N.LE.0 .OR. INCX.LE.0 .OR. DA.EQ.ONE) RETURN
    if n == 0 || incx <= 0 || da == ONE {
        return;
    }

    let incx_usize = incx as usize;

    // IF (INCX.EQ.1) THEN
    if incx_usize == 1 {
        // code for increment equal to 1
        // clean-up loop
        let m = n % 5;
        if m != 0 {
            for i in 0..m {
                dx[i] *= da;
            }
            // IF (N.LT.5) RETURN
            if n < 5 {
                return;
            }
        }

        // DO I = MP1,N,5
        let mp1 = m + 1;
        for i in (mp1..=n).step_by(5) {
            let j = i - 1; // convert to 0-based
            dx[j] *= da;
            dx[j + 1] *= da;
            dx[j + 2] *= da;
            dx[j + 3] *= da;
            dx[j + 4] *= da;
        }
    } else {
        // code for increment not equal to 1
        // NINCX = N*INCX
        let nincx = n * incx_usize;
        for i in (0..nincx).step_by(incx_usize) {
            dx[i] *= da;
        }
    }
}
