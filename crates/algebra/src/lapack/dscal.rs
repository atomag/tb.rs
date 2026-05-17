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
                dx[i] = da * dx[i];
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
            dx[j] = da * dx[j];
            dx[j + 1] = da * dx[j + 1];
            dx[j + 2] = da * dx[j + 2];
            dx[j + 3] = da * dx[j + 3];
            dx[j + 4] = da * dx[j + 4];
        }
    } else {
        // code for increment not equal to 1
        // NINCX = N*INCX
        let nincx = n * incx_usize;
        for i in (0..nincx).step_by(incx_usize) {
            dx[i] = da * dx[i];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dscal_incx_one_cleanup() {
        let mut dx = [1.0, 2.0, 3.0, 4.0, 9.0];
        dscal(4, 2.0, &mut dx, 1);

        assert_eq!(dx, [2.0, 4.0, 6.0, 8.0, 9.0]);
    }

    #[test]
    fn dscal_incx_one_unrolled() {
        let mut dx = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0];
        dscal(10, 3.0, &mut dx, 1);

        assert_eq!(
            dx,
            [3.0, 6.0, 9.0, 12.0, 15.0, 18.0, 21.0, 24.0, 27.0, 30.0]
        );
    }

    #[test]
    fn dscal_incx_gt_one() {
        let mut dx = [1.0, 2.0, 3.0, 4.0, 5.0];
        dscal(3, 2.0, &mut dx, 2);

        assert_eq!(dx, [2.0, 2.0, 6.0, 4.0, 10.0]);
    }

    #[test]
    fn dscal_incx_le_zero_quick_return() {
        let mut dx = [1.0, 2.0, 3.0];
        dscal(3, 2.0, &mut dx, 0);

        assert_eq!(dx, [1.0, 2.0, 3.0]);
    }

    #[test]
    fn dscal_da_eq_one_quick_return() {
        let mut dx = [1.0, 2.0, 3.0];
        dscal(3, 1.0, &mut dx, 1);

        assert_eq!(dx, [1.0, 2.0, 3.0]);
    }

    #[test]
    #[should_panic]
    fn dscal_insufficient_length_panics() {
        let mut dx = [1.0, 2.0, 3.0];
        dscal(4, 2.0, &mut dx, 1);
    }
}
