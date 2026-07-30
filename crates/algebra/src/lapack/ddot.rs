//! DDOT: Dot product of two vectors
//!
//! Translated from LAPACK's `ddot.f`.
//!
//! Expected layout:
//! - `dx` must contain at least `1 + (n - 1) * abs(incx)` elements (if `incx != 0`).
//! - `dy` must contain at least `1 + (n - 1) * abs(incy)` elements (if `incy != 0`).
//! - `n` is the logical vector length.
use crate::Real;

/// Compute a dot product with optional strided access.
///
/// # Safety
///
/// This helper follows the exact BLAS indexing behavior and does not validate
/// `dx`/`dy` lengths.
pub(crate) fn ddot(n: usize, dx: &[Real], incx: isize, dy: &[Real], incy: isize) -> Real {
    let mut dtemp: Real = 0.0;

    // Fortran: N.LE.0.
    if n == 0 {
        return 0.0;
    }

    if incx == 1 && incy == 1 {
        // code for both increments equal to 1
        let m: usize = n % 5;

        // clean-up loop
        if m != 0 {
            for i in 0..m {
                dtemp = dtemp + dx[i] * dy[i];
            }
            if n < 5 {
                return dtemp;
            }
        }

        let mut mp1: usize = m;
        while mp1 < n {
            dtemp = dtemp
                + dx[mp1] * dy[mp1]
                + dx[mp1 + 1] * dy[mp1 + 1]
                + dx[mp1 + 2] * dy[mp1 + 2]
                + dx[mp1 + 3] * dy[mp1 + 3]
                + dx[mp1 + 4] * dy[mp1 + 4];
            mp1 += 5;
        }
    } else {
        // code for unequal increments or equal increments not equal to 1
        let mut ix: isize = 0;
        let mut iy: isize = 0;
        if incx < 0 {
            ix = (-(n as isize) + 1) * incx;
        }
        if incy < 0 {
            iy = (-(n as isize) + 1) * incy;
        }

        for _ in 0..n {
            dtemp = dtemp + dx[ix as usize] * dy[iy as usize];
            ix += incx;
            iy += incy;
        }
    }

    dtemp
}

#[cfg(test)]
mod tests {
    use super::ddot;

    #[test]
    fn test_ddot_incx_eq_1_cleanup_path() {
        let dx = [1.0, 2.0, 3.0, 4.0];
        let dy = [-1.0, 5.0, 7.0, 2.0];
        let expected = 1.0 * -1.0 + 2.0 * 5.0 + 3.0 * 7.0 + 4.0 * 2.0;

        assert!((ddot(4, &dx, 1, &dy, 1) - expected).abs() < 1e-15);
    }

    #[test]
    fn test_ddot_incx_eq_1_unrolled_path() {
        let dx = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0];
        let dy = [2.0, -1.0, 0.0, 3.0, 1.0, 1.0, -2.0];
        let expected =
            1.0 * 2.0 + 2.0 * -1.0 + 3.0 * 0.0 + 4.0 * 3.0 + 5.0 * 1.0 + 6.0 * 1.0 + 7.0 * -2.0;

        assert!((ddot(7, &dx, 1, &dy, 1) - expected).abs() < 1e-15);
    }

    #[test]
    fn test_ddot_positive_strided_increments() {
        let dx = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0];
        let dy = [9.0, 8.0, 7.0, 12.0, 11.0, 10.0, 15.0, 14.0, 13.0, 18.0];
        let expected = dx[0] * dy[0] + dx[2] * dy[3] + dx[4] * dy[6] + dx[6] * dy[9];

        assert!((ddot(4, &dx, 2, &dy, 3) - expected).abs() < 1e-15);
    }

    #[test]
    fn test_ddot_negative_increments() {
        let dx = [1.0, 2.0, 3.0, 4.0];
        let dy = [5.0, 6.0, 7.0, 8.0];
        let expected = 4.0 * 8.0 + 3.0 * 7.0 + 2.0 * 6.0 + 1.0 * 5.0;

        assert!((ddot(4, &dx, -1, &dy, -1) - expected).abs() < 1e-15);
    }

    #[test]
    fn test_ddot_n_eq_zero() {
        assert_eq!(ddot(0, &[1.0], 1, &[2.0], 1), 0.0);
    }
}
