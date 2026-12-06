//! DROT: apply a plane rotation.
//!
//! Translated from LAPACK's `drot.f`.
//!
//! For each element pair `(dx_i, dy_i)`, applies:
//! `dx <- c * dx + s * dy` and
//! `dy <- c * dy - s * dx` (using original `dx` in both assignments).
//! The indexing behavior matches BLAS reference, including non-unit and negative
//! increments.

use crate::Real;

/// Applies a plane rotation to two real vectors.
///
/// Mirrors LAPACK's `DROT` routine.
pub(crate) fn drot(
    n: usize,
    dx: &mut [Real],
    incx: isize,
    dy: &mut [Real],
    incy: isize,
    c: Real,
    s: Real,
) {
    // IF (N.LE.0) RETURN
    if n == 0 {
        return;
    }

    // IF (INCX.EQ.1 .AND. INCY.EQ.1) THEN
    if incx == 1 && incy == 1 {
        // code for both increments equal to 1
        for i in 0..n {
            let dtemp = c * dx[i] + s * dy[i];
            dy[i] = c * dy[i] - s * dx[i];
            dx[i] = dtemp;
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
        let idx_x = ix as usize;
        let idx_y = iy as usize;
        let dtemp = c * dx[idx_x] + s * dy[idx_y];
        dy[idx_y] = c * dy[idx_y] - s * dx[idx_x];
        dx[idx_x] = dtemp;

        ix += incx;
        iy += incy;
    }
}

#[cfg(test)]
mod tests {
    use super::drot;
    use crate::Real;

    fn assert_close(lhs: &[Real], rhs: &[Real], tol: Real) {
        assert_eq!(lhs.len(), rhs.len());
        for (l, r) in lhs.iter().zip(rhs.iter()) {
            assert!((l - r).abs() <= tol, "lhs={l}, rhs={r}");
        }
    }

    #[test]
    fn drot_unit_strides() {
        let mut dx = [1.0, 2.0, 3.0, 4.0];
        let mut dy = [10.0, 20.0, 30.0, 40.0];

        drot(4, &mut dx, 1, &mut dy, 1, 0.6, 0.8);

        assert_close(&dx, &[8.6, 17.2, 25.8, 34.4], 1e-12);
        assert_close(&dy, &[5.2, 10.4, 15.6, 20.8], 1e-12);
    }

    #[test]
    fn drot_unequal_positive_strides() {
        let mut dx = [1.0, 99.0, 2.0, 99.0, 3.0, 99.0];
        let mut dy = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0];

        drot(3, &mut dx, 2, &mut dy, 3, 0.0, 1.0);

        assert_eq!(dx, [10.0, 99.0, 40.0, 99.0, 70.0, 99.0]);
        assert_eq!(dy, [-1.0, 20.0, 30.0, -2.0, 50.0, 60.0, -3.0, 80.0]);
    }

    #[test]
    fn drot_negative_increments() {
        let mut dx = [1.0, 2.0, 3.0, 4.0];
        let mut dy = [10.0, 20.0, 30.0, 40.0];

        drot(4, &mut dx, -1, &mut dy, -1, 0.0, 1.0);

        assert_eq!(dx, [10.0, 20.0, 30.0, 40.0]);
        assert_eq!(dy, [-1.0, -2.0, -3.0, -4.0]);
    }

    #[test]
    fn drot_n_eq_zero_noop() {
        let mut dx = [1.0, 2.0, 3.0];
        let mut dy = [10.0, 20.0, 30.0];

        drot(0, &mut dx, 1, &mut dy, 1, 0.5, 0.5);

        assert_eq!(dx, [1.0, 2.0, 3.0]);
        assert_eq!(dy, [10.0, 20.0, 30.0]);
    }

    #[test]
    fn drot_identity_rotation() {
        let mut dx = [1.0, 99.0, 2.0, 99.0, 3.0, 99.0];
        let mut dy = [4.0, 5.0, 6.0, 7.0, 8.0, 9.0];

        drot(3, &mut dx, 2, &mut dy, 2, 1.0, 0.0);

        assert_eq!(dx, [1.0, 99.0, 2.0, 99.0, 3.0, 99.0]);
        assert_eq!(dy, [4.0, 5.0, 6.0, 7.0, 8.0, 9.0]);
    }
}
