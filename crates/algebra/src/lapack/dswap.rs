//! DSWAP: Swap two vectors.
//!
//! Translated from LAPACK's `dswap.f`.

use crate::Real;

/// Swaps two vectors `dx` and `dy` element-wise.
///
/// `n` is the number of elements. `incx` and `incy` are the storage strides.
pub(crate) fn dswap(n: usize, dx: &mut [Real], incx: isize, dy: &mut [Real], incy: isize) {
    // IF (N.LE.0) RETURN
    if n == 0 {
        return;
    }

    // IF (INCX.EQ.1 .AND. INCY.EQ.1) THEN
    if incx == 1 && incy == 1 {
        // code for both increments equal to 1

        // clean-up loop
        let m = n % 3;
        if m != 0 {
            for i in 0..m {
                let dtemp = dx[i];
                dx[i] = dy[i];
                dy[i] = dtemp;
            }
            // IF (N.LT.3) RETURN
            if n < 3 {
                return;
            }
        }

        // DO I = MP1,N,3
        let mut i = m;
        while i < n {
            let mut dtemp = dx[i];
            dx[i] = dy[i];
            dy[i] = dtemp;

            dtemp = dx[i + 1];
            dx[i + 1] = dy[i + 1];
            dy[i + 1] = dtemp;

            dtemp = dx[i + 2];
            dx[i + 2] = dy[i + 2];
            dy[i + 2] = dtemp;

            i += 3;
        }

        return;
    }

    // code for unequal increments or equal increments not equal
    // to 1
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
        let dtemp = dx[idx_x];
        dx[idx_x] = dy[idx_y];
        dy[idx_y] = dtemp;

        ix += incx;
        iy += incy;
    }
}

#[cfg(test)]
mod tests {
    use super::dswap;

    #[test]
    fn dswap_incx_incy_eq_one() {
        let mut dx = [1.0, 2.0, 3.0, 4.0, 5.0];
        let mut dy = [10.0, 20.0, 30.0, 40.0, 50.0];

        dswap(4, &mut dx, 1, &mut dy, 1);

        assert_eq!(dx, [10.0, 20.0, 30.0, 40.0, 5.0]);
        assert_eq!(dy, [1.0, 2.0, 3.0, 4.0, 50.0]);
    }

    #[test]
    fn dswap_strided_increments() {
        let mut dx = [1.0, 99.0, 2.0, 99.0, 3.0, 99.0, 4.0, 99.0, 5.0, 99.0, 6.0];
        let mut dy = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0, 100.0];

        dswap(4, &mut dx, 2, &mut dy, 3);

        assert_eq!(
            dx,
            [10.0, 99.0, 40.0, 99.0, 70.0, 99.0, 100.0, 99.0, 5.0, 99.0, 6.0]
        );
        assert_eq!(dy, [1.0, 20.0, 30.0, 2.0, 50.0, 60.0, 3.0, 80.0, 90.0, 4.0]);
    }

    #[test]
    fn dswap_negative_increments() {
        let mut dx = [1.0, 2.0, 3.0, 4.0];
        let mut dy = [10.0, 20.0, 30.0, 40.0];

        dswap(4, &mut dx, -1, &mut dy, -1);

        assert_eq!(dx, [10.0, 20.0, 30.0, 40.0]);
        assert_eq!(dy, [1.0, 2.0, 3.0, 4.0]);
    }

    #[test]
    fn dswap_n_zero_noop() {
        let mut dx = [1.0, 2.0];
        let mut dy = [10.0, 20.0];

        dswap(0, &mut dx, 1, &mut dy, 1);

        assert_eq!(dx, [1.0, 2.0]);
        assert_eq!(dy, [10.0, 20.0]);
    }
}
