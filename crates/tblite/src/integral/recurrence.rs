use crate::basis::slater_data::DF_FACTORIAL;
use mctc::env::Real;

/// Compute 1D overlap integral for a given moment and exponent.
pub fn overlap_1d(moment: usize, alpha: Real) -> Real {
    if moment % 2 == 0 {
        let half_moment = moment / 2;
        (0.5 / alpha).powi(half_moment as i32) * DF_FACTORIAL[half_moment]
    } else {
        0.0
    }
}

/// Horizontal shift for Gaussian coefficients.
pub fn horizontal_shift(ae: Real, l: usize, cfs: &mut [Real]) {
    match l {
        0 => (),
        1 => {
            cfs[0] += ae * cfs[1];
        }
        2 => {
            cfs[0] += ae * ae * cfs[2];
            cfs[1] += 2.0 * ae * cfs[2];
        }
        3 => {
            cfs[0] += ae * ae * ae * cfs[3];
            cfs[1] += 3.0 * ae * ae * cfs[3];
            cfs[2] += 3.0 * ae * cfs[3];
        }
        4 => {
            cfs[0] += ae.powi(4) * cfs[4];
            cfs[1] += 4.0 * ae.powi(3) * cfs[4];
            cfs[2] += 6.0 * ae.powi(2) * cfs[4];
            cfs[3] += 4.0 * ae * cfs[4];
        }
        _ => (),
    }
}

/// Form product of two Gaussian coefficient arrays.
pub fn form_product(a: &[Real], b: &[Real], la: usize, lb: usize, d: &mut [Real]) {
    if la >= 4 || lb >= 4 {
        d[0] = a[0] * b[0];
        d[1] = a[0] * b[1] + a[1] * b[0];
        d[2] = a[0] * b[2] + a[2] * b[0];
        d[3] = a[0] * b[3] + a[3] * b[0];
        d[4] = a[0] * b[4] + a[4] * b[0];
        if la == 0 || lb == 0 {
            return;
        }

        d[2] += a[1] * b[1];
        d[3] += a[1] * b[2] + a[2] * b[1];
        d[4] += a[1] * b[3] + a[3] * b[1];
        d[5] = a[1] * b[4] + a[4] * b[1];
        if la <= 1 || lb <= 1 {
            return;
        }

        d[4] += a[2] * b[2];
        d[5] = d[4] + a[2] * b[3] + a[3] * b[2];
        d[6] = a[2] * b[4] + a[4] * b[2];
        if la <= 2 || lb <= 2 {
            return;
        }

        d[6] += a[3] * b[3];
        d[7] = a[3] * b[4] + a[4] * b[3];
        if la <= 3 || lb <= 3 {
            return;
        }

        d[8] = a[4] * b[4];
        return;
    }

    if la >= 3 || lb >= 3 {
        d[0] = a[0] * b[0];
        d[1] = a[0] * b[1] + a[1] * b[0];
        d[2] = a[0] * b[2] + a[2] * b[0];
        d[3] = a[0] * b[3] + a[3] * b[0];
        if la == 0 || lb == 0 {
            return;
        }

        d[2] += a[1] * b[1];
        d[3] += a[1] * b[2] + a[2] * b[1];
        d[4] = a[1] * b[3] + a[3] * b[1];
        if la <= 1 || lb <= 1 {
            return;
        }

        d[4] += a[2] * b[2];
        d[5] = a[2] * b[3] + a[3] * b[2];
        if la <= 2 || lb <= 2 {
            return;
        }

        d[6] = a[3] * b[3];
        return;
    }

    if la >= 2 || lb >= 2 {
        d[0] = a[0] * b[0];
        d[1] = a[0] * b[1] + a[1] * b[0];
        d[2] = a[0] * b[2] + a[2] * b[0];
        if la == 0 || lb == 0 {
            return;
        }

        d[2] += a[1] * b[1];
        d[3] = a[1] * b[2] + a[2] * b[1];
        if la <= 1 || lb <= 1 {
            return;
        }

        d[4] = a[2] * b[2];
        return;
    }

    d[0] = a[0] * b[0];
    if la == 0 && lb == 0 {
        return;
    }
    d[1] = a[0] * b[1] + a[1] * b[0];
    if la == 0 || lb == 0 {
        return;
    }
    d[2] = a[1] * b[1];
}
