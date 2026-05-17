//! DLARFG: Generate a real elementary reflector.
//!
//! Translated from LAPACK's `dlarfg.f`.

use crate::Real;

use super::dlamch::{dlamch_eps, dlamch_sfmin};
use super::dlapy2::dlapy2;
use super::dnrm2::dnrm2;
use super::dscal::dscal;

const ZERO: Real = 0.0;
const ONE: Real = 1.0;

fn sign(a: Real, b: Real) -> Real {
    if b >= ZERO {
        a.abs()
    } else {
        -a.abs()
    }
}

/// Generates a real elementary reflector (Householder vector).
///
/// # Arguments
/// - `n`: The order of the reflector.
/// - `alpha`: On entry, the first scalar. On exit, overwritten with `beta`.
/// - `x`: Tail vector storage.
/// - `incx`: Vector stride.
///
/// # Returns
/// The reflector scalar `tau`.
pub(crate) fn dlarfg(n: usize, alpha: &mut Real, x: &mut [Real], incx: isize) -> Real {
    let mut beta: Real;
    let safmin: Real;
    let mut xnorm: Real;
    let mut knt: usize;

    // IF( N.LE.1 ) THEN
    if n <= 1 {
        // TAU = ZERO
        return ZERO;
    }

    xnorm = dnrm2(n - 1, x, incx);

    // IF( XNORM.EQ.ZERO ) THEN
    if xnorm == ZERO {
        // TAU = ZERO
        return ZERO;
    }

    // general case
    beta = -sign(dlapy2(*alpha, xnorm), *alpha);
    safmin = dlamch_sfmin() / dlamch_eps();
    knt = 0usize;

    if beta.abs() < safmin {
        // XNORM, BETA may be inaccurate; scale X and recompute them
        let rsafmn = ONE / safmin;

        loop {
            // 10 CONTINUE
            knt += 1;
            dscal(n - 1, rsafmn, x, incx);
            beta = beta * rsafmn;
            *alpha = *alpha * rsafmn;

            if !((beta.abs() < safmin) && (knt < 20)) {
                break;
            }
        }

        // New BETA is at most 1, at least SAFMIN
        xnorm = dnrm2(n - 1, x, incx);
        beta = -sign(dlapy2(*alpha, xnorm), *alpha);
    }

    let tau = (beta - *alpha) / beta;
    dscal(n - 1, ONE / (*alpha - beta), x, incx);

    // If ALPHA is subnormal, it may lose relative accuracy
    beta = if knt > 0 {
        let mut beta = beta;
        for _ in 0..knt {
            beta = beta * safmin;
        }
        beta
    } else {
        beta
    };
    *alpha = beta;

    tau
}

#[cfg(test)]
mod tests {
    use super::*;

    fn apply_reflector(alpha_orig: Real, x_orig: &[Real], x: &[Real], tau: Real) -> Vec<Real> {
        // y = [alpha; x_orig] transformed by H = I - tau * [1; x] [1 x^T]
        let mut out = Vec::with_capacity(1 + x_orig.len());
        let dot = alpha_orig
            + x.iter()
                .zip(x_orig.iter())
                .map(|(&vi, &xi)| vi * xi)
                .sum::<Real>();
        out.push(alpha_orig - tau * dot);
        for (&xi, &vi) in x_orig.iter().zip(x.iter()) {
            out.push(xi - tau * vi * dot);
        }
        out
    }

    #[test]
    fn dlarfg_general_case_annihilates_tail() {
        let n = 5usize;
        let mut alpha = 1.7;
        let mut x = [2.0, -1.5, 0.75, -0.25];
        let x_original = x;

        let tau = dlarfg(n, &mut alpha, &mut x, 1);

        assert!(tau.is_finite());
        let y = apply_reflector(1.7, &x_original, &x, tau);
        assert_eq!(y.len(), n);
        assert!((y[0] - alpha).abs() < 1e-12);

        for yi in y.iter().skip(1) {
            assert!(yi.abs() < 1e-12);
        }
    }

    #[test]
    fn dlarfg_subnormal_scaling_path() {
        let n = 2usize;
        let mut alpha = 5.0e-324;
        let mut x = [7.0e-324];

        let tau = dlarfg(n, &mut alpha, &mut x, 1);

        assert!(tau.is_finite());
        assert!(alpha.is_finite());
        assert!(x[0].is_finite());

        let y = apply_reflector(5.0e-324, &[7.0e-324], &x, tau);
        assert!(y[1].abs() < 1e-220);
    }

    #[test]
    fn dlarfg_n_le_one_leaves_alpha_and_tau_zero() {
        let mut alpha = 3.5;
        let mut x: [Real; 0] = [];
        let tau = dlarfg(1, &mut alpha, &mut x, 1);

        assert_eq!(tau, ZERO);
        assert_eq!(alpha, 3.5);
    }

    #[test]
    fn dlarfg_zero_xnorm_returns_zero_tau() {
        let mut alpha = -2.0;
        let mut x = [0.0, 0.0, 0.0];
        let tau = dlarfg(4, &mut alpha, &mut x, 1);

        assert_eq!(tau, ZERO);
        assert_eq!(alpha, -2.0);
        assert_eq!(x, [0.0, 0.0, 0.0]);
    }
}
