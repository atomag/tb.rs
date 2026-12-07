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
            beta *= rsafmn;
            *alpha *= rsafmn;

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
            beta *= safmin;
        }
        beta
    } else {
        beta
    };
    *alpha = beta;

    tau
}
