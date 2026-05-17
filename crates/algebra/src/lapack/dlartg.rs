//! DLARTG: Generate a plane rotation with real cosine and real sine.
//!
//! Translated from LAPACK's dlartg.f.
//!
//! Generates a plane rotation so that
//! ```text
//! [ c  s ] [ f ] = [ r ]
//! [ -s c ] [ g ]   [ 0 ]
//! ```
//! with c^2 + s^2 = 1.

use crate::Real;

use super::dlamch::dlamch_sfmin;

const ZERO: Real = 0.0;
const ONE: Real = 1.0;
const TWO: Real = 2.0;

fn sign(a: Real, b: Real) -> Real {
    if b >= ZERO {
        a.abs()
    } else {
        -a.abs()
    }
}

/// Generate a Givens rotation from components `f` and `g`.
///
/// # Returns
/// * `(c, s, r)` where `c` and `s` are cosine and sine and `r` is the
///   nonzero component after rotation.
pub(crate) fn dlartg(f: Real, g: Real) -> (Real, Real, Real) {
    let f1: Real;
    let g1: Real;
    let rtmin: Real;
    let rtmax: Real;

    let safmin = dlamch_sfmin();
    let safmax = ONE / safmin;
    rtmin = safmin.sqrt();
    rtmax = (safmax / TWO).sqrt();

    f1 = f.abs();
    g1 = g.abs();

    let (c, s, r) = if g == ZERO {
        (ONE, ZERO, f)
    } else if f == ZERO {
        (ZERO, sign(ONE, g), g1)
    } else if f1 > rtmin && f1 < rtmax && g1 > rtmin && g1 < rtmax {
        let d = (f * f + g * g).sqrt();
        (f1 / d, g / sign(d, f), sign(d, f))
    } else {
        let u = safmax.min(safmin.max(f1.max(g1)));
        let fs = f / u;
        let gs = g / u;
        let d = (fs * fs + gs * gs).sqrt();
        let r = sign(d, f);
        (fs.abs() / d, gs / r, r * u)
    };

    (c, s, r)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dlartg_g_zero() {
        let (c, s, r) = dlartg(3.0, 0.0);
        assert_eq!(c, 1.0);
        assert_eq!(s, 0.0);
        assert_eq!(r, 3.0);
    }

    #[test]
    fn test_dlartg_f_zero() {
        let (c, s, r) = dlartg(0.0, -4.0);
        assert_eq!(c, 0.0);
        assert_eq!(s, -1.0);
        assert_eq!(r, 4.0);
    }

    #[test]
    fn test_dlartg_normal_finite() {
        let (c, s, r) = dlartg(3.0, 4.0);
        assert!((c - 0.6).abs() < 1e-15);
        assert!((s - 0.8).abs() < 1e-15);
        assert!((r - 5.0).abs() < 1e-15);
        assert!(((c * 3.0 + s * 4.0) - r).abs() < 1e-14);
        assert!((-s * 3.0 + c * 4.0).abs() < 1e-14);
    }

    #[test]
    fn test_dlartg_sign_behavior() {
        let (c, s, r) = dlartg(-3.0, 4.0);
        assert!((c - 0.6).abs() < 1e-15);
        assert!((s + 0.8).abs() < 1e-15);
        assert!((r + 5.0).abs() < 1e-15);
    }

    #[test]
    fn test_dlartg_scaling_sensitive_case() {
        let cases = [(1.0e308, -1.0e308), (1.0e-320, 2.5e-320)];

        for (f, g) in cases {
            let (c, s, r) = dlartg(f, g);
            let scale = (f.abs() + g.abs() + r.abs()).max(1.0);

            assert!(c.is_finite());
            assert!(s.is_finite());
            assert!(r.is_finite());
            assert!((c * c + s * s - 1.0).abs() < 1e-14);
            assert!((c * f + s * g - r).abs() <= 200.0 * Real::EPSILON * scale);
            assert!((-s * f + c * g).abs() <= 200.0 * Real::EPSILON * scale);
        }
    }
}
