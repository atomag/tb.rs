//! DLASV2: Compute SVD of a 2-by-2 triangular matrix
//!
//! Translated from LAPACK's dlasv2.f
//!
//! Computes the singular value decomposition of:
//! ```text
//! [ F  G ]
//! [ 0  H ]
//! ```
//! On return, |ssmax| is the larger singular value, |ssmin| is the
//! smaller singular value, and (csl,snl) and (csr,snr) are the left
//! and right singular vectors for |ssmax|.

use crate::Real;

/// Result of 2x2 SVD computation
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Dlasv2Result {
    /// Smaller singular value
    pub ssmin: Real,
    /// Larger singular value
    pub ssmax: Real,
    /// Left singular vector component (cosine)
    pub snl: Real,
    /// Left singular vector component (sine)
    pub csl: Real,
    /// Right singular vector component (sine)
    pub snr: Real,
    /// Right singular vector component (cosine)
    pub csr: Real,
}

/// Compute SVD of a 2-by-2 triangular matrix
///
/// # Arguments
/// * `f` - The (1,1) element
/// * `g` - The (1,2) element
/// * `h` - The (2,2) element
///
/// # Returns
/// SVD result with singular values and vectors
pub fn dlasv2(f: Real, g: Real, h: Real) -> Dlasv2Result {
    const ZERO: Real = 0.0;
    const HALF: Real = 0.5;
    const ONE: Real = 1.0;
    const TWO: Real = 2.0;
    const FOUR: Real = 4.0;

    let ft = f;
    let fa = ft.abs();
    let ht = h;
    let ha = ht.abs();

    // PMAX points to the maximum absolute element of matrix
    // PMAX = 1 if F largest in absolute values
    // PMAX = 2 if G largest in absolute values
    // PMAX = 3 if H largest in absolute values
    let mut pmax = 1;
    let swap = ha > fa;
    let (fa, ha, ft, ht) = if swap {
        pmax = 3;
        let temp_ft = ft;
        let temp_fa = fa;
        (ha, temp_fa, ht, temp_ft)
    } else {
        (fa, ha, ft, ht)
    };
    // Now fa >= ha

    let gt = g;
    let ga = gt.abs();

    if ga == ZERO {
        // Diagonal matrix
        let ssmin = ha;
        let ssmax = fa;
        let clt = ONE;
        let crt = ONE;
        let slt = ZERO;
        let srt = ZERO;

        let (csl, snl, csr, snr) = if swap {
            (srt, crt, slt, clt)
        } else {
            (clt, slt, crt, srt)
        };

        Dlasv2Result {
            ssmin,
            ssmax,
            snl,
            csl,
            snr,
            csr,
        }
    } else {
        let eps: Real = Real::EPSILON;
        let mut gasmal = true;
        let mut pmax = if ga > fa { 2 } else { pmax };

        let (ssmin, ssmax, clt, slt, crt, srt, gasmal) = if ga > fa && (fa / ga) < eps {
            // Case of very large GA
            let gasmal = false;
            let ssmax = ga;
            let ssmin = if ha > ONE {
                fa / (ga / ha)
            } else {
                (fa / ga) * ha
            };
            let clt = ONE;
            let slt = ht / gt;
            let srt = ONE;
            let crt = ft / gt;
            (ssmin, ssmax, clt, slt, crt, srt, gasmal)
        } else {
            (ZERO, ZERO, ZERO, ZERO, ZERO, ZERO, gasmal)
        };

        let (ssmin, ssmax, clt, slt, crt, srt) = if gasmal {
            // Normal case
            let d = fa - ha;
            let l = if d == fa {
                // Copes with infinite F or H
                ONE
            } else {
                d / fa
            };
            // Note that 0 <= l <= 1

            let m = gt / ft;
            // Note that abs(m) <= 1/macheps

            let t = TWO - l;
            // Note that t >= 1

            let mm = m * m;
            let tt = t * t;
            let s = (tt + mm).sqrt();
            // Note that 1 <= s <= 1 + 1/macheps

            let r = if l == ZERO {
                m.abs()
            } else {
                (l * l + mm).sqrt()
            };
            // Note that 0 <= r <= 1 + 1/macheps

            let a = HALF * (s + r);
            // Note that 1 <= a <= 1 + abs(m)

            let ssmin = ha / a;
            let ssmax = fa * a;

            let t = if mm == ZERO {
                // Note that M is very tiny
                if l == ZERO {
                    ft.signum() * gt.signum() * TWO
                } else {
                    gt / (d.signum() * ft.abs()) + m / t
                }
            } else {
                (m / (s + t) + m / (r + l)) * (ONE + a)
            };

            let l = (t * t + FOUR).sqrt();
            let crt = TWO / l;
            let srt = t / l;
            let clt = (crt + srt * m) / a;
            let slt = (ht / ft) * srt / a;

            (ssmin, ssmax, clt, slt, crt, srt)
        } else {
            (ssmin, ssmax, clt, slt, crt, srt)
        };

        let (csl, snl, csr, snr) = if swap {
            (srt, crt, slt, clt)
        } else {
            (clt, slt, crt, srt)
        };

        // Correct signs of SSMAX and SSMIN
        let tsign = if pmax == 1 {
            csr.signum() * csl.signum() * f.signum()
        } else if pmax == 2 {
            snr.signum() * csl.signum() * g.signum()
        } else {
            snr.signum() * snl.signum() * h.signum()
        };

        let ssmax = ssmax.abs() * tsign;
        let ssmin = ssmin.abs() * tsign * f.signum() * h.signum();

        Dlasv2Result {
            ssmin,
            ssmax,
            snl,
            csl,
            snr,
            csr,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dlasv2_diagonal() {
        // [3 0]
        // [0 1]
        let result = dlasv2(3.0, 0.0, 1.0);
        assert!((result.ssmax.abs() - 3.0).abs() < 1e-14);
        assert!((result.ssmin.abs() - 1.0).abs() < 1e-14);
    }

    #[test]
    fn test_dlasv2_upper_triangular() {
        // [2 1]
        // [0 1]
        // Singular values are sqrt of eigenvalues of A^T A
        // A^T A = [4 2; 2 2], eigenvalues are 3+sqrt(5) and 3-sqrt(5)
        let result = dlasv2(2.0, 1.0, 1.0);
        let expected_max = (3.0 + 5f64.sqrt()).sqrt();
        let expected_min = (3.0 - 5f64.sqrt()).sqrt();
        assert!((result.ssmax.abs() - expected_max).abs() < 1e-12);
        assert!((result.ssmin.abs() - expected_min).abs() < 1e-12);
    }

    #[test]
    fn test_dlasv2_zero() {
        let result = dlasv2(0.0, 0.0, 0.0);
        assert_eq!(result.ssmax, 0.0);
        assert_eq!(result.ssmin, 0.0);
    }
}
