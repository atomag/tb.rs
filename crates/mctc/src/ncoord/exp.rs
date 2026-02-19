//! Exponential coordination number (GFN1 default)
//!
//! Reference: mctc-lib/src/mctc/ncoord/exp.f90

use crate::env::Real;

/// Default steepness parameter for exponential CN (GFN1)
pub const DEFAULT_KCN: Real = 16.0;

/// Exponential coordination number
///
/// # Arguments
/// * `r` - Distance
/// * `rc` - Cutoff radius (sum of covalent radii)
/// * `kcn` - Steepness parameter (default: 16.0 for exponential)
pub fn cn_exp(r: Real, rc: Real, kcn: Real) -> Real {
    let k = if kcn == 0.0 { DEFAULT_KCN } else { kcn };
    1.0 / (1.0 + (-k * (rc / r - 1.0)).exp())
}

/// Derivative of exponential CN
pub fn cn_exp_derivative(r: Real, rc: Real, kcn: Real) -> Real {
    let k = if kcn == 0.0 { DEFAULT_KCN } else { kcn };
    let expterm = (-k * (rc / r - 1.0)).exp();
    -k * rc * expterm / (r.powi(2) * (expterm + 1.0).powi(2))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cn_exp() {
        // At r = rc, CN should be 0.5
        let cn = cn_exp(2.0, 2.0, 0.0);
        assert!((cn - 0.5).abs() < 1e-10);

        // At large r, CN should approach 0
        let cn_far = cn_exp(10.0, 2.0, 0.0);
        assert!(cn_far < 0.01);

        // At small r, CN should approach 1
        let cn_close = cn_exp(1.0, 2.0, 0.0);
        assert!(cn_close > 0.99);
    }

    #[test]
    fn test_cn_exp_derivative() {
        let dcn = cn_exp_derivative(2.0, 2.0, 0.0);
        assert!(dcn < 0.0);
    }
}
