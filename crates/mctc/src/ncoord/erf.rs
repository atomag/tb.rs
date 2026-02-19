//! Error function coordination number (GFN2 default)
//!
//! Reference: mctc-lib/src/mctc/ncoord/erf.f90

use crate::env::Real;

/// Default steepness parameter for ERF CN (GFN2)
pub const DEFAULT_KCN: Real = 3.15;
/// Default norm exponent for ERF CN
pub const DEFAULT_NORM_EXP: Real = 1.0;

/// Error function for coordination number
///
/// # Arguments
/// * `r` - Distance
/// * `rc` - Cutoff radius (sum of covalent radii)
/// * `kcn` - Steepness parameter (default: 3.15 for ERF)
pub fn cn_erf(r: Real, rc: Real, kcn: Real) -> Real {
    let k = if kcn == 0.0 { DEFAULT_KCN } else { kcn };
    let x = k * (r - rc) / rc.powf(DEFAULT_NORM_EXP);
    0.5 * (1.0 + libm::erf(-x))
}

/// Derivative of error function CN
pub fn cn_erf_derivative(r: Real, rc: Real, kcn: Real) -> Real {
    let k = if kcn == 0.0 { DEFAULT_KCN } else { kcn };
    let x = k * (r - rc) / rc.powf(DEFAULT_NORM_EXP);
    let sqrt_pi = libm::sqrt(std::f64::consts::PI);
    -k / rc.powf(DEFAULT_NORM_EXP) / sqrt_pi * (-x * x).exp()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cn_erf() {
        // At r = rc, CN should be 0.5
        let cn = cn_erf(2.0, 2.0, 0.0);
        assert!((cn - 0.5).abs() < 1e-10);

        // At large r, CN should approach 0
        let cn_far = cn_erf(10.0, 2.0, 0.0);
        assert!(cn_far < 0.01);

        // At small r, CN should approach 1 (with kcn=3.15, this is true for r much smaller)
        let cn_close = cn_erf(0.5, 2.0, 0.0);
        assert!(cn_close > 0.99);
    }

    #[test]
    fn test_cn_erf_derivative() {
        // Test derivative at r = rc (should be negative)
        let dcn = cn_erf_derivative(2.0, 2.0, 0.0);
        assert!(dcn < 0.0);
    }
}
