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
