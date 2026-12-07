//! Exponential coordination number
//!
//! Reference: mctc-lib/src/mctc/ncoord/exp.f90

use crate::env::Real;

/// Default steepness parameter for exponential CN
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
