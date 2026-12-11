//! Rational damping for DFT-D4 dispersion correction
//!
//! This module implements the rational (Becke-Johnson) damping function for the DFT-D4
//! dispersion correction. The rational damping function prevents divergence of the
//! dispersion energy at small interatomic distances.

use std::fmt;
mod screened;
pub use screened::ScreenedDampingParameters;

/// Rational damping parameters for DFT-D4 dispersion correction
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RationalDampingParameters {
    /// C6 scaling factor
    pub s6: f64,
    /// C8 scaling factor
    pub s8: f64,
    /// Three-body (ATM) scaling factor
    pub s9: f64,
    /// First damping parameter
    pub a1: f64,
    /// Second damping parameter
    pub a2: f64,
    /// Exponent for three-body damping (default: 16.0)
    pub alp: f64,
}

impl Default for RationalDampingParameters {
    fn default() -> Self {
        Self {
            s6: 1.0,
            s8: 0.0,
            s9: 1.0,
            a1: 0.0,
            a2: 0.0,
            alp: 16.0,
        }
    }
}

impl fmt::Display for RationalDampingParameters {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "Rational damping parameters:")?;
        writeln!(f, "  s6 : {:.6}", self.s6)?;
        writeln!(f, "  s8 : {:.6}", self.s8)?;
        writeln!(f, "  s9 : {:.6}", self.s9)?;
        writeln!(f, "  a1 : {:.6}", self.a1)?;
        writeln!(f, "  a2 : {:.6}", self.a2)?;
        writeln!(f, "  alp: {:.6}", self.alp)
    }
}

impl RationalDampingParameters {
    /// GFN2-xTB self-consistent D4 damping parameters (`tblite` / Grimme 2019).
    pub const GFN2_XTB: Self = Self {
        s6: 1.0,
        s8: 2.7,
        s9: 5.0,
        a1: 0.52,
        a2: 5.0,
        alp: 16.0,
    };

    /// Create new rational damping parameters
    pub fn new(s6: f64, s8: f64, s9: f64, a1: f64, a2: f64) -> Self {
        Self {
            s6,
            s8,
            s9,
            a1,
            a2,
            alp: 16.0,
        }
    }
}

/// Compute Becke-Johnson rational damping factor
///
/// # Arguments
///
/// * `r` - Interatomic distance
/// * `r0` - Damping reference distance
/// * `a1` - First damping parameter
/// * `a2` - Second damping parameter
/// * `order` - Dispersion order (6 for C6, 8 for C8)
///
/// # Returns
///
/// Damping factor between 0 and 1
pub fn bj_damping_factor(r: f64, r0: f64, a1: f64, a2: f64, order: u8) -> f64 {
    let r0_damp = a1 * r0 + a2;
    let r_n = r.powi(order.into());
    let r0_n = r0_damp.powi(order.into());
    r_n / (r_n + r0_n)
}

/// Compute derivative of Becke-Johnson rational damping factor with respect to distance
///
/// # Arguments
///
/// * `r` - Interatomic distance
/// * `r0` - Damping reference distance
/// * `a1` - First damping parameter
/// * `a2` - Second damping parameter
/// * `order` - Dispersion order (6 for C6, 8 for C8)
///
/// # Returns
///
/// Derivative of damping factor with respect to r
pub fn bj_damping_factor_deriv(r: f64, r0: f64, a1: f64, a2: f64, order: u8) -> f64 {
    let n = order as i32;
    let r0_damp = a1 * r0 + a2;
    let r_n = r.powi(n);
    let r0_n = r0_damp.powi(n);
    let denom = r_n + r0_n;
    n as f64 * r.powi(n - 1) * r0_n / (denom * denom)
}

/// Compute damped C6 dispersion contribution
///
/// # Arguments
///
/// * `params` - Damping parameters
/// * `r` - Interatomic distance
/// * `r0` - Damping reference distance
/// * `c6` - C6 coefficient
///
/// # Returns
///
/// Damped C6 dispersion energy
pub fn compute_damped_c6(params: RationalDampingParameters, r: f64, r0: f64, c6: f64) -> f64 {
    let f_damp = bj_damping_factor(r, r0, params.a1, params.a2, 6);
    -params.s6 * c6 * f_damp / r.powi(6)
}

/// Compute damped C8 dispersion contribution
///
/// # Arguments
///
/// * `params` - Damping parameters
/// * `r` - Interatomic distance
/// * `r0` - Damping reference distance
/// * `c8` - C8 coefficient
///
/// # Returns
///
/// Damped C8 dispersion energy
pub fn compute_damped_c8(params: RationalDampingParameters, r: f64, r0: f64, c8: f64) -> f64 {
    let f_damp = bj_damping_factor(r, r0, params.a1, params.a2, 8);
    -params.s8 * c8 * f_damp / r.powi(8)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_damping_factor_at_r0() {
        let r = 10.0;
        let r0 = 10.0;
        let a1 = 0.0;
        let a2 = r;
        let f6 = bj_damping_factor(r, r0, a1, a2, 6);
        assert!((f6 - 0.5).abs() < 1e-10);
        let f8 = bj_damping_factor(r, r0, a1, a2, 8);
        assert!((f8 - 0.5).abs() < 1e-10);
    }
}
