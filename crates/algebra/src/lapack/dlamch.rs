//! DLAMCH: Determine double precision machine parameters
//!
//! Translated from LAPACK's dlamch.f
//!
//! Determines machine parameters such as epsilon, safe minimum, etc.

use crate::Real;

/// Machine constant type
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LamchType {
    /// Epsilon (relative machine precision)
    Eps,
    /// Safe minimum (such that 1/sfmin does not overflow)
    SafeMin,
    /// Base of the machine
    Base,
    /// Overflow threshold
    OverflowThreshold,
}

/// Get machine constant
///
/// # Arguments
/// * `cmach` - Type of machine constant to return
///
/// # Returns
/// The requested machine constant value
pub fn dlamch(cmach: LamchType) -> Real {
    match cmach {
        LamchType::Eps => Real::EPSILON,
        LamchType::SafeMin => {
            let sfmin = Real::MIN_POSITIVE;
            let small = 1.0 / Real::MAX;
            if small >= sfmin {
                // Use SMALL plus a bit to avoid overflow when computing 1/sfmin
                small * (1.0 + Real::EPSILON)
            } else {
                sfmin
            }
        }
        LamchType::Base => 2.0, // Binary floating point
        LamchType::OverflowThreshold => Real::MAX,
    }
}

/// Get epsilon (machine precision)
pub fn dlamch_eps() -> Real {
    dlamch(LamchType::Eps)
}

/// Get safe minimum
pub fn dlamch_sfmin() -> Real {
    dlamch(LamchType::SafeMin)
}

/// Get base
pub fn dlamch_base() -> Real {
    dlamch(LamchType::Base)
}

/// Get overflow threshold
pub fn dlamch_ovfl() -> Real {
    dlamch(LamchType::OverflowThreshold)
}
