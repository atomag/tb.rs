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
    /// Precision (eps * base)
    Prec,
    /// Number of digits in the mantissa
    MantissaDigits,
    /// Rounding mode (1.0 when rounding, 0.0 when chopping)
    Rounding,
    /// Minimum exponent before underflow
    MinExponent,
    /// Underflow threshold
    UnderflowThreshold,
    /// Maximum exponent before overflow
    MaxExponent,
    /// Overflow threshold
    OverflowThreshold,
}

impl LamchType {
    /// Create from character code (matches LAPACK interface)
    pub fn from_char(c: char) -> Option<Self> {
        match c.to_ascii_lowercase() {
            'e' => Some(Self::Eps),
            's' => Some(Self::SafeMin),
            'b' => Some(Self::Base),
            'p' => Some(Self::Prec),
            'n' => Some(Self::MantissaDigits),
            'r' => Some(Self::Rounding),
            'm' => Some(Self::MinExponent),
            'u' => Some(Self::UnderflowThreshold),
            'l' => Some(Self::MaxExponent),
            'o' => Some(Self::OverflowThreshold),
            _ => None,
        }
    }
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
        LamchType::Prec => Real::EPSILON * 2.0,
        LamchType::MantissaDigits => Real::MANTISSA_DIGITS as Real,
        LamchType::Rounding => 1.0, // Assume rounding, not chopping
        LamchType::MinExponent => (Real::MIN_EXP - 1) as Real,
        LamchType::UnderflowThreshold => Real::MIN_POSITIVE,
        LamchType::MaxExponent => Real::MAX_EXP as Real,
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

/// Get underflow threshold
pub fn dlamch_unfl() -> Real {
    dlamch(LamchType::UnderflowThreshold)
}

/// DLAMC3: Force A and B to be stored prior to addition
///
/// This is intended to prevent optimizers from holding values in registers.
/// In Rust, we use black_box to achieve similar effect.
pub fn dlamc3(a: Real, b: Real) -> Real {
    std::hint::black_box(a) + std::hint::black_box(b)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dlamch_eps() {
        let eps = dlamch_eps();
        assert!(eps > 0.0);
        assert!(eps < 1e-10); // For f64, eps is about 2e-16
        assert_eq!(eps, Real::EPSILON);
    }

    #[test]
    fn test_dlamch_base() {
        assert_eq!(dlamch_base(), 2.0);
    }

    #[test]
    fn test_dlamch_sfmin() {
        let sfmin = dlamch_sfmin();
        assert!(sfmin > 0.0);
        assert!(1.0 / sfmin < Real::MAX);
    }

    #[test]
    fn test_dlamch_overflow() {
        let ovfl = dlamch_ovfl();
        assert!(ovfl > 1e100);
        assert!(ovfl.is_finite());
    }

    #[test]
    fn test_dlamch_underflow() {
        let unfl = dlamch_unfl();
        assert!(unfl > 0.0);
        assert!(unfl < 1.0);
    }

    #[test]
    fn test_dlamch_prec() {
        let prec = dlamch(LamchType::Prec);
        assert_eq!(prec, Real::EPSILON * 2.0);
    }
}
