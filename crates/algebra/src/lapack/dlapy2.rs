//! DLAPY2: Compute the Euclidean norm of two values
//!
//! Translated from LAPACK's `dlapy2.f`
//!
//! Returns `sqrt(x^2 + y^2)` while avoiding unnecessary overflow.

use crate::Real;

use super::dlamch::dlamch_ovfl;

const ZERO: Real = 0.0;
const ONE: Real = 1.0;

/// Compute `sqrt(x^2 + y^2)` without unnecessary overflow.
///
/// # Arguments
/// * `x` - First input value
/// * `y` - Second input value
///
/// # Returns
/// The hypotenuse length of `(x, y)`.
pub(crate) fn dlapy2(x: Real, y: Real) -> Real {
    let x_is_nan = x.is_nan();
    let y_is_nan = y.is_nan();

    let mut dlapy2 = 0.0;
    if x_is_nan {
        dlapy2 = x;
    }
    if y_is_nan {
        dlapy2 = y;
    }

    let hugeval = dlamch_ovfl();

    if !(x_is_nan || y_is_nan) {
        let xabs = x.abs();
        let yabs = y.abs();
        let w = xabs.max(yabs);
        let z = xabs.min(yabs);

        if z == ZERO || w > hugeval {
            dlapy2 = w;
        } else {
            dlapy2 = w * (ONE + (z / w).powi(2)).sqrt();
        }
    }

    dlapy2
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dlapy2_3_4_5() {
        let result = dlapy2(3.0, 4.0);
        assert!((result - 5.0).abs() < 1e-15);
    }

    #[test]
    fn test_dlapy2_zero_and_sign() {
        assert_eq!(dlapy2(0.0, 0.0), 0.0);
        assert_eq!(dlapy2(0.0, -7.0), 7.0);
        assert_eq!(dlapy2(7.0, 0.0), 7.0);
    }

    #[test]
    fn test_dlapy2_large_values_no_overflow() {
        let x = 3.0e200;
        let y = 4.0e200;
        let expected = 5.0e200;
        let result = dlapy2(x, y);
        assert!(((result / expected) - 1.0).abs() < 1e-15);
    }

    #[test]
    fn test_dlapy2_small_values_no_underflow() {
        let x = 1.0e-320;
        let y = 1.0e-320;
        let expected = (2.0f64).sqrt() * 1.0e-320;
        let result = dlapy2(x, y);
        assert!((result / expected - 1.0).abs() < 1e-12);
    }

    #[test]
    fn test_dlapy2_nan_propagation() {
        let x = f64::from_bits(0x7ff8_0000_0000_0001);
        let y = f64::from_bits(0x7ff8_0000_0000_0002);

        assert_eq!(dlapy2(x, 1.0).to_bits(), x.to_bits());
        assert_eq!(dlapy2(1.0, y).to_bits(), y.to_bits());
        assert_eq!(dlapy2(x, y).to_bits(), y.to_bits());
    }
}
