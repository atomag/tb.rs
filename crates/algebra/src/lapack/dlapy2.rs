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
