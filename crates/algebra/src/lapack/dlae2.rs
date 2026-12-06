//! DLAE2: Compute eigenvalues of a 2-by-2 symmetric matrix
//!
//! Translated from LAPACK's dlae2.f
//!
//! Computes the eigenvalues of:
//! ```text
//! [ A  B ]
//! [ B  C ]
//! ```
//! On return, rt1 is the eigenvalue of larger absolute value,
//! and rt2 is the eigenvalue of smaller absolute value.

use crate::Real;

/// Compute eigenvalues of a 2-by-2 symmetric matrix
///
/// # Arguments
/// * `a` - The (1,1) element
/// * `b` - The (1,2) and (2,1) elements
/// * `c` - The (2,2) element
///
/// # Returns
/// * `(rt1, rt2)` - Eigenvalues where |rt1| >= |rt2|
pub fn dlae2(a: Real, b: Real, c: Real) -> (Real, Real) {
    const ZERO: Real = 0.0;
    const ONE: Real = 1.0;
    const TWO: Real = 2.0;
    const HALF: Real = 0.5;

    // Compute the eigenvalues
    let sm = a + c;
    let df = a - c;
    let adf = df.abs();
    let tb = b + b;
    let ab = tb.abs();

    let (acmx, acmn) = if a.abs() > c.abs() { (a, c) } else { (c, a) };

    let rt = if adf > ab {
        adf * (ONE + (ab / adf).powi(2)).sqrt()
    } else if adf < ab {
        ab * (ONE + (adf / ab).powi(2)).sqrt()
    } else {
        // Includes case ab = adf = 0
        ab * TWO.sqrt()
    };

    let (rt1, rt2) = if sm < ZERO {
        let rt1 = HALF * (sm - rt);
        // Order of execution important.
        // To get fully accurate smaller eigenvalue,
        // this needs higher precision in theory.
        let rt2 = (acmx / rt1) * acmn - (b / rt1) * b;
        (rt1, rt2)
    } else if sm > ZERO {
        let rt1 = HALF * (sm + rt);
        // Order of execution important.
        let rt2 = (acmx / rt1) * acmn - (b / rt1) * b;
        (rt1, rt2)
    } else {
        // Includes case rt1 = rt2 = 0
        let rt1 = HALF * rt;
        let rt2 = -HALF * rt;
        (rt1, rt2)
    };

    (rt1, rt2)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dlae2_diagonal() {
        // [3 0]
        // [0 1]
        let (rt1, rt2) = dlae2(3.0, 0.0, 1.0);
        assert!((rt1 - 3.0).abs() < 1e-14);
        assert!((rt2 - 1.0).abs() < 1e-14);
    }

    #[test]
    fn test_dlae2_simple() {
        // [2 1]
        // [1 2]
        // Eigenvalues should be 3 and 1
        let (rt1, rt2) = dlae2(2.0, 1.0, 2.0);
        assert!((rt1 - 3.0).abs() < 1e-14);
        assert!((rt2 - 1.0).abs() < 1e-14);
    }

    #[test]
    fn test_dlae2_negative() {
        // [-1  2]
        // [ 2 -1]
        // Eigenvalues should be 1 and -3
        // rt1 has larger absolute value, so rt1 = -3, rt2 = 1
        let (rt1, rt2) = dlae2(-1.0, 2.0, -1.0);
        assert!((rt1 - (-3.0)).abs() < 1e-14);
        assert!((rt2 - 1.0).abs() < 1e-14);
    }

    #[test]
    fn test_dlae2_zero() {
        // [0 0]
        // [0 0]
        let (rt1, rt2) = dlae2(0.0, 0.0, 0.0);
        assert_eq!(rt1, 0.0);
        assert_eq!(rt2, 0.0);
    }
}
