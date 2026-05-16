//! DLAEV2: Compute eigenvalues and eigenvectors of a 2-by-2 symmetric matrix
//!
//! Translated from LAPACK's dlaev2.f
//!
//! Computes the eigendecomposition of:
//! ```text
//! [ A  B ]
//! [ B  C ]
//! ```
//! On return, rt1 is the eigenvalue of larger absolute value, rt2 is the
//! eigenvalue of smaller absolute value, and (cs1, sn1) is the unit right
//! eigenvector for rt1.

use crate::Real;

/// Result of 2x2 symmetric eigendecomposition
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Dlaev2Result {
    /// Eigenvalue of larger absolute value
    pub rt1: Real,
    /// Eigenvalue of smaller absolute value
    pub rt2: Real,
    /// Cosine component of eigenvector for rt1
    pub cs1: Real,
    /// Sine component of eigenvector for rt1
    pub sn1: Real,
}

/// Compute eigendecomposition of a 2-by-2 symmetric matrix
///
/// # Arguments
/// * `a` - The (1,1) element
/// * `b` - The (1,2) element
/// * `c` - The (2,2) element
///
/// # Returns
/// Eigenvalues and eigenvector for the larger eigenvalue
pub fn dlaev2(a: Real, b: Real, c: Real) -> Dlaev2Result {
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

    let (rt1, rt2, sgn1) = if sm < ZERO {
        let rt1 = HALF * (sm - rt);
        let sgn1 = -1;
        // Order of execution important.
        let rt2 = (acmx / rt1) * acmn - (b / rt1) * b;
        (rt1, rt2, sgn1)
    } else if sm > ZERO {
        let rt1 = HALF * (sm + rt);
        let sgn1 = 1;
        let rt2 = (acmx / rt1) * acmn - (b / rt1) * b;
        (rt1, rt2, sgn1)
    } else {
        // Includes case rt1 = rt2 = 0
        let rt1 = HALF * rt;
        let rt2 = -HALF * rt;
        let sgn1 = 1;
        (rt1, rt2, sgn1)
    };

    // Compute the eigenvector
    let (cs, sgn2) = if df >= ZERO {
        let cs = df + rt;
        let sgn2 = 1;
        (cs, sgn2)
    } else {
        let cs = df - rt;
        let sgn2 = -1;
        (cs, sgn2)
    };

    let acs = cs.abs();
    let (cs1, sn1) = if acs > ab {
        let ct = -tb / cs;
        let sn1 = ONE / (ONE + ct * ct).sqrt();
        let cs1 = ct * sn1;
        (cs1, sn1)
    } else {
        if ab == ZERO {
            let cs1 = ONE;
            let sn1 = ZERO;
            (cs1, sn1)
        } else {
            let tn = -cs / tb;
            let cs1 = ONE / (ONE + tn * tn).sqrt();
            let sn1 = tn * cs1;
            (cs1, sn1)
        }
    };

    // Apply sign correction if needed
    // Fortran: IF( SGN1.EQ.SGN2 ) THEN TN = CS1; CS1 = -SN1; SN1 = TN; END IF
    let (cs1, sn1) = if sgn1 == sgn2 {
        let tn = cs1;
        let cs1 = -sn1;
        let sn1 = tn;
        (cs1, sn1)
    } else {
        (cs1, sn1)
    };

    Dlaev2Result { rt1, rt2, cs1, sn1 }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dlaev2_diagonal() {
        // [3 0]
        // [0 1]
        let result = dlaev2(3.0, 0.0, 1.0);
        assert!((result.rt1 - 3.0).abs() < 1e-14);
        assert!((result.rt2 - 1.0).abs() < 1e-14);
        // Eigenvector for rt1 should be (1, 0) or (-1, 0)
        // Either is valid since eigenvectors are defined up to sign
        assert!((result.cs1.abs() - 1.0).abs() < 1e-14);
        assert!(result.sn1.abs() < 1e-14);
    }

    #[test]
    fn test_dlaev2_simple() {
        // [2 1]
        // [1 2]
        let result = dlaev2(2.0, 1.0, 2.0);
        assert!((result.rt1 - 3.0).abs() < 1e-14);
        assert!((result.rt2 - 1.0).abs() < 1e-14);
        // Eigenvector for rt1=3 should be (1/sqrt(2), 1/sqrt(2)) up to sign
        let expected = 1.0 / 2f64.sqrt();
        // Either (cs1, sn1) or (-cs1, -sn1) is valid
        assert!((result.cs1.abs() - expected).abs() < 1e-14);
        assert!((result.sn1.abs() - expected).abs() < 1e-14);
        // cs1 and sn1 should have the same sign
        assert_eq!((result.cs1 >= 0.0), (result.sn1 >= 0.0));
    }

    #[test]
    fn test_dlaev2_normalized() {
        // Check that eigenvector is normalized
        let result = dlaev2(2.0, 1.0, 2.0);
        let norm = (result.cs1 * result.cs1 + result.sn1 * result.sn1).sqrt();
        assert!((norm - 1.0).abs() < 1e-14);
    }

    #[test]
    fn test_dlaev2_zero() {
        let result = dlaev2(0.0, 0.0, 0.0);
        assert_eq!(result.rt1, 0.0);
        assert_eq!(result.rt2, 0.0);
        // Eigenvector is arbitrary for zero matrix, just check it's normalized
        let norm = (result.cs1 * result.cs1 + result.sn1 * result.sn1).sqrt();
        assert!((norm - 1.0).abs() < 1e-14);
    }
}
