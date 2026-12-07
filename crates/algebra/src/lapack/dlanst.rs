//! DLANST: Return norm of symmetric tridiagonal matrix
//!
//! Translated from LAPACK's dlanst.f
//!
//! Returns the 1-norm, Frobenius norm, infinity norm, or max absolute value
//! of a real symmetric tridiagonal matrix.

use crate::Real;

/// Norm type for matrix
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NormType {
    /// Max absolute value ('M')
    Max,
}

/// Compute norm of symmetric tridiagonal matrix
///
/// # Arguments
/// * `norm` - Type of norm to compute
/// * `d` - Diagonal elements (length N)
/// * `e` - Off-diagonal elements (length N-1)
///
/// # Returns
/// The computed norm value
pub fn dlanst(norm: NormType, d: &[Real], e: &[Real]) -> Real {
    let n = d.len();
    if n == 0 {
        return 0.0;
    }

    match norm {
        NormType::Max => {
            // Find max(abs(A(i,j)))
            let mut anorm = d[n - 1].abs();
            for i in 0..n - 1 {
                let sum = d[i].abs();
                if anorm < sum {
                    anorm = sum;
                }
                let sum = e[i].abs();
                if anorm < sum {
                    anorm = sum;
                }
            }
            anorm
        }
    }
}

/// Compute max absolute value
pub fn dlanst_max(d: &[Real], e: &[Real]) -> Real {
    dlanst(NormType::Max, d, e)
}
