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
    /// One norm/max column sum ('1' or 'O')
    #[cfg(test)]
    One,
    /// Frobenius norm ('F' or 'E')
    #[cfg(test)]
    Frobenius,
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
        #[cfg(test)]
        NormType::One => {
            // For symmetric tridiagonal, 1-norm = inf-norm
            // Find max column sum
            if n == 1 {
                d[0].abs()
            } else {
                let mut anorm = d[0].abs() + e[0].abs();
                let sum = e[n - 2].abs() + d[n - 1].abs();
                if anorm < sum {
                    anorm = sum;
                }
                for i in 1..n - 1 {
                    let sum = d[i].abs() + e[i].abs() + e[i - 1].abs();
                    if anorm < sum {
                        anorm = sum;
                    }
                }
                anorm
            }
        }
        #[cfg(test)]
        NormType::Frobenius => {
            // Frobenius norm: sqrt(sum of squares)
            let mut scale = 0.0;
            let mut sum = 1.0;

            // Process off-diagonals
            for i in 0..n - 1 {
                let val = e[i];
                if val != 0.0 {
                    let abs_val = val.abs();
                    if scale < abs_val {
                        let r = scale / abs_val;
                        sum = 1.0 + sum * r * r;
                        scale = abs_val;
                    } else {
                        let r = abs_val / scale;
                        sum += r * r;
                    }
                }
            }
            // Off-diagonals appear twice in symmetric matrix
            sum *= 2.0;

            // Process diagonal
            for i in 0..n {
                let val = d[i];
                if val != 0.0 {
                    let abs_val = val.abs();
                    if scale < abs_val {
                        let r = scale / abs_val;
                        sum = 1.0 + sum * r * r;
                        scale = abs_val;
                    } else {
                        let r = abs_val / scale;
                        sum += r * r;
                    }
                }
            }

            scale * sum.sqrt()
        }
    }
}

/// Compute max absolute value
pub fn dlanst_max(d: &[Real], e: &[Real]) -> Real {
    dlanst(NormType::Max, d, e)
}

/// Compute Frobenius norm
#[cfg(test)]
pub fn dlanst_fro(d: &[Real], e: &[Real]) -> Real {
    dlanst(NormType::Frobenius, d, e)
}

/// Compute one norm
#[cfg(test)]
pub fn dlanst_one(d: &[Real], e: &[Real]) -> Real {
    dlanst(NormType::One, d, e)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dlanst_max() {
        // Matrix: diag = [1, 2, 3], off-diag = [4, 5]
        // Max element is 5
        let d = vec![1.0, 2.0, 3.0];
        let e = vec![4.0, 5.0];
        assert!((dlanst_max(&d, &e) - 5.0).abs() < 1e-14);
    }

    #[test]
    fn test_dlanst_one_simple() {
        // Matrix: [1 4 0; 4 2 5; 0 5 3]
        // Column sums: |1|+|4|=5, |4|+|2|+|5|=11, |5|+|3|=8
        // Max is 11
        let d = vec![1.0, 2.0, 3.0];
        let e = vec![4.0, 5.0];
        assert!((dlanst_one(&d, &e) - 11.0).abs() < 1e-14);
    }

    #[test]
    fn test_dlanst_frobenius() {
        // Matrix: [1 4 0; 4 2 5; 0 5 3]
        // Frobenius norm: sqrt(1 + 16 + 16 + 4 + 25 + 25 + 9) = sqrt(96)
        let d = vec![1.0, 2.0, 3.0];
        let e = vec![4.0, 5.0];
        let expected = (96.0f64).sqrt();
        assert!((dlanst_fro(&d, &e) - expected).abs() < 1e-14);
    }

    #[test]
    fn test_dlanst_empty() {
        let d: Vec<Real> = vec![];
        let e: Vec<Real> = vec![];
        assert_eq!(dlanst_max(&d, &e), 0.0);
    }

    #[test]
    fn test_dlanst_single() {
        let d = vec![5.0];
        let e: Vec<Real> = vec![];
        assert_eq!(dlanst_max(&d, &e), 5.0);
        assert_eq!(dlanst_one(&d, &e), 5.0);
    }
}
