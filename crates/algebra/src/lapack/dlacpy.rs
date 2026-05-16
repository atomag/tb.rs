//! DLACPY: Copy all or part of one two-dimensional array to another
//!
//! Translated from LAPACK's dlacpy.f

use crate::{Real, Result};
use ndarray::{Array2, ArrayView2};

/// Copy all or part of matrix A to matrix B
///
/// # Arguments
/// * `uplo` - Specifies the part of A to be copied:
///   - 'U': Upper triangular (including diagonal)
///   - 'L': Lower triangular (including diagonal)
///   - otherwise: All of A
/// * `a` - Source matrix
/// * `b` - Destination matrix (must have compatible dimensions)
pub fn dlacpy(uplo: char, a: &ArrayView2<Real>, b: &mut Array2<Real>) -> Result<()> {
    if a.dim() != b.dim() {
        return Err(crate::Error::InvalidInput(
            "dlacpy: matrix dimensions must match".to_string(),
        ));
    }

    let (m, n) = a.dim();

    match uplo.to_ascii_uppercase() {
        'U' => {
            // Copy upper triangular
            for j in 0..n {
                for i in 0..=j.min(m - 1) {
                    b[[i, j]] = a[[i, j]];
                }
            }
        }
        'L' => {
            // Copy lower triangular
            for j in 0..n {
                for i in j..m {
                    b[[i, j]] = a[[i, j]];
                }
            }
        }
        _ => {
            // Copy all
            b.assign(a);
        }
    }

    Ok(())
}

/// Copy upper triangular part of matrix (including diagonal)
pub fn dlacpy_upper(a: &ArrayView2<Real>, b: &mut Array2<Real>) -> Result<()> {
    dlacpy('U', a, b)
}

/// Copy lower triangular part of matrix (including diagonal)
pub fn dlacpy_lower(a: &ArrayView2<Real>, b: &mut Array2<Real>) -> Result<()> {
    dlacpy('L', a, b)
}

/// Copy entire matrix
pub fn dlacpy_full(a: &ArrayView2<Real>, b: &mut Array2<Real>) -> Result<()> {
    dlacpy('A', a, b)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn test_dlacpy_full() {
        let a = array![[1.0, 2.0], [3.0, 4.0]];
        let mut b = Array2::zeros((2, 2));
        dlacpy('A', &a.view(), &mut b).unwrap();
        assert_eq!(a, b);
    }

    #[test]
    fn test_dlacpy_upper() {
        let a = array![[1.0, 2.0], [3.0, 4.0]];
        let mut b = Array2::zeros((2, 2));
        dlacpy('U', &a.view(), &mut b).unwrap();
        assert_eq!(b[[0, 0]], 1.0);
        assert_eq!(b[[0, 1]], 2.0);
        assert_eq!(b[[1, 1]], 4.0);
        assert_eq!(b[[1, 0]], 0.0); // Not copied
    }

    #[test]
    fn test_dlacpy_lower() {
        let a = array![[1.0, 2.0], [3.0, 4.0]];
        let mut b = Array2::zeros((2, 2));
        dlacpy('L', &a.view(), &mut b).unwrap();
        assert_eq!(b[[0, 0]], 1.0);
        assert_eq!(b[[1, 0]], 3.0);
        assert_eq!(b[[1, 1]], 4.0);
        assert_eq!(b[[0, 1]], 0.0); // Not copied
    }

    #[test]
    fn test_dlacpy_dimension_mismatch() {
        let a = array![[1.0, 2.0], [3.0, 4.0]];
        let mut b = Array2::zeros((3, 3));
        assert!(dlacpy('A', &a.view(), &mut b).is_err());
    }
}
