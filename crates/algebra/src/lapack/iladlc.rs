//! ILADLC: Scan a matrix for its last non-zero column.
//!
//! Translated from LAPACK's `iladlc.f`.

use crate::Real;
#[cfg(test)]
use ndarray::Array2;
use ndarray::ArrayView2;

const ZERO: Real = 0.0;

/// Scan the first `m` rows and `n` columns of `a` for the last column that
/// contains a non-zero entry.
///
/// Returns the value in Fortran's 1-based convention, with `0` meaning that
/// no non-zero was found.
#[cfg(test)]
pub(crate) fn iladlc(m: usize, n: usize, a: &Array2<Real>) -> usize {
    iladlc_view(m, n, a.view())
}

pub(crate) fn iladlc_view(m: usize, n: usize, a: ArrayView2<'_, Real>) -> usize {
    if n == 0 || m == 0 {
        return 0;
    }

    // Quick test for the common case where one corner is non-zero.
    if (a[[0, n - 1]] != ZERO) || (a[[m - 1, n - 1]] != ZERO) {
        return n;
    }

    // Now scan each column from the end, returning with the first non-zero.
    for iladlc in (1..=n).rev() {
        for i in 0..m {
            if a[[i, iladlc - 1]] != ZERO {
                return iladlc;
            }
        }
    }
    0
}

#[cfg(test)]
mod tests {
    use super::iladlc;
    use ndarray::array;

    #[test]
    fn iladlc_all_zero() {
        let a = array![[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]];
        assert_eq!(iladlc(3, 3, &a), 0);
    }

    #[test]
    fn iladlc_nonzero_last_column() {
        let a = array![[0.0, 0.0, 9.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]];
        assert_eq!(iladlc(3, 3, &a), 3);
    }

    #[test]
    fn iladlc_nonzero_first_column() {
        let a = array![[6.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]];
        assert_eq!(iladlc(3, 3, &a), 1);
    }

    #[test]
    fn iladlc_partial_dims_ignores_tail() {
        let a = array![
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0]
        ];
        assert_eq!(iladlc(2, 2, &a), 0);
    }
}
