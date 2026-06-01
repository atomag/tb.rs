//! ILADLR: Scan a matrix for its last non-zero row.
//!
//! Translated from LAPACK's `iladlr.f`.

use crate::Real;
#[cfg(test)]
use ndarray::Array2;
use ndarray::ArrayView2;

const ZERO: Real = 0.0;

/// Scan the first `m` rows and `n` columns of `a` for the last row that
/// contains a non-zero entry.
///
/// Returns the value in Fortran's 1-based convention, with `0` meaning that
/// no non-zero was found.
#[cfg(test)]
pub(crate) fn iladlr(m: usize, n: usize, a: &Array2<Real>) -> usize {
    iladlr_view(m, n, a.view())
}

pub(crate) fn iladlr_view(m: usize, n: usize, a: ArrayView2<'_, Real>) -> usize {
    if m == 0 || n == 0 {
        return 0;
    }

    // Quick test for the common case where one corner is non-zero.
    let m_idx = m - 1;
    let n_idx = n - 1;
    if (a[[m_idx, 0]] != ZERO) || (a[[m_idx, n_idx]] != ZERO) {
        return m;
    }

    // Scan up each column tracking the last non-zero row seen.
    let mut iladlr = 0usize;
    for j in 0..n {
        let mut i = m;
        while i > 0 && a[[i - 1, j]] == ZERO {
            i -= 1;
        }
        iladlr = iladlr.max(i);
    }
    iladlr
}

#[cfg(test)]
mod tests {
    use super::iladlr;
    use ndarray::array;

    #[test]
    fn iladlr_all_zero() {
        let a = array![
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0]
        ];
        assert_eq!(iladlr(4, 3, &a), 0);
    }

    #[test]
    fn iladlr_nonzero_last_row() {
        let a = array![[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [7.0, 0.0, 0.0]];
        assert_eq!(iladlr(3, 3, &a), 3);
    }

    #[test]
    fn iladlr_nonzero_first_row() {
        let a = array![[5.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]];
        assert_eq!(iladlr(3, 3, &a), 1);
    }

    #[test]
    fn iladlr_partial_dims_ignores_tail() {
        let a = array![
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 0.0]
        ];
        assert_eq!(iladlr(2, 2, &a), 0);
    }
}
