//! ILADLR: Scan a matrix for its last non-zero row.
//!
//! Translated from LAPACK's `iladlr.f`.

use crate::Real;
use ndarray::ArrayView2;

const ZERO: Real = 0.0;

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
