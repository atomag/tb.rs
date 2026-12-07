//! ILADLC: Scan a matrix for its last non-zero column.
//!
//! Translated from LAPACK's `iladlc.f`.

use crate::Real;
use ndarray::ArrayView2;

const ZERO: Real = 0.0;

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
