//! Small shared utilities for pair-indexed atom kernels.

/// Row-major offset for a dense matrix.
#[inline(always)]
pub fn row_major(row: usize, col: usize, ncols: usize) -> usize {
    row * ncols + col
}

/// Number of unordered off-diagonal pairs `(i, j)` with `i < j`.
#[inline(always)]
pub fn unordered_pair_count(n: usize) -> usize {
    n.saturating_mul(n.saturating_sub(1)) / 2
}

/// Start offset of row `i` in a packed upper triangle without diagonal.
///
/// Rows are ordered as `(0,1), (0,2), ..., (0,n-1), (1,2), ...`.
#[inline(always)]
pub fn upper_triangle_row_start(n: usize, i: usize) -> usize {
    debug_assert!(i < n || n == 0);
    i * (2 * n - i - 1) / 2
}
