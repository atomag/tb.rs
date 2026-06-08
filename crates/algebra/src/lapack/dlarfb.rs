//! DLARFB: apply a block reflector to a matrix.
//!
//! Translated from LAPACK's `dlarfb.f`.

use crate::{Error, Real, Result};
#[cfg(test)]
use ndarray::Array2;
use ndarray::{s, ArrayView2, ArrayViewMut2};

use super::dgemm::dgemm_view;
use super::dtrmm::dtrmm_view;
use super::support::{lsame, xerbla};

const ONE: Real = 1.0;
const NEG_ONE: Real = -1.0;

#[allow(clippy::many_single_char_names)]
#[cfg(test)]
pub(crate) fn dlarfb(
    side: char,
    trans: char,
    direct: char,
    storev: char,
    m: usize,
    n: usize,
    k: usize,
    v: &Array2<Real>,
    t: &Array2<Real>,
    c: &mut Array2<Real>,
    work: &mut Array2<Real>,
) -> Result<()> {
    dlarfb_view(
        side,
        trans,
        direct,
        storev,
        m,
        n,
        k,
        v.view(),
        t.view(),
        c.view_mut(),
        work.view_mut(),
    )
}

#[allow(clippy::many_single_char_names)]
pub(crate) fn dlarfb_view(
    side: char,
    trans: char,
    direct: char,
    storev: char,
    m: usize,
    n: usize,
    k: usize,
    v: ArrayView2<'_, Real>,
    t: ArrayView2<'_, Real>,
    c: ArrayViewMut2<'_, Real>,
    work: ArrayViewMut2<'_, Real>,
) -> Result<()> {
    let left = lsame(side, 'L');
    if !left && !lsame(side, 'R') {
        return Err(xerbla("DLARFB", 1));
    }
    if !lsame(trans, 'N') && !lsame(trans, 'T') {
        return Err(xerbla("DLARFB", 2));
    }
    let forward = lsame(direct, 'F');
    if !forward && !lsame(direct, 'B') {
        return Err(xerbla("DLARFB", 3));
    }
    if !lsame(storev, 'C') {
        return Err(Error::InvalidInput(
            "DLARFB: rowwise STOREV path is not translated yet".to_string(),
        ));
    }
    if c.nrows() < m || c.ncols() < n {
        return Err(Error::InvalidInput(
            "DLARFB: C dimensions are too small".to_string(),
        ));
    }
    if t.nrows() < k || t.ncols() < k {
        return Err(Error::InvalidInput(
            "DLARFB: T dimensions are too small".to_string(),
        ));
    }
    let nq = if left { m } else { n };
    if v.nrows() < nq || v.ncols() < k {
        return Err(Error::InvalidInput(
            "DLARFB: V dimensions are too small".to_string(),
        ));
    }
    let work_rows = if left { n } else { m };
    if work.nrows() < work_rows || work.ncols() < k {
        return Err(Error::InvalidInput(
            "DLARFB: WORK dimensions are too small".to_string(),
        ));
    }

    if m == 0 || n == 0 {
        return Ok(());
    }

    let transt = if lsame(trans, 'N') { 'T' } else { 'N' };
    if forward {
        if left {
            dlarfb_column_forward_left(trans, transt, m, n, k, v, t, c, work)
        } else {
            dlarfb_column_forward_right(trans, m, n, k, v, t, c, work)
        }
    } else if left {
        dlarfb_column_backward_left(trans, transt, m, n, k, v, t, c, work)
    } else {
        dlarfb_column_backward_right(trans, m, n, k, v, t, c, work)
    }
}

#[allow(clippy::many_single_char_names)]
fn dlarfb_column_forward_left(
    _trans: char,
    transt: char,
    m: usize,
    n: usize,
    k: usize,
    v: ArrayView2<'_, Real>,
    t: ArrayView2<'_, Real>,
    mut c: ArrayViewMut2<'_, Real>,
    mut work: ArrayViewMut2<'_, Real>,
) -> Result<()> {
    copy_c_rows_to_work_columns(c.view(), 0, n, k, work.view_mut());

    dtrmm_view(
        'R',
        'L',
        'N',
        'U',
        n,
        k,
        ONE,
        v.slice(s![0..k, 0..k]),
        work.view_mut(),
    )?;

    if m > k {
        dgemm_view(
            'T',
            'N',
            n,
            k,
            m - k,
            ONE,
            c.slice(s![k..m, 0..n]),
            v.slice(s![k..m, 0..k]),
            ONE,
            work.view_mut(),
        )?;
    }

    dtrmm_view('R', 'U', transt, 'N', n, k, ONE, t, work.view_mut())?;

    if m > k {
        dgemm_view(
            'N',
            'T',
            m - k,
            n,
            k,
            NEG_ONE,
            v.slice(s![k..m, 0..k]),
            work.view(),
            ONE,
            c.slice_mut(s![k..m, 0..n]),
        )?;
    }

    dtrmm_view(
        'R',
        'L',
        'T',
        'U',
        n,
        k,
        ONE,
        v.slice(s![0..k, 0..k]),
        work.view_mut(),
    )?;
    subtract_work_columns_from_c_rows(c.view_mut(), 0, n, k, work.view());
    Ok(())
}

#[allow(clippy::many_single_char_names)]
fn dlarfb_column_forward_right(
    trans: char,
    m: usize,
    n: usize,
    k: usize,
    v: ArrayView2<'_, Real>,
    t: ArrayView2<'_, Real>,
    mut c: ArrayViewMut2<'_, Real>,
    mut work: ArrayViewMut2<'_, Real>,
) -> Result<()> {
    copy_c_columns_to_work(c.view(), 0, m, k, work.view_mut());

    dtrmm_view(
        'R',
        'L',
        'N',
        'U',
        m,
        k,
        ONE,
        v.slice(s![0..k, 0..k]),
        work.view_mut(),
    )?;

    if n > k {
        dgemm_view(
            'N',
            'N',
            m,
            k,
            n - k,
            ONE,
            c.slice(s![0..m, k..n]),
            v.slice(s![k..n, 0..k]),
            ONE,
            work.view_mut(),
        )?;
    }

    dtrmm_view('R', 'U', trans, 'N', m, k, ONE, t, work.view_mut())?;

    if n > k {
        dgemm_view(
            'N',
            'T',
            m,
            n - k,
            k,
            NEG_ONE,
            work.view(),
            v.slice(s![k..n, 0..k]),
            ONE,
            c.slice_mut(s![0..m, k..n]),
        )?;
    }

    dtrmm_view(
        'R',
        'L',
        'T',
        'U',
        m,
        k,
        ONE,
        v.slice(s![0..k, 0..k]),
        work.view_mut(),
    )?;
    subtract_work_from_c_columns(c.view_mut(), 0, m, k, work.view());
    Ok(())
}

#[allow(clippy::many_single_char_names)]
fn dlarfb_column_backward_left(
    _trans: char,
    transt: char,
    m: usize,
    n: usize,
    k: usize,
    v: ArrayView2<'_, Real>,
    t: ArrayView2<'_, Real>,
    mut c: ArrayViewMut2<'_, Real>,
    mut work: ArrayViewMut2<'_, Real>,
) -> Result<()> {
    copy_c_rows_to_work_columns(c.view(), m - k, n, k, work.view_mut());

    dtrmm_view(
        'R',
        'U',
        'N',
        'U',
        n,
        k,
        ONE,
        v.slice(s![m - k..m, 0..k]),
        work.view_mut(),
    )?;

    if m > k {
        dgemm_view(
            'T',
            'N',
            n,
            k,
            m - k,
            ONE,
            c.slice(s![0..m - k, 0..n]),
            v.slice(s![0..m - k, 0..k]),
            ONE,
            work.view_mut(),
        )?;
    }

    dtrmm_view('R', 'L', transt, 'N', n, k, ONE, t, work.view_mut())?;

    if m > k {
        dgemm_view(
            'N',
            'T',
            m - k,
            n,
            k,
            NEG_ONE,
            v.slice(s![0..m - k, 0..k]),
            work.view(),
            ONE,
            c.slice_mut(s![0..m - k, 0..n]),
        )?;
    }

    dtrmm_view(
        'R',
        'U',
        'T',
        'U',
        n,
        k,
        ONE,
        v.slice(s![m - k..m, 0..k]),
        work.view_mut(),
    )?;
    subtract_work_columns_from_c_rows(c.view_mut(), m - k, n, k, work.view());
    Ok(())
}

#[allow(clippy::many_single_char_names)]
fn dlarfb_column_backward_right(
    trans: char,
    m: usize,
    n: usize,
    k: usize,
    v: ArrayView2<'_, Real>,
    t: ArrayView2<'_, Real>,
    mut c: ArrayViewMut2<'_, Real>,
    mut work: ArrayViewMut2<'_, Real>,
) -> Result<()> {
    copy_c_columns_to_work(c.view(), n - k, m, k, work.view_mut());

    dtrmm_view(
        'R',
        'U',
        'N',
        'U',
        m,
        k,
        ONE,
        v.slice(s![n - k..n, 0..k]),
        work.view_mut(),
    )?;

    if n > k {
        dgemm_view(
            'N',
            'N',
            m,
            k,
            n - k,
            ONE,
            c.slice(s![0..m, 0..n - k]),
            v.slice(s![0..n - k, 0..k]),
            ONE,
            work.view_mut(),
        )?;
    }

    dtrmm_view('R', 'L', trans, 'N', m, k, ONE, t, work.view_mut())?;

    if n > k {
        dgemm_view(
            'N',
            'T',
            m,
            n - k,
            k,
            NEG_ONE,
            work.view(),
            v.slice(s![0..n - k, 0..k]),
            ONE,
            c.slice_mut(s![0..m, 0..n - k]),
        )?;
    }

    dtrmm_view(
        'R',
        'U',
        'T',
        'U',
        m,
        k,
        ONE,
        v.slice(s![n - k..n, 0..k]),
        work.view_mut(),
    )?;
    subtract_work_from_c_columns(c.view_mut(), n - k, m, k, work.view());
    Ok(())
}

fn copy_c_rows_to_work_columns(
    c: ArrayView2<'_, Real>,
    c_row_start: usize,
    c_cols: usize,
    k: usize,
    mut work: ArrayViewMut2<'_, Real>,
) {
    debug_assert!(c.nrows() >= c_row_start + k);
    debug_assert!(c.ncols() >= c_cols);
    debug_assert!(work.nrows() >= c_cols);
    debug_assert!(work.ncols() >= k);
    let c_ptr = c.as_ptr();
    let work_ptr = work.as_mut_ptr();
    let (c_row_stride, c_col_stride) = strides2(c.strides());
    let (work_row_stride, work_col_stride) = strides2(work.strides());
    for col in 0..c_cols {
        let work_row = col as isize * work_row_stride;
        let c_col = col as isize * c_col_stride;
        for reflector in 0..k {
            unsafe {
                *work_ptr.offset(work_row + reflector as isize * work_col_stride) =
                    *c_ptr.offset((c_row_start + reflector) as isize * c_row_stride + c_col);
            }
        }
    }
}

fn subtract_work_columns_from_c_rows(
    mut c: ArrayViewMut2<'_, Real>,
    c_row_start: usize,
    c_cols: usize,
    k: usize,
    work: ArrayView2<'_, Real>,
) {
    debug_assert!(c.nrows() >= c_row_start + k);
    debug_assert!(c.ncols() >= c_cols);
    debug_assert!(work.nrows() >= c_cols);
    debug_assert!(work.ncols() >= k);
    let c_ptr = c.as_mut_ptr();
    let work_ptr = work.as_ptr();
    let (c_row_stride, c_col_stride) = strides2(c.strides());
    let (work_row_stride, work_col_stride) = strides2(work.strides());
    for col in 0..c_cols {
        let work_row = col as isize * work_row_stride;
        let c_col = col as isize * c_col_stride;
        for reflector in 0..k {
            unsafe {
                *c_ptr.offset((c_row_start + reflector) as isize * c_row_stride + c_col) -=
                    *work_ptr.offset(work_row + reflector as isize * work_col_stride);
            }
        }
    }
}

fn copy_c_columns_to_work(
    c: ArrayView2<'_, Real>,
    c_col_start: usize,
    rows: usize,
    k: usize,
    mut work: ArrayViewMut2<'_, Real>,
) {
    debug_assert!(c.nrows() >= rows);
    debug_assert!(c.ncols() >= c_col_start + k);
    debug_assert!(work.nrows() >= rows);
    debug_assert!(work.ncols() >= k);
    let c_ptr = c.as_ptr();
    let work_ptr = work.as_mut_ptr();
    let (c_row_stride, c_col_stride) = strides2(c.strides());
    let (work_row_stride, work_col_stride) = strides2(work.strides());
    for row in 0..rows {
        let c_row = row as isize * c_row_stride + c_col_start as isize * c_col_stride;
        let work_row = row as isize * work_row_stride;
        for col in 0..k {
            unsafe {
                *work_ptr.offset(work_row + col as isize * work_col_stride) =
                    *c_ptr.offset(c_row + col as isize * c_col_stride);
            }
        }
    }
}

fn subtract_work_from_c_columns(
    mut c: ArrayViewMut2<'_, Real>,
    c_col_start: usize,
    rows: usize,
    k: usize,
    work: ArrayView2<'_, Real>,
) {
    debug_assert!(c.nrows() >= rows);
    debug_assert!(c.ncols() >= c_col_start + k);
    debug_assert!(work.nrows() >= rows);
    debug_assert!(work.ncols() >= k);
    let c_ptr = c.as_mut_ptr();
    let work_ptr = work.as_ptr();
    let (c_row_stride, c_col_stride) = strides2(c.strides());
    let (work_row_stride, work_col_stride) = strides2(work.strides());
    for row in 0..rows {
        let c_row = row as isize * c_row_stride + c_col_start as isize * c_col_stride;
        let work_row = row as isize * work_row_stride;
        for col in 0..k {
            unsafe {
                *c_ptr.offset(c_row + col as isize * c_col_stride) -=
                    *work_ptr.offset(work_row + col as isize * work_col_stride);
            }
        }
    }
}

#[inline]
fn strides2(strides: &[isize]) -> (isize, isize) {
    (strides[0], strides[1])
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    fn matmul(a: &Array2<Real>, b: &Array2<Real>) -> Array2<Real> {
        let (m, kk) = a.dim();
        let (kk_b, n) = b.dim();
        assert_eq!(kk, kk_b);
        let mut out = Array2::zeros((m, n));
        for i in 0..m {
            for k in 0..kk {
                for j in 0..n {
                    out[[i, j]] += a[[i, k]] * b[[k, j]];
                }
            }
        }
        out
    }

    fn identity(n: usize) -> Array2<Real> {
        Array2::from_shape_fn((n, n), |(row, col)| if row == col { ONE } else { 0.0 })
    }

    fn dense_v(direct: char, q: usize, k: usize, v: &Array2<Real>) -> Array2<Real> {
        let mut out = Array2::zeros((q, k));
        for col in 0..k {
            let implicit = if lsame(direct, 'F') { col } else { q - k + col };
            for row in 0..q {
                out[[row, col]] = if row == implicit {
                    ONE
                } else if (lsame(direct, 'F') && row > implicit)
                    || (lsame(direct, 'B') && row < implicit)
                {
                    v[[row, col]]
                } else {
                    0.0
                };
            }
        }
        out
    }

    fn expected(
        side: char,
        trans: char,
        direct: char,
        k: usize,
        v: &Array2<Real>,
        t: &Array2<Real>,
        c: &Array2<Real>,
    ) -> Array2<Real> {
        let q = if lsame(side, 'L') {
            c.nrows()
        } else {
            c.ncols()
        };
        let vfull = dense_v(direct, q, k, v);
        let op_t = if lsame(trans, 'N') {
            t.clone()
        } else {
            t.t().to_owned()
        };
        if lsame(side, 'L') {
            let update = matmul(&matmul(&vfull, &op_t), &vfull.t().to_owned());
            matmul(&(identity(q) - update), c)
        } else {
            let update = matmul(&matmul(&vfull, &op_t), &vfull.t().to_owned());
            matmul(c, &(identity(q) - update))
        }
    }

    fn assert_close(a: &Array2<Real>, b: &Array2<Real>) {
        assert_eq!(a.dim(), b.dim());
        for (lhs, rhs) in a.iter().zip(b.iter()) {
            assert!(
                (lhs - rhs).abs() < 1e-11,
                "lhs={lhs}, rhs={rhs}, diff={}",
                (lhs - rhs).abs()
            );
        }
    }

    #[test]
    fn dlarfb_forward_left_matches_explicit_block_reflector() {
        let m = 5;
        let n = 3;
        let k = 2;
        let v = array![[0.0, 0.0], [0.2, 0.0], [-0.3, 0.4], [0.5, -0.1], [0.1, 0.3]];
        let t = array![[0.6, -0.2], [0.0, 0.4]];
        let mut c = array![
            [1.0, 2.0, -1.0],
            [0.5, -0.4, 2.0],
            [1.2, 0.7, -0.3],
            [0.1, 0.9, 1.1],
            [-0.2, 0.4, 0.8]
        ];
        let expected = expected('L', 'N', 'F', k, &v, &t, &c);
        let mut work = Array2::zeros((n, k));
        dlarfb('L', 'N', 'F', 'C', m, n, k, &v, &t, &mut c, &mut work).unwrap();
        assert_close(&c, &expected);
    }

    #[test]
    fn dlarfb_forward_right_transpose_matches_explicit_block_reflector() {
        let m = 3;
        let n = 5;
        let k = 2;
        let v = array![[0.0, 0.0], [0.2, 0.0], [-0.3, 0.4], [0.5, -0.1], [0.1, 0.3]];
        let t = array![[0.6, -0.2], [0.0, 0.4]];
        let mut c = array![
            [1.0, 0.5, 1.2, 0.1, -0.2],
            [2.0, -0.4, 0.7, 0.9, 0.4],
            [-1.0, 2.0, -0.3, 1.1, 0.8]
        ];
        let expected = expected('R', 'T', 'F', k, &v, &t, &c);
        let mut work = Array2::zeros((m, k));
        dlarfb('R', 'T', 'F', 'C', m, n, k, &v, &t, &mut c, &mut work).unwrap();
        assert_close(&c, &expected);
    }

    #[test]
    fn dlarfb_backward_left_transpose_matches_explicit_block_reflector() {
        let m = 5;
        let n = 3;
        let k = 2;
        let v = array![
            [0.2, -0.1],
            [-0.3, 0.4],
            [0.5, 0.2],
            [0.0, -0.6],
            [0.0, 0.0]
        ];
        let t = array![[0.5, 0.0], [0.3, 0.7]];
        let mut c = array![
            [1.0, 2.0, -1.0],
            [0.5, -0.4, 2.0],
            [1.2, 0.7, -0.3],
            [0.1, 0.9, 1.1],
            [-0.2, 0.4, 0.8]
        ];
        let expected = expected('L', 'T', 'B', k, &v, &t, &c);
        let mut work = Array2::zeros((n, k));
        dlarfb('L', 'T', 'B', 'C', m, n, k, &v, &t, &mut c, &mut work).unwrap();
        assert_close(&c, &expected);
    }

    #[test]
    fn dlarfb_backward_right_matches_explicit_block_reflector() {
        let m = 3;
        let n = 5;
        let k = 2;
        let v = array![
            [0.2, -0.1],
            [-0.3, 0.4],
            [0.5, 0.2],
            [0.0, -0.6],
            [0.0, 0.0]
        ];
        let t = array![[0.5, 0.0], [0.3, 0.7]];
        let mut c = array![
            [1.0, 0.5, 1.2, 0.1, -0.2],
            [2.0, -0.4, 0.7, 0.9, 0.4],
            [-1.0, 2.0, -0.3, 1.1, 0.8]
        ];
        let expected = expected('R', 'N', 'B', k, &v, &t, &c);
        let mut work = Array2::zeros((m, k));
        dlarfb('R', 'N', 'B', 'C', m, n, k, &v, &t, &mut c, &mut work).unwrap();
        assert_close(&c, &expected);
    }
}
