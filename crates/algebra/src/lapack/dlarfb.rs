//! DLARFB: apply a block reflector to a matrix.
//!
//! Translated from LAPACK's `dlarfb.f`.

use crate::{Error, Real, Result};
use ndarray::Array2;

use super::dgemm::dgemm;
use super::dtrmm::dtrmm;
use super::support::{lsame, xerbla};

const ONE: Real = 1.0;
const NEG_ONE: Real = -1.0;

#[allow(clippy::many_single_char_names)]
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
    v: &Array2<Real>,
    t: &Array2<Real>,
    c: &mut Array2<Real>,
    work: &mut Array2<Real>,
) -> Result<()> {
    for j in 0..k {
        for i in 0..n {
            work[[i, j]] = c[[j, i]];
        }
    }

    let v1 = copy_rect(v, 0, 0, k, k)?;
    dtrmm('R', 'L', 'N', 'U', n, k, ONE, &v1, work)?;

    if m > k {
        let c2 = copy_rect(c, k, 0, m - k, n)?;
        let v2 = copy_rect(v, k, 0, m - k, k)?;
        dgemm('T', 'N', n, k, m - k, ONE, &c2, &v2, ONE, work)?;
    }

    dtrmm('R', 'U', transt, 'N', n, k, ONE, t, work)?;

    if m > k {
        let v2 = copy_rect(v, k, 0, m - k, k)?;
        let mut c2 = copy_rect(c, k, 0, m - k, n)?;
        dgemm('N', 'T', m - k, n, k, NEG_ONE, &v2, work, ONE, &mut c2)?;
        write_rect(c, k, 0, &c2)?;
    }

    dtrmm('R', 'L', 'T', 'U', n, k, ONE, &v1, work)?;
    for j in 0..k {
        for i in 0..n {
            c[[j, i]] -= work[[i, j]];
        }
    }
    Ok(())
}

#[allow(clippy::many_single_char_names)]
fn dlarfb_column_forward_right(
    trans: char,
    m: usize,
    n: usize,
    k: usize,
    v: &Array2<Real>,
    t: &Array2<Real>,
    c: &mut Array2<Real>,
    work: &mut Array2<Real>,
) -> Result<()> {
    for j in 0..k {
        for i in 0..m {
            work[[i, j]] = c[[i, j]];
        }
    }

    let v1 = copy_rect(v, 0, 0, k, k)?;
    dtrmm('R', 'L', 'N', 'U', m, k, ONE, &v1, work)?;

    if n > k {
        let c2 = copy_rect(c, 0, k, m, n - k)?;
        let v2 = copy_rect(v, k, 0, n - k, k)?;
        dgemm('N', 'N', m, k, n - k, ONE, &c2, &v2, ONE, work)?;
    }

    dtrmm('R', 'U', trans, 'N', m, k, ONE, t, work)?;

    if n > k {
        let v2 = copy_rect(v, k, 0, n - k, k)?;
        let mut c2 = copy_rect(c, 0, k, m, n - k)?;
        dgemm('N', 'T', m, n - k, k, NEG_ONE, work, &v2, ONE, &mut c2)?;
        write_rect(c, 0, k, &c2)?;
    }

    dtrmm('R', 'L', 'T', 'U', m, k, ONE, &v1, work)?;
    for j in 0..k {
        for i in 0..m {
            c[[i, j]] -= work[[i, j]];
        }
    }
    Ok(())
}

#[allow(clippy::many_single_char_names)]
fn dlarfb_column_backward_left(
    _trans: char,
    transt: char,
    m: usize,
    n: usize,
    k: usize,
    v: &Array2<Real>,
    t: &Array2<Real>,
    c: &mut Array2<Real>,
    work: &mut Array2<Real>,
) -> Result<()> {
    for j in 0..k {
        for i in 0..n {
            work[[i, j]] = c[[m - k + j, i]];
        }
    }

    let v2 = copy_rect(v, m - k, 0, k, k)?;
    dtrmm('R', 'U', 'N', 'U', n, k, ONE, &v2, work)?;

    if m > k {
        let c1 = copy_rect(c, 0, 0, m - k, n)?;
        let v1 = copy_rect(v, 0, 0, m - k, k)?;
        dgemm('T', 'N', n, k, m - k, ONE, &c1, &v1, ONE, work)?;
    }

    dtrmm('R', 'L', transt, 'N', n, k, ONE, t, work)?;

    if m > k {
        let v1 = copy_rect(v, 0, 0, m - k, k)?;
        let mut c1 = copy_rect(c, 0, 0, m - k, n)?;
        dgemm('N', 'T', m - k, n, k, NEG_ONE, &v1, work, ONE, &mut c1)?;
        write_rect(c, 0, 0, &c1)?;
    }

    dtrmm('R', 'U', 'T', 'U', n, k, ONE, &v2, work)?;
    for j in 0..k {
        for i in 0..n {
            c[[m - k + j, i]] -= work[[i, j]];
        }
    }
    Ok(())
}

#[allow(clippy::many_single_char_names)]
fn dlarfb_column_backward_right(
    trans: char,
    m: usize,
    n: usize,
    k: usize,
    v: &Array2<Real>,
    t: &Array2<Real>,
    c: &mut Array2<Real>,
    work: &mut Array2<Real>,
) -> Result<()> {
    for j in 0..k {
        for i in 0..m {
            work[[i, j]] = c[[i, n - k + j]];
        }
    }

    let v2 = copy_rect(v, n - k, 0, k, k)?;
    dtrmm('R', 'U', 'N', 'U', m, k, ONE, &v2, work)?;

    if n > k {
        let c1 = copy_rect(c, 0, 0, m, n - k)?;
        let v1 = copy_rect(v, 0, 0, n - k, k)?;
        dgemm('N', 'N', m, k, n - k, ONE, &c1, &v1, ONE, work)?;
    }

    dtrmm('R', 'L', trans, 'N', m, k, ONE, t, work)?;

    if n > k {
        let v1 = copy_rect(v, 0, 0, n - k, k)?;
        let mut c1 = copy_rect(c, 0, 0, m, n - k)?;
        dgemm('N', 'T', m, n - k, k, NEG_ONE, work, &v1, ONE, &mut c1)?;
        write_rect(c, 0, 0, &c1)?;
    }

    dtrmm('R', 'U', 'T', 'U', m, k, ONE, &v2, work)?;
    for j in 0..k {
        for i in 0..m {
            c[[i, n - k + j]] -= work[[i, j]];
        }
    }
    Ok(())
}

fn copy_rect(
    a: &Array2<Real>,
    row_offset: usize,
    col_offset: usize,
    rows: usize,
    cols: usize,
) -> Result<Array2<Real>> {
    if a.nrows() < row_offset + rows || a.ncols() < col_offset + cols {
        return Err(Error::InvalidInput(
            "DLARFB: cannot extract rectangular submatrix".to_string(),
        ));
    }

    let mut out = Array2::zeros((rows, cols));
    for row in 0..rows {
        for col in 0..cols {
            out[[row, col]] = a[[row_offset + row, col_offset + col]];
        }
    }
    Ok(out)
}

fn write_rect(
    a: &mut Array2<Real>,
    row_offset: usize,
    col_offset: usize,
    values: &Array2<Real>,
) -> Result<()> {
    if a.nrows() < row_offset + values.nrows() || a.ncols() < col_offset + values.ncols() {
        return Err(Error::InvalidInput(
            "DLARFB: cannot write rectangular submatrix".to_string(),
        ));
    }

    for row in 0..values.nrows() {
        for col in 0..values.ncols() {
            a[[row_offset + row, col_offset + col]] = values[[row, col]];
        }
    }
    Ok(())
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
