//! DORMTR: multiply a matrix by an orthogonal matrix from symmetric reduction.
//!
//! Translated from LAPACK's `dormtr.f`.

use crate::{Error, Real, Result};
use ndarray::Array2;

use super::dlarf1l::dlarf1l;
use super::dormqr::dormqr;
use super::ilaenv::ilaenv;
use super::support::{lsame, xerbla};

#[cfg(test)]
fn copy_submatrix(
    src: &Array2<Real>,
    row_start: usize,
    col_start: usize,
    rows: usize,
    cols: usize,
) -> Result<Array2<Real>> {
    let mut out = Array2::zeros((rows, cols));
    copy_submatrix_into(src, row_start, col_start, rows, cols, &mut out)?;
    Ok(out)
}

fn copy_submatrix_into(
    src: &Array2<Real>,
    row_start: usize,
    col_start: usize,
    rows: usize,
    cols: usize,
    out: &mut Array2<Real>,
) -> Result<()> {
    if src.nrows() < row_start + rows || src.ncols() < col_start + cols {
        return Err(Error::InvalidInput(
            "DORMTR: cannot extract requested submatrix".to_string(),
        ));
    }
    if out.nrows() < rows || out.ncols() < cols {
        return Err(Error::InvalidInput(
            "DORMTR: scratch submatrix is too small".to_string(),
        ));
    }

    for row in 0..rows {
        for col in 0..cols {
            out[[row, col]] = src[[row_start + row, col_start + col]];
        }
    }

    Ok(())
}

fn write_submatrix(dst: &mut Array2<Real>, row_start: usize, col_start: usize, src: &Array2<Real>) {
    for row in 0..src.nrows() {
        for col in 0..src.ncols() {
            dst[[row_start + row, col_start + col]] = src[[row, col]];
        }
    }
}

pub(crate) struct DormtrScratch {
    v: Vec<Real>,
    a_block: Array2<Real>,
    c_block: Array2<Real>,
}

impl DormtrScratch {
    pub(crate) fn new() -> Self {
        Self {
            v: Vec::new(),
            a_block: Array2::zeros((0, 0)),
            c_block: Array2::zeros((0, 0)),
        }
    }
}

#[allow(clippy::many_single_char_names)]
pub(crate) fn dormtr(
    side: char,
    uplo: char,
    trans: char,
    m: usize,
    n: usize,
    a: &Array2<Real>,
    tau: &[Real],
    c: &mut Array2<Real>,
    work: &mut [Real],
) -> Result<()> {
    let mut scratch = DormtrScratch::new();
    dormtr_with_scratch(side, uplo, trans, m, n, a, tau, c, work, &mut scratch)
}

#[allow(clippy::many_single_char_names)]
pub(crate) fn dormtr_with_scratch(
    side: char,
    uplo: char,
    trans: char,
    m: usize,
    n: usize,
    a: &Array2<Real>,
    tau: &[Real],
    c: &mut Array2<Real>,
    work: &mut [Real],
    scratch: &mut DormtrScratch,
) -> Result<()> {
    let left = lsame(side, 'L');
    let upper = lsame(uplo, 'U');

    let nq = if left { m } else { n };
    let nw = if left { n.max(1) } else { m.max(1) };

    let mut info = 0;
    if !left && !lsame(side, 'R') {
        info = 1;
    } else if !upper && !lsame(uplo, 'L') {
        info = 2;
    } else if !lsame(trans, 'N') && !lsame(trans, 'T') {
        info = 3;
    } else if a.nrows() < nq.max(1) {
        info = 7;
    } else if c.nrows() < m.max(1) {
        info = 10;
    } else if work.len() < nw {
        info = 12;
    }

    let mut nb = 0usize;
    if info == 0 {
        if upper {
            nb = if left {
                ilaenv(
                    1,
                    "DORMQL",
                    &format!("{side}{trans}"),
                    m as i32 - 1,
                    n as i32,
                    m as i32 - 1,
                    -1,
                ) as usize
            } else {
                ilaenv(
                    1,
                    "DORMQL",
                    &format!("{side}{trans}"),
                    m as i32,
                    n as i32 - 1,
                    n as i32 - 1,
                    -1,
                ) as usize
            };
        } else {
            nb = if left {
                ilaenv(
                    1,
                    "DORMQR",
                    &format!("{side}{trans}"),
                    m as i32 - 1,
                    n as i32,
                    m as i32 - 1,
                    -1,
                ) as usize
            } else {
                ilaenv(
                    1,
                    "DORMQR",
                    &format!("{side}{trans}"),
                    m as i32,
                    n as i32 - 1,
                    n as i32 - 1,
                    -1,
                ) as usize
            };
        }

        let lwkopt = nw.saturating_mul(nb);
        if !work.is_empty() {
            work[0] = lwkopt as Real;
        }
    }

    if info != 0 {
        return Err(xerbla("DORMTR", info));
    }

    if m == 0 || n == 0 || nq == 1 {
        if !work.is_empty() {
            work[0] = 1.0;
        }
        return Ok(());
    }

    let k = nq - 1;

    let (mi, ni) = if left { (m - 1, n) } else { (m, n - 1) };

    if upper {
        if a.ncols() < nq {
            return Err(Error::InvalidInput(
                "DORMTR: A has too few columns for upper UPLO path".to_string(),
            ));
        }
        if tau.len() < k {
            return Err(Error::InvalidInput(format!(
                "DORMTR: TAU length {0} is less than required {1}",
                tau.len(),
                k
            )));
        }
        if c.ncols() < n {
            return Err(Error::InvalidInput(
                "DORMTR: C has fewer columns than N".to_string(),
            ));
        }

        apply_shifted_upper_ql_reflectors(side, trans, mi, ni, k, a, tau, c, work, &mut scratch.v)?;
    } else {
        if a.ncols() < nq {
            return Err(Error::InvalidInput(
                "DORMTR: A has too few columns for lower UPLO path".to_string(),
            ));
        }
        if tau.len() < k {
            return Err(Error::InvalidInput(format!(
                "DORMTR: TAU length {0} is less than required {1}",
                tau.len(),
                k
            )));
        }
        if c.ncols() < n {
            return Err(Error::InvalidInput(
                "DORMTR: C has fewer columns than N".to_string(),
            ));
        }

        let (i1, i2) = if left {
            (1usize, 0usize)
        } else {
            (0usize, 1usize)
        };

        ensure_matrix(&mut scratch.a_block, nq - 1, k);
        copy_submatrix_into(a, 1, 0, nq - 1, k, &mut scratch.a_block)?;
        ensure_matrix(&mut scratch.c_block, mi, ni);
        copy_submatrix_into(c, i1, i2, mi, ni, &mut scratch.c_block)?;

        dormqr(
            side,
            trans,
            mi,
            ni,
            k,
            &scratch.a_block,
            tau,
            &mut scratch.c_block,
            work,
        )?;
        write_submatrix(c, i1, i2, &scratch.c_block);
    }

    if !work.is_empty() {
        work[0] = (nw.saturating_mul(nb)) as Real;
    }

    Ok(())
}

fn ensure_matrix(matrix: &mut Array2<Real>, rows: usize, cols: usize) {
    if matrix.dim() != (rows, cols) {
        *matrix = Array2::zeros((rows, cols));
    }
}

#[allow(clippy::many_single_char_names)]
fn apply_shifted_upper_ql_reflectors(
    side: char,
    trans: char,
    m: usize,
    n: usize,
    k: usize,
    a: &Array2<Real>,
    tau: &[Real],
    c: &mut Array2<Real>,
    work: &mut [Real],
    v: &mut Vec<Real>,
) -> Result<()> {
    let left = lsame(side, 'L');
    let notran = lsame(trans, 'N');
    let nq = if left { m } else { n };

    if k == 0 || m == 0 || n == 0 {
        return Ok(());
    }
    if k > nq || a.nrows() < nq.max(1) || a.ncols() < k + 1 || tau.len() < k {
        return Err(Error::InvalidInput(
            "DORMTR: shifted upper reflector dimensions are inconsistent".to_string(),
        ));
    }
    let min_work = if left { n } else { m };
    if work.len() < min_work {
        return Err(Error::InvalidInput(format!(
            "DORMTR: WORK length {} is less than required {}",
            work.len(),
            min_work
        )));
    }

    v.resize(nq.max(1), 0.0);
    let forward = (left && notran) || (!left && !notran);
    if forward {
        for i in 1..=k {
            apply_shifted_upper_ql_reflector(side, m, n, k, i, a, tau, c, work, v)?;
        }
    } else {
        for i in (1..=k).rev() {
            apply_shifted_upper_ql_reflector(side, m, n, k, i, a, tau, c, work, v)?;
        }
    }

    Ok(())
}

fn apply_shifted_upper_ql_reflector(
    side: char,
    m: usize,
    n: usize,
    k: usize,
    i: usize,
    a: &Array2<Real>,
    tau: &[Real],
    c: &mut Array2<Real>,
    work: &mut [Real],
    v: &mut [Real],
) -> Result<()> {
    let left = lsame(side, 'L');
    let mi = if left { m - k + i } else { m };
    let ni = if left { n } else { n - k + i };
    let lastv = if left { mi } else { ni };
    for row in 0..lastv {
        v[row] = a[[row, i]];
    }
    v[lastv - 1] = 1.0;
    dlarf1l(side, mi, ni, &v[..lastv], 1, tau[i - 1], c, work)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    fn matmul(left: &Array2<Real>, right: &Array2<Real>) -> Array2<Real> {
        let (m, k) = left.dim();
        let (k_rhs, n) = right.dim();
        assert_eq!(k, k_rhs);

        let mut out = Array2::zeros((m, n));
        for i in 0..m {
            for kk in 0..k {
                let value = left[[i, kk]];
                for j in 0..n {
                    out[[i, j]] += value * right[[kk, j]];
                }
            }
        }
        out
    }

    fn transpose(a: &Array2<Real>) -> Array2<Real> {
        let (m, n) = a.dim();
        let mut out = Array2::zeros((n, m));
        for row in 0..m {
            for col in 0..n {
                out[[col, row]] = a[[row, col]];
            }
        }
        out
    }

    fn identity(n: usize) -> Array2<Real> {
        Array2::from_shape_fn((n, n), |(row, col)| if row == col { 1.0 } else { 0.0 })
    }

    fn build_ql_q(order: usize, a: &Array2<Real>, tau: &[Real]) -> Array2<Real> {
        let mut q = identity(order);
        for idx in (0..order).rev() {
            let tau_i = tau[idx];
            let mut v = vec![0.0; order];
            let implicit = idx;
            for row in 0..implicit {
                v[row] = a[[row, idx + 1]];
            }
            v[implicit] = 1.0;

            let mut h = identity(order);
            if tau_i != 0.0 {
                for row in 0..order {
                    for col in 0..order {
                        h[[row, col]] -= tau_i * v[row] * v[col];
                    }
                }
            }
            q = matmul(&q, &h);
        }
        q
    }

    fn build_qr_q(order: usize, a: &Array2<Real>, tau: &[Real]) -> Array2<Real> {
        let mut q = identity(order);
        for idx in 0..order {
            let tau_i = tau[idx];
            let mut v = vec![0.0; order];
            v[idx] = 1.0;
            for row in (idx + 1)..order {
                v[row] = a[[row + 1, idx]];
            }

            let mut h = identity(order);
            if tau_i != 0.0 {
                for row in 0..order {
                    for col in 0..order {
                        h[[row, col]] -= tau_i * v[row] * v[col];
                    }
                }
            }
            q = matmul(&q, &h);
        }
        q
    }

    fn assert_matrix_close(lhs: &Array2<Real>, rhs: &Array2<Real>, tol: Real) {
        assert_eq!(lhs.dim(), rhs.dim());
        for (left, right) in lhs.iter().zip(rhs.iter()) {
            assert!(
                (left - right).abs() <= tol,
                "lhs={left}, rhs={right}, diff={}",
                (left - right).abs()
            );
        }
    }

    #[test]
    fn dormtr_upper_left_no_transpose_matches_explicit_ql_reflectors() {
        let m = 4usize;
        let n = 5usize;
        let mi = m - 1;
        let a = array![
            [0.0, 0.2, -0.7, 0.4, 0.1],
            [1.1, 0.3, 0.8, -0.2, -0.6],
            [0.7, -0.4, 0.5, 0.9, 0.2],
            [-0.3, 1.2, -0.2, 0.3, 0.4],
        ];
        let tau = [0.4, 0.1, 0.6];

        let c = array![
            [1.0, 2.0, 3.0, 4.0, 5.0],
            [6.0, 7.0, 8.0, 9.0, 0.5],
            [2.0, 4.0, 0.5, 1.5, -0.4],
            [3.0, 1.5, 2.5, -1.0, 0.2],
        ];

        let q = build_ql_q(mi, &a, &tau);
        let mut expected = c.clone();
        let c_top = copy_submatrix(&c, 0, 0, mi, n).unwrap();
        let expected_top = matmul(&q, &c_top);
        for row in 0..mi {
            for col in 0..n {
                expected[[row, col]] = expected_top[[row, col]];
            }
        }

        let mut actual = c.clone();
        let mut work = vec![0.0; n];
        dormtr('L', 'U', 'N', m, n, &a, &tau, &mut actual, &mut work).unwrap();

        assert_matrix_close(&actual, &expected, 1e-12);
    }

    #[test]
    fn dormtr_lower_right_transpose_matches_explicit_qr_reflectors() {
        let m = 3usize;
        let n = 4usize;
        let ni = n - 1;
        let a = array![
            [0.0, 0.0, 0.0, 0.0],
            [0.8, 0.2, -0.5, 0.4],
            [0.1, -0.3, 0.6, -0.7],
            [-0.4, 0.9, -0.2, 0.3],
        ];
        let tau = [0.3, 0.25, 0.5];

        let c = array![
            [1.0, 0.5, -0.75, 1.5],
            [6.0, -1.0, 0.25, 0.4],
            [2.0, -0.7, 0.6, -1.0],
        ];

        let q = build_qr_q(ni, &a, &tau);
        let q_t = transpose(&q);

        let mut expected = c.clone();
        let c_tail = copy_submatrix(&c, 0, 1, m, ni).unwrap();
        let expected_tail = matmul(&c_tail, &q_t);
        for row in 0..m {
            for col in 1..n {
                expected[[row, col]] = expected_tail[[row, col - 1]];
            }
        }

        let mut actual = c.clone();
        let mut work = vec![0.0; m];
        dormtr('R', 'L', 'T', m, n, &a, &tau, &mut actual, &mut work).unwrap();

        assert_matrix_close(&actual, &expected, 1e-12);
    }

    #[test]
    fn dormtr_invalid_side_is_rejected() {
        let a = array![[0.0, 0.2], [0.5, 0.1], [0.3, -0.4], [0.2, 0.0]];
        let mut c = array![[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]];
        let tau = [0.0, 0.0, 0.0];
        let err = dormtr(
            'X',
            'U',
            'N',
            c.nrows(),
            c.ncols(),
            &a,
            &tau,
            &mut c,
            &mut vec![0.0; 4],
        )
        .unwrap_err();
        assert!(err.to_string().contains("parameter number  1"));
    }

    #[test]
    fn dormtr_invalid_uplo_is_rejected() {
        let a = array![[0.0, 0.2], [0.5, 0.1], [0.3, -0.4], [0.2, 0.0]];
        let mut c = array![[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]];
        let tau = [0.0, 0.0, 0.0];
        let err = dormtr(
            'L',
            'X',
            'N',
            c.nrows(),
            c.ncols(),
            &a,
            &tau,
            &mut c,
            &mut vec![0.0; 2],
        )
        .unwrap_err();
        assert!(err.to_string().contains("parameter number  2"));
    }

    #[test]
    fn dormtr_invalid_trans_is_rejected() {
        let a = array![[0.0, 0.2], [0.5, 0.1], [0.3, -0.4], [0.2, 0.0]];
        let mut c = array![[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]];
        let tau = [0.0, 0.0, 0.0];
        let err = dormtr(
            'L',
            'U',
            'X',
            c.nrows(),
            c.ncols(),
            &a,
            &tau,
            &mut c,
            &mut vec![0.0; 4],
        )
        .unwrap_err();
        assert!(err.to_string().contains("parameter number  3"));
    }
}
