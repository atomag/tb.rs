//! DORM2L: multiply a matrix by orthogonal reflectors from an unblocked QL factorization.
//!
//! Translated from LAPACK's `dorm2l.f`.

use crate::{Error, Real, Result};
use ndarray::Array2;

use super::dlarf1l::dlarf1l;
use super::support::{lsame, xerbla};

const ZERO: Real = 0.0;
const ONE: Real = 1.0;

fn copy_top_left(src: &Array2<Real>, m: usize, n: usize) -> Result<Array2<Real>> {
    let (src_rows, src_cols) = src.dim();
    if src_rows < m || src_cols < n {
        return Err(Error::InvalidInput(
            "DORM2L: cannot extract submatrix from C".to_string(),
        ));
    }
    let mut out = Array2::zeros((m, n));
    for i in 0..m {
        for j in 0..n {
            out[[i, j]] = src[[i, j]];
        }
    }
    Ok(out)
}

fn write_top_left(dst: &mut Array2<Real>, src: &Array2<Real>) -> Result<()> {
    let (src_rows, src_cols) = src.dim();
    let (dst_rows, dst_cols) = dst.dim();
    if dst_rows < src_rows || dst_cols < src_cols {
        return Err(Error::InvalidInput(
            "DORM2L: cannot write submatrix back to C".to_string(),
        ));
    }
    for i in 0..src_rows {
        for j in 0..src_cols {
            dst[[i, j]] = src[[i, j]];
        }
    }
    Ok(())
}

#[allow(clippy::many_single_char_names)]
pub(crate) fn dorm2l(
    side: char,
    trans: char,
    m: usize,
    n: usize,
    k: usize,
    a: &Array2<Real>,
    tau: &[Real],
    c: &mut Array2<Real>,
    work: &mut [Real],
) -> Result<()> {
    let left = lsame(side, 'L');
    let notran = lsame(trans, 'N');

    let nq = if left { m } else { n };

    let mut info = 0;
    if !left && !lsame(side, 'R') {
        info = 1;
    } else if !notran && !lsame(trans, 'T') {
        info = 2;
    } else if k > nq {
        info = 5;
    } else if a.nrows() < nq.max(1) {
        info = 7;
    } else if c.nrows() < m.max(1) {
        info = 10;
    }
    if info != 0 {
        return Err(xerbla("DORM2L", info));
    }

    if c.ncols() < n {
        return Err(Error::InvalidInput(
            "DORM2L: C dimensions are too small".to_string(),
        ));
    }

    if m == 0 || n == 0 || k == 0 {
        return Ok(());
    }

    if tau.len() < k {
        return Err(Error::InvalidInput(format!(
            "DORM2L: TAU length {0} is less than required {1}",
            tau.len(),
            k
        )));
    }
    if a.ncols() < k {
        return Err(Error::InvalidInput(
            "DORM2L: A has too few columns for K".to_string(),
        ));
    }

    let max_work = if left { n } else { m };
    if work.len() < max_work {
        return Err(Error::InvalidInput(format!(
            "DORM2L: WORK length {0} is less than required {1}",
            work.len(),
            max_work,
        )));
    }

    let forward = (left && notran) || (!left && !notran);
    if forward {
        for i in 1..=k {
            let mi = if left { m - k + i } else { m };
            let ni = if left { n } else { n - k + i };

            let lastv = if left { mi } else { ni };
            let mut v = vec![ZERO; lastv.max(1)];
            for row in 0..lastv {
                v[row] = a[[row, i - 1]];
            }
            v[lastv - 1] = ONE;
            let tau_i = tau[i - 1];

            if mi == m && ni == n {
                dlarf1l(side, mi, ni, &v, 1, tau_i, c, work)?;
            } else {
                let mut c_sub = copy_top_left(c, mi, ni)?;
                dlarf1l(side, mi, ni, &v, 1, tau_i, &mut c_sub, work)?;
                write_top_left(c, &c_sub)?;
            }
        }
    } else {
        for i in (1..=k).rev() {
            let mi = if left { m - k + i } else { m };
            let ni = if left { n } else { n - k + i };

            let lastv = if left { mi } else { ni };
            let mut v = vec![ZERO; lastv.max(1)];
            for row in 0..lastv {
                v[row] = a[[row, i - 1]];
            }
            v[lastv - 1] = ONE;
            let tau_i = tau[i - 1];

            if mi == m && ni == n {
                dlarf1l(side, mi, ni, &v, 1, tau_i, c, work)?;
            } else {
                let mut c_sub = copy_top_left(c, mi, ni)?;
                dlarf1l(side, mi, ni, &v, 1, tau_i, &mut c_sub, work)?;
                write_top_left(c, &c_sub)?;
            }
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    fn assert_close(lhs: &Array2<Real>, rhs: &Array2<Real>, tol: Real) {
        assert_eq!(lhs.dim(), rhs.dim());
        for (l, r) in lhs.iter().zip(rhs.iter()) {
            assert!((l - r).abs() <= tol, "lhs={l}, rhs={r}");
        }
    }

    fn identity(n: usize) -> Array2<Real> {
        let mut out = Array2::zeros((n, n));
        for i in 0..n {
            out[[i, i]] = ONE;
        }
        out
    }

    fn householder_from_a(
        side: char,
        m: usize,
        n: usize,
        k: usize,
        idx: usize,
        a: &Array2<Real>,
        tau: &[Real],
    ) -> Array2<Real> {
        let nq = if lsame(side, 'L') { m } else { n };
        let len = if lsame(side, 'L') {
            m - k + idx
        } else {
            n - k + idx
        };

        let mut v = vec![ZERO; nq];
        for row in 0..len {
            v[row] = a[[row, idx - 1]];
        }
        v[len - 1] = ONE;

        let mut h = identity(nq);
        let tau_i = tau[idx - 1];
        for i in 0..nq {
            for j in 0..nq {
                h[[i, j]] -= tau_i * v[i] * v[j];
            }
        }
        h
    }

    fn expected_c(
        side: char,
        trans: char,
        m: usize,
        n: usize,
        k: usize,
        a: &Array2<Real>,
        tau: &[Real],
        c: &Array2<Real>,
    ) -> Array2<Real> {
        let left = lsame(side, 'L');
        let notran = lsame(trans, 'N');
        let forward = (left && notran) || (!left && !notran);

        let mut result = c.clone();
        if forward {
            for i in 1..=k {
                let h = householder_from_a(side, m, n, k, i, a, tau);
                result = if left { h.dot(&result) } else { result.dot(&h) };
            }
        } else {
            for i in (1..=k).rev() {
                let h = householder_from_a(side, m, n, k, i, a, tau);
                result = if left { h.dot(&result) } else { result.dot(&h) };
            }
        }
        result
    }

    #[test]
    fn dorm2l_left_no_transpose_matches_explicit_reflectors() {
        let m = 4usize;
        let n = 3usize;
        let k = 2usize;
        let a = array![[0.2, 0.9], [0.4, -0.1], [0.3, 0.7], [0.6, 0.2]];
        let tau = [0.5, 0.75];
        let mut c = array![
            [1.0, 2.0, 3.0],
            [4.0, 5.0, 6.0],
            [7.0, 8.0, 9.0],
            [2.0, 1.0, 0.5]
        ];
        let expected = expected_c('L', 'N', m, n, k, &a, &tau, &c);
        let mut work = vec![ZERO; n];

        dorm2l('L', 'N', m, n, k, &a, &tau, &mut c, &mut work).unwrap();

        assert_close(&c, &expected, 1e-12);
    }

    #[test]
    fn dorm2l_left_transpose_matches_explicit_reflectors() {
        let m = 4usize;
        let n = 3usize;
        let k = 2usize;
        let a = array![[0.2, 0.9], [0.4, -0.1], [0.3, 0.7], [0.6, 0.2]];
        let tau = [0.5, 0.75];
        let mut c = array![
            [1.0, 2.0, 3.0],
            [4.0, 5.0, 6.0],
            [7.0, 8.0, 9.0],
            [2.0, 1.0, 0.5]
        ];
        let expected = expected_c('L', 'T', m, n, k, &a, &tau, &c);
        let mut work = vec![ZERO; n];

        dorm2l('L', 'T', m, n, k, &a, &tau, &mut c, &mut work).unwrap();

        assert_close(&c, &expected, 1e-12);
    }

    #[test]
    fn dorm2l_right_no_transpose_matches_explicit_reflectors() {
        let m = 3usize;
        let n = 5usize;
        let k = 2usize;
        let a = array![
            [0.15, 1.1],
            [0.35, -0.25],
            [0.55, 0.4],
            [0.75, -0.8],
            [0.95, 0.2]
        ];
        let tau = [0.45, 0.65];
        let mut c = array![
            [1.0, 2.0, 3.0, 4.0, 5.0],
            [6.0, 7.0, 8.0, 9.0, 0.5],
            [0.2, 0.4, 0.6, 0.8, 1.0]
        ];
        let expected = expected_c('R', 'N', m, n, k, &a, &tau, &c);
        let mut work = vec![ZERO; m];

        dorm2l('R', 'N', m, n, k, &a, &tau, &mut c, &mut work).unwrap();

        assert_close(&c, &expected, 1e-12);
    }

    #[test]
    fn dorm2l_right_transpose_matches_explicit_reflectors() {
        let m = 3usize;
        let n = 5usize;
        let k = 2usize;
        let a = array![
            [0.15, 1.1],
            [0.35, -0.25],
            [0.55, 0.4],
            [0.75, -0.8],
            [0.95, 0.2]
        ];
        let tau = [0.45, 0.65];
        let mut c = array![
            [1.0, 2.0, 3.0, 4.0, 5.0],
            [6.0, 7.0, 8.0, 9.0, 0.5],
            [0.2, 0.4, 0.6, 0.8, 1.0]
        ];
        let expected = expected_c('R', 'T', m, n, k, &a, &tau, &c);
        let mut work = vec![ZERO; m];

        dorm2l('R', 'T', m, n, k, &a, &tau, &mut c, &mut work).unwrap();

        assert_close(&c, &expected, 1e-12);
    }
}
