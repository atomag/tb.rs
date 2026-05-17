//! DORM2R: multiply by an orthogonal matrix from a QR factorization.
//!
//! Translated from LAPACK's `dorm2r.f`.

use crate::{Error, Real, Result};
use ndarray::Array2;

use super::dlarf1f::dlarf1f;
use super::support::{lsame, xerbla};

fn copy_submatrix(
    src: &Array2<Real>,
    row_start: usize,
    col_start: usize,
    rows: usize,
    cols: usize,
) -> Array2<Real> {
    let mut out = Array2::zeros((rows, cols));
    for row in 0..rows {
        for col in 0..cols {
            out[[row, col]] = src[[row_start + row, col_start + col]];
        }
    }
    out
}

fn write_submatrix(
    dst: &mut Array2<Real>,
    row_start: usize,
    col_start: usize,
    block: &Array2<Real>,
) {
    for row in 0..block.nrows() {
        for col in 0..block.ncols() {
            dst[[row_start + row, col_start + col]] = block[[row, col]];
        }
    }
}

fn reflector_vector(a: &Array2<Real>, start: usize, col: usize, len: usize) -> Result<Vec<Real>> {
    if col >= a.ncols() {
        return Err(Error::InvalidInput(
            "DORM2R: A matrix does not contain the requested reflector column".to_string(),
        ));
    }
    if start > a.nrows() || start.checked_add(len).is_none() || start + len > a.nrows() {
        return Err(Error::InvalidInput(
            "DORM2R: A matrix does not contain the requested reflector vector".to_string(),
        ));
    }

    let mut v = Vec::with_capacity(len);
    for row in 0..len {
        v.push(a[[start + row, col]]);
    }
    Ok(v)
}

#[allow(clippy::many_single_char_names)]
pub(crate) fn dorm2r(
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

    let mut info = 0i32;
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
        return Err(xerbla("DORM2R", info));
    }

    if m == 0 || n == 0 || k == 0 {
        return Ok(());
    }

    if a.ncols() < k {
        return Err(Error::InvalidInput(
            "DORM2R: A matrix has fewer columns than K".to_string(),
        ));
    }
    if c.ncols() < n {
        return Err(Error::InvalidInput(
            "DORM2R: C matrix has fewer columns than N".to_string(),
        ));
    }
    if tau.len() < k {
        return Err(Error::InvalidInput(format!(
            "DORM2R: TAU length {0} is less than required {1}",
            tau.len(),
            k
        )));
    }

    let min_work = if left { n } else { m };
    if work.len() < min_work {
        return Err(Error::InvalidInput(format!(
            "DORM2R: WORK length {0} is less than required {1}",
            work.len(),
            min_work
        )));
    }

    let (i_start, i_end_inclusive, i_step) = if (left && !notran) || (!left && notran) {
        (0usize, k - 1, 1isize)
    } else {
        (k - 1, 0usize, -1isize)
    };

    let mut i = i_start as isize;
    while if i_step > 0 {
        i <= i_end_inclusive as isize
    } else {
        i >= i_end_inclusive as isize
    } {
        let index = i as usize;
        if left {
            let mi = m - index;
            let mut block = copy_submatrix(c, index, 0, mi, n);
            let v = reflector_vector(a, index, index, mi)?;
            dlarf1f(side, mi, n, &v, 1, tau[index], &mut block, work)?;
            write_submatrix(c, index, 0, &block);
        } else {
            let ni = n - index;
            let mut block = copy_submatrix(c, 0, index, m, ni);
            let v = reflector_vector(a, index, index, ni)?;
            dlarf1f(side, m, ni, &v, 1, tau[index], &mut block, work)?;
            write_submatrix(c, 0, index, &block);
        }

        if i_step > 0 {
            i += 1;
        } else {
            i -= 1;
        }
    }

    Ok(())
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
        for row in 0..m {
            for kk in 0..k {
                let value = left[[row, kk]];
                for col in 0..n {
                    out[[row, col]] += value * right[[kk, col]];
                }
            }
        }
        out
    }

    fn transpose(a: &Array2<Real>) -> Array2<Real> {
        let (m, n) = a.dim();
        let mut t = Array2::zeros((n, m));
        for row in 0..m {
            for col in 0..n {
                t[[col, row]] = a[[row, col]];
            }
        }
        t
    }

    fn apply_reflector_h(
        order: usize,
        reflector: usize,
        tau: Real,
        a: &Array2<Real>,
    ) -> Array2<Real> {
        let mut h = Array2::from_shape_fn((order, order), |(r, c)| if r == c { 1.0 } else { 0.0 });
        if tau == 0.0 {
            return h;
        }

        let mut v = vec![0.0; order];
        v[reflector] = 1.0;
        for row in (reflector + 1)..order {
            v[row] = a[[row, reflector]];
        }

        for row in 0..order {
            for col in 0..order {
                h[[row, col]] -= tau * v[row] * v[col];
            }
        }

        h
    }

    fn build_q(order: usize, a: &Array2<Real>, tau: &[Real], k: usize) -> Array2<Real> {
        let mut q = Array2::from_shape_fn(
            (order, order),
            |(row, col)| if row == col { 1.0 } else { 0.0 },
        );

        for i in 0..k {
            let h = apply_reflector_h(order, i, tau[i], a);
            q = matmul(&q, &h);
        }
        q
    }

    fn assert_close(actual: &Array2<Real>, expected: &Array2<Real>, tol: Real) {
        assert_eq!(actual.dim(), expected.dim());
        for (lhs, rhs) in actual.iter().zip(expected.iter()) {
            assert!(
                (lhs - rhs).abs() < tol,
                "lhs={lhs}, rhs={rhs}, diff={}",
                (lhs - rhs).abs()
            );
        }
    }

    #[test]
    fn dorm2r_left_no_transpose_matches_explicit_reflectors() {
        let c = array![
            [1.0, 0.5, -0.75],
            [2.0, -1.0, 0.25],
            [3.0, 2.5, 1.0],
            [4.0, -0.5, -2.0],
        ];
        let a = array![[0.8, 0.2], [2.0, -0.6], [3.0, 0.4], [4.0, -0.7],];
        let tau = [0.3, 0.7];

        let q = build_q(c.nrows(), &a, &tau, 2);
        let expected = matmul(&q, &c);
        let mut actual = c.clone();
        dorm2r(
            'L',
            'N',
            c.nrows(),
            c.ncols(),
            2,
            &a,
            &tau,
            &mut actual,
            &mut vec![0.0; c.ncols()],
        )
        .unwrap();

        assert_close(&actual, &expected, 1.0e-12);
    }

    #[test]
    fn dorm2r_left_transpose_matches_explicit_reflectors() {
        let c = array![
            [1.0, 0.5, -0.75],
            [2.0, -1.0, 0.25],
            [3.0, 2.5, 1.0],
            [4.0, -0.5, -2.0],
        ];
        let a = array![[0.8, 0.2], [2.0, -0.6], [3.0, 0.4], [4.0, -0.7],];
        let tau = [0.3, 0.7];

        let q = build_q(c.nrows(), &a, &tau, 2);
        let expected = matmul(&transpose(&q), &c);
        let mut actual = c.clone();
        dorm2r(
            'L',
            'T',
            c.nrows(),
            c.ncols(),
            2,
            &a,
            &tau,
            &mut actual,
            &mut vec![0.0; c.ncols()],
        )
        .unwrap();

        assert_close(&actual, &expected, 1.0e-12);
    }

    #[test]
    fn dorm2r_right_no_transpose_matches_explicit_reflectors() {
        let c = array![
            [1.0, 0.5, -0.75, 1.5, -1.0],
            [2.0, -1.0, 0.25, 0.4, 2.0],
            [3.0, 2.5, 1.0, -0.5, -2.0],
        ];
        let a = array![
            [0.8, -0.1],
            [-2.0, 0.3],
            [3.0, 0.4],
            [-1.0, -0.7],
            [0.6, 0.9],
        ];
        let tau = [0.2, 0.55];

        let q = build_q(c.ncols(), &a, &tau, 2);
        let expected = matmul(&c, &q);
        let mut actual = c.clone();
        dorm2r(
            'R',
            'N',
            c.nrows(),
            c.ncols(),
            2,
            &a,
            &tau,
            &mut actual,
            &mut vec![0.0; c.nrows()],
        )
        .unwrap();

        assert_close(&actual, &expected, 1.0e-12);
    }

    #[test]
    fn dorm2r_right_transpose_matches_explicit_reflectors() {
        let c = array![
            [1.0, 0.5, -0.75, 1.5, -1.0],
            [2.0, -1.0, 0.25, 0.4, 2.0],
            [3.0, 2.5, 1.0, -0.5, -2.0],
        ];
        let a = array![
            [0.8, -0.1],
            [-2.0, 0.3],
            [3.0, 0.4],
            [-1.0, -0.7],
            [0.6, 0.9],
        ];
        let tau = [0.2, 0.55];

        let q = build_q(c.ncols(), &a, &tau, 2);
        let expected = matmul(&c, &transpose(&q));
        let mut actual = c.clone();
        dorm2r(
            'R',
            'T',
            c.nrows(),
            c.ncols(),
            2,
            &a,
            &tau,
            &mut actual,
            &mut vec![0.0; c.nrows()],
        )
        .unwrap();

        assert_close(&actual, &expected, 1.0e-12);
    }
}
