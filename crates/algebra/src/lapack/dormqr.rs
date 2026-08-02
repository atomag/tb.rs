//! DORMQR: multiply a matrix by an orthogonal matrix from a QR factorization.
//!
//! Translated from LAPACK's `dormqr.f`.

use crate::{Error, Real, Result};
use ndarray::{s, Array2, ArrayView2, ArrayViewMut2};

use super::dlarfb::dlarfb_parallel_view;
use super::dlarft::dlarft_view;
use super::dorm2r::dorm2r_view;
use super::ilaenv::ilaenv;
use super::support::{lsame, xerbla};

const NBMAX: usize = 64;
const LDT: usize = NBMAX + 1;
const TSIZE: usize = LDT * NBMAX;

pub(crate) struct DormqrScratch {
    t: Array2<Real>,
    work_matrix: Array2<Real>,
}

impl DormqrScratch {
    pub(crate) fn new() -> Self {
        Self {
            t: Array2::zeros((0, 0)),
            work_matrix: Array2::zeros((0, 0)),
        }
    }
}

#[allow(clippy::many_single_char_names)]
#[cfg(test)]
pub(crate) fn dormqr(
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
    let mut scratch = DormqrScratch::new();
    dormqr_with_scratch(
        side,
        trans,
        m,
        n,
        k,
        a.view(),
        tau,
        c.view_mut(),
        work,
        &mut scratch,
    )
}

#[allow(clippy::many_single_char_names)]
pub(crate) fn dormqr_with_scratch(
    side: char,
    trans: char,
    m: usize,
    n: usize,
    k: usize,
    a: ArrayView2<'_, Real>,
    tau: &[Real],
    mut c: ArrayViewMut2<'_, Real>,
    work: &mut [Real],
    scratch: &mut DormqrScratch,
) -> Result<()> {
    let left = lsame(side, 'L');
    let notran = lsame(trans, 'N');
    let nq = if left { m } else { n };
    let nw = if left { n.max(1) } else { m.max(1) };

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
    } else if work.len() < nw {
        info = 12;
    }
    if info != 0 {
        return Err(xerbla("DORMQR", info));
    }

    if m == 0 || n == 0 || k == 0 {
        if !work.is_empty() {
            work[0] = 1.0;
        }
        return Ok(());
    }

    if a.ncols() < k.max(1) {
        return Err(Error::InvalidInput(
            "DORMQR: A has fewer columns than K".to_string(),
        ));
    }
    if c.ncols() < n {
        return Err(Error::InvalidInput(
            "DORMQR: C has fewer columns than N".to_string(),
        ));
    }
    if tau.len() < k {
        return Err(Error::InvalidInput(format!(
            "DORMQR: TAU length {0} is less than required {1}",
            tau.len(),
            k
        )));
    }

    let mut nb = NBMAX.min(ilaenv(
        1,
        "DORMQR",
        &format!("{side}{trans}"),
        m as i32,
        n as i32,
        k as i32,
        -1,
    ) as usize);
    let lworkopt = nw * nb + TSIZE;
    let mut nbmin = 2usize;
    if nb > 1 && nb < k {
        if work.len() < lworkopt {
            if work.len() > TSIZE {
                nb = (work.len() - TSIZE) / nw;
            } else {
                nb = 0;
            }
            let crossover = ilaenv(
                2,
                "DORMQR",
                &format!("{side}{trans}"),
                m as i32,
                n as i32,
                k as i32,
                -1,
            ) as usize;
            nbmin = std::cmp::max(2, crossover);
        }
    }

    if !work.is_empty() {
        work[0] = lworkopt as Real;
    }

    if nb < nbmin || nb >= k {
        let min_work = if left { n } else { m };
        if work.len() < min_work {
            return Err(Error::InvalidInput(format!(
                "DORMQR: WORK length {} is less than required {}",
                work.len(),
                min_work
            )));
        }
        return dorm2r_view(side, trans, m, n, k, a, tau, c, work);
    }

    let i3: isize = if (left && !notran) || (!left && notran) {
        nb as isize
    } else {
        -(nb as isize)
    };

    let (i1, i2) = if (left && !notran) || (!left && notran) {
        (0usize, k - 1)
    } else {
        (((k - 1) / nb) * nb, 0usize)
    };

    let mut i = i1 as isize;
    let i2i = i2 as isize;
    while if i3 > 0 { i <= i2i } else { i >= i2i } {
        let i0 = i as usize;
        let ib = std::cmp::min(nb, k - i0);

        ensure_matrix(&mut scratch.t, LDT, ib);
        scratch.t.fill(0.0);
        let a_block_for_t = a.slice(s![i0..nq, i0..(i0 + ib)]);
        dlarft_view(
            'F',
            'C',
            nq - i0,
            ib,
            a_block_for_t,
            &tau[i0..(i0 + ib)],
            &mut scratch.t,
        )?;

        let (mi, ni, ic, jc) = if left {
            (m - i0, n, i0, 0usize)
        } else {
            (m, n - i0, 0usize, i0)
        };

        ensure_matrix(&mut scratch.work_matrix, nw, ib);
        let a_block = a.slice(s![i0..nq, i0..(i0 + ib)]);
        dlarfb_parallel_view(
            side,
            trans,
            'F',
            'C',
            mi,
            ni,
            ib,
            a_block,
            scratch.t.view(),
            c.slice_mut(s![ic..(ic + mi), jc..(jc + ni)]),
            scratch.work_matrix.view_mut(),
        )?;

        if i3 > 0 {
            i += i3;
        } else {
            i -= -i3;
        }
    }

    if !work.is_empty() {
        work[0] = lworkopt as Real;
    }
    Ok(())
}

fn ensure_matrix(matrix: &mut Array2<Real>, rows: usize, cols: usize) {
    if matrix.dim() != (rows, cols) {
        *matrix = Array2::zeros((rows, cols));
    }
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
        let mut out = Array2::zeros((n, m));
        for row in 0..m {
            for col in 0..n {
                out[[col, row]] = a[[row, col]];
            }
        }
        out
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

    fn assert_matrix_close(lhs: &Array2<Real>, rhs: &Array2<Real>, tol: Real) {
        assert_eq!(lhs.dim(), rhs.dim());
        for (l, r) in lhs.iter().zip(rhs.iter()) {
            assert!(
                (l - r).abs() <= tol,
                "lhs={l}, rhs={r}, diff={}",
                (l - r).abs()
            );
        }
    }

    #[test]
    fn dormqr_left_no_transpose_matches_explicit_reflectors() {
        let c = array![[1.0, 0.5], [2.0, -1.0], [3.0, 2.5], [4.0, -0.5],];
        let a = array![[0.8, 0.2], [2.0, -0.6], [3.0, 0.4], [4.0, -0.7]];
        let tau = [0.3, 0.7];

        let q = build_q(c.nrows(), &a, &tau, 2);
        let expected = matmul(&q, &c);
        let mut actual = c.clone();
        dormqr(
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
        assert_matrix_close(&actual, &expected, 1.0e-12);
    }

    #[test]
    fn dormqr_left_transpose_matches_explicit_reflectors() {
        let c = array![[1.0, 0.5], [2.0, -1.0], [3.0, 2.5], [4.0, -0.5],];
        let a = array![[0.8, 0.2], [2.0, -0.6], [3.0, 0.4], [4.0, -0.7]];
        let tau = [0.3, 0.7];

        let q = build_q(c.nrows(), &a, &tau, 2);
        let expected = matmul(&transpose(&q), &c);
        let mut actual = c.clone();
        dormqr(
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
        assert_matrix_close(&actual, &expected, 1.0e-12);
    }

    #[test]
    fn dormqr_right_no_transpose_matches_explicit_reflectors() {
        let c = array![
            [1.0, 0.5, -0.75, 1.5],
            [2.0, -1.0, 0.25, 0.4],
            [3.0, 2.5, 1.0, -0.5],
        ];
        let a = array![[0.8, -0.1], [-2.0, 0.3], [3.0, 0.4], [0.6, 0.9],];
        let tau = [0.2, 0.55];

        let q = build_q(c.ncols(), &a, &tau, 2);
        let expected = matmul(&c, &q);
        let mut actual = c.clone();
        dormqr(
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
        assert_matrix_close(&actual, &expected, 1.0e-12);
    }

    #[test]
    fn dormqr_right_transpose_matches_explicit_reflectors() {
        let c = array![
            [1.0, 0.5, -0.75, 1.5],
            [2.0, -1.0, 0.25, 0.4],
            [3.0, 2.5, 1.0, -0.5],
        ];
        let a = array![[0.8, -0.1], [-2.0, 0.3], [3.0, 0.4], [0.6, 0.9],];
        let tau = [0.2, 0.55];

        let q = build_q(c.ncols(), &a, &tau, 2);
        let expected = matmul(&c, &transpose(&q));
        let mut actual = c.clone();
        dormqr(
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
        assert_matrix_close(&actual, &expected, 1.0e-12);
    }

    fn blocked_case_data() -> (Array2<Real>, Vec<Real>, Array2<Real>) {
        let order = 50usize;
        let k = 40usize;
        let mut a = Array2::zeros((order, k));
        for row in 0..order {
            for col in 0..k {
                let value =
                    ((row as Real + 1.0) * 0.011).sin() + ((col as Real + 1.0) * 0.017).cos();
                a[[row, col]] = if row == col { 1.0 } else { value * 0.1 };
            }
        }
        for row in 0..order {
            for col in 0..k {
                if row < col {
                    a[[row, col]] = 0.0;
                }
            }
        }
        let mut tau = Vec::with_capacity(k);
        for index in 0..k {
            tau.push(0.15 + 0.008 * index as Real);
        }

        let c = Array2::from_shape_fn((order, 16), |(r, c)| {
            (((r + 1) * 7 + (c + 2) * 13) as Real).sin() * 0.2 + (r as Real - c as Real) * 0.05
        });
        (a, tau, c)
    }

    #[test]
    fn dormqr_blocked_left_no_transpose_matches_explicit_product() {
        let (a, tau, c) = blocked_case_data();
        let k = 40usize;
        let q = build_q(a.nrows(), &a, &tau, k);
        let expected = matmul(&q, &c);

        let mut actual = c.clone();
        let mut work = vec![0.0; c.ncols() * 40 + 65 * 64];
        dormqr(
            'L',
            'N',
            a.nrows(),
            c.ncols(),
            k,
            &a,
            &tau,
            &mut actual,
            &mut work,
        )
        .unwrap();
        assert_matrix_close(&actual, &expected, 1.0e-10);
    }

    #[test]
    fn dormqr_invalid_side_is_rejected() {
        let c = array![[1.0, 0.5], [2.0, -1.0], [3.0, 2.5]];
        let a = Array2::zeros((3, 2));
        let tau = [0.0, 0.0];
        let err = dormqr(
            'X',
            'N',
            c.nrows(),
            c.ncols(),
            2,
            &a,
            &tau,
            &mut c.clone(),
            &mut vec![0.0; c.nrows().max(c.ncols())],
        )
        .unwrap_err();
        assert!(err.to_string().contains("parameter number  1"));
    }

    #[test]
    fn dormqr_invalid_trans_is_rejected() {
        let c = array![[1.0, 0.5], [2.0, -1.0], [3.0, 2.5]];
        let a = Array2::zeros((3, 2));
        let tau = [0.0, 0.0];
        let err = dormqr(
            'L',
            'X',
            c.nrows(),
            c.ncols(),
            2,
            &a,
            &tau,
            &mut c.clone(),
            &mut vec![0.0; c.nrows().max(c.ncols())],
        )
        .unwrap_err();
        assert!(err.to_string().contains("parameter number  2"));
    }

    #[test]
    fn dormqr_dimension_error_for_k_exceeding_order() {
        let c = Array2::zeros((2, 2));
        let a = Array2::zeros((2, 2));
        let tau = [0.0; 3];
        let err = dormqr(
            'L',
            'N',
            c.nrows(),
            c.ncols(),
            3,
            &a,
            &tau,
            &mut c.clone(),
            &mut vec![0.0; 2],
        )
        .unwrap_err();
        assert!(err.to_string().contains("parameter number  5"));
    }
}
