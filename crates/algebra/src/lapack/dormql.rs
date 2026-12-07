//! DORMQL: multiply a matrix by an orthogonal matrix from a QL factorization.
//!
//! Translated from LAPACK's `dormql.f`.

use crate::{Error, Real, Result};
use ndarray::{s, Array2, ArrayView2, ArrayViewMut2};

use super::dlarfb::dlarfb_parallel_view;
use super::dlarft::dlarft_view;
use super::dorm2l::dorm2l_view;
use super::ilaenv::ilaenv;
use super::support::{lsame, xerbla};

const NBMAX: usize = 64;
const LDT: usize = NBMAX + 1;
const TSIZE: usize = LDT * NBMAX;

pub(crate) struct DormqlScratch {
    t: Array2<Real>,
    work_matrix: Array2<Real>,
}

impl DormqlScratch {
    pub(crate) fn new() -> Self {
        Self {
            t: Array2::zeros((0, 0)),
            work_matrix: Array2::zeros((0, 0)),
        }
    }
}

#[allow(clippy::many_single_char_names)]
pub(crate) fn dormql_with_scratch(
    side: char,
    trans: char,
    m: usize,
    n: usize,
    k: usize,
    a: ArrayView2<'_, Real>,
    tau: &[Real],
    mut c: ArrayViewMut2<'_, Real>,
    work: &mut [Real],
    scratch: &mut DormqlScratch,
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
        return Err(xerbla("DORMQL", info));
    }

    // Preserve LAPACK behavior: return for trivial M,N even when K > 0.
    if m == 0 || n == 0 {
        if !work.is_empty() {
            work[0] = 1.0;
        }
        return Ok(());
    }

    if a.ncols() < k {
        return Err(Error::InvalidInput(
            "DORMQL: A has fewer columns than K".to_string(),
        ));
    }
    if c.ncols() < n {
        return Err(Error::InvalidInput(
            "DORMQL: C has fewer columns than N".to_string(),
        ));
    }
    if tau.len() < k {
        return Err(Error::InvalidInput(format!(
            "DORMQL: TAU length {0} is less than required {1}",
            tau.len(),
            k
        )));
    }

    let mut nb = NBMAX.min(ilaenv(
        1,
        "DORMQL",
        &format!("{side}{trans}"),
        m as i32,
        n as i32,
        k as i32,
        -1,
    ) as usize);
    let lworkopt = nw.saturating_mul(nb) + TSIZE;
    let mut nbmin = 2usize;
    if nb > 1 && nb < k {
        if work.len() < lworkopt {
            if work.len() > TSIZE {
                nb = (work.len() - TSIZE) / nw;
            } else {
                nb = 0;
            }
            nbmin = nbmin.max(ilaenv(
                2,
                "DORMQL",
                &format!("{side}{trans}"),
                m as i32,
                n as i32,
                k as i32,
                -1,
            ) as usize);
        }
    }

    if !work.is_empty() {
        work[0] = lworkopt as Real;
    }

    if nb < nbmin || nb >= k {
        return dorm2l_view(side, trans, m, n, k, a, tau, c, work);
    }

    let i3 = if (left && notran) || (!left && !notran) {
        nb as isize
    } else {
        -(nb as isize)
    };

    let (i1, i2) = if (left && notran) || (!left && !notran) {
        (0usize, k - 1)
    } else {
        (((k - 1) / nb) * nb, 0usize)
    };

    let mut i = i1 as isize;
    let i2_i = i2 as isize;

    while if i3 > 0 { i <= i2_i } else { i >= i2_i } {
        let i0 = i as usize;
        let ib = std::cmp::min(nb, k - i0);

        let nq_block = nq - k + i0 + ib;
        ensure_matrix(&mut scratch.t, LDT, ib);
        scratch.t.fill(0.0);
        let a_block_for_t = a.slice(s![0..nq_block, i0..(i0 + ib)]);
        dlarft_view(
            'B',
            'C',
            nq_block,
            ib,
            a_block_for_t,
            &tau[i0..(i0 + ib)],
            &mut scratch.t,
        )?;

        let (mi, ni) = if left {
            (m - k + i0 + ib, n)
        } else {
            (m, n - k + i0 + ib)
        };

        ensure_matrix(&mut scratch.work_matrix, nw, ib);
        let a_block = a.slice(s![0..nq_block, i0..(i0 + ib)]);
        dlarfb_parallel_view(
            side,
            trans,
            'B',
            'C',
            mi,
            ni,
            ib,
            a_block,
            scratch.t.view(),
            c.slice_mut(s![0..mi, 0..ni]),
            scratch.work_matrix.view_mut(),
        )?;

        if i3 > 0 {
            i += i3;
        } else {
            i -= i3.abs();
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
