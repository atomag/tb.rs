//! DORM2L: multiply a matrix by orthogonal reflectors from an unblocked QL factorization.
//!
//! Translated from LAPACK's `dorm2l.f`.

use crate::{Error, Real, Result};
use ndarray::{s, ArrayView2, ArrayViewMut2};

use super::dlarf1l::dlarf1l_view;
use super::support::{lsame, xerbla};

const ZERO: Real = 0.0;
const ONE: Real = 1.0;

#[allow(clippy::many_single_char_names)]
pub(crate) fn dorm2l_view(
    side: char,
    trans: char,
    m: usize,
    n: usize,
    k: usize,
    a: ArrayView2<'_, Real>,
    tau: &[Real],
    mut c: ArrayViewMut2<'_, Real>,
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

    let mut v = vec![ZERO; nq.max(1)];
    let forward = (left && notran) || (!left && !notran);
    if forward {
        for i in 1..=k {
            let mi = if left { m - k + i } else { m };
            let ni = if left { n } else { n - k + i };

            let lastv = if left { mi } else { ni };
            for row in 0..lastv {
                v[row] = a[[row, i - 1]];
            }
            v[lastv - 1] = ONE;
            let tau_i = tau[i - 1];

            dlarf1l_view(
                side,
                mi,
                ni,
                &v[..lastv],
                1,
                tau_i,
                c.slice_mut(s![0..mi, 0..ni]),
                work,
            )?;
        }
    } else {
        for i in (1..=k).rev() {
            let mi = if left { m - k + i } else { m };
            let ni = if left { n } else { n - k + i };

            let lastv = if left { mi } else { ni };
            for row in 0..lastv {
                v[row] = a[[row, i - 1]];
            }
            v[lastv - 1] = ONE;
            let tau_i = tau[i - 1];

            dlarf1l_view(
                side,
                mi,
                ni,
                &v[..lastv],
                1,
                tau_i,
                c.slice_mut(s![0..mi, 0..ni]),
                work,
            )?;
        }
    }

    Ok(())
}
