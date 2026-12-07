//! DORM2R: multiply by an orthogonal matrix from a QR factorization.
//!
//! Translated from LAPACK's `dorm2r.f`.

use crate::{Error, Real, Result};
use ndarray::{s, ArrayView2, ArrayViewMut2};

use super::dlarf1f::dlarf1f_view;
use super::support::{lsame, xerbla};

fn reflector_vector(
    a: &ArrayView2<'_, Real>,
    start: usize,
    col: usize,
    len: usize,
) -> Result<Vec<Real>> {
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
pub(crate) fn dorm2r_view(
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
            let v = reflector_vector(&a, index, index, mi)?;
            dlarf1f_view(
                side,
                mi,
                n,
                &v,
                1,
                tau[index],
                c.slice_mut(s![index..m, 0..n]),
                work,
            )?;
        } else {
            let ni = n - index;
            let v = reflector_vector(&a, index, index, ni)?;
            dlarf1f_view(
                side,
                m,
                ni,
                &v,
                1,
                tau[index],
                c.slice_mut(s![0..m, index..n]),
                work,
            )?;
        }

        if i_step > 0 {
            i += 1;
        } else {
            i -= 1;
        }
    }

    Ok(())
}
