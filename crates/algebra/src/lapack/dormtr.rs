//! DORMTR: multiply a matrix by an orthogonal matrix from symmetric reduction.
//!
//! Translated from LAPACK's `dormtr.f`.

use crate::{Error, Real, Result};
use ndarray::{s, Array2};

use super::dormql::{dormql_with_scratch, DormqlScratch};
use super::dormqr::{dormqr_with_scratch, DormqrScratch};
use super::ilaenv::ilaenv;
use super::support::{lsame, xerbla};

pub(crate) struct DormtrScratch {
    dormql: DormqlScratch,
    dormqr: DormqrScratch,
}

impl DormtrScratch {
    pub(crate) fn new() -> Self {
        Self {
            dormql: DormqlScratch::new(),
            dormqr: DormqrScratch::new(),
        }
    }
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

        dormql_with_scratch(
            side,
            trans,
            mi,
            ni,
            k,
            a.slice(s![0..k, 1..nq]),
            tau,
            c.slice_mut(s![0..mi, 0..ni]),
            work,
            &mut scratch.dormql,
        )?;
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

        dormqr_with_scratch(
            side,
            trans,
            mi,
            ni,
            k,
            a.slice(s![1..nq, 0..k]),
            tau,
            c.slice_mut(s![i1..(i1 + mi), i2..(i2 + ni)]),
            work,
            &mut scratch.dormqr,
        )?;
    }

    if !work.is_empty() {
        work[0] = (nw.saturating_mul(nb)) as Real;
    }

    Ok(())
}
