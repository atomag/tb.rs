//! DLARFT: form the triangular factor of a block reflector.
//!
//! Translated from the entry-point control flow of LAPACK's `dlarft.f`.

use crate::{Error, Real, Result};
use ndarray::{Array2, ArrayView2};

use super::dlarft_lvl2::dlarft_lvl2_view;
use super::ilaenv::ilaenv;
use super::support::{lsame, xerbla};

pub(crate) fn dlarft_view(
    direct: char,
    storev: char,
    n: usize,
    k: usize,
    v: ArrayView2<'_, Real>,
    tau: &[Real],
    t: &mut Array2<Real>,
) -> Result<()> {
    if !lsame(direct, 'F') && !lsame(direct, 'B') {
        return Err(xerbla("DLARFT", 1));
    }
    if !lsame(storev, 'C') && !lsame(storev, 'R') {
        return Err(xerbla("DLARFT", 2));
    }
    if tau.len() < k {
        return Err(Error::InvalidInput(format!(
            "DLARFT: TAU length {0} is less than required {1}",
            tau.len(),
            k
        )));
    }
    if t.nrows() < k || t.ncols() < k {
        return Err(Error::InvalidInput(
            "DLARFT: T dimensions are too small".to_string(),
        ));
    }

    if n == 0 || k == 0 {
        return Ok(());
    }
    if n == 1 || k == 1 {
        t[[0, 0]] = tau[0];
        return Ok(());
    }

    let nx = ilaenv(
        3,
        "DLARFT",
        &format!("{direct}{storev}"),
        n as i32,
        k as i32,
        -1,
        -1,
    );
    if (k as i32) < nx {
        return dlarft_lvl2_view(direct, storev, n, k, v, tau, t);
    }

    Err(Error::InvalidInput(
        "DLARFT: recursive branch for K >= ILAENV crossover is not translated yet".to_string(),
    ))
}
