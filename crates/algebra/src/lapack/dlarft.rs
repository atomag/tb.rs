//! DLARFT: form the triangular factor of a block reflector.
//!
//! Translated from the entry-point control flow of LAPACK's `dlarft.f`.

use crate::{Error, Real, Result};
use ndarray::{Array2, ArrayView2};

#[cfg(test)]
use super::dlarft_lvl2::dlarft_lvl2;
use super::dlarft_lvl2::dlarft_lvl2_view;
use super::ilaenv::ilaenv;
use super::support::{lsame, xerbla};

/// Forms the triangular factor `T` of a real block reflector.
///
/// The `DORMQL`/`DORMQR` path currently calls this with `k <= 32`; upstream
/// `ILAENV(3, "DLARFT", ...)` returns 64, so the reference code enters
/// `DLARFT_LVL2`. The larger recursive branch remains intentionally explicit
/// instead of silently using a different algorithm.
#[cfg(test)]
pub(crate) fn dlarft(
    direct: char,
    storev: char,
    n: usize,
    k: usize,
    v: &Array2<Real>,
    tau: &[Real],
    t: &mut Array2<Real>,
) -> Result<()> {
    dlarft_view(direct, storev, n, k, v.view(), tau, t)
}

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

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn dlarft_base_case_sets_tau() {
        let v = array![[1.0]];
        let tau = [0.25];
        let mut t = Array2::zeros((1, 1));
        dlarft('F', 'C', 1, 1, &v, &tau, &mut t).unwrap();
        assert_eq!(t[[0, 0]], 0.25);
    }

    #[test]
    fn dlarft_uses_lvl2_crossover_path_for_dorm_blocks() {
        let n = 5;
        let k = 3;
        let v = array![
            [0.0, 0.0, 0.0],
            [0.2, 0.0, 0.0],
            [-0.3, 0.4, 0.0],
            [0.5, -0.2, 0.7],
            [0.1, 0.3, -0.4],
        ];
        let tau = [0.4, 0.6, 0.5];
        let mut actual = Array2::zeros((k, k));
        let mut expected = Array2::zeros((k, k));

        dlarft('F', 'C', n, k, &v, &tau, &mut actual).unwrap();
        dlarft_lvl2('F', 'C', n, k, &v, &tau, &mut expected).unwrap();

        assert_eq!(actual, expected);
    }
}
