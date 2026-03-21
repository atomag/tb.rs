use crate::{Error, Real, Result};
use ndarray::{s, ArrayView2, ArrayViewMut2};

use super::{dlarfb, dlarft, dorm2r};

fn dormqr_left(
    trans: char,
    a: ArrayView2<'_, Real>,
    tau: &[Real],
    mut c: ArrayViewMut2<'_, Real>,
) -> Result<()> {
    if a.ncols() < tau.len() {
        return Err(Error::InvalidInput(
            "DORMQR: reflector block has fewer columns than tau entries".to_string(),
        ));
    }
    if c.nrows() != a.nrows() {
        return Err(Error::InvalidInput(
            "DORMQR: left application requires matching row counts".to_string(),
        ));
    }
    if tau.is_empty() || c.nrows() == 0 || c.ncols() == 0 {
        return Ok(());
    }

    if tau.len() == 1 {
        return dorm2r::dorm2r('L', trans, a, tau, c);
    }

    let nb = 16usize;
    if nb >= tau.len() {
        return dorm2r::dorm2r('L', trans, a, tau, c);
    }

    let apply_transpose = trans.eq_ignore_ascii_case(&'T');
    let mut end = tau.len();
    while end > 0 {
        let start = end.saturating_sub(nb);
        let v = a.slice(s![start.., start..end]);
        let t = dlarft::dlarft_forward_columnwise(v, &tau[start..end])?;
        let c_block = c.slice_mut(s![start.., ..]);
        let dlarfb_trans = if apply_transpose { 'N' } else { 'T' };
        dlarfb::dlarfb_left_forward_columnwise(dlarfb_trans, v, &t, c_block)?;
        end = start;
    }

    Ok(())
}

pub(crate) fn dormqr_left_no_trans(
    a: ArrayView2<'_, Real>,
    tau: &[Real],
    c: ArrayViewMut2<'_, Real>,
) -> Result<()> {
    dormqr_left('N', a, tau, c)
}

pub(crate) fn dormqr(
    side: char,
    trans: char,
    a: ArrayView2<'_, Real>,
    tau: &[Real],
    c: ArrayViewMut2<'_, Real>,
) -> Result<()> {
    if !side.eq_ignore_ascii_case(&'L') {
        return dorm2r::dorm2r(side, trans, a, tau, c);
    }
    dormqr_left(trans, a, tau, c)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array2;

    #[test]
    fn test_dormqr_left_no_trans_matches_dorm2r_fallback() {
        let n = 20usize;
        let mut a = Array2::zeros((n, n));
        for i in 0..n {
            a[[i, i]] = 1.0;
            for j in (i + 1)..n {
                a[[j, i]] = (((i + 2) * (j + 3)) as Real).sin() * 0.02;
            }
        }
        let tau: Vec<Real> = (0..n).map(|i| 0.2 + 0.01 * i as Real).collect();
        let mut blocked = Array2::zeros((n, 3));
        for row in 0..n {
            for col in 0..3 {
                blocked[[row, col]] = (((row + 3) * (col + 5)) as Real * 0.13).cos();
            }
        }
        let mut fallback = blocked.clone();

        dormqr_left_no_trans(a.view(), &tau, blocked.view_mut()).unwrap();
        dorm2r::dorm2r('L', 'N', a.view(), &tau, fallback.view_mut()).unwrap();

        for row in 0..n {
            for col in 0..3 {
                assert!((blocked[[row, col]] - fallback[[row, col]]).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn test_dormqr_left_no_trans_matches_dorm2r_for_small_k() {
        let m = 12usize;
        let k = 11usize;
        let mut a = Array2::zeros((m, k));
        for i in 0..k {
            for row in i..m {
                a[[row, i]] = if row == i {
                    1.0
                } else {
                    (((row + 2) * (i + 3)) as Real * 0.17).sin() * 0.05
                };
            }
        }
        let tau: Vec<Real> = (0..k).map(|i| 0.15 + 0.02 * i as Real).collect();
        let mut blocked = Array2::zeros((m, 4));
        for row in 0..m {
            for col in 0..4 {
                blocked[[row, col]] = (((row + 5) * (col + 7)) as Real * 0.11).cos();
            }
        }
        let mut fallback = blocked.clone();

        dormqr_left_no_trans(a.view(), &tau, blocked.view_mut()).unwrap();
        dorm2r::dorm2r('L', 'N', a.view(), &tau, fallback.view_mut()).unwrap();

        for row in 0..m {
            for col in 0..4 {
                assert!((blocked[[row, col]] - fallback[[row, col]]).abs() < 1e-12);
            }
        }
    }
}
