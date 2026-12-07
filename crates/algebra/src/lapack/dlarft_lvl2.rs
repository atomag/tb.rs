//! DLARFT_LVL2: level-2 triangular factor for a block reflector.
//!
//! Translated from LAPACK's `dlarft_lvl2.f`.

use crate::{Error, Real, Result};
use ndarray::{Array2, ArrayView2};

use super::support::{lsame, xerbla};

const ZERO: Real = 0.0;

#[allow(clippy::many_single_char_names)]
pub(crate) fn dlarft_lvl2_view(
    direct: char,
    storev: char,
    n: usize,
    k: usize,
    v: ArrayView2<'_, Real>,
    tau: &[Real],
    t: &mut Array2<Real>,
) -> Result<()> {
    let forward = lsame(direct, 'F');
    if !forward && !lsame(direct, 'B') {
        return Err(xerbla("DLARFT_LVL2", 1));
    }
    let colv = lsame(storev, 'C');
    if !colv && !lsame(storev, 'R') {
        return Err(xerbla("DLARFT_LVL2", 2));
    }
    if tau.len() < k {
        return Err(Error::InvalidInput(format!(
            "DLARFT_LVL2: TAU length {0} is less than required {1}",
            tau.len(),
            k
        )));
    }
    if t.nrows() < k || t.ncols() < k {
        return Err(Error::InvalidInput(
            "DLARFT_LVL2: T dimensions are too small".to_string(),
        ));
    }
    if colv {
        if v.nrows() < n || v.ncols() < k {
            return Err(Error::InvalidInput(
                "DLARFT_LVL2: V dimensions are too small for columnwise storage".to_string(),
            ));
        }
    } else if v.nrows() < k || v.ncols() < n {
        return Err(Error::InvalidInput(
            "DLARFT_LVL2: V dimensions are too small for rowwise storage".to_string(),
        ));
    }

    if n == 0 {
        return Ok(());
    }

    if forward {
        let mut prevlastv = n;
        for i in 1..=k {
            prevlastv = i.max(prevlastv);
            let i0 = i - 1;
            if tau[i0] == ZERO {
                for j in 1..=i {
                    t[[j - 1, i0]] = ZERO;
                }
            } else {
                let lastv;
                if colv {
                    lastv = last_nonzero_forward_col(n, i, &v);
                    for j in 1..i {
                        t[[j - 1, i0]] = -tau[i0] * v[[i0, j - 1]];
                    }
                    let jlim = lastv.min(prevlastv);
                    for jj in 0..i0 {
                        let mut sum = ZERO;
                        for row in i..jlim {
                            sum += v[[row, jj]] * v[[row, i0]];
                        }
                        t[[jj, i0]] += -tau[i0] * sum;
                    }
                } else {
                    lastv = last_nonzero_forward_row(n, i, &v);
                    for j in 1..i {
                        t[[j - 1, i0]] = -tau[i0] * v[[j - 1, i0]];
                    }
                    let jlim = lastv.min(prevlastv);
                    for jj in 0..i0 {
                        let mut sum = ZERO;
                        for col in i..jlim {
                            sum += v[[jj, col]] * v[[i0, col]];
                        }
                        t[[jj, i0]] += -tau[i0] * sum;
                    }
                }

                upper_no_trans_nonunit_mul(i0, t, i0);
                t[[i0, i0]] = tau[i0];
                if i > 1 {
                    prevlastv = prevlastv.max(lastv);
                } else {
                    prevlastv = lastv;
                }
            }
        }
    } else {
        let mut prevlastv = 1usize;
        for i in (1..=k).rev() {
            let i0 = i - 1;
            if tau[i0] == ZERO {
                for j in i..=k {
                    t[[j - 1, i0]] = ZERO;
                }
            } else {
                if i < k {
                    let lastv;
                    let implicit = n - k + i;
                    if colv {
                        lastv = first_nonzero_backward_col(i, &v);
                        for j in (i + 1)..=k {
                            t[[j - 1, i0]] = -tau[i0] * v[[implicit - 1, j - 1]];
                        }
                        let jstart = lastv.max(prevlastv);
                        for jj in i..k {
                            let mut sum = ZERO;
                            for row in (jstart - 1)..(implicit - 1) {
                                sum += v[[row, jj]] * v[[row, i0]];
                            }
                            t[[jj, i0]] += -tau[i0] * sum;
                        }
                    } else {
                        lastv = first_nonzero_backward_row(i, &v);
                        for j in (i + 1)..=k {
                            t[[j - 1, i0]] = -tau[i0] * v[[j - 1, implicit - 1]];
                        }
                        let jstart = lastv.max(prevlastv);
                        for jj in i..k {
                            let mut sum = ZERO;
                            for col in (jstart - 1)..(implicit - 1) {
                                sum += v[[jj, col]] * v[[i0, col]];
                            }
                            t[[jj, i0]] += -tau[i0] * sum;
                        }
                    }

                    lower_no_trans_nonunit_mul(i, k, t, i0);
                    if i > 1 {
                        prevlastv = prevlastv.min(lastv);
                    } else {
                        prevlastv = lastv;
                    }
                }
                t[[i0, i0]] = tau[i0];
            }
        }
    }

    Ok(())
}

fn last_nonzero_forward_col(n: usize, i: usize, v: &ArrayView2<'_, Real>) -> usize {
    for lastv in ((i + 1)..=n).rev() {
        if v[[lastv - 1, i - 1]] != ZERO {
            return lastv;
        }
    }
    i
}

fn last_nonzero_forward_row(n: usize, i: usize, v: &ArrayView2<'_, Real>) -> usize {
    for lastv in ((i + 1)..=n).rev() {
        if v[[i - 1, lastv - 1]] != ZERO {
            return lastv;
        }
    }
    i
}

fn first_nonzero_backward_col(i: usize, v: &ArrayView2<'_, Real>) -> usize {
    for lastv in 1..i {
        if v[[lastv - 1, i - 1]] != ZERO {
            return lastv;
        }
    }
    i
}

fn first_nonzero_backward_row(i: usize, v: &ArrayView2<'_, Real>) -> usize {
    for lastv in 1..i {
        if v[[i - 1, lastv - 1]] != ZERO {
            return lastv;
        }
    }
    i
}

fn upper_no_trans_nonunit_mul(n: usize, t: &mut Array2<Real>, col: usize) {
    if n == 0 {
        return;
    }
    let old = (0..n).map(|row| t[[row, col]]).collect::<Vec<_>>();
    for row in 0..n {
        let mut value = ZERO;
        for idx in row..n {
            value += t[[row, idx]] * old[idx];
        }
        t[[row, col]] = value;
    }
}

fn lower_no_trans_nonunit_mul(start: usize, k: usize, t: &mut Array2<Real>, col: usize) {
    let n = k - start;
    if n == 0 {
        return;
    }
    let old = (0..n).map(|row| t[[start + row, col]]).collect::<Vec<_>>();
    for row in 0..n {
        let mut value = ZERO;
        for idx in 0..=row {
            value += t[[start + row, start + idx]] * old[idx];
        }
        t[[start + row, col]] = value;
    }
}
