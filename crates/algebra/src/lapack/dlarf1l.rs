//! DLARF1L: apply an elementary reflector with implicit trailing one.
//!
//! Translated from LAPACK's `dlarf1l.f`.

use crate::{Error, Real, Result};
#[cfg(test)]
use ndarray::Array2;
use ndarray::ArrayViewMut2;

use super::iladlc::iladlc_view;
use super::iladlr::iladlr_view;
use super::support::{lsame, xerbla};

const ZERO: Real = 0.0;
const ONE: Real = 1.0;

fn required_length(n: usize, inc: isize) -> Result<usize> {
    if n == 0 {
        return Ok(1);
    }

    let inc_abs = if inc < 0 { -(inc as i128) } else { inc as i128 };
    let required = (n as i128 - 1)
        .checked_mul(inc_abs)
        .and_then(|value| value.checked_add(1))
        .ok_or_else(|| Error::InvalidInput("DLARF1L: vector length overflow".to_string()))?;
    usize::try_from(required).map_err(|_| {
        Error::InvalidInput("DLARF1L: required vector length does not fit in usize".to_string())
    })
}

fn v_index(position: usize, incv: isize) -> usize {
    if incv > 0 {
        position * incv as usize
    } else {
        position * (-incv) as usize
    }
}

/// Applies `H = I - tau * v * v**T`, where the last active element of `v` is
/// implicitly one and is not referenced from storage.
#[allow(clippy::many_single_char_names)]
#[cfg(test)]
pub(crate) fn dlarf1l(
    side: char,
    m: usize,
    n: usize,
    v: &[Real],
    incv: isize,
    tau: Real,
    c: &mut Array2<Real>,
    work: &mut [Real],
) -> Result<()> {
    dlarf1l_view(side, m, n, v, incv, tau, c.view_mut(), work)
}

#[allow(clippy::many_single_char_names)]
pub(crate) fn dlarf1l_view(
    side: char,
    m: usize,
    n: usize,
    v: &[Real],
    incv: isize,
    tau: Real,
    mut c: ArrayViewMut2<'_, Real>,
    work: &mut [Real],
) -> Result<()> {
    let applyleft = lsame(side, 'L');
    if !applyleft && !lsame(side, 'R') {
        return Err(xerbla("DLARF1L", 1));
    }
    if incv == 0 {
        return Err(xerbla("DLARF1L", 5));
    }
    if c.nrows() < m || c.ncols() < n {
        return Err(Error::InvalidInput(
            "DLARF1L: C dimensions are too small".to_string(),
        ));
    }

    let max_work = if applyleft { n } else { m };
    if work.len() < max_work {
        return Err(Error::InvalidInput(format!(
            "DLARF1L: WORK length {0} is less than required {1}",
            work.len(),
            max_work,
        )));
    }

    let lastv = if applyleft { m } else { n };
    let mut firstv = 0usize;
    if tau != ZERO {
        if v.len() < required_length(lastv, incv)? {
            return Err(Error::InvalidInput(
                "DLARF1L: V vector is shorter than required".to_string(),
            ));
        }

        while lastv > firstv + 1 && v[v_index(firstv, incv)] == ZERO {
            firstv += 1;
        }
    }

    let lastc = if tau != ZERO {
        if applyleft {
            iladlc_view(lastv, n, c.view())
        } else {
            iladlr_view(m, lastv, c.view())
        }
    } else {
        0
    };
    if lastc == 0 {
        return Ok(());
    }

    let implicit = lastv - 1;
    if applyleft {
        if lastv == firstv + 1 {
            for col in 0..lastc {
                c[[firstv, col]] *= ONE - tau;
            }
            return Ok(());
        }

        for col in 0..lastc {
            let mut value = c[[implicit, col]];
            for row in firstv..implicit {
                value += c[[row, col]] * v[v_index(row, incv)];
            }
            work[col] = value;
        }

        for col in 0..lastc {
            c[[implicit, col]] -= tau * work[col];
        }
        for row in firstv..implicit {
            let vrow = v[v_index(row, incv)];
            for col in 0..lastc {
                c[[row, col]] -= tau * vrow * work[col];
            }
        }
    } else {
        if lastv == firstv + 1 {
            for row in 0..lastc {
                c[[row, firstv]] *= ONE - tau;
            }
            return Ok(());
        }

        for row in 0..lastc {
            let mut value = c[[row, implicit]];
            for col in firstv..implicit {
                value += c[[row, col]] * v[v_index(col, incv)];
            }
            work[row] = value;
        }

        for row in 0..lastc {
            c[[row, implicit]] -= tau * work[row];
        }
        for col in firstv..implicit {
            let vcol = v[v_index(col, incv)];
            for row in 0..lastc {
                c[[row, col]] -= tau * work[row] * vcol;
            }
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn dlarf1l_left_applies_trailing_implicit_one() {
        let mut c = array![[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]];
        let v = [0.5, -0.25, 99.0];
        let mut work = vec![0.0; 2];

        dlarf1l('L', 3, 2, &v, 1, 0.75, &mut c, &mut work).unwrap();

        let full_v = [0.5, -0.25, 1.0];
        let original = array![[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]];
        for row in 0..3 {
            for col in 0..2 {
                let dot = (0..3).map(|i| full_v[i] * original[[i, col]]).sum::<Real>();
                let expected = original[[row, col]] - 0.75 * full_v[row] * dot;
                assert!((c[[row, col]] - expected).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn dlarf1l_right_applies_trailing_implicit_one() {
        let mut c = array![[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]];
        let v = [-0.5, 0.25, 99.0];
        let mut work = vec![0.0; 2];

        dlarf1l('R', 2, 3, &v, 1, 0.5, &mut c, &mut work).unwrap();

        let full_v = [-0.5, 0.25, 1.0];
        let original = array![[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]];
        for row in 0..2 {
            let dot = (0..3).map(|j| original[[row, j]] * full_v[j]).sum::<Real>();
            for col in 0..3 {
                let expected = original[[row, col]] - 0.5 * dot * full_v[col];
                assert!((c[[row, col]] - expected).abs() < 1e-12);
            }
        }
    }
}
