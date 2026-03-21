use crate::{Error, Real, Result};
use ndarray::{Array2, ArrayView2, ArrayViewMut2};

fn reflector_entry(a: &ArrayView2<'_, Real>, row: usize, col: usize) -> Real {
    if row < col {
        0.0
    } else if row == col {
        1.0
    } else {
        a[[row, col]]
    }
}

fn apply_left_reflector(
    a: &ArrayView2<'_, Real>,
    col: usize,
    tau: Real,
    c: &mut ArrayViewMut2<'_, Real>,
) {
    let start = col;
    let len = a.nrows() - start;
    for j in 0..c.ncols() {
        let mut dot = c[[start, j]];
        for offset in 1..len {
            dot += reflector_entry(a, start + offset, col) * c[[start + offset, j]];
        }
        let scaled = tau * dot;
        c[[start, j]] -= scaled;
        for offset in 1..len {
            c[[start + offset, j]] -= reflector_entry(a, start + offset, col) * scaled;
        }
    }
}

fn apply_right_reflector(
    a: &ArrayView2<'_, Real>,
    col: usize,
    tau: Real,
    c: &mut ArrayViewMut2<'_, Real>,
) {
    let start = col;
    let len = a.nrows() - start;
    for i in 0..c.nrows() {
        let mut dot = c[[i, start]];
        for offset in 1..len {
            dot += c[[i, start + offset]] * reflector_entry(a, start + offset, col);
        }
        let scaled = tau * dot;
        c[[i, start]] -= scaled;
        for offset in 1..len {
            c[[i, start + offset]] -= scaled * reflector_entry(a, start + offset, col);
        }
    }
}

pub(crate) fn dorm2r(
    side: char,
    trans: char,
    a: ArrayView2<'_, Real>,
    tau: &[Real],
    mut c: ArrayViewMut2<'_, Real>,
) -> Result<()> {
    let left = side.eq_ignore_ascii_case(&'L');
    let notran = trans.eq_ignore_ascii_case(&'N');
    if !left && !side.eq_ignore_ascii_case(&'R') {
        return Err(Error::InvalidInput("DORM2R: invalid SIDE".to_string()));
    }
    if !notran && !trans.eq_ignore_ascii_case(&'T') {
        return Err(Error::InvalidInput("DORM2R: invalid TRANS".to_string()));
    }
    if a.ncols() < tau.len() {
        return Err(Error::InvalidInput(
            "DORM2R: reflector block has fewer columns than tau entries".to_string(),
        ));
    }
    if left && c.nrows() != a.nrows() {
        return Err(Error::InvalidInput(
            "DORM2R: left application requires matching row counts".to_string(),
        ));
    }
    if !left && c.ncols() != a.nrows() {
        return Err(Error::InvalidInput(
            "DORM2R: right application requires matching column counts".to_string(),
        ));
    }

    if tau.is_empty() || c.nrows() == 0 || c.ncols() == 0 {
        return Ok(());
    }

    let mut order: Vec<usize> = (0..tau.len()).collect();
    if left && notran {
        order.reverse();
    }

    for &i in &order {
        if tau[i] == 0.0 {
            continue;
        }
        if left {
            apply_left_reflector(&a, i, tau[i], &mut c);
        } else {
            apply_right_reflector(&a, i, tau[i], &mut c);
        }
    }

    Ok(())
}

pub(crate) fn dorm2r_left_no_trans(
    packed_reflectors: &Array2<Real>,
    tau: &[Real],
    start_row: usize,
    vectors: &mut Array2<Real>,
) -> Result<()> {
    dorm2r(
        'L',
        'N',
        packed_reflectors.slice(ndarray::s![start_row.., ..tau.len()]),
        tau,
        vectors.slice_mut(ndarray::s![start_row.., ..]),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn test_dorm2r_left_no_trans_matches_sequential_reflectors() {
        let a = array![[1.0, 0.0], [0.25, 1.0], [0.5, -0.75]];
        let tau = [0.4, 0.3];
        let mut c = array![[2.0, 1.0], [0.5, -1.0], [1.5, 0.25]];
        let mut expected = c.clone();

        for i in (0..2).rev() {
            let start = i;
            let len = a.nrows() - start;
            for j in 0..expected.ncols() {
                let mut dot = expected[[start, j]];
                for offset in 1..len {
                    let v = if start + offset == i {
                        1.0
                    } else {
                        a[[start + offset, i]]
                    };
                    dot += v * expected[[start + offset, j]];
                }
                let scaled = tau[i] * dot;
                expected[[start, j]] -= scaled;
                for offset in 1..len {
                    let v = if start + offset == i {
                        1.0
                    } else {
                        a[[start + offset, i]]
                    };
                    expected[[start + offset, j]] -= v * scaled;
                }
            }
        }

        dorm2r('L', 'N', a.view(), &tau, c.view_mut()).unwrap();
        for row in 0..3 {
            for col in 0..2 {
                assert!((c[[row, col]] - expected[[row, col]]).abs() < 1e-12);
            }
        }
    }
}
