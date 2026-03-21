use crate::{Error, Real, Result};
use ndarray::{Array2, ArrayView2, ArrayViewMut2};

fn v_entry(v: &ArrayView2<'_, Real>, row: usize, col: usize) -> Real {
    if row < col {
        0.0
    } else if row == col {
        1.0
    } else {
        v[[row, col]]
    }
}

pub(crate) fn dlarfb_left_forward_columnwise(
    trans: char,
    v: ArrayView2<'_, Real>,
    t: &Array2<Real>,
    mut c: ArrayViewMut2<'_, Real>,
) -> Result<()> {
    let k = t.nrows();
    if t.ncols() != k {
        return Err(Error::InvalidInput(
            "DLARFB: triangular factor must be square".to_string(),
        ));
    }
    if v.nrows() < k || v.ncols() < k {
        return Err(Error::InvalidInput(
            "DLARFB: reflector block dimensions do not match T".to_string(),
        ));
    }
    if c.nrows() != v.nrows() {
        return Err(Error::InvalidInput(
            "DLARFB: reflector block and target matrix row counts must match".to_string(),
        ));
    }

    let use_transpose = trans.eq_ignore_ascii_case(&'T');
    let mut w = Array2::zeros((k, c.ncols()));
    for i in 0..k {
        for j in 0..c.ncols() {
            let mut sum = 0.0;
            for row in 0..c.nrows() {
                sum += v_entry(&v, row, i) * c[[row, j]];
            }
            w[[i, j]] = sum;
        }
    }

    let mut transformed = Array2::zeros((k, c.ncols()));
    for i in 0..k {
        for j in 0..c.ncols() {
            let mut sum = 0.0;
            if use_transpose {
                for l in 0..k {
                    sum += t[[l, i]] * w[[l, j]];
                }
            } else {
                for l in i..k {
                    sum += t[[i, l]] * w[[l, j]];
                }
            }
            transformed[[i, j]] = sum;
        }
    }

    for row in 0..c.nrows() {
        for col in 0..c.ncols() {
            let mut sum = 0.0;
            for i in 0..k {
                sum += v_entry(&v, row, i) * transformed[[i, col]];
            }
            c[[row, col]] -= sum;
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn test_dlarfb_left_forward_columnwise_matches_manual_update() {
        let v = array![[1.0, 0.0], [0.25, 1.0], [0.5, -0.75]];
        let t = array![[0.4, -0.06], [0.0, 0.3]];
        let mut c = array![[2.0, 1.0], [0.5, -1.0], [1.5, 0.25]];
        let mut expected = c.clone();

        // Apply H = I - V T V^T explicitly.
        let mut w = Array2::zeros((2, 2));
        for i in 0..2 {
            for j in 0..2 {
                let mut sum = 0.0;
                for row in 0..3 {
                    sum += v_entry(&v.view(), row, i) * expected[[row, j]];
                }
                w[[i, j]] = sum;
            }
        }
        let mut transformed = Array2::zeros((2, 2));
        for i in 0..2 {
            for j in 0..2 {
                let mut sum = 0.0;
                for l in i..2 {
                    sum += t[[i, l]] * w[[l, j]];
                }
                transformed[[i, j]] = sum;
            }
        }
        for row in 0..3 {
            for col in 0..2 {
                let mut sum = 0.0;
                for i in 0..2 {
                    sum += v_entry(&v.view(), row, i) * transformed[[i, col]];
                }
                expected[[row, col]] -= sum;
            }
        }

        dlarfb_left_forward_columnwise('N', v.view(), &t, c.view_mut()).unwrap();
        for row in 0..3 {
            for col in 0..2 {
                assert!((c[[row, col]] - expected[[row, col]]).abs() < 1e-12);
            }
        }
    }
}
