use crate::{Error, Real, Result};
use ndarray::{Array2, ArrayView2};

fn v_entry(v: &ArrayView2<'_, Real>, row: usize, col: usize) -> Real {
    if row < col {
        0.0
    } else if row == col {
        1.0
    } else {
        v[[row, col]]
    }
}

pub(crate) fn dlarft_forward_columnwise(
    v: ArrayView2<'_, Real>,
    tau: &[Real],
) -> Result<Array2<Real>> {
    let k = tau.len();
    if v.nrows() < k || v.ncols() < k {
        return Err(Error::InvalidInput(
            "DLARFT: reflector block dimensions do not match tau".to_string(),
        ));
    }

    let mut t = Array2::zeros((k, k));
    for i in 0..k {
        t[[i, i]] = tau[i];
        if i == 0 || tau[i] == 0.0 {
            continue;
        }

        let mut overlaps = vec![0.0; i];
        for j in 0..i {
            let mut sum = 0.0;
            for row in 0..v.nrows() {
                sum += v_entry(&v, row, j) * v_entry(&v, row, i);
            }
            overlaps[j] = sum;
        }

        let mut projected = vec![0.0; i];
        for row in 0..i {
            let mut sum = 0.0;
            for col in row..i {
                sum += t[[row, col]] * overlaps[col];
            }
            projected[row] = sum;
        }

        for row in 0..i {
            t[[row, i]] = -tau[i] * projected[row];
        }
    }

    Ok(t)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn test_dlarft_forward_columnwise_builds_expected_t() {
        let v = array![[1.0, 0.0], [0.5, 1.0], [0.25, -0.5]];
        let tau = [0.4, 0.3];
        let t = dlarft_forward_columnwise(v.view(), &tau).unwrap();

        assert!((t[[0, 0]] - 0.4).abs() < 1e-12);
        assert!((t[[1, 1]] - 0.3).abs() < 1e-12);
        assert_eq!(t[[1, 0]], 0.0);
        assert!(t[[0, 1]].is_finite());
    }
}
