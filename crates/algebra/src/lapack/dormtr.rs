use crate::{Error, Real, Result};
use ndarray::{s, Array2, ArrayView2, ArrayViewMut2};

use super::dormqr;

pub(crate) fn dormtr_left_lower_no_trans(
    a: &Array2<Real>,
    tau: &[Real],
    c: &mut Array2<Real>,
) -> Result<()> {
    if a.nrows() != a.ncols() {
        return Err(Error::InvalidInput(
            "DORMTR: reflector matrix must be square".to_string(),
        ));
    }
    if c.nrows() != a.nrows() {
        return Err(Error::InvalidInput(
            "DORMTR: output matrix row count must match reflector matrix".to_string(),
        ));
    }
    if a.nrows() == 0 || c.ncols() == 0 {
        return Ok(());
    }
    if tau.len() + 1 < a.nrows() {
        return Err(Error::InvalidInput(
            "DORMTR: tau length does not match the matrix size".to_string(),
        ));
    }

    let reflectors: ArrayView2<'_, Real> = a.slice(s![1.., 0..a.nrows() - 1]);
    let c_block: ArrayViewMut2<'_, Real> = c.slice_mut(s![1.., ..]);
    dormqr::dormqr_left_no_trans(reflectors, tau, c_block)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn test_dormtr_left_lower_no_trans_matches_manual_reflector_application() {
        let a = array![
            [4.0, 0.0, 0.0, 0.0],
            [0.2, 3.0, 0.0, 0.0],
            [0.1, -0.3, 2.0, 0.0],
            [0.4, 0.25, -0.2, 1.0],
        ];
        let tau = [0.5, 0.25, 0.4];
        let mut c = array![[9.0, 8.0], [1.0, 2.0], [3.0, 4.0], [5.0, 6.0],];
        let mut expected = c.clone();

        for i in 0..tau.len() {
            let start = i + 1;
            for col in 0..expected.ncols() {
                let mut dot = expected[[start, col]];
                for row in (start + 1)..expected.nrows() {
                    dot += a[[row, i]] * expected[[row, col]];
                }
                let scaled = tau[i] * dot;
                expected[[start, col]] -= scaled;
                for row in (start + 1)..expected.nrows() {
                    expected[[row, col]] -= a[[row, i]] * scaled;
                }
            }
        }

        dormtr_left_lower_no_trans(&a, &tau, &mut c).unwrap();
        for row in 0..c.nrows() {
            for col in 0..c.ncols() {
                assert!((c[[row, col]] - expected[[row, col]]).abs() < 1e-12);
            }
        }
    }
}
