use crate::{Error, Real, Result};
use ndarray::Array2;

use super::support::dlarfg;

fn dot(lhs: &[Real], rhs: &[Real]) -> Real {
    lhs.iter().zip(rhs.iter()).map(|(l, r)| l * r).sum()
}

fn symv_lower(matrix: &Array2<Real>, start: usize, vector: &[Real], out: &mut [Real]) {
    let n = matrix.nrows();
    let m = n - start;
    debug_assert_eq!(vector.len(), m);
    debug_assert_eq!(out.len(), m);
    out.fill(0.0);
    for local_row in 0..m {
        let row = start + local_row;
        let mut sum = 0.0;
        for local_col in 0..m {
            let col = start + local_col;
            let value = if row >= col {
                matrix[[row, col]]
            } else {
                matrix[[col, row]]
            };
            sum += value * vector[local_col];
        }
        out[local_row] = sum;
    }
}

fn syr2_lower(matrix: &mut Array2<Real>, start: usize, alpha: Real, x: &[Real], y: &[Real]) {
    let n = matrix.nrows();
    let m = n - start;
    debug_assert_eq!(x.len(), m);
    debug_assert_eq!(y.len(), m);
    for local_row in 0..m {
        let row = start + local_row;
        for local_col in 0..=local_row {
            let col = start + local_col;
            matrix[[row, col]] += alpha * x[local_row] * y[local_col];
            matrix[[row, col]] += alpha * y[local_row] * x[local_col];
        }
    }
}

pub(crate) fn dsytd2_lower_from(
    matrix: &mut Array2<Real>,
    start: usize,
    diagonal: &mut [Real],
    off_diagonal: &mut [Real],
    tau: &mut [Real],
) -> Result<()> {
    let n = matrix.nrows();
    if n != matrix.ncols() {
        return Err(Error::InvalidInput(
            "DSYTD2: matrix must be square".to_string(),
        ));
    }
    if diagonal.len() < n || off_diagonal.len() + 1 < n || tau.len() + 1 < n {
        return Err(Error::InvalidInput(
            "DSYTD2: workspace dimensions do not match matrix size".to_string(),
        ));
    }
    if n == 0 || start >= n {
        return Ok(());
    }

    let mut work = vec![0.0; n.saturating_sub(start + 1)];
    for i in start..n.saturating_sub(1) {
        let m = n - i - 1;
        let mut tail = if m > 1 {
            ((i + 2)..n).map(|row| matrix[[row, i]]).collect::<Vec<_>>()
        } else {
            Vec::new()
        };
        let alpha = matrix[[i + 1, i]];
        let (tau_i, beta) = dlarfg(m, alpha, &mut tail, 1)?;
        off_diagonal[i] = beta;

        if tau_i != 0.0 {
            matrix[[i + 1, i]] = 1.0;
            for (offset, row) in ((i + 2)..n).enumerate() {
                matrix[[row, i]] = tail[offset];
            }

            let reflector = ((i + 1)..n).map(|row| matrix[[row, i]]).collect::<Vec<_>>();
            let work_slice = &mut work[..m];
            symv_lower(matrix, i + 1, &reflector, work_slice);
            for value in work_slice.iter_mut() {
                *value *= tau_i;
            }
            let alpha_corr = -0.5 * tau_i * dot(work_slice, &reflector);
            for (value, refl) in work_slice.iter_mut().zip(reflector.iter()) {
                *value += alpha_corr * refl;
            }
            syr2_lower(matrix, i + 1, -1.0, &reflector, work_slice);
            matrix[[i + 1, i]] = beta;
        } else {
            matrix[[i + 1, i]] = beta;
        }
        diagonal[i] = matrix[[i, i]];
        tau[i] = tau_i;
    }
    diagonal[n - 1] = matrix[[n - 1, n - 1]];
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn test_dsytd2_lower_from_handles_small_matrix() {
        let mut matrix = array![[4.0, 0.2, -0.1], [0.2, 5.0, 0.3], [-0.1, 0.3, 6.0]];
        let mut d = vec![0.0; 3];
        let mut e = vec![0.0; 2];
        let mut tau = vec![0.0; 2];
        dsytd2_lower_from(&mut matrix, 0, &mut d, &mut e, &mut tau).unwrap();
        assert_eq!(d.len(), 3);
        assert_eq!(e.len(), 2);
        assert_eq!(tau.len(), 2);
        assert!(d.iter().all(|value| value.is_finite()));
        assert!(e.iter().all(|value| value.is_finite()));
        assert!(tau.iter().all(|value| value.is_finite()));
    }
}
