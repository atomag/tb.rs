use crate::{Error, Real, Result};
use ndarray::{Array2, ArrayViewMut2};

use super::support::dlarfg;

fn dot(lhs: &[Real], rhs: &[Real]) -> Real {
    lhs.iter().zip(rhs.iter()).map(|(l, r)| l * r).sum()
}

fn symv_lower(matrix: &Array2<Real>, start: usize, vector: &[Real], out: &mut [Real]) {
    let n = matrix.nrows();
    let m = n - start;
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

pub(crate) fn dlatrd_lower(
    matrix: &mut Array2<Real>,
    start: usize,
    nb: usize,
    off_diagonal: &mut [Real],
    tau: &mut [Real],
    mut w: ArrayViewMut2<'_, Real>,
) -> Result<()> {
    let n = matrix.nrows();
    if n != matrix.ncols() {
        return Err(Error::InvalidInput(
            "DLATRD: matrix must be square".to_string(),
        ));
    }
    if w.nrows() != n || w.ncols() < nb {
        return Err(Error::InvalidInput(
            "DLATRD: work matrix dimensions do not match matrix size".to_string(),
        ));
    }
    if start + nb > n {
        return Err(Error::InvalidInput(
            "DLATRD: panel extends beyond matrix".to_string(),
        ));
    }

    let mut temp = vec![0.0; nb];
    let mut symv_work = vec![0.0; n.saturating_sub(start + 1)];

    for local_i in 0..nb {
        let i = start + local_i;

        for row in i..n {
            let mut value = matrix[[row, i]];
            for k in 0..local_i {
                let col_k = start + k;
                value -= matrix[[row, col_k]] * w[[i, k]];
                value -= w[[row, k]] * matrix[[i, col_k]];
            }
            matrix[[row, i]] = value;
        }

        if i + 1 >= n {
            continue;
        }

        let m = n - i - 1;
        let mut tail = if m > 1 {
            ((i + 2)..n).map(|row| matrix[[row, i]]).collect::<Vec<_>>()
        } else {
            Vec::new()
        };
        let alpha = matrix[[i + 1, i]];
        let (tau_i, beta) = dlarfg(m, alpha, &mut tail, 1)?;
        off_diagonal[i] = beta;
        tau[i] = tau_i;
        matrix[[i + 1, i]] = 1.0;
        for (offset, row) in ((i + 2)..n).enumerate() {
            matrix[[row, i]] = tail[offset];
        }

        let reflector = ((i + 1)..n).map(|row| matrix[[row, i]]).collect::<Vec<_>>();
        let wcol = &mut symv_work[..m];
        symv_lower(matrix, i + 1, &reflector, wcol);

        if local_i > 0 {
            for k in 0..local_i {
                let col_k = start + k;
                temp[k] = 0.0;
                for (offset, row) in ((i + 1)..n).enumerate() {
                    temp[k] += w[[row, k]] * reflector[offset];
                }
                for (offset, row) in ((i + 1)..n).enumerate() {
                    wcol[offset] -= matrix[[row, col_k]] * temp[k];
                }
            }
            for k in 0..local_i {
                let col_k = start + k;
                temp[k] = 0.0;
                for (offset, row) in ((i + 1)..n).enumerate() {
                    temp[k] += matrix[[row, col_k]] * reflector[offset];
                }
                for (offset, row) in ((i + 1)..n).enumerate() {
                    wcol[offset] -= w[[row, k]] * temp[k];
                }
            }
        }

        for value in wcol.iter_mut() {
            *value *= tau_i;
        }
        let correction = -0.5 * tau_i * dot(wcol, &reflector);
        for (offset, row) in ((i + 1)..n).enumerate() {
            wcol[offset] += correction * reflector[offset];
            w[[row, local_i]] = wcol[offset];
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn test_dlatrd_lower_produces_finite_panel_work() {
        let mut matrix = array![
            [4.0, 0.1, 0.2, -0.1],
            [0.1, 5.0, 0.3, 0.0],
            [0.2, 0.3, 6.0, 0.4],
            [-0.1, 0.0, 0.4, 7.0],
        ];
        let mut e = vec![0.0; 3];
        let mut tau = vec![0.0; 3];
        let mut work_storage = vec![0.0; 8];
        let work = ArrayViewMut2::from_shape((4, 2), work_storage.as_mut_slice()).unwrap();
        dlatrd_lower(&mut matrix, 0, 2, &mut e, &mut tau, work).unwrap();
        assert!(e.iter().all(|value| value.is_finite()));
        assert!(tau.iter().all(|value| value.is_finite()));
    }
}
