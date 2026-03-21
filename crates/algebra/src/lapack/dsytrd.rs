use crate::{Error, Real, Result};
use ndarray::{ArrayView2, ArrayViewMut2};

use super::dlatrd::dlatrd_lower;
use super::dsytd2::dsytd2_lower_from;
use super::support::ilaenv;

pub(crate) fn dsytrd_lower(
    matrix: &mut ndarray::Array2<Real>,
    diagonal: &mut [Real],
    off_diagonal: &mut [Real],
    tau: &mut [Real],
    work: &mut [Real],
) -> Result<()> {
    let n = matrix.nrows();
    if n != matrix.ncols() {
        return Err(Error::InvalidInput(
            "DSYTRD: matrix must be square".to_string(),
        ));
    }
    if diagonal.len() < n || off_diagonal.len() + 1 < n || tau.len() + 1 < n {
        return Err(Error::InvalidInput(
            "DSYTRD: workspace dimensions do not match matrix size".to_string(),
        ));
    }
    if n == 0 {
        return Ok(());
    }

    let mut nb = ilaenv(1, "DSYTRD", "L", n as i32, -1, -1, -1);
    if nb < 1 {
        nb = 32;
    }
    let mut nb = nb as usize;
    if nb <= 1 || nb >= n {
        return dsytd2_lower_from(matrix, 0, diagonal, off_diagonal, tau);
    }

    let mut nx = ilaenv(3, "DSYTRD", "L", n as i32, -1, -1, -1);
    if nx < nb as i32 {
        nx = nb as i32;
    }
    let mut nx = nx as usize;

    let mut iws = n * nb;
    if work.len() < iws {
        nb = (work.len() / n).max(1);
        let mut nbmin = ilaenv(2, "DSYTRD", "L", n as i32, -1, -1, -1);
        if nbmin < 2 {
            nbmin = 2;
        }
        if nb < nbmin as usize {
            nx = n;
            nb = 1;
        }
        iws = n * nb.max(1);
    }
    if nb <= 1 || nb >= n {
        return dsytd2_lower_from(matrix, 0, diagonal, off_diagonal, tau);
    }

    let mut i = 0usize;
    while i < n.saturating_sub(nx) {
        let ib = nb.min(n - nx - i);
        let work_len = n * ib;
        let w = ArrayViewMut2::from_shape((n, ib), &mut work[..work_len]).map_err(|_| {
            Error::InvalidInput("DSYTRD: unable to reshape work buffer".to_string())
        })?;
        dlatrd_lower(matrix, i, ib, off_diagonal, tau, w)?;
        let w = ArrayView2::from_shape((n, ib), &work[..work_len])
            .map_err(|_| Error::InvalidInput("DSYTRD: unable to view work buffer".to_string()))?;

        let trail = i + ib;
        if trail < n {
            for row in trail..n {
                for col in trail..=row {
                    let mut updated = matrix[[row, col]];
                    for k in 0..ib {
                        let vk_row = matrix[[row, i + k]];
                        let vk_col = matrix[[col, i + k]];
                        let wk_row = w[[row, k]];
                        let wk_col = w[[col, k]];
                        updated -= vk_row * wk_col + wk_row * vk_col;
                    }
                    matrix[[row, col]] = updated;
                }
            }
        }

        for j in i..(i + ib) {
            diagonal[j] = matrix[[j, j]];
            if j + 1 < n {
                matrix[[j + 1, j]] = off_diagonal[j];
            }
        }
        i += ib;
    }

    if i < n {
        dsytd2_lower_from(matrix, i, diagonal, off_diagonal, tau)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn test_dsytrd_lower_handles_small_matrix() {
        let mut matrix = array![[4.0, 0.2], [0.2, 5.0]];
        let mut d = vec![0.0; 2];
        let mut e = vec![0.0; 1];
        let mut tau = vec![0.0; 1];
        let mut work = vec![0.0; 32];
        dsytrd_lower(&mut matrix, &mut d, &mut e, &mut tau, &mut work).unwrap();
        assert!(d.iter().all(|value| value.is_finite()));
        assert!(e.iter().all(|value| value.is_finite()));
        assert!(tau.iter().all(|value| value.is_finite()));
    }
}
