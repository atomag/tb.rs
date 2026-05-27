//! DLATRD: Reduce a real symmetric matrix to tridiagonal form.
//!
//! Translated from LAPACK's `dlatrd.f`.
//! This mirrors the auxiliary blocked reduction used by `DSYTRD`.

use crate::{Error, Real, Result};
use ndarray::Array2;

use super::daxpy::daxpy;
use super::ddot::ddot;
use super::dgemv::dgemv;
use super::dlarfg::dlarfg;
use super::dscal::dscal;
use super::dsymv::dsymv;
use super::support::{lsame, xerbla};

const ZERO: Real = 0.0;
const ONE: Real = 1.0;
const HALF: Real = 0.5;

/// Reduces the first or last `nb` columns of a real symmetric matrix.
#[allow(clippy::many_single_char_names)]
pub(crate) fn dlatrd(
    uplo: char,
    n: usize,
    nb: usize,
    a: &mut Array2<Real>,
    e: &mut [Real],
    tau: &mut [Real],
    w: &mut Array2<Real>,
) -> Result<()> {
    if n == 0 || nb == 0 {
        return Ok(());
    }

    if !(lsame(uplo, 'U') || lsame(uplo, 'L')) {
        return Err(xerbla("DLATRD", -1));
    }

    let nrows = a.nrows();
    let ncols = a.ncols();
    if nrows < n || ncols < n {
        return Err(Error::InvalidInput(format!(
            "DLATRD: matrix must be at least {0}x{0} for n={0}",
            n
        )));
    }
    if nb > n {
        return Err(Error::InvalidInput(format!(
            "DLATRD: NB {0} exceeds N {1}",
            nb, n
        )));
    }
    if w.nrows() < n || w.ncols() < nb {
        return Err(Error::InvalidInput(format!(
            "DLATRD: W shape must be at least ({0}, {1})",
            n, nb
        )));
    }

    let offdiag = n.saturating_sub(1);
    if e.len() < offdiag {
        return Err(Error::InvalidInput(format!(
            "DLATRD: E length {0} is less than required {1}",
            e.len(),
            offdiag
        )));
    }
    if tau.len() < offdiag {
        return Err(Error::InvalidInput(format!(
            "DLATRD: TAU length {0} is less than required {1}",
            tau.len(),
            offdiag
        )));
    }

    if lsame(uplo, 'U') {
        // Upper triangle: reduce the last NB columns.
        for i1 in ((n - nb + 1)..=n).rev() {
            let iw = i1 + nb - n - 1; // zero-based IW index.

            // Update A(1:i,i).
            if i1 < n {
                let m = i1;
                let ncols_block = n - i1;

                let mut y = read_col(a, i1 - 1, 0, m);
                let x = read_row(w, i1 - 1, iw + 1, ncols_block);
                dgemv_submatrix('N', m, ncols_block, -ONE, a, 0, i1, &x, ONE, &mut y)?;

                let x = read_row(a, i1 - 1, i1, ncols_block);
                dgemv_submatrix('N', m, ncols_block, -ONE, w, 0, iw + 1, &x, ONE, &mut y)?;
                write_col(a, i1 - 1, 0, &y);
            }

            // Generate reflector for column I.
            if i1 > 1 {
                let k = i1 - 1;

                let mut x_tail = read_col(a, i1 - 1, 0, k - 1);
                let mut alpha = a[[k - 1, i1 - 1]];
                let taui = dlarfg(k, &mut alpha, &mut x_tail, 1);
                tau[k - 1] = taui;
                a[[k - 1, i1 - 1]] = alpha;
                e[k - 1] = a[[k - 1, i1 - 1]];
                a[[k - 1, i1 - 1]] = ONE;
                write_col(a, i1 - 1, 0, &x_tail);

                // Compute W(1:i, iw).
                let mut w_col = vec![ZERO; k];
                let x = read_col(a, i1 - 1, 0, k);
                dsymv_upper_submatrix(k, ONE, a, 0, &x, ZERO, &mut w_col)?;

                if i1 < n {
                    let ncols_block = n - i1;

                    let mut w_lower = vec![ZERO; ncols_block];

                    dgemv_submatrix(
                        'T',
                        k,
                        ncols_block,
                        ONE,
                        w,
                        0,
                        iw + 1,
                        &x,
                        ZERO,
                        &mut w_lower,
                    )?;
                    dgemv_submatrix(
                        'N',
                        k,
                        ncols_block,
                        -ONE,
                        a,
                        0,
                        i1,
                        &w_lower,
                        ONE,
                        &mut w_col,
                    )?;
                    dgemv_submatrix('T', k, ncols_block, ONE, a, 0, i1, &x, ZERO, &mut w_lower)?;
                    dgemv_submatrix(
                        'N',
                        k,
                        ncols_block,
                        -ONE,
                        w,
                        0,
                        iw + 1,
                        &w_lower,
                        ONE,
                        &mut w_col,
                    )?;
                    write_col(w, iw, i1, &w_lower);
                }

                dscal(k, taui, &mut w_col, 1);
                let alpha = -HALF * taui * ddot(k, &w_col, 1, &x, 1);
                daxpy(k, alpha, &x, 1, &mut w_col, 1);
                write_col(w, iw, 0, &w_col);
            }
        }
    } else {
        // Lower triangle: reduce the first NB columns.
        for i1 in 1..=nb {
            let i = i1 - 1;
            let m = n - i;
            let ncols_block = i1 - 1;

            // Update A(i:n, i).
            let mut y = read_col(a, i, i, m);
            let x_a = read_row(a, i, 0, ncols_block);
            let a_block = copy_submatrix(a, i, 0, m, ncols_block);
            let x_w = read_row(w, i, 0, ncols_block);
            dgemv('N', m, ncols_block, -ONE, &a_block, &x_w, 1, ONE, &mut y, 1)?;
            let w_block = copy_submatrix(w, i, 0, m, ncols_block);
            dgemv('N', m, ncols_block, -ONE, &w_block, &x_a, 1, ONE, &mut y, 1)?;
            write_col(a, i, i, &y);

            if i1 < n {
                let len = n - i1;
                let mut x_tail = read_col(a, i, i + 2, len.saturating_sub(1));
                let mut alpha = a[[i + 1, i]];
                let taui = dlarfg(len, &mut alpha, &mut x_tail, 1);
                tau[i] = taui;
                a[[i + 1, i]] = alpha;
                e[i] = a[[i + 1, i]];
                a[[i + 1, i]] = ONE;
                write_col(a, i, i + 2, &x_tail);

                // Compute W(i+1:n, i).
                let mut w_col = read_col(w, i, i + 1, len);
                let a_block = copy_submatrix(a, i + 1, i + 1, len, len);
                let x = read_col(a, i, i + 1, len);
                dsymv('L', len, ONE, &a_block, &x, 1, ZERO, &mut w_col, 1)?;

                let mut w_top = read_col(w, i, 0, i);
                let w_block = copy_submatrix(w, i + 1, 0, len, i);
                let a_block = copy_submatrix(a, i + 1, 0, len, i);

                dgemv('T', len, i, ONE, &w_block, &x, 1, ZERO, &mut w_top, 1)?;
                dgemv('N', len, i, -ONE, &a_block, &w_top, 1, ONE, &mut w_col, 1)?;
                dgemv('T', len, i, ONE, &a_block, &x, 1, ZERO, &mut w_top, 1)?;
                dgemv('N', len, i, -ONE, &w_block, &w_top, 1, ONE, &mut w_col, 1)?;

                dscal(len, taui, &mut w_col, 1);
                let alpha = -HALF * taui * ddot(len, &w_col, 1, &x, 1);
                daxpy(len, alpha, &x, 1, &mut w_col, 1);
                write_col(w, i, i + 1, &w_col);
                write_col(w, i, 0, &w_top);
            }
        }
    }

    Ok(())
}

fn copy_submatrix(
    src: &Array2<Real>,
    row_start: usize,
    col_start: usize,
    m: usize,
    n: usize,
) -> Array2<Real> {
    let mut out = Array2::zeros((m, n));
    for i in 0..m {
        for j in 0..n {
            out[[i, j]] = src[[row_start + i, col_start + j]];
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn dgemv_submatrix(
    trans: char,
    m: usize,
    n: usize,
    alpha: Real,
    a: &Array2<Real>,
    row_start: usize,
    col_start: usize,
    x: &[Real],
    beta: Real,
    y: &mut [Real],
) -> Result<()> {
    if a.nrows() < row_start + m || a.ncols() < col_start + n {
        return Err(Error::InvalidInput(
            "DLATRD: submatrix DGEMV dimensions exceed source matrix".to_string(),
        ));
    }

    if lsame(trans, 'N') {
        if x.len() < n || y.len() < m {
            return Err(Error::InvalidInput(
                "DLATRD: submatrix DGEMV vector length mismatch".to_string(),
            ));
        }
        if beta == ZERO {
            y[..m].fill(ZERO);
        } else if beta != ONE {
            for value in &mut y[..m] {
                *value *= beta;
            }
        }
        if alpha == ZERO {
            return Ok(());
        }
        for j in 0..n {
            let temp = alpha * x[j];
            for i in 0..m {
                y[i] += temp * a[[row_start + i, col_start + j]];
            }
        }
    } else {
        if x.len() < m || y.len() < n {
            return Err(Error::InvalidInput(
                "DLATRD: submatrix DGEMV vector length mismatch".to_string(),
            ));
        }
        if beta == ZERO {
            y[..n].fill(ZERO);
        } else if beta != ONE {
            for value in &mut y[..n] {
                *value *= beta;
            }
        }
        if alpha == ZERO {
            return Ok(());
        }
        for j in 0..n {
            let mut temp = ZERO;
            for i in 0..m {
                temp += a[[row_start + i, col_start + j]] * x[i];
            }
            y[j] += alpha * temp;
        }
    }

    Ok(())
}

fn dsymv_upper_submatrix(
    n: usize,
    alpha: Real,
    a: &Array2<Real>,
    offset: usize,
    x: &[Real],
    beta: Real,
    y: &mut [Real],
) -> Result<()> {
    if a.nrows() < offset + n || a.ncols() < offset + n || x.len() < n || y.len() < n {
        return Err(Error::InvalidInput(
            "DLATRD: submatrix DSYMV dimensions exceed inputs".to_string(),
        ));
    }

    if beta == ZERO {
        y[..n].fill(ZERO);
    } else if beta != ONE {
        for value in &mut y[..n] {
            *value *= beta;
        }
    }
    if alpha == ZERO {
        return Ok(());
    }

    for j in 0..n {
        let temp1 = alpha * x[j];
        let mut temp2 = ZERO;
        for i in 0..j {
            let aij = a[[offset + i, offset + j]];
            y[i] += temp1 * aij;
            temp2 += aij * x[i];
        }
        y[j] += temp1 * a[[offset + j, offset + j]] + alpha * temp2;
    }

    Ok(())
}

fn read_row(src: &Array2<Real>, row: usize, start: usize, len: usize) -> Vec<Real> {
    let mut out = vec![ZERO; len];
    for i in 0..len {
        out[i] = src[[row, start + i]];
    }
    out
}

fn read_col(src: &Array2<Real>, col: usize, start: usize, len: usize) -> Vec<Real> {
    let mut out = vec![ZERO; len];
    for i in 0..len {
        out[i] = src[[start + i, col]];
    }
    out
}

fn write_col(dst: &mut Array2<Real>, col: usize, start: usize, values: &[Real]) {
    for (i, value) in values.iter().enumerate() {
        dst[[start + i, col]] = *value;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dlatrd_upper_4x4() {
        let n = 4usize;
        let nb = 2usize;
        let base = vec![
            4.0, 1.0, -2.0, 1.5, //
            1.0, 3.0, 5.0, -1.0, //
            -2.0, 5.0, 6.0, 0.25, //
            1.5, -1.0, 0.25, 2.0, //
        ];
        let mut a = Array2::from_shape_vec((n, n), base).expect("4x4 matrix");
        let mut e = vec![ZERO; n - 1];
        let mut tau = vec![ZERO; n - 1];
        let mut w = Array2::zeros((n, nb));

        dlatrd('U', n, nb, &mut a, &mut e, &mut tau, &mut w).expect("dlatrd upper");

        assert!(a.iter().all(|value| value.is_finite()));
        assert!(w.iter().all(|value| value.is_finite()));
        assert!(e.iter().all(|value| value.is_finite()));
        assert!(tau.iter().all(|value| value.is_finite()));
        assert_eq!(a.nrows(), n);
        assert_eq!(a.ncols(), n);
        assert_eq!(w.nrows(), n);
        assert_eq!(w.ncols(), nb);
        assert_eq!(e.len(), n - 1);
        assert_eq!(tau.len(), n - 1);
    }

    #[test]
    fn dlatrd_lower_4x4() {
        let n = 4usize;
        let nb = 2usize;
        let base = vec![
            4.0, 1.0, -2.0, 1.5, //
            1.0, 3.0, 5.0, -1.0, //
            -2.0, 5.0, 6.0, 0.25, //
            1.5, -1.0, 0.25, 2.0, //
        ];
        let mut a = Array2::from_shape_vec((n, n), base).expect("4x4 matrix");
        let mut e = vec![ZERO; n - 1];
        let mut tau = vec![ZERO; n - 1];
        let mut w = Array2::zeros((n, nb));

        dlatrd('L', n, nb, &mut a, &mut e, &mut tau, &mut w).expect("dlatrd lower");

        assert!(a.iter().all(|value| value.is_finite()));
        assert!(w.iter().all(|value| value.is_finite()));
        assert!(e.iter().all(|value| value.is_finite()));
        assert!(tau.iter().all(|value| value.is_finite()));
        assert_eq!(a.nrows(), n);
        assert_eq!(a.ncols(), n);
        assert_eq!(w.nrows(), n);
        assert_eq!(w.ncols(), nb);
        assert_eq!(e.len(), n - 1);
        assert_eq!(tau.len(), n - 1);
    }
}
