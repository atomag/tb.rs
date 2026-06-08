//! DLATRD: Reduce a real symmetric matrix to tridiagonal form.
//!
//! Translated from LAPACK's `dlatrd.f`.
//! This mirrors the auxiliary blocked reduction used by `DSYTRD`.

use crate::{Error, Real, Result};
use ndarray::{s, Array2, ArrayView1};

use super::support::{lsame, xerbla};
use super::vector_view::{ddot_view, dlarfg_view};

const ZERO: Real = 0.0;
const ONE: Real = 1.0;
const HALF: Real = 0.5;

pub(crate) struct DlatrdScratch {
    w_col: Vec<Real>,
    aux: Vec<Real>,
}

impl DlatrdScratch {
    pub(crate) fn new() -> Self {
        Self {
            w_col: Vec::new(),
            aux: Vec::new(),
        }
    }
}

/// Reduces the first or last `nb` columns of a real symmetric matrix.
#[allow(clippy::many_single_char_names)]
#[cfg(test)]
pub(crate) fn dlatrd(
    uplo: char,
    n: usize,
    nb: usize,
    a: &mut Array2<Real>,
    e: &mut [Real],
    tau: &mut [Real],
    w: &mut Array2<Real>,
) -> Result<()> {
    let mut scratch = DlatrdScratch::new();
    dlatrd_with_scratch(uplo, n, nb, a, e, tau, w, &mut scratch)
}

/// Reduces the first or last `nb` columns of a real symmetric matrix.
#[allow(clippy::many_single_char_names)]
pub(crate) fn dlatrd_with_scratch(
    uplo: char,
    n: usize,
    nb: usize,
    a: &mut Array2<Real>,
    e: &mut [Real],
    tau: &mut [Real],
    w: &mut Array2<Real>,
    scratch: &mut DlatrdScratch,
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

                for col_off in 0..ncols_block {
                    let scale = -w[[i1 - 1, iw + 1 + col_off]];
                    for row in 0..m {
                        a[[row, i1 - 1]] += scale * a[[row, i1 + col_off]];
                    }
                }

                for col_off in 0..ncols_block {
                    let scale = -a[[i1 - 1, i1 + col_off]];
                    for row in 0..m {
                        a[[row, i1 - 1]] += scale * w[[row, iw + 1 + col_off]];
                    }
                }
            }

            // Generate reflector for column I.
            if i1 > 1 {
                let k = i1 - 1;

                let mut alpha = a[[k - 1, i1 - 1]];
                let taui = dlarfg_view(k, &mut alpha, a.slice_mut(s![0..k - 1, i1 - 1]));
                tau[k - 1] = taui;
                a[[k - 1, i1 - 1]] = alpha;
                e[k - 1] = a[[k - 1, i1 - 1]];
                a[[k - 1, i1 - 1]] = ONE;

                // Compute W(1:i, iw).
                resize_and_zero(&mut scratch.w_col, k);
                dsymv_upper_submatrix_view(
                    k,
                    ONE,
                    a,
                    0,
                    a.slice(s![0..k, i1 - 1]),
                    ZERO,
                    &mut scratch.w_col,
                )?;

                if i1 < n {
                    let ncols_block = n - i1;

                    resize_and_zero(&mut scratch.aux, ncols_block);

                    dgemv_submatrix(
                        'T',
                        k,
                        ncols_block,
                        ONE,
                        w,
                        0,
                        iw + 1,
                        a.slice(s![0..k, i1 - 1]),
                        ZERO,
                        &mut scratch.aux,
                    )?;
                    dgemv_submatrix(
                        'N',
                        k,
                        ncols_block,
                        -ONE,
                        a,
                        0,
                        i1,
                        ArrayView1::from(&scratch.aux[..ncols_block]),
                        ONE,
                        &mut scratch.w_col,
                    )?;
                    dgemv_submatrix(
                        'T',
                        k,
                        ncols_block,
                        ONE,
                        a,
                        0,
                        i1,
                        a.slice(s![0..k, i1 - 1]),
                        ZERO,
                        &mut scratch.aux,
                    )?;
                    dgemv_submatrix(
                        'N',
                        k,
                        ncols_block,
                        -ONE,
                        w,
                        0,
                        iw + 1,
                        ArrayView1::from(&scratch.aux[..ncols_block]),
                        ONE,
                        &mut scratch.w_col,
                    )?;
                    write_col(w, iw, i1, &scratch.aux[..ncols_block]);
                }

                for value in &mut scratch.w_col[..k] {
                    *value *= taui;
                }
                let dot = ddot_view(
                    ArrayView1::from(&scratch.w_col[..k]),
                    a.slice(s![0..k, i1 - 1]),
                );
                let alpha = -HALF * taui * dot;
                axpy_view_to_slice(alpha, a.slice(s![0..k, i1 - 1]), &mut scratch.w_col[..k]);
                write_col(w, iw, 0, &scratch.w_col[..k]);
            }
        }
    } else {
        // Lower triangle: reduce the first NB columns.
        for i1 in 1..=nb {
            let i = i1 - 1;
            let m = n - i;
            let ncols_block = i1 - 1;

            // Update A(i:n, i).
            for col in 0..ncols_block {
                let scale = -w[[i, col]];
                for row_off in 0..m {
                    a[[i + row_off, i]] += scale * a[[i + row_off, col]];
                }
            }
            for col in 0..ncols_block {
                let scale = -a[[i, col]];
                for row_off in 0..m {
                    a[[i + row_off, i]] += scale * w[[i + row_off, col]];
                }
            }

            if i1 < n {
                let len = n - i1;
                let mut alpha = a[[i + 1, i]];
                let taui = dlarfg_view(len, &mut alpha, a.slice_mut(s![i + 2..n, i]));
                tau[i] = taui;
                a[[i + 1, i]] = alpha;
                e[i] = a[[i + 1, i]];
                a[[i + 1, i]] = ONE;

                // Compute W(i+1:n, i).
                resize_and_zero(&mut scratch.w_col, len);
                dsymv_lower_submatrix_view(
                    len,
                    ONE,
                    a,
                    i + 1,
                    a.slice(s![i + 1..n, i]),
                    ZERO,
                    &mut scratch.w_col,
                )?;

                resize_and_zero(&mut scratch.aux, i);

                dgemv_submatrix(
                    'T',
                    len,
                    i,
                    ONE,
                    w,
                    i + 1,
                    0,
                    a.slice(s![i + 1..n, i]),
                    ZERO,
                    &mut scratch.aux,
                )?;
                dgemv_submatrix(
                    'N',
                    len,
                    i,
                    -ONE,
                    a,
                    i + 1,
                    0,
                    ArrayView1::from(&scratch.aux[..i]),
                    ONE,
                    &mut scratch.w_col,
                )?;
                dgemv_submatrix(
                    'T',
                    len,
                    i,
                    ONE,
                    a,
                    i + 1,
                    0,
                    a.slice(s![i + 1..n, i]),
                    ZERO,
                    &mut scratch.aux,
                )?;
                dgemv_submatrix(
                    'N',
                    len,
                    i,
                    -ONE,
                    w,
                    i + 1,
                    0,
                    ArrayView1::from(&scratch.aux[..i]),
                    ONE,
                    &mut scratch.w_col,
                )?;

                for value in &mut scratch.w_col[..len] {
                    *value *= taui;
                }
                let dot = ddot_view(
                    ArrayView1::from(&scratch.w_col[..len]),
                    a.slice(s![i + 1..n, i]),
                );
                let alpha = -HALF * taui * dot;
                axpy_view_to_slice(alpha, a.slice(s![i + 1..n, i]), &mut scratch.w_col[..len]);
                write_col(w, i, i + 1, &scratch.w_col[..len]);
                write_col(w, i, 0, &scratch.aux[..i]);
            }
        }
    }

    Ok(())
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
    x: ArrayView1<'_, Real>,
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
        scale_y(&mut y[..m], beta);
        if alpha != ZERO {
            let cols = a.ncols();
            let data = a
                .as_slice_memory_order()
                .expect("DLATRD: matrix storage must be contiguous");
            for row in 0..m {
                let base = (row_start + row) * cols + col_start;
                let mut sum = ZERO;
                for col in 0..n {
                    sum += data[base + col] * x[col];
                }
                y[row] += alpha * sum;
            }
        }
    } else {
        if x.len() < m || y.len() < n {
            return Err(Error::InvalidInput(
                "DLATRD: submatrix DGEMV vector length mismatch".to_string(),
            ));
        }
        scale_y(&mut y[..n], beta);
        if alpha != ZERO {
            let cols = a.ncols();
            let data = a
                .as_slice_memory_order()
                .expect("DLATRD: matrix storage must be contiguous");
            for col in 0..n {
                let mut sum = ZERO;
                for row in 0..m {
                    sum += data[(row_start + row) * cols + col_start + col] * x[row];
                }
                y[col] += alpha * sum;
            }
        }
    }

    Ok(())
}

fn scale_y(y: &mut [Real], beta: Real) {
    if beta == ZERO {
        y.fill(ZERO);
    } else if beta != ONE {
        for value in y {
            *value *= beta;
        }
    }
}

fn dsymv_upper_submatrix_view(
    n: usize,
    alpha: Real,
    a: &Array2<Real>,
    offset: usize,
    x: ArrayView1<'_, Real>,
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

    let cols = a.ncols();
    let data = a
        .as_slice_memory_order()
        .expect("DLATRD: matrix storage must be contiguous");
    for j in 0..n {
        let temp1 = alpha * x[j];
        let mut temp2 = ZERO;
        for i in 0..j {
            let aij = data[(offset + i) * cols + offset + j];
            y[i] += temp1 * aij;
            temp2 += aij * x[i];
        }
        y[j] += temp1 * data[(offset + j) * cols + offset + j] + alpha * temp2;
    }

    Ok(())
}

fn dsymv_lower_submatrix_view(
    n: usize,
    alpha: Real,
    a: &Array2<Real>,
    offset: usize,
    x: ArrayView1<'_, Real>,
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

    let cols = a.ncols();
    let data = a
        .as_slice_memory_order()
        .expect("DLATRD: matrix storage must be contiguous");
    for j in 0..n {
        let temp1 = alpha * x[j];
        let mut temp2 = ZERO;
        y[j] += temp1 * data[(offset + j) * cols + offset + j];
        for i in (j + 1)..n {
            let aij = data[(offset + i) * cols + offset + j];
            y[i] += temp1 * aij;
            temp2 += aij * x[i];
        }
        y[j] += alpha * temp2;
    }

    Ok(())
}

fn resize_and_zero(values: &mut Vec<Real>, len: usize) {
    values.resize(len, ZERO);
    values[..len].fill(ZERO);
}

fn axpy_view_to_slice(alpha: Real, x: ArrayView1<'_, Real>, y: &mut [Real]) {
    debug_assert_eq!(x.len(), y.len());
    if alpha == ZERO {
        return;
    }
    for i in 0..y.len() {
        y[i] += alpha * x[i];
    }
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
