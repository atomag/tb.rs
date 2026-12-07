//! DLATRD: Reduce a real symmetric matrix to tridiagonal form.
//!
//! Translated from LAPACK's `dlatrd.f`.
//! This mirrors the auxiliary blocked reduction used by `DSYTRD`.

use crate::{Error, Real, Result};
use ndarray::{linalg::general_mat_vec_mul, s, Array2, ArrayView1, ArrayViewMut1};

use super::support::{lsame, xerbla};
use super::vector_view::{ddot_view, dlarfg_view};

const ZERO: Real = 0.0;
const ONE: Real = 1.0;
const HALF: Real = 0.5;
pub(crate) struct DlatrdScratch {
    w_col: Vec<Real>,
    aux: Vec<Real>,
    v_col: Vec<Real>,
}

impl DlatrdScratch {
    pub(crate) fn new() -> Self {
        Self {
            w_col: Vec::new(),
            aux: Vec::new(),
            v_col: Vec::new(),
        }
    }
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

    dlatrd_panel(uplo, n, nb, a, e, tau, w, scratch)
}

#[allow(clippy::too_many_arguments, clippy::many_single_char_names)]
fn dlatrd_panel(
    uplo: char,
    n: usize,
    nb: usize,
    a: &mut Array2<Real>,
    e: &mut [Real],
    tau: &mut [Real],
    w: &mut Array2<Real>,
    scratch: &mut DlatrdScratch,
) -> Result<()> {

    if lsame(uplo, 'U') {
        // Upper triangle: reduce the last NB columns.
        for i1 in ((n - nb + 1)..=n).rev() {
            let iw = i1 + nb - n - 1; // zero-based IW index.

            if i1 < n {
                let m = i1;
                let ncols_block = n - i1;
                apply_double_gemv_column_update(
                    a,
                    w,
                    0,
                    i1 - 1,
                    i1,
                    0,
                    iw + 1,
                    i1 - 1,
                    m,
                    ncols_block,
                    &mut scratch.w_col,
                )?;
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
                copy_column_segment(a, 0, i1 - 1, k, &mut scratch.v_col)?;
                let v_col = &scratch.v_col[..k];

                // Compute W(1:i, iw).
                resize_and_zero(&mut scratch.w_col, k);
                dsymv_upper_submatrix_view(k, ONE, a, 0, v_col, ZERO, &mut scratch.w_col)?;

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
                        ArrayView1::from(v_col),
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
                        ArrayView1::from(v_col),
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
                    ArrayView1::from(v_col),
                );
                let alpha = -HALF * taui * dot;
                axpy_view_to_slice(alpha, ArrayView1::from(v_col), &mut scratch.w_col[..k]);
                write_col(w, iw, 0, &scratch.w_col[..k]);
            }
        }
    } else {
        // Lower triangle: reduce the first NB columns.
        for i1 in 1..=nb {
            let i = i1 - 1;
            let m = n - i;
            let ncols_block = i1 - 1;

            apply_double_gemv_column_update(
                a,
                w,
                i,
                i,
                0,
                i,
                0,
                i,
                m,
                ncols_block,
                &mut scratch.w_col,
            )?;

            if i1 < n {
                let len = n - i1;
                let mut alpha = a[[i + 1, i]];
                let taui = dlarfg_view(len, &mut alpha, a.slice_mut(s![i + 2..n, i]));
                tau[i] = taui;
                a[[i + 1, i]] = alpha;
                e[i] = a[[i + 1, i]];
                a[[i + 1, i]] = ONE;
                copy_column_segment(a, i + 1, i, len, &mut scratch.v_col)?;
                let v_col = &scratch.v_col[..len];

                // Compute W(i+1:n, i).
                resize_and_zero(&mut scratch.w_col, len);
                dsymv_lower_submatrix_view(len, ONE, a, i + 1, v_col, ZERO, &mut scratch.w_col)?;

                resize_and_zero(&mut scratch.aux, i);

                dgemv_submatrix(
                    'T',
                    len,
                    i,
                    ONE,
                    w,
                    i + 1,
                    0,
                    ArrayView1::from(v_col),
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
                    ArrayView1::from(v_col),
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
                    ArrayView1::from(v_col),
                );
                let alpha = -HALF * taui * dot;
                axpy_view_to_slice(alpha, ArrayView1::from(v_col), &mut scratch.w_col[..len]);
                write_col(w, i, i + 1, &scratch.w_col[..len]);
                write_col(w, i, 0, &scratch.aux[..i]);
            }
        }
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn apply_double_gemv_column_update(
    a: &mut Array2<Real>,
    w: &Array2<Real>,
    target_row_start: usize,
    target_col: usize,
    a_panel_col_start: usize,
    w_panel_row_start: usize,
    w_panel_col_start: usize,
    x_row: usize,
    rows: usize,
    cols: usize,
    work: &mut Vec<Real>,
) -> Result<()> {
    if rows == 0 || cols == 0 {
        return Ok(());
    }
    if a.nrows() < target_row_start + rows
        || a.ncols() <= target_col
        || a.nrows() <= x_row
        || a.ncols() < a_panel_col_start + cols
        || w.nrows() < w_panel_row_start + rows
        || w.nrows() <= x_row
        || w.ncols() < w_panel_col_start + cols
    {
        return Err(Error::InvalidInput(
            "DLATRD: double GEMV column update dimensions exceed inputs".to_string(),
        ));
    }

    resize_and_zero(work, rows);
    dgemv_submatrix(
        'N',
        rows,
        cols,
        -ONE,
        a,
        target_row_start,
        a_panel_col_start,
        w.slice(s![x_row, w_panel_col_start..(w_panel_col_start + cols)]),
        ZERO,
        work,
    )?;
    dgemv_submatrix(
        'N',
        rows,
        cols,
        -ONE,
        w,
        w_panel_row_start,
        w_panel_col_start,
        a.slice(s![x_row, a_panel_col_start..(a_panel_col_start + cols)]),
        ONE,
        work,
    )?;
    add_slice_to_col(a, target_row_start, target_col, &work[..rows]);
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
            let a_view = a.slice(s![row_start..(row_start + m), col_start..(col_start + n)]);
            let x_view = x.slice(s![..n]);
            let mut y_view = ArrayViewMut1::from(&mut y[..m]);
            general_mat_vec_mul(alpha, &a_view, &x_view, ONE, &mut y_view);
        }
    } else {
        if x.len() < m || y.len() < n {
            return Err(Error::InvalidInput(
                "DLATRD: submatrix DGEMV vector length mismatch".to_string(),
            ));
        }
        scale_y(&mut y[..n], beta);
        if alpha != ZERO {
            dgemv_transpose_submatrix_rows(alpha, a, row_start, col_start, m, n, x, y)?;
        }
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn dgemv_transpose_submatrix_rows(
    alpha: Real,
    a: &Array2<Real>,
    row_start: usize,
    col_start: usize,
    m: usize,
    n: usize,
    x: ArrayView1<'_, Real>,
    y: &mut [Real],
) -> Result<()> {
    let cols = a.ncols();
    let data = a
        .as_slice_memory_order()
        .expect("DLATRD: matrix storage must be contiguous");
    let y = &mut y[..n];
    if let Some(x_slice) = x.slice(s![..m]).as_slice_memory_order() {
        for row in 0..m {
            let scale = alpha * x_slice[row];
            if scale != ZERO {
                let row_base = (row_start + row) * cols + col_start;
                axpy_slice(scale, &data[row_base..(row_base + n)], y);
            }
        }
    } else {
        for row in 0..m {
            let scale = alpha * x[row];
            if scale != ZERO {
                let row_base = (row_start + row) * cols + col_start;
                axpy_slice(scale, &data[row_base..(row_base + n)], y);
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

fn copy_column_segment(
    src: &Array2<Real>,
    row_start: usize,
    col: usize,
    len: usize,
    out: &mut Vec<Real>,
) -> Result<()> {
    if src.nrows() < row_start + len || src.ncols() <= col {
        return Err(Error::InvalidInput(
            "DLATRD: column copy dimensions exceed source matrix".to_string(),
        ));
    }
    out.resize(len, ZERO);
    let cols = src.ncols();
    let data = src
        .as_slice_memory_order()
        .expect("DLATRD: matrix storage must be contiguous");
    for row_off in 0..len {
        out[row_off] = data[(row_start + row_off) * cols + col];
    }
    Ok(())
}

fn add_slice_to_col(dst: &mut Array2<Real>, row_start: usize, col: usize, values: &[Real]) {
    let cols = dst.ncols();
    let data = dst
        .as_slice_memory_order_mut()
        .expect("DLATRD: matrix storage must be contiguous");
    for (row_off, value) in values.iter().enumerate() {
        data[(row_start + row_off) * cols + col] += *value;
    }
}

fn dsymv_upper_submatrix_view(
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

    let cols = a.ncols();
    let data = a
        .as_slice_memory_order()
        .expect("DLATRD: matrix storage must be contiguous");
    let x = &x[..n];
    let y = &mut y[..n];
    for row in 0..n {
        let base = (offset + row) * cols + offset;
        let xi = x[row];
        let mut sum = data[base + row] * xi;
        if row + 1 < n {
            let a_tail = &data[(base + row + 1)..(base + n)];
            sum += dot_axpy_slice(alpha * xi, a_tail, &x[(row + 1)..n], &mut y[(row + 1)..n]);
        }
        y[row] += alpha * sum;
    }

    Ok(())
}

fn dsymv_lower_submatrix_view(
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

    let cols = a.ncols();
    let data = a
        .as_slice_memory_order()
        .expect("DLATRD: matrix storage must be contiguous");
    let x = &x[..n];
    let y = &mut y[..n];
    for row in 0..n {
        let base = (offset + row) * cols + offset;
        let xi = x[row];
        let mut sum = data[base + row] * xi;
        if row > 0 {
            let a_prefix = &data[base..(base + row)];
            sum += dot_axpy_slice(alpha * xi, a_prefix, &x[..row], &mut y[..row]);
        }
        y[row] += alpha * sum;
    }

    Ok(())
}

/// Accumulate a row dot product and its symmetric transpose update in one pass.
/// Four independent lanes shorten the reduction dependency chain and expose
/// fixed-size arrays to vectorization. The scalar remainder keeps all tails.
/// The caller has validated equal extents; no allocation or unsafe indexing.
#[inline]
fn dot_axpy_slice(alpha: Real, a: &[Real], x: &[Real], y: &mut [Real]) -> Real {
    debug_assert_eq!(a.len(), x.len());
    debug_assert_eq!(a.len(), y.len());
    if alpha == ZERO {
        return dot_slice(a, x);
    }
    let (a4, ar) = a.as_chunks::<4>();
    let (x4, xr) = x.as_chunks::<4>();
    let (y4, yr) = y.as_chunks_mut::<4>();
    let mut sums = [ZERO; 4];
    for ((a, x), y) in a4.iter().zip(x4).zip(y4) {
        for lane in 0..4 {
            sums[lane] += a[lane] * x[lane];
            y[lane] += alpha * a[lane];
        }
    }
    let mut sum = (sums[0] + sums[1]) + (sums[2] + sums[3]);
    for ((&a, &x), y) in ar.iter().zip(xr).zip(yr) {
        sum += a * x;
        *y += alpha * a;
    }
    sum
}

fn dot_slice(x: &[Real], y: &[Real]) -> Real {
    debug_assert_eq!(x.len(), y.len());
    x.iter()
        .zip(y.iter())
        .map(|(x_value, y_value)| x_value * y_value)
        .sum()
}

fn axpy_slice(alpha: Real, x: &[Real], y: &mut [Real]) {
    debug_assert_eq!(x.len(), y.len());
    if alpha == ZERO {
        return;
    }
    for (y_value, x_value) in y.iter_mut().zip(x.iter()) {
        *y_value += alpha * x_value;
    }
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
    let cols = dst.ncols();
    let data = dst
        .as_slice_memory_order_mut()
        .expect("DLATRD: matrix storage must be contiguous");
    for (row_off, value) in values.iter().enumerate() {
        data[(start + row_off) * cols + col] = *value;
    }
}
