//! DLATRD: Reduce a real symmetric matrix to tridiagonal form.
//!
//! Translated from LAPACK's `dlatrd.f`.
//! This mirrors the auxiliary blocked reduction used by `DSYTRD`.

use crate::parallel::{parallel_for, thread_count};
use crate::{Error, Real, Result};
use ndarray::{linalg::general_mat_vec_mul, s, Array2, ArrayView1, ArrayViewMut1};

use super::support::{lsame, xerbla};
use super::vector_view::{ddot_view, dlarfg_view};

const ZERO: Real = 0.0;
const ONE: Real = 1.0;
const HALF: Real = 0.5;
// A symmetric output entry visits O(n) matrix elements. This floor keeps the
// 396-AO case serial, uses two workers near 528, and five near 792 when the
// caller requests enough workers. Those crossover choices passed the paired
// Apple arm64 campaign recorded with this implementation.
const DLATRD_SYMV_MIN_WORK_PER_THREAD: usize = 120_000;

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

    let symv_workers = thread_count(n, n.saturating_mul(n), DLATRD_SYMV_MIN_WORK_PER_THREAD);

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
                dsymv_submatrix_output_parallel_with_threads(
                    true,
                    k,
                    ONE,
                    a,
                    0,
                    v_col,
                    ZERO,
                    &mut scratch.w_col,
                    symv_workers,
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
                dsymv_submatrix_output_parallel_with_threads(
                    false,
                    len,
                    ONE,
                    a,
                    i + 1,
                    v_col,
                    ZERO,
                    &mut scratch.w_col,
                    symv_workers,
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
            sum += dot_slice(a_tail, &x[(row + 1)..n]);
            axpy_slice(alpha * xi, a_tail, &mut y[(row + 1)..n]);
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
            sum += dot_slice(a_prefix, &x[..row]);
            axpy_slice(alpha * xi, a_prefix, &mut y[..row]);
        }
        y[row] += alpha * sum;
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn dsymv_submatrix_output_parallel_with_threads(
    upper: bool,
    n: usize,
    alpha: Real,
    a: &Array2<Real>,
    offset: usize,
    x: &[Real],
    beta: Real,
    y: &mut [Real],
    workers: usize,
) -> Result<()> {
    assert!(workers > 0, "DLATRD SYMV worker count must be positive");
    if workers == 1 || n < 2 {
        return if upper {
            dsymv_upper_submatrix_view(n, alpha, a, offset, x, beta, y)
        } else {
            dsymv_lower_submatrix_view(n, alpha, a, offset, x, beta, y)
        };
    }
    if a.nrows() < offset + n || a.ncols() < offset + n || x.len() < n || y.len() < n {
        return Err(Error::InvalidInput(
            "DLATRD: parallel submatrix DSYMV dimensions exceed inputs".to_string(),
        ));
    }

    let workers = workers.min(n);
    let cols = a.ncols();
    let data = a
        .as_slice_memory_order()
        .expect("DLATRD: matrix storage must be contiguous");
    let x = &x[..n];
    let output = SharedSymvOutput(y.as_mut_ptr());

    parallel_for(workers, |worker| {
        let start = n * worker / workers;
        let end = n * (worker + 1) / workers;
        // SAFETY: worker intervals are deterministic, contiguous, disjoint,
        // and cover 0..n exactly. A and X remain immutable until the cohort
        // completes.
        let owned = unsafe { output.range(start, end - start) };
        scale_y(owned, beta);
        if alpha == ZERO {
            return;
        }

        if upper {
            for source in 0..n {
                let source_base = (offset + source) * cols + offset;
                let first_target = (source + 1).max(start);
                if first_target < end {
                    axpy_slice(
                        alpha * x[source],
                        &data[(source_base + first_target)..(source_base + end)],
                        &mut owned[(first_target - start)..],
                    );
                }
                if (start..end).contains(&source) {
                    let mut sum = data[source_base + source] * x[source];
                    if source + 1 < n {
                        sum += dot_slice(
                            &data[(source_base + source + 1)..(source_base + n)],
                            &x[(source + 1)..n],
                        );
                    }
                    owned[source - start] += alpha * sum;
                }
            }
        } else {
            for source in 0..n {
                let source_base = (offset + source) * cols + offset;
                let last_target = source.min(end);
                if start < last_target {
                    axpy_slice(
                        alpha * x[source],
                        &data[(source_base + start)..(source_base + last_target)],
                        &mut owned[..(last_target - start)],
                    );
                }
                if (start..end).contains(&source) {
                    let mut sum = data[source_base + source] * x[source];
                    if source > 0 {
                        sum += dot_slice(&data[source_base..(source_base + source)], &x[..source]);
                    }
                    owned[source - start] += alpha * sum;
                }
            }
        }
    });
    Ok(())
}

struct SharedSymvOutput(*mut Real);

// SAFETY: callers create disjoint output intervals before exposing mutable
// slices to cohort workers, and do not access the output until the cohort
// completes.
unsafe impl Sync for SharedSymvOutput {}

impl SharedSymvOutput {
    // The immutable wrapper is shared only so cohort workers can derive mutually
    // disjoint mutable ranges. The caller-enforced partition is documented above.
    #[allow(clippy::mut_from_ref)]
    unsafe fn range(&self, start: usize, len: usize) -> &mut [Real] {
        unsafe { std::slice::from_raw_parts_mut(self.0.add(start), len) }
    }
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn output_owned_symv_matches_serial_bitwise() {
        for n in [31usize, 32, 33, 67, 127] {
            let offset = 3usize;
            let order = n + offset + 4;
            let a = Array2::from_shape_fn((order, order), |(row, col)| {
                let low = row.min(col);
                let high = row.max(col);
                (((low * 29 + high * 17 + 11) % 97) as Real - 48.0) / 113.0
            });
            let x = (0..n)
                .map(|index| (((index * 19 + 7) % 53) as Real - 26.0) / 61.0)
                .collect::<Vec<_>>();
            let initial = (0..n)
                .map(|index| (((index * 23 + 5) % 47) as Real - 23.0) / 59.0)
                .collect::<Vec<_>>();

            for upper in [true, false] {
                let mut expected = initial.clone();
                if upper {
                    dsymv_upper_submatrix_view(n, 0.625, &a, offset, &x, -0.375, &mut expected)
                        .unwrap();
                } else {
                    dsymv_lower_submatrix_view(n, 0.625, &a, offset, &x, -0.375, &mut expected)
                        .unwrap();
                }

                for workers in 2..=11 {
                    let mut actual = initial.clone();
                    dsymv_submatrix_output_parallel_with_threads(
                        upper,
                        n,
                        0.625,
                        &a,
                        offset,
                        &x,
                        -0.375,
                        &mut actual,
                        workers,
                    )
                    .unwrap();

                    assert_eq!(
                        actual
                            .iter()
                            .map(|value| value.to_bits())
                            .collect::<Vec<_>>(),
                        expected
                            .iter()
                            .map(|value| value.to_bits())
                            .collect::<Vec<_>>(),
                        "output-owned SYMV differs for n={n}, upper={upper}, workers={workers}"
                    );
                }
            }
        }
    }

    #[test]
    fn dlatrd_panel_column_update_matches_scalar_reference() {
        let mut a = Array2::from_shape_fn((6, 6), |(i, j)| {
            (((i + 2) * (j + 5)) as Real).sin() * 0.25 + 0.02 * (i + j) as Real
        });
        let w = Array2::from_shape_fn((6, 3), |(i, j)| {
            (((i + 7) * (j + 3)) as Real).cos() * 0.17 - 0.01 * i as Real
        });

        let mut expected_upper = a.clone();
        for col_off in 0..2 {
            let scale = -w[[3, 1 + col_off]];
            for row in 0..4 {
                expected_upper[[row, 3]] += scale * a[[row, 4 + col_off]];
            }
        }
        for col_off in 0..2 {
            let scale = -a[[3, 4 + col_off]];
            for row in 0..4 {
                expected_upper[[row, 3]] += scale * w[[row, 1 + col_off]];
            }
        }
        let mut work_col = Vec::new();
        apply_double_gemv_column_update(&mut a, &w, 0, 3, 4, 0, 1, 3, 4, 2, &mut work_col).unwrap();
        for row in 0..4 {
            assert!(
                (a[[row, 3]] - expected_upper[[row, 3]]).abs() < 1.0e-12,
                "upper column update mismatch at row {row}"
            );
        }

        let mut expected_lower = a.clone();
        for col in 0..2 {
            let scale = -w[[2, col]];
            for row_off in 0..4 {
                expected_lower[[2 + row_off, 2]] += scale * a[[2 + row_off, col]];
            }
        }
        for col in 0..2 {
            let scale = -a[[2, col]];
            for row_off in 0..4 {
                expected_lower[[2 + row_off, 2]] += scale * w[[2 + row_off, col]];
            }
        }
        apply_double_gemv_column_update(&mut a, &w, 2, 2, 0, 2, 0, 2, 4, 2, &mut work_col).unwrap();
        for row in 2..6 {
            assert!(
                (a[[row, 2]] - expected_lower[[row, 2]]).abs() < 1.0e-12,
                "lower column update mismatch at row {row}"
            );
        }
    }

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
