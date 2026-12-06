//! DLATRD: Reduce a real symmetric matrix to tridiagonal form.
//!
//! Translated from LAPACK's `dlatrd.f`.
//! This mirrors the auxiliary blocked reduction used by `DSYTRD`.

use crate::parallel::{parallel_for, thread_count, with_parallel_team, ParallelTeam};
use crate::{Error, Real, Result};
use ndarray::{linalg::general_mat_vec_mul, s, Array2, ArrayView1, ArrayViewMut1};

use super::support::{lsame, xerbla};
use super::vector_view::{ddot_view, dlarfg_view};

const ZERO: Real = 0.0;
const ONE: Real = 1.0;
const HALF: Real = 0.5;
// Post-P1/P2 Apple-Silicon caffeine10 screening places the tiled-kernel
// crossover at 15,000 units of symmetric matvec work per worker. A final
// seven-pair screen found 7,500 slower for GFN2 and a negative median paired
// gain for both methods. Keep the established threshold elsewhere until
// equivalent architecture-specific measurements exist.
#[cfg(target_arch = "aarch64")]
const DLATRD_SYMV_MIN_WORK_PER_THREAD: usize = 15_000;
#[cfg(not(target_arch = "aarch64"))]
const DLATRD_SYMV_MIN_WORK_PER_THREAD: usize = 120_000;
const DLATRD_SYMV_TILE: usize = 32;
#[cfg(target_arch = "aarch64")]
const CACHE_LINE_BYTES: usize = 128;
#[cfg(not(target_arch = "aarch64"))]
const CACHE_LINE_BYTES: usize = 64;
const CACHE_LINE_DOUBLES: usize = CACHE_LINE_BYTES / std::mem::size_of::<Real>();

pub(crate) struct DlatrdScratch {
    w_col: Vec<Real>,
    aux: Vec<Real>,
    v_col: Vec<Real>,
    partial_y: Vec<Real>,
}

impl DlatrdScratch {
    pub(crate) fn new() -> Self {
        Self {
            w_col: Vec::new(),
            aux: Vec::new(),
            v_col: Vec::new(),
            partial_y: Vec::new(),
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
    if symv_workers > 1 {
        return with_parallel_team(symv_workers, |team| {
            dlatrd_panel_with_team(uplo, n, nb, a, e, tau, w, scratch, Some(team))
        });
    }
    dlatrd_panel_with_team(uplo, n, nb, a, e, tau, w, scratch, None)
}

#[allow(clippy::too_many_arguments, clippy::many_single_char_names)]
fn dlatrd_panel_with_team(
    uplo: char,
    n: usize,
    nb: usize,
    a: &mut Array2<Real>,
    e: &mut [Real],
    tau: &mut [Real],
    w: &mut Array2<Real>,
    scratch: &mut DlatrdScratch,
    team: Option<&ParallelTeam<'_>>,
) -> Result<()> {
    let symv_workers = team.map_or(1, ParallelTeam::worker_count);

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
                    team,
                    &mut scratch.partial_y,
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
                    team,
                    &mut scratch.partial_y,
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
    team: Option<&ParallelTeam<'_>>,
    partial_y: &mut Vec<Real>,
) -> Result<()> {
    let workers = team.map_or(workers, ParallelTeam::worker_count);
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

    scale_y(&mut y[..n], beta);
    if alpha == ZERO {
        return Ok(());
    }

    // Keep a complete cache line between the used parts of adjacent private
    // outputs regardless of the Vec's base alignment.
    let stride = n.checked_add(CACHE_LINE_DOUBLES).ok_or_else(|| {
        Error::InvalidInput("DLATRD: symmetric matvec scratch size overflow".to_string())
    })?;
    let required = workers.checked_mul(stride).ok_or_else(|| {
        Error::InvalidInput("DLATRD: symmetric matvec scratch size overflow".to_string())
    })?;
    if partial_y.len() < required {
        partial_y.resize(required, ZERO);
    }

    let cols = a.ncols();
    let data = a
        .as_slice_memory_order()
        .expect("DLATRD: matrix storage must be contiguous");
    let x = &x[..n];
    let tile_count = n.div_ceil(DLATRD_SYMV_TILE);
    let partials = SharedSymvPartials {
        ptr: partial_y.as_mut_ptr(),
        stride,
    };

    let work = |worker| {
        // SAFETY: worker indices are unique within a team step and every used
        // range is stride-separated from every other worker range.
        let partial = unsafe { partials.worker(worker, n) };
        partial.fill(ZERO);
        let mut task = 0usize;
        if upper {
            for tile_row in 0..tile_count {
                let row_start = tile_row * DLATRD_SYMV_TILE;
                let row_end = (row_start + DLATRD_SYMV_TILE).min(n);
                for tile_col in tile_row..tile_count {
                    if task % workers == worker {
                        let col_start = tile_col * DLATRD_SYMV_TILE;
                        let col_end = (col_start + DLATRD_SYMV_TILE).min(n);
                        if tile_row == tile_col {
                            accumulate_upper_diagonal_tile(
                                data, cols, offset, row_start, row_end, x, partial,
                            );
                        } else {
                            accumulate_offdiagonal_tile(
                                data, cols, offset, row_start, row_end, col_start, col_end, x,
                                partial,
                            );
                        }
                    }
                    task += 1;
                }
            }
        } else {
            for tile_row in 0..tile_count {
                let row_start = tile_row * DLATRD_SYMV_TILE;
                let row_end = (row_start + DLATRD_SYMV_TILE).min(n);
                for tile_col in 0..=tile_row {
                    if task % workers == worker {
                        let col_start = tile_col * DLATRD_SYMV_TILE;
                        let col_end = (col_start + DLATRD_SYMV_TILE).min(n);
                        if tile_row == tile_col {
                            accumulate_lower_diagonal_tile(
                                data, cols, offset, row_start, row_end, x, partial,
                            );
                        } else {
                            accumulate_offdiagonal_tile(
                                data, cols, offset, row_start, row_end, col_start, col_end, x,
                                partial,
                            );
                        }
                    }
                    task += 1;
                }
            }
        }
    };

    if let Some(team) = team {
        team.run(work);
    } else {
        parallel_for(workers, work);
    }
    drop(partials);

    // Reduction order is fixed by worker index and independent of completion
    // order, making a selected worker count reproducible.
    for worker in 0..workers {
        let start = worker * stride;
        axpy_slice(alpha, &partial_y[start..(start + n)], &mut y[..n]);
    }
    Ok(())
}

struct SharedSymvPartials {
    ptr: *mut Real,
    stride: usize,
}

// SAFETY: each worker receives one non-overlapping private output and a full
// cache-line gap separates adjacent used ranges.
unsafe impl Sync for SharedSymvPartials {}

impl SharedSymvPartials {
    #[allow(clippy::mut_from_ref)]
    unsafe fn worker(&self, worker: usize, n: usize) -> &mut [Real] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr.add(worker * self.stride), n) }
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn accumulate_offdiagonal_tile(
    data: &[Real],
    cols: usize,
    offset: usize,
    row_start: usize,
    row_end: usize,
    col_start: usize,
    col_end: usize,
    x: &[Real],
    partial: &mut [Real],
) {
    debug_assert!(row_end <= col_start || col_end <= row_start);
    let x_cols = &x[col_start..col_end];
    for row in row_start..row_end {
        let base = (offset + row) * cols + offset;
        let values = &data[(base + col_start)..(base + col_end)];
        let xi = x[row];
        let mut row_sum = ZERO;
        {
            let partial_cols = &mut partial[col_start..col_end];
            for ((&value, &xj), target) in values.iter().zip(x_cols).zip(partial_cols) {
                row_sum += value * xj;
                *target += value * xi;
            }
        }
        partial[row] += row_sum;
    }
}

#[inline(always)]
fn accumulate_upper_diagonal_tile(
    data: &[Real],
    cols: usize,
    offset: usize,
    start: usize,
    end: usize,
    x: &[Real],
    partial: &mut [Real],
) {
    for row in start..end {
        let base = (offset + row) * cols + offset;
        let xi = x[row];
        let mut row_sum = data[base + row] * xi;
        if row + 1 < end {
            let values = &data[(base + row + 1)..(base + end)];
            let x_tail = &x[(row + 1)..end];
            let partial_tail = &mut partial[(row + 1)..end];
            for ((&value, &xj), target) in values.iter().zip(x_tail).zip(partial_tail) {
                row_sum += value * xj;
                *target += value * xi;
            }
        }
        partial[row] += row_sum;
    }
}

#[inline(always)]
fn accumulate_lower_diagonal_tile(
    data: &[Real],
    cols: usize,
    offset: usize,
    start: usize,
    end: usize,
    x: &[Real],
    partial: &mut [Real],
) {
    for row in start..end {
        let base = (offset + row) * cols + offset;
        let xi = x[row];
        let mut row_sum = data[base + row] * xi;
        if start < row {
            let values = &data[(base + start)..(base + row)];
            let x_prefix = &x[start..row];
            let partial_prefix = &mut partial[start..row];
            for ((&value, &xj), target) in values.iter().zip(x_prefix).zip(partial_prefix) {
                row_sum += value * xj;
                *target += value * xi;
            }
        }
        partial[row] += row_sum;
    }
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

#[cfg(test)]
mod tests {
    use super::*;

    fn reference_symv(
        upper: bool,
        n: usize,
        alpha: Real,
        a: &Array2<Real>,
        offset: usize,
        x: &[Real],
        beta: Real,
        y: &mut [Real],
    ) {
        if beta == ZERO {
            y.fill(ZERO);
        } else {
            for v in y.iter_mut() {
                *v *= beta;
            }
        }
        if alpha == ZERO {
            return;
        }
        let data = a.as_slice().unwrap();
        let stride = a.ncols();
        for row in 0..n {
            let base = (offset + row) * stride + offset;
            let range = if upper { row + 1..n } else { 0..row };
            let mut sum = data[base + row] * x[row];
            sum += dot_slice(
                &data[base + range.start..base + range.end],
                &x[range.clone()],
            );
            axpy_slice(
                alpha * x[row],
                &data[base + range.start..base + range.end],
                &mut y[range],
            );
            y[row] += alpha * sum;
        }
    }

    #[test]
    fn fused_symv_matches_unfused_with_offsets_tails_and_poisoned_triangle() {
        for n in [0_usize, 1, 2, 3, 4, 7, 31, 33, 65, 127, 257] {
            let offset = 3;
            let extent = n + offset + 2;
            let x: Vec<Real> = (0..n)
                .map(|i| ((i * 19 % 41) as Real - 20.0) / 37.0)
                .collect();
            for upper in [false, true] {
                let a = Array2::from_shape_fn((extent, extent), |(r, c)| {
                    if (upper && r > c) || (!upper && r < c) {
                        Real::NAN
                    } else {
                        ((r * 17 + c * 13) % 31) as Real / 27.0 - 0.5
                    }
                });
                for alpha in [ZERO, 0.625, -0.5] {
                    for beta in [ZERO, ONE, -0.375] {
                        let mut expected = vec![0.123; n];
                        let mut actual = expected.clone();
                        reference_symv(upper, n, alpha, &a, offset, &x, beta, &mut expected);
                        if upper {
                            dsymv_upper_submatrix_view(n, alpha, &a, offset, &x, beta, &mut actual)
                                .unwrap();
                        } else {
                            dsymv_lower_submatrix_view(n, alpha, &a, offset, &x, beta, &mut actual)
                                .unwrap();
                        }
                        assert!(
                            actual
                                .iter()
                                .zip(&expected)
                                .all(|(a, b)| a.is_finite() && (a - b).abs() < 5e-13),
                            "fused SYMV differs n={n} upper={upper} alpha={alpha} beta={beta}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn tiled_symv_matches_serial() {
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
            let mut partial_y = Vec::new();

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
                        None,
                        &mut partial_y,
                    )
                    .unwrap();

                    for (index, (&actual, &expected)) in actual.iter().zip(&expected).enumerate() {
                        assert!(
                            (actual - expected).abs() < 2.0e-14,
                            "tiled SYMV differs for n={n}, upper={upper}, workers={workers}, index={index}: actual={actual:e} expected={expected:e}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn panel_team_dlatrd_matches_serial_and_repeats() {
        let n = 67usize;
        let nb = 8usize;
        let base = Array2::from_shape_fn((n, n), |(row, col)| {
            let low = row.min(col);
            let high = row.max(col);
            let value = (((low * 31 + high * 17 + 13) % 101) as Real - 50.0) / 211.0;
            if row == col {
                value + 3.0 + row as Real / n as Real
            } else {
                value
            }
        });

        for uplo in ['U', 'L'] {
            let mut serial_a = base.clone();
            let mut serial_e = vec![ZERO; n - 1];
            let mut serial_tau = vec![ZERO; n - 1];
            let mut serial_w = Array2::zeros((n, nb));
            let mut serial_scratch = DlatrdScratch::new();
            dlatrd_panel_with_team(
                uplo,
                n,
                nb,
                &mut serial_a,
                &mut serial_e,
                &mut serial_tau,
                &mut serial_w,
                &mut serial_scratch,
                None,
            )
            .unwrap();

            let (parallel, repeat) = with_parallel_team(4, |team| {
                let run = || {
                    let mut a = base.clone();
                    let mut e = vec![ZERO; n - 1];
                    let mut tau = vec![ZERO; n - 1];
                    let mut w = Array2::zeros((n, nb));
                    let mut scratch = DlatrdScratch::new();
                    dlatrd_panel_with_team(
                        uplo,
                        n,
                        nb,
                        &mut a,
                        &mut e,
                        &mut tau,
                        &mut w,
                        &mut scratch,
                        Some(team),
                    )
                    .unwrap();
                    (a, e, tau, w)
                };
                (run(), run())
            });
            let (parallel_a, parallel_e, parallel_tau, parallel_w) = parallel;
            let (repeat_a, repeat_e, repeat_tau, repeat_w) = repeat;

            for (name, serial, parallel) in [
                (
                    "matrix",
                    serial_a.as_slice().unwrap(),
                    parallel_a.as_slice().unwrap(),
                ),
                ("offdiagonal", serial_e.as_slice(), parallel_e.as_slice()),
                ("reflector", serial_tau.as_slice(), parallel_tau.as_slice()),
                (
                    "workspace",
                    serial_w.as_slice().unwrap(),
                    parallel_w.as_slice().unwrap(),
                ),
            ] {
                for (index, (&lhs, &rhs)) in serial.iter().zip(parallel).enumerate() {
                    assert!(
                        (lhs - rhs).abs() < 2.0e-11,
                        "panel-team {name} differs for uplo={uplo}, index={index}: serial={lhs:e} parallel={rhs:e}"
                    );
                }
            }

            for (name, first, second) in [
                (
                    "matrix",
                    parallel_a.as_slice().unwrap(),
                    repeat_a.as_slice().unwrap(),
                ),
                ("offdiagonal", parallel_e.as_slice(), repeat_e.as_slice()),
                ("reflector", parallel_tau.as_slice(), repeat_tau.as_slice()),
                (
                    "workspace",
                    parallel_w.as_slice().unwrap(),
                    repeat_w.as_slice().unwrap(),
                ),
            ] {
                for (index, (&lhs, &rhs)) in first.iter().zip(second).enumerate() {
                    assert_eq!(
                        lhs.to_bits(),
                        rhs.to_bits(),
                        "panel-team {name} is nondeterministic for uplo={uplo}, index={index}"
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
