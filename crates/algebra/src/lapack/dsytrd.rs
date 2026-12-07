//! DSYTRD: reduce a real symmetric matrix to tridiagonal form.
//!
//! Translated from LAPACK's `dsytrd.f`.

use crate::parallel::{balanced_ranges, parallel_for, thread_count};
use crate::{Error, Real, Result};
use ndarray::{s, Array2, ArrayView2, ArrayViewMut2, ShapeBuilder};

use super::dgemm::dgemm_mat_mul;
use super::dlatrd::{dlatrd_with_scratch, DlatrdScratch};
use super::dsytd2::dsytd2;
use super::ilaenv::ilaenv;
use super::support::{lsame, xerbla};

const ZERO: Real = 0.0;
const ONE: Real = 1.0;
const DSYTRD_UPDATE_TILE: usize = 64;
const DSYTRD_GEMM_UPDATE_MIN_N: usize = 96;
const DSYTRD_STRIPE_MIN_WORK_PER_THREAD: usize = 1_000_000;
const DSYTRD_STRIPE_MIN_THREADS: usize = 4;

pub(crate) struct DsytrdScratch {
    work: Array2<Real>,
    sub_a: Array2<Real>,
    update_tile: Array2<Real>,
    dlatrd: DlatrdScratch,
}

impl DsytrdScratch {
    pub(crate) fn new() -> Self {
        Self {
            work: Array2::zeros((0, 0)),
            sub_a: Array2::zeros((0, 0)),
            update_tile: Array2::zeros((0, 0)),
            dlatrd: DlatrdScratch::new(),
        }
    }
}

/// Reduce a real symmetric matrix to real symmetric tridiagonal form.
#[cfg(test)]
pub(crate) fn dsytrd(
    uplo: char,
    a: &mut Array2<Real>,
    d: &mut [Real],
    e: &mut [Real],
    tau: &mut [Real],
) -> Result<()> {
    let mut scratch = DsytrdScratch::new();
    dsytrd_with_scratch(uplo, a, d, e, tau, &mut scratch)
}

/// Reduce a real symmetric matrix to real symmetric tridiagonal form.
pub(crate) fn dsytrd_with_scratch(
    uplo: char,
    a: &mut Array2<Real>,
    d: &mut [Real],
    e: &mut [Real],
    tau: &mut [Real],
    scratch: &mut DsytrdScratch,
) -> Result<()> {
    let n = a.nrows();
    if a.ncols() != n {
        return Err(Error::InvalidInput(
            "DSYTRD: matrix must be square".to_string(),
        ));
    }
    if d.len() != n {
        return Err(Error::InvalidInput(format!(
            "DSYTRD: D length {0} does not match matrix order {1}",
            d.len(),
            n,
        )));
    }

    let offdiag_count = n.saturating_sub(1);
    if e.len() < offdiag_count {
        return Err(Error::InvalidInput(format!(
            "DSYTRD: E length {0} is less than required {1}",
            e.len(),
            offdiag_count,
        )));
    }
    if tau.len() < offdiag_count {
        return Err(Error::InvalidInput(format!(
            "DSYTRD: TAU length {0} is less than required {1}",
            tau.len(),
            offdiag_count,
        )));
    }

    let upper = lsame(uplo, 'U');
    if !upper && !lsame(uplo, 'L') {
        return Err(xerbla("DSYTRD", -1));
    }

    if n == 0 {
        return Ok(());
    }

    let e = &mut e[..offdiag_count];
    let tau = &mut tau[..offdiag_count];

    let mut nx = n;
    let mut nb = ilaenv(1, "DSYTRD", &uplo.to_string(), n as i32, -1, -1, -1) as usize;
    if nb > 1 && nb < n {
        nx = nb.max(ilaenv(3, "DSYTRD", &uplo.to_string(), n as i32, -1, -1, -1) as usize);
        // Fortran allows NX > N here and the blocked loop is skipped. Clamp
        // before using Rust unsigned arithmetic for the loop bounds.
        nx = nx.min(n);
    } else {
        nb = 1;
    }

    if upper {
        let kk = if nb > 1 {
            n - (n - nx).div_ceil(nb) * nb
        } else {
            n
        };

        if nb > 1 {
            let mut i = n - nb;
            loop {
                if i < kk {
                    break;
                }

                let n_panel = i + nb;
                ensure_matrix(&mut scratch.work, n_panel, nb);
                scratch.work.fill(ZERO);
                dlatrd_with_scratch(
                    uplo,
                    n_panel,
                    nb,
                    a,
                    e,
                    tau,
                    &mut scratch.work,
                    &mut scratch.dlatrd,
                )?;

                let update_n = i;
                if update_n > 0 {
                    syr2k_update_from_panel(
                        a,
                        &scratch.work,
                        'U',
                        0,
                        0,
                        i,
                        0,
                        0,
                        update_n,
                        nb,
                        &mut scratch.update_tile,
                    )?;
                }

                for j in i..(i + nb) {
                    a[[j - 1, j]] = e[j - 1];
                    d[j] = a[[j, j]];
                }

                if i < nb {
                    break;
                }
                i -= nb;
            }
        }

        reduce_unblocked_submatrix(uplo, 0, kk, a, &mut d[..kk], e, tau, scratch)?;
        return Ok(());
    }

    let mut i = 0usize;
    if nb > 1 {
        while i < n - nx {
            let n_panel = n - i;
            ensure_matrix(&mut scratch.sub_a, n_panel, n_panel);
            copy_square_submatrix_into(a, i, n_panel, &mut scratch.sub_a)?;
            ensure_matrix(&mut scratch.work, n_panel, nb);
            scratch.work.fill(ZERO);
            dlatrd_with_scratch(
                uplo,
                n_panel,
                nb,
                &mut scratch.sub_a,
                &mut e[i..],
                &mut tau[i..],
                &mut scratch.work,
                &mut scratch.dlatrd,
            )?;
            write_square_submatrix(a, i, &scratch.sub_a)?;

            let update_n = n_panel - nb;
            if update_n > 0 {
                syr2k_update_from_panel(
                    a,
                    &scratch.work,
                    'L',
                    i + nb,
                    i + nb,
                    i,
                    nb,
                    0,
                    update_n,
                    nb,
                    &mut scratch.update_tile,
                )?;
            }

            for j in i..(i + nb) {
                a[[j + 1, j]] = e[j];
                d[j] = a[[j, j]];
            }

            i += nb;
        }
    }

    reduce_unblocked_submatrix(
        uplo,
        i,
        n - i,
        a,
        &mut d[i..],
        &mut e[i..],
        &mut tau[i..],
        scratch,
    )
}

fn reduce_unblocked_submatrix(
    uplo: char,
    offset: usize,
    n: usize,
    a: &mut Array2<Real>,
    d: &mut [Real],
    e: &mut [Real],
    tau: &mut [Real],
    scratch: &mut DsytrdScratch,
) -> Result<()> {
    if offset == 0 && n == a.nrows() {
        return dsytd2(uplo, a, d, e, tau);
    }
    ensure_matrix(&mut scratch.sub_a, n, n);
    copy_square_submatrix_into(a, offset, n, &mut scratch.sub_a)?;
    dsytd2(uplo, &mut scratch.sub_a, d, e, tau)?;
    write_square_submatrix(a, offset, &scratch.sub_a)
}

fn ensure_matrix(matrix: &mut Array2<Real>, rows: usize, cols: usize) {
    if matrix.dim() != (rows, cols) {
        *matrix = Array2::zeros((rows, cols));
    }
}

fn ensure_matrix_at_least(matrix: &mut Array2<Real>, rows: usize, cols: usize) {
    if matrix.nrows() < rows || matrix.ncols() < cols {
        *matrix = Array2::zeros((matrix.nrows().max(rows), matrix.ncols().max(cols)));
    }
}

#[allow(clippy::too_many_arguments)]
fn syr2k_update_from_panel(
    a: &mut Array2<Real>,
    work: &Array2<Real>,
    uplo: char,
    c_offset: usize,
    v_row_offset: usize,
    v_col_offset: usize,
    w_row_offset: usize,
    w_col_offset: usize,
    n: usize,
    k: usize,
    update_tile: &mut Array2<Real>,
) -> Result<()> {
    if a.nrows() < c_offset + n
        || a.ncols() < c_offset + n
        || a.nrows() < v_row_offset + n
        || a.ncols() < v_col_offset + k
        || work.nrows() < w_row_offset + n
        || work.ncols() < w_col_offset + k
    {
        return Err(Error::InvalidInput(
            "DSYTRD: panel update dimensions exceed source matrices".to_string(),
        ));
    }

    if n == 0 || k == 0 {
        return Ok(());
    }

    // DSYTRD only updates the trailing/leading triangle outside the current
    // Householder panel. That column-disjointness lets us read the panel
    // directly from `a` while mutating the triangle, avoiding a full panel pack.
    debug_assert!(
        c_offset + n <= v_col_offset || v_col_offset + k <= c_offset,
        "DSYTRD: panel update requires disjoint panel and target columns",
    );

    if n >= DSYTRD_GEMM_UPDATE_MIN_N && k >= 8 {
        syr2k_update_from_panel_tiled(
            a,
            work,
            uplo,
            c_offset,
            v_row_offset,
            v_col_offset,
            w_row_offset,
            w_col_offset,
            n,
            k,
            update_tile,
        );
    } else if lsame(uplo, 'U') {
        syr2k_update_upper_direct(
            a,
            work,
            c_offset,
            v_row_offset,
            v_col_offset,
            w_row_offset,
            w_col_offset,
            n,
            k,
        );
    } else {
        syr2k_update_lower_direct(
            a,
            work,
            c_offset,
            v_row_offset,
            v_col_offset,
            w_row_offset,
            w_col_offset,
            n,
            k,
        );
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn syr2k_update_from_panel_tiled(
    a: &mut Array2<Real>,
    work: &Array2<Real>,
    uplo: char,
    c_offset: usize,
    v_row_offset: usize,
    v_col_offset: usize,
    w_row_offset: usize,
    w_col_offset: usize,
    n: usize,
    k: usize,
    update_tile: &mut Array2<Real>,
) {
    if thread_count(DSYTRD_STRIPE_MIN_THREADS, DSYTRD_STRIPE_MIN_THREADS, 1)
        >= DSYTRD_STRIPE_MIN_THREADS
    {
        syr2k_update_from_panel_striped(
            a,
            work,
            uplo,
            c_offset,
            v_row_offset,
            v_col_offset,
            w_row_offset,
            w_col_offset,
            n,
            k,
            update_tile,
        );
        return;
    }
    if lsame(uplo, 'U') {
        syr2k_update_upper_tiled(
            a,
            work,
            c_offset,
            v_row_offset,
            v_col_offset,
            w_row_offset,
            w_col_offset,
            n,
            k,
            update_tile,
        );
    } else {
        syr2k_update_lower_tiled(
            a,
            work,
            c_offset,
            v_row_offset,
            v_col_offset,
            w_row_offset,
            w_col_offset,
            n,
            k,
            update_tile,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn syr2k_update_upper_tiled(
    a: &mut Array2<Real>,
    work: &Array2<Real>,
    c_offset: usize,
    v_row_offset: usize,
    v_col_offset: usize,
    w_row_offset: usize,
    w_col_offset: usize,
    n: usize,
    k: usize,
    update_tile: &mut Array2<Real>,
) {
    let a_cols = a.ncols();
    let work_cols = work.ncols();
    let a_ptr = a
        .as_slice_memory_order_mut()
        .expect("DSYTRD: matrix storage must be contiguous")
        .as_mut_ptr();
    let work_ptr = work
        .as_slice_memory_order()
        .expect("DSYTRD: work storage must be contiguous")
        .as_ptr();

    let mut row0 = 0usize;
    while row0 < n {
        let row1 = (row0 + DSYTRD_UPDATE_TILE).min(n);
        let rows = row1 - row0;
        let mut col0 = row0;
        while col0 < n {
            let col1 = (col0 + DSYTRD_UPDATE_TILE).min(n);
            let cols = col1 - col0;

            if row0 == col0 {
                ensure_matrix_at_least(update_tile, rows, cols);
                {
                    let mut tile = update_tile.slice_mut(s![..rows, ..cols]);
                    tile.fill(ZERO);
                    unsafe {
                        let v_rows = matrix_view_from_ptr(
                            a_ptr.cast_const(),
                            a_cols,
                            v_row_offset + row0,
                            v_col_offset,
                            rows,
                            k,
                        );
                        let w_rows = matrix_view_from_ptr(
                            work_ptr,
                            work_cols,
                            w_row_offset + row0,
                            w_col_offset,
                            rows,
                            k,
                        );
                        let v_cols = matrix_view_from_ptr(
                            a_ptr.cast_const(),
                            a_cols,
                            v_row_offset + col0,
                            v_col_offset,
                            cols,
                            k,
                        );
                        let w_cols_view = matrix_view_from_ptr(
                            work_ptr,
                            work_cols,
                            w_row_offset + col0,
                            w_col_offset,
                            cols,
                            k,
                        );
                        dgemm_mat_mul(
                            ONE,
                            v_rows,
                            w_cols_view.reversed_axes(),
                            ZERO,
                            tile.view_mut(),
                        )
                        .expect("DSYTRD: tiled upper update views must be BLAS-compatible");
                        dgemm_mat_mul(ONE, w_rows, v_cols.reversed_axes(), ONE, tile.view_mut())
                            .expect("DSYTRD: tiled upper update views must be BLAS-compatible");
                    }
                }
                subtract_upper_tile(
                    a_ptr,
                    a_cols,
                    c_offset + row0,
                    c_offset + col0,
                    update_tile.slice(s![..rows, ..cols]),
                    rows,
                    cols,
                );
            } else {
                unsafe {
                    let v_rows = matrix_view_from_ptr(
                        a_ptr.cast_const(),
                        a_cols,
                        v_row_offset + row0,
                        v_col_offset,
                        rows,
                        k,
                    );
                    let w_rows = matrix_view_from_ptr(
                        work_ptr,
                        work_cols,
                        w_row_offset + row0,
                        w_col_offset,
                        rows,
                        k,
                    );
                    let v_cols = matrix_view_from_ptr(
                        a_ptr.cast_const(),
                        a_cols,
                        v_row_offset + col0,
                        v_col_offset,
                        cols,
                        k,
                    );
                    let w_cols_view = matrix_view_from_ptr(
                        work_ptr,
                        work_cols,
                        w_row_offset + col0,
                        w_col_offset,
                        cols,
                        k,
                    );
                    let mut c_block = matrix_view_mut_from_ptr(
                        a_ptr,
                        a_cols,
                        c_offset + row0,
                        c_offset + col0,
                        rows,
                        cols,
                    );
                    dgemm_mat_mul(
                        -ONE,
                        v_rows,
                        w_cols_view.reversed_axes(),
                        ONE,
                        c_block.view_mut(),
                    )
                    .expect("DSYTRD: upper update views must be BLAS-compatible");
                    dgemm_mat_mul(
                        -ONE,
                        w_rows,
                        v_cols.reversed_axes(),
                        ONE,
                        c_block.view_mut(),
                    )
                    .expect("DSYTRD: upper update views must be BLAS-compatible");
                }
            }

            col0 += DSYTRD_UPDATE_TILE;
        }
        row0 += DSYTRD_UPDATE_TILE;
    }
}

#[allow(clippy::too_many_arguments)]
fn syr2k_update_lower_tiled(
    a: &mut Array2<Real>,
    work: &Array2<Real>,
    c_offset: usize,
    v_row_offset: usize,
    v_col_offset: usize,
    w_row_offset: usize,
    w_col_offset: usize,
    n: usize,
    k: usize,
    update_tile: &mut Array2<Real>,
) {
    let a_cols = a.ncols();
    let work_cols = work.ncols();
    let a_ptr = a
        .as_slice_memory_order_mut()
        .expect("DSYTRD: matrix storage must be contiguous")
        .as_mut_ptr();
    let work_ptr = work
        .as_slice_memory_order()
        .expect("DSYTRD: work storage must be contiguous")
        .as_ptr();

    let mut row0 = 0usize;
    while row0 < n {
        let row1 = (row0 + DSYTRD_UPDATE_TILE).min(n);
        let rows = row1 - row0;
        let mut col0 = 0usize;
        while col0 <= row0 {
            let col1 = (col0 + DSYTRD_UPDATE_TILE).min(n);
            let cols = col1 - col0;

            if row0 == col0 {
                ensure_matrix_at_least(update_tile, rows, cols);
                {
                    let mut tile = update_tile.slice_mut(s![..rows, ..cols]);
                    tile.fill(ZERO);
                    unsafe {
                        let v_rows = matrix_view_from_ptr(
                            a_ptr.cast_const(),
                            a_cols,
                            v_row_offset + row0,
                            v_col_offset,
                            rows,
                            k,
                        );
                        let w_rows = matrix_view_from_ptr(
                            work_ptr,
                            work_cols,
                            w_row_offset + row0,
                            w_col_offset,
                            rows,
                            k,
                        );
                        let v_cols = matrix_view_from_ptr(
                            a_ptr.cast_const(),
                            a_cols,
                            v_row_offset + col0,
                            v_col_offset,
                            cols,
                            k,
                        );
                        let w_cols_view = matrix_view_from_ptr(
                            work_ptr,
                            work_cols,
                            w_row_offset + col0,
                            w_col_offset,
                            cols,
                            k,
                        );
                        dgemm_mat_mul(
                            ONE,
                            v_rows,
                            w_cols_view.reversed_axes(),
                            ZERO,
                            tile.view_mut(),
                        )
                        .expect("DSYTRD: tiled lower update views must be BLAS-compatible");
                        dgemm_mat_mul(ONE, w_rows, v_cols.reversed_axes(), ONE, tile.view_mut())
                            .expect("DSYTRD: tiled lower update views must be BLAS-compatible");
                    }
                }
                subtract_lower_tile(
                    a_ptr,
                    a_cols,
                    c_offset + row0,
                    c_offset + col0,
                    update_tile.slice(s![..rows, ..cols]),
                    rows,
                    cols,
                );
            } else {
                unsafe {
                    let v_rows = matrix_view_from_ptr(
                        a_ptr.cast_const(),
                        a_cols,
                        v_row_offset + row0,
                        v_col_offset,
                        rows,
                        k,
                    );
                    let w_rows = matrix_view_from_ptr(
                        work_ptr,
                        work_cols,
                        w_row_offset + row0,
                        w_col_offset,
                        rows,
                        k,
                    );
                    let v_cols = matrix_view_from_ptr(
                        a_ptr.cast_const(),
                        a_cols,
                        v_row_offset + col0,
                        v_col_offset,
                        cols,
                        k,
                    );
                    let w_cols_view = matrix_view_from_ptr(
                        work_ptr,
                        work_cols,
                        w_row_offset + col0,
                        w_col_offset,
                        cols,
                        k,
                    );
                    let mut c_block = matrix_view_mut_from_ptr(
                        a_ptr,
                        a_cols,
                        c_offset + row0,
                        c_offset + col0,
                        rows,
                        cols,
                    );
                    dgemm_mat_mul(
                        -ONE,
                        v_rows,
                        w_cols_view.reversed_axes(),
                        ONE,
                        c_block.view_mut(),
                    )
                    .expect("DSYTRD: lower update views must be BLAS-compatible");
                    dgemm_mat_mul(
                        -ONE,
                        w_rows,
                        v_cols.reversed_axes(),
                        ONE,
                        c_block.view_mut(),
                    )
                    .expect("DSYTRD: lower update views must be BLAS-compatible");
                }
            }

            col0 += DSYTRD_UPDATE_TILE;
        }
        row0 += DSYTRD_UPDATE_TILE;
    }
}

#[allow(clippy::too_many_arguments)]
fn syr2k_update_from_panel_striped(
    a: &mut Array2<Real>,
    work: &Array2<Real>,
    uplo: char,
    c_offset: usize,
    v_row_offset: usize,
    v_col_offset: usize,
    w_row_offset: usize,
    w_col_offset: usize,
    n: usize,
    k: usize,
    update_tile: &mut Array2<Real>,
) {
    let upper = lsame(uplo, 'U');
    let a_cols = a.ncols();
    let work_cols = work.ncols();
    let a_addr = a
        .as_slice_memory_order_mut()
        .expect("DSYTRD: matrix storage must be contiguous")
        .as_mut_ptr() as usize;
    let work_addr = work
        .as_slice_memory_order()
        .expect("DSYTRD: work storage must be contiguous")
        .as_ptr() as usize;

    // Each output stripe is disjoint.  Fuse all off-diagonal 64x64 tiles in
    // one tile row into two rectangular GEMMs, then distribute whole rows of
    // tiles across the persistent cohort.  The contraction dimension K stays
    // intact, preserving every output element's summation order.
    let tile_rows = n.div_ceil(DSYTRD_UPDATE_TILE);
    let mut row_work = Vec::with_capacity(tile_rows);
    for tile_row in 0..tile_rows {
        let row0 = tile_row * DSYTRD_UPDATE_TILE;
        let row1 = (row0 + DSYTRD_UPDATE_TILE).min(n);
        let rows = row1 - row0;
        let cols = if upper { n.saturating_sub(row1) } else { row0 };
        row_work.push(
            rows.saturating_mul(cols)
                .saturating_mul(k)
                .saturating_mul(2),
        );
    }
    let total_work = row_work.iter().copied().sum::<usize>();
    let workers = thread_count(tile_rows, total_work, DSYTRD_STRIPE_MIN_WORK_PER_THREAD);
    let ranges = balanced_ranges(&row_work, workers);
    parallel_for(ranges.len(), |worker| {
        let a_ptr = a_addr as *mut Real;
        let work_ptr = work_addr as *const Real;
        for tile_row in ranges[worker].clone() {
            let row0 = tile_row * DSYTRD_UPDATE_TILE;
            let row1 = (row0 + DSYTRD_UPDATE_TILE).min(n);
            let col0 = if upper { row1 } else { 0 };
            let col1 = if upper { n } else { row0 };
            if col0 >= col1 {
                continue;
            }
            let rows = row1 - row0;
            let cols = col1 - col0;
            unsafe {
                let v_rows = matrix_view_from_ptr(
                    a_ptr.cast_const(),
                    a_cols,
                    v_row_offset + row0,
                    v_col_offset,
                    rows,
                    k,
                );
                let w_rows = matrix_view_from_ptr(
                    work_ptr,
                    work_cols,
                    w_row_offset + row0,
                    w_col_offset,
                    rows,
                    k,
                );
                let v_cols = matrix_view_from_ptr(
                    a_ptr.cast_const(),
                    a_cols,
                    v_row_offset + col0,
                    v_col_offset,
                    cols,
                    k,
                );
                let w_cols_view = matrix_view_from_ptr(
                    work_ptr,
                    work_cols,
                    w_row_offset + col0,
                    w_col_offset,
                    cols,
                    k,
                );
                let mut c_block = matrix_view_mut_from_ptr(
                    a_ptr,
                    a_cols,
                    c_offset + row0,
                    c_offset + col0,
                    rows,
                    cols,
                );
                dgemm_mat_mul(
                    -ONE,
                    v_rows,
                    w_cols_view.reversed_axes(),
                    ONE,
                    c_block.view_mut(),
                )
                .expect("DSYTRD: striped update views must be BLAS-compatible");
                dgemm_mat_mul(
                    -ONE,
                    w_rows,
                    v_cols.reversed_axes(),
                    ONE,
                    c_block.view_mut(),
                )
                .expect("DSYTRD: striped update views must be BLAS-compatible");
            }
        }
    });

    // Diagonal tiles contain only one triangle, so retain the established
    // triangular tiled kernel for those small blocks.
    for row0 in (0..n).step_by(DSYTRD_UPDATE_TILE) {
        let rows = (row0 + DSYTRD_UPDATE_TILE).min(n) - row0;
        if upper {
            syr2k_update_upper_tiled(
                a,
                work,
                c_offset + row0,
                v_row_offset + row0,
                v_col_offset,
                w_row_offset + row0,
                w_col_offset,
                rows,
                k,
                update_tile,
            );
        } else {
            syr2k_update_lower_tiled(
                a,
                work,
                c_offset + row0,
                v_row_offset + row0,
                v_col_offset,
                w_row_offset + row0,
                w_col_offset,
                rows,
                k,
                update_tile,
            );
        }
    }
}
#[inline(always)]
unsafe fn matrix_view_from_ptr<'a>(
    ptr: *const Real,
    leading_dim: usize,
    row: usize,
    col: usize,
    rows: usize,
    cols: usize,
) -> ArrayView2<'a, Real> {
    unsafe {
        ArrayView2::from_shape_ptr(
            (rows, cols).strides((leading_dim, 1)),
            ptr.add(row * leading_dim + col),
        )
    }
}

#[inline(always)]
unsafe fn matrix_view_mut_from_ptr<'a>(
    ptr: *mut Real,
    leading_dim: usize,
    row: usize,
    col: usize,
    rows: usize,
    cols: usize,
) -> ArrayViewMut2<'a, Real> {
    unsafe {
        ArrayViewMut2::from_shape_ptr(
            (rows, cols).strides((leading_dim, 1)),
            ptr.add(row * leading_dim + col),
        )
    }
}

fn subtract_upper_tile(
    a_ptr: *mut Real,
    a_cols: usize,
    row_offset: usize,
    col_offset: usize,
    tile: ArrayView2<'_, Real>,
    rows: usize,
    cols: usize,
) {
    for row in 0..rows {
        let start_col = row;
        let a_base = (row_offset + row) * a_cols + col_offset;
        for col in start_col..cols {
            unsafe {
                *a_ptr.add(a_base + col) -= tile[[row, col]];
            }
        }
    }
}

fn subtract_lower_tile(
    a_ptr: *mut Real,
    a_cols: usize,
    row_offset: usize,
    col_offset: usize,
    tile: ArrayView2<'_, Real>,
    rows: usize,
    cols: usize,
) {
    for row in 0..rows {
        let end_col = (row + 1).min(cols);
        let a_base = (row_offset + row) * a_cols + col_offset;
        for col in 0..end_col {
            unsafe {
                *a_ptr.add(a_base + col) -= tile[[row, col]];
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn syr2k_update_upper_direct(
    a: &mut Array2<Real>,
    work: &Array2<Real>,
    c_offset: usize,
    v_row_offset: usize,
    v_col_offset: usize,
    w_row_offset: usize,
    w_col_offset: usize,
    n: usize,
    k: usize,
) {
    let a_cols = a.ncols();
    let work_cols = work.ncols();
    let a_data = a
        .as_slice_memory_order_mut()
        .expect("DSYTRD: matrix storage must be contiguous");
    let work_data = work
        .as_slice_memory_order()
        .expect("DSYTRD: work storage must be contiguous");
    for row in 0..n {
        let c_row_base = (c_offset + row) * a_cols + c_offset;
        update_panel_row_8_direct(
            a_data,
            work_data,
            a_cols,
            work_cols,
            c_row_base,
            row,
            row,
            n,
            k,
            v_row_offset,
            v_col_offset,
            w_row_offset,
            w_col_offset,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn syr2k_update_lower_direct(
    a: &mut Array2<Real>,
    work: &Array2<Real>,
    c_offset: usize,
    v_row_offset: usize,
    v_col_offset: usize,
    w_row_offset: usize,
    w_col_offset: usize,
    n: usize,
    k: usize,
) {
    let a_cols = a.ncols();
    let work_cols = work.ncols();
    let a_data = a
        .as_slice_memory_order_mut()
        .expect("DSYTRD: matrix storage must be contiguous");
    let work_data = work
        .as_slice_memory_order()
        .expect("DSYTRD: work storage must be contiguous");
    for row in 0..n {
        let c_row_base = (c_offset + row) * a_cols + c_offset;
        update_panel_row_8_direct(
            a_data,
            work_data,
            a_cols,
            work_cols,
            c_row_base,
            row,
            0,
            row + 1,
            k,
            v_row_offset,
            v_col_offset,
            w_row_offset,
            w_col_offset,
        );
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn update_panel_row_8_direct(
    a_data: &mut [Real],
    work_data: &[Real],
    a_cols: usize,
    work_cols: usize,
    c_row_base: usize,
    row: usize,
    col_start: usize,
    col_end: usize,
    k: usize,
    v_row_offset: usize,
    v_col_offset: usize,
    w_row_offset: usize,
    w_col_offset: usize,
) {
    debug_assert!(a_data.len() >= c_row_base + col_end);
    let v_row_base = (v_row_offset + row) * a_cols + v_col_offset;
    let w_row_base = (w_row_offset + row) * work_cols + w_col_offset;
    let a_ptr = a_data.as_mut_ptr();
    let work_ptr = work_data.as_ptr();
    let mut col = col_start;
    while col + 8 <= col_end {
        let v_col0 = (v_row_offset + col) * a_cols + v_col_offset;
        let v_col1 = v_col0 + a_cols;
        let v_col2 = v_col1 + a_cols;
        let v_col3 = v_col2 + a_cols;
        let v_col4 = v_col3 + a_cols;
        let v_col5 = v_col4 + a_cols;
        let v_col6 = v_col5 + a_cols;
        let v_col7 = v_col6 + a_cols;
        let w_col0 = (w_row_offset + col) * work_cols + w_col_offset;
        let w_col1 = w_col0 + work_cols;
        let w_col2 = w_col1 + work_cols;
        let w_col3 = w_col2 + work_cols;
        let w_col4 = w_col3 + work_cols;
        let w_col5 = w_col4 + work_cols;
        let w_col6 = w_col5 + work_cols;
        let w_col7 = w_col6 + work_cols;
        let mut sum0 = ZERO;
        let mut sum1 = ZERO;
        let mut sum2 = ZERO;
        let mut sum3 = ZERO;
        let mut sum4 = ZERO;
        let mut sum5 = ZERO;
        let mut sum6 = ZERO;
        let mut sum7 = ZERO;
        for p in 0..k {
            unsafe {
                let v_row = *a_ptr.add(v_row_base + p);
                let w_row = *work_ptr.add(w_row_base + p);
                sum0 += v_row * *work_ptr.add(w_col0 + p) + w_row * *a_ptr.add(v_col0 + p);
                sum1 += v_row * *work_ptr.add(w_col1 + p) + w_row * *a_ptr.add(v_col1 + p);
                sum2 += v_row * *work_ptr.add(w_col2 + p) + w_row * *a_ptr.add(v_col2 + p);
                sum3 += v_row * *work_ptr.add(w_col3 + p) + w_row * *a_ptr.add(v_col3 + p);
                sum4 += v_row * *work_ptr.add(w_col4 + p) + w_row * *a_ptr.add(v_col4 + p);
                sum5 += v_row * *work_ptr.add(w_col5 + p) + w_row * *a_ptr.add(v_col5 + p);
                sum6 += v_row * *work_ptr.add(w_col6 + p) + w_row * *a_ptr.add(v_col6 + p);
                sum7 += v_row * *work_ptr.add(w_col7 + p) + w_row * *a_ptr.add(v_col7 + p);
            }
        }
        unsafe {
            *a_ptr.add(c_row_base + col) -= sum0;
            *a_ptr.add(c_row_base + col + 1) -= sum1;
            *a_ptr.add(c_row_base + col + 2) -= sum2;
            *a_ptr.add(c_row_base + col + 3) -= sum3;
            *a_ptr.add(c_row_base + col + 4) -= sum4;
            *a_ptr.add(c_row_base + col + 5) -= sum5;
            *a_ptr.add(c_row_base + col + 6) -= sum6;
            *a_ptr.add(c_row_base + col + 7) -= sum7;
        }
        col += 8;
    }
    while col + 4 <= col_end {
        let v_col0 = (v_row_offset + col) * a_cols + v_col_offset;
        let v_col1 = v_col0 + a_cols;
        let v_col2 = v_col1 + a_cols;
        let v_col3 = v_col2 + a_cols;
        let w_col0 = (w_row_offset + col) * work_cols + w_col_offset;
        let w_col1 = w_col0 + work_cols;
        let w_col2 = w_col1 + work_cols;
        let w_col3 = w_col2 + work_cols;
        let mut sum0 = ZERO;
        let mut sum1 = ZERO;
        let mut sum2 = ZERO;
        let mut sum3 = ZERO;
        for p in 0..k {
            unsafe {
                let v_row = *a_ptr.add(v_row_base + p);
                let w_row = *work_ptr.add(w_row_base + p);
                sum0 += v_row * *work_ptr.add(w_col0 + p) + w_row * *a_ptr.add(v_col0 + p);
                sum1 += v_row * *work_ptr.add(w_col1 + p) + w_row * *a_ptr.add(v_col1 + p);
                sum2 += v_row * *work_ptr.add(w_col2 + p) + w_row * *a_ptr.add(v_col2 + p);
                sum3 += v_row * *work_ptr.add(w_col3 + p) + w_row * *a_ptr.add(v_col3 + p);
            }
        }
        unsafe {
            *a_ptr.add(c_row_base + col) -= sum0;
            *a_ptr.add(c_row_base + col + 1) -= sum1;
            *a_ptr.add(c_row_base + col + 2) -= sum2;
            *a_ptr.add(c_row_base + col + 3) -= sum3;
        }
        col += 4;
    }
    while col < col_end {
        let v_col_base = (v_row_offset + col) * a_cols + v_col_offset;
        let w_col_base = (w_row_offset + col) * work_cols + w_col_offset;
        let mut sum = ZERO;
        for p in 0..k {
            unsafe {
                sum += *a_ptr.add(v_row_base + p) * *work_ptr.add(w_col_base + p)
                    + *work_ptr.add(w_row_base + p) * *a_ptr.add(v_col_base + p);
            }
        }
        unsafe {
            *a_ptr.add(c_row_base + col) -= sum;
        }
        col += 1;
    }
}

fn copy_square_submatrix_into(
    a: &Array2<Real>,
    offset: usize,
    n: usize,
    out: &mut Array2<Real>,
) -> Result<()> {
    if a.nrows() < offset + n || a.ncols() < offset + n {
        return Err(Error::InvalidInput(
            "DSYTRD: cannot extract square submatrix".to_string(),
        ));
    }
    if out.nrows() < n || out.ncols() < n {
        return Err(Error::InvalidInput(
            "DSYTRD: scratch submatrix is too small".to_string(),
        ));
    }

    for row in 0..n {
        for col in 0..n {
            out[[row, col]] = a[[offset + row, offset + col]];
        }
    }
    Ok(())
}

fn write_square_submatrix(a: &mut Array2<Real>, offset: usize, sub_a: &Array2<Real>) -> Result<()> {
    let n = sub_a.nrows();
    if sub_a.ncols() != n || a.nrows() < offset + n || a.ncols() < offset + n {
        return Err(Error::InvalidInput(
            "DSYTRD: cannot write square submatrix".to_string(),
        ));
    }

    for row in 0..n {
        for col in 0..n {
            a[[offset + row, offset + col]] = sub_a[[row, col]];
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mat_mul(left: &Array2<Real>, right: &Array2<Real>) -> Array2<Real> {
        let n = left.nrows();
        let mut out = Array2::zeros((n, right.ncols()));
        for i in 0..n {
            for k in 0..n {
                let left_ik = left[[i, k]];
                for j in 0..right.ncols() {
                    out[[i, j]] += left_ik * right[[k, j]];
                }
            }
        }
        out
    }

    fn transpose_times(left: &Array2<Real>, right: &Array2<Real>) -> Array2<Real> {
        let n = left.nrows();
        let mut out = Array2::zeros((n, right.ncols()));
        for i in 0..n {
            for k in 0..n {
                let left_ki = left[[k, i]];
                for j in 0..right.ncols() {
                    out[[i, j]] += left_ki * right[[k, j]];
                }
            }
        }
        out
    }

    fn apply_reflector_right(q: &mut Array2<Real>, v: &[Real], tau: Real) {
        let n = q.nrows();
        for row in 0..n {
            let mut w = 0.0;
            for col in 0..n {
                w += q[[row, col]] * v[col];
            }
            for col in 0..n {
                q[[row, col]] -= tau * w * v[col];
            }
        }
    }

    fn build_q(uplo: char, a: &Array2<Real>, tau: &[Real]) -> Array2<Real> {
        let n = a.nrows();
        let mut q = Array2::from_shape_fn((n, n), |(row, col)| if row == col { 1.0 } else { 0.0 });

        if lsame(uplo, 'U') {
            for i in (0..(n - 1)).rev() {
                if tau[i] == 0.0 {
                    continue;
                }
                let mut v = vec![0.0; n];
                for row in 0..i {
                    v[row] = a[[row, i + 1]];
                }
                v[i] = 1.0;
                apply_reflector_right(&mut q, &v, tau[i]);
            }
            return q;
        }

        for i in 0..(n - 1) {
            if tau[i] == 0.0 {
                continue;
            }
            let mut v = vec![0.0; n];
            v[i + 1] = 1.0;
            for row in (i + 2)..n {
                v[row] = a[[row, i]];
            }
            apply_reflector_right(&mut q, &v, tau[i]);
        }

        q
    }

    fn symmetric_matrix(n: usize) -> Array2<Real> {
        let mut a = Array2::zeros((n, n));
        for i in 0..n {
            for j in i..n {
                let value = if i == j {
                    2.0 + i as Real * 0.25
                } else {
                    (((i + 3) * (j + 5)) % 11) as Real * 0.125 - 0.5
                };
                a[[i, j]] = value;
                a[[j, i]] = value;
            }
        }
        a
    }

    fn assert_close(left: &[Real], right: &[Real], tol: Real) {
        assert_eq!(left.len(), right.len());
        for (lhs, rhs) in left.iter().zip(right) {
            assert!(
                (lhs - rhs).abs() < tol,
                "left={lhs:e} right={rhs:e} diff={:e}",
                (lhs - rhs).abs()
            );
        }
    }

    fn assert_reduction_matches_q(
        a0: &Array2<Real>,
        a: &Array2<Real>,
        d: &[Real],
        e: &[Real],
        tau: &[Real],
        uplo: char,
    ) {
        let q = build_q(uplo, a, tau);
        let qt_a = transpose_times(&q, a0);
        let t = mat_mul(&qt_a, &q);

        let n = a.nrows();
        for i in 0..n {
            for j in 0..n {
                let expected = if i == j {
                    d[i]
                } else if i + 1 == j {
                    e[i]
                } else if j + 1 == i {
                    e[j]
                } else {
                    0.0
                };
                assert!(
                    (t[[i, j]] - expected).abs() < 1e-7,
                    "entry ({i},{j}) left={:e} expected={expected:e} diff={:e}",
                    t[[i, j]],
                    (t[[i, j]] - expected).abs(),
                );
            }
        }
    }

    fn assert_panel_update_matches_scalar_reference(uplo: char, n: usize, k: usize) {
        let upper = lsame(uplo, 'U');
        let c_offset = if upper { 1 } else { k + 3 };
        let v_row_offset = c_offset;
        let v_col_offset = if upper { c_offset + n + 2 } else { 1 };
        let w_row_offset = 2usize;
        let w_col_offset = 1usize;
        let a_rows = (c_offset + n).max(v_row_offset + n) + 2;
        let a_cols = (c_offset + n).max(v_col_offset + k) + 2;
        let work_rows = w_row_offset + n + 2;
        let work_cols = w_col_offset + k + 2;

        let mut a = Array2::from_shape_fn((a_rows, a_cols), |(i, j)| {
            (((i + 3) * (j + 11)) as Real).sin() * 0.11 + 0.01 * (i + 2 * j) as Real
        });
        let work = Array2::from_shape_fn((work_rows, work_cols), |(i, j)| {
            (((i + 5) * (j + 7)) as Real).cos() * 0.19 - 0.02 * j as Real
        });
        let mut expected = a.clone();
        let mut update_tile = Array2::zeros((0, 0));

        for row in 0..n {
            let col_start = if upper { row } else { 0 };
            let col_end = if upper { n } else { row + 1 };
            for col in col_start..col_end {
                let mut update = ZERO;
                for p in 0..k {
                    update += a[[v_row_offset + row, v_col_offset + p]]
                        * work[[w_row_offset + col, w_col_offset + p]]
                        + work[[w_row_offset + row, w_col_offset + p]]
                            * a[[v_row_offset + col, v_col_offset + p]];
                }
                expected[[c_offset + row, c_offset + col]] -= update;
            }
        }

        syr2k_update_from_panel(
            &mut a,
            &work,
            uplo,
            c_offset,
            v_row_offset,
            v_col_offset,
            w_row_offset,
            w_col_offset,
            n,
            k,
            &mut update_tile,
        )
        .unwrap();

        for row in 0..a.nrows() {
            for col in 0..a.ncols() {
                assert!(
                    (a[[row, col]] - expected[[row, col]]).abs() < 1.0e-10,
                    "panel update mismatch uplo={uplo} n={n} k={k} at ({row},{col})"
                );
            }
        }
    }

    #[test]
    fn dsytrd_direct_panel_updates_match_scalar_reference() {
        assert_panel_update_matches_scalar_reference('U', 17, 5);
        assert_panel_update_matches_scalar_reference('L', 17, 5);
    }

    #[test]
    fn dsytrd_tiled_panel_updates_match_scalar_reference() {
        assert_panel_update_matches_scalar_reference('U', 131, 9);
        assert_panel_update_matches_scalar_reference('L', 131, 9);
    }

    // Bitwise only with the portable GEMM; a vendor BLAS may reassociate K.
    fn assert_striped_panel_update_matches_tiled(uplo: char) {
        let n = 257usize;
        let k = 32usize;
        let c_offset = 0usize;
        let v_row_offset = 0usize;
        let v_col_offset = n + 2;
        let w_row_offset = 0usize;
        let w_col_offset = 0usize;
        let a_cols = v_col_offset + k;
        let mut tiled = Array2::from_shape_fn((n, a_cols), |(i, j)| {
            (((i + 7) * (j + 13)) as Real).sin() * 0.07 + 0.003 * (2 * i + j) as Real
        });
        let work = Array2::from_shape_fn((n, k), |(i, j)| {
            (((i + 3) * (j + 17)) as Real).cos() * 0.09 - 0.004 * (i + j) as Real
        });
        let mut striped = tiled.clone();
        let mut tiled_scratch = Array2::zeros((0, 0));
        let mut striped_scratch = Array2::zeros((0, 0));

        syr2k_update_from_panel_tiled(
            &mut tiled,
            &work,
            uplo,
            c_offset,
            v_row_offset,
            v_col_offset,
            w_row_offset,
            w_col_offset,
            n,
            k,
            &mut tiled_scratch,
        );
        syr2k_update_from_panel_striped(
            &mut striped,
            &work,
            uplo,
            c_offset,
            v_row_offset,
            v_col_offset,
            w_row_offset,
            w_col_offset,
            n,
            k,
            &mut striped_scratch,
        );

        for (index, (lhs, rhs)) in tiled.iter().zip(striped.iter()).enumerate() {
            assert!(
                (lhs - rhs).abs() <= 1.0e-14 * lhs.abs().max(1.0),
                "striped DSYTRD update differs for uplo={uplo} at flat index {index}: {lhs} vs {rhs}"
            );
        }
    }

    #[test]
    fn dsytrd_striped_panel_updates_match_tiled() {
        assert_striped_panel_update_matches_tiled('U');
        assert_striped_panel_update_matches_tiled('L');
    }

    #[test]
    fn dsytrd_small_upper_matches_dsytd2() {
        let mut a = symmetric_matrix(6);
        let mut a_ref = a.clone();
        let mut d = vec![0.0; 6];
        let mut e = vec![0.0; 5];
        let mut tau = vec![0.0; 5];
        let mut d_ref = vec![0.0; 6];
        let mut e_ref = vec![0.0; 5];
        let mut tau_ref = vec![0.0; 5];

        dsytrd('U', &mut a, &mut d, &mut e, &mut tau).unwrap();
        dsytd2('U', &mut a_ref, &mut d_ref, &mut e_ref, &mut tau_ref).unwrap();

        assert_close(&d, &d_ref, 1e-12);
        assert_close(&e, &e_ref, 1e-12);
        assert_close(&tau, &tau_ref, 1e-12);
    }

    #[test]
    fn dsytrd_small_lower_matches_dsytd2() {
        let mut a = symmetric_matrix(6);
        let mut a_ref = a.clone();
        let mut d = vec![0.0; 6];
        let mut e = vec![0.0; 5];
        let mut tau = vec![0.0; 5];
        let mut d_ref = vec![0.0; 6];
        let mut e_ref = vec![0.0; 5];
        let mut tau_ref = vec![0.0; 5];

        dsytrd('L', &mut a, &mut d, &mut e, &mut tau).unwrap();
        dsytd2('L', &mut a_ref, &mut d_ref, &mut e_ref, &mut tau_ref).unwrap();

        assert_close(&d, &d_ref, 1e-12);
        assert_close(&e, &e_ref, 1e-12);
        assert_close(&tau, &tau_ref, 1e-12);
    }

    #[test]
    fn dsytrd_blocked_upper_reduces_to_tridiagonal() {
        let n = 40;
        let a0 = symmetric_matrix(n);
        let mut a = a0.clone();
        let mut d = vec![0.0; n];
        let mut e = vec![0.0; n - 1];
        let mut tau = vec![0.0; n - 1];

        dsytrd('U', &mut a, &mut d, &mut e, &mut tau).unwrap();

        assert_reduction_matches_q(&a0, &a, &d, &e, &tau, 'U');
    }

    #[test]
    fn dsytrd_blocked_lower_reduces_to_tridiagonal() {
        let n = 40;
        let a0 = symmetric_matrix(n);
        let mut a = a0.clone();
        let mut d = vec![0.0; n];
        let mut e = vec![0.0; n - 1];
        let mut tau = vec![0.0; n - 1];

        dsytrd('L', &mut a, &mut d, &mut e, &mut tau).unwrap();

        assert_reduction_matches_q(&a0, &a, &d, &e, &tau, 'L');
    }
}
