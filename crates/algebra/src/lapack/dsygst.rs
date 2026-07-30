use crate::parallel::{balanced_ranges, parallel_for, thread_count_from_env};
use crate::{Error, Real, Result};
use ndarray::{s, Array2};

use super::trsm_blocked::{
    solve_left_upper_nonunit_packed_in_place_with_scratch, TrsmBlockedScratch,
};

pub(crate) const DSYGST_BLOCK_SIZE: usize = 32;

const DSYGST_UPDATE_MIN_WORK_PER_THREAD: usize = 8_000_000;
const DSYGST_PANEL_MIN_WORK_PER_THREAD: usize = 4_000_000;

pub(crate) struct DsygstScratch {
    trsm: TrsmBlockedScratch,
    unblocked_work: Vec<Real>,
}

impl DsygstScratch {
    pub(crate) fn new() -> Self {
        Self {
            trsm: TrsmBlockedScratch::new(),
            unblocked_work: Vec::new(),
        }
    }
}

fn use_blocked(n: usize) -> bool {
    n > 1 && DSYGST_BLOCK_SIZE > 1 && DSYGST_BLOCK_SIZE < n
}

fn validate_inputs(a: &Array2<Real>, b: &Array2<Real>, routine: &str) -> Result<()> {
    if a.nrows() != a.ncols() || b.nrows() != b.ncols() {
        return Err(Error::InvalidInput(format!(
            "{routine}: input matrices must be square"
        )));
    }
    if a.dim() != b.dim() {
        return Err(Error::InvalidInput(format!(
            "{routine}: matrix dimensions mismatch"
        )));
    }
    Ok(())
}

#[inline]
fn sym_upper(matrix: &Array2<Real>, i: usize, j: usize) -> Real {
    if i <= j {
        matrix[[i, j]]
    } else {
        matrix[[j, i]]
    }
}

fn solve_row_right_upper_in_place(
    rhs: &mut Array2<Real>,
    row: usize,
    col_start: usize,
    upper: &Array2<Real>,
    col_count: usize,
) -> Result<()> {
    for col_offset in 0..col_count {
        let col = col_start + col_offset;
        let diag = upper[[col, col]];
        if diag == 0.0 {
            return Err(Error::Numerical(
                "dsygst: singular triangular matrix".to_string(),
            ));
        }
        let mut value = rhs[[row, col]];
        for k in col_start..col {
            value -= rhs[[row, k]] * upper[[k, col]];
        }
        rhs[[row, col]] = value / diag;
    }
    Ok(())
}

fn dsygs2_itype1_upper_range_in_place(
    a: &mut Array2<Real>,
    b: &Array2<Real>,
    start: usize,
    n: usize,
) -> Result<()> {
    for kk in 0..n {
        let k = start + kk;
        let bkk = b[[k, k]];
        if bkk == 0.0 {
            return Err(Error::Numerical(
                "dsygst: singular triangular matrix".to_string(),
            ));
        }

        let akk = a[[k, k]] / (bkk * bkk);
        a[[k, k]] = akk;
        if kk + 1 == n {
            continue;
        }

        let tail = start + n - (k + 1);
        for j in (k + 1)..(start + n) {
            a[[k, j]] /= bkk;
        }

        let ct = -0.5 * akk;
        for j in (k + 1)..(start + n) {
            a[[k, j]] += ct * b[[k, j]];
        }

        for ii in 0..tail {
            let i = k + 1 + ii;
            let aki = a[[k, i]];
            let bki = b[[k, i]];
            for jj in ii..tail {
                let j = k + 1 + jj;
                a[[i, j]] -= aki * b[[k, j]] + bki * a[[k, j]];
            }
        }

        for j in (k + 1)..(start + n) {
            a[[k, j]] += ct * b[[k, j]];
        }

        solve_row_right_upper_in_place(a, k, k + 1, b, tail)?;
    }

    Ok(())
}

#[allow(dead_code)]
pub(crate) fn dsygs2_itype1_upper_in_place(a: &mut Array2<Real>, b: &Array2<Real>) -> Result<()> {
    validate_inputs(a, b, "dsygs2")?;
    dsygs2_itype1_upper_range_in_place(a, b, 0, a.nrows())
}

fn dsygs2_itype1_lower_range_in_place(
    a: &mut Array2<Real>,
    b: &Array2<Real>,
    start: usize,
    n: usize,
) -> Result<()> {
    for kk in 0..n {
        let k = start + kk;
        let bkk = b[[k, k]];
        if bkk == 0.0 {
            return Err(Error::Numerical(
                "dsygst: singular triangular matrix".to_string(),
            ));
        }

        let akk = a[[k, k]] / (bkk * bkk);
        a[[k, k]] = akk;
        if kk + 1 == n {
            continue;
        }

        let end = start + n;
        for i in (k + 1)..end {
            a[[i, k]] /= bkk;
        }

        let ct = -0.5 * akk;
        for i in (k + 1)..end {
            a[[i, k]] += ct * b[[i, k]];
        }

        for i in (k + 1)..end {
            let aki = a[[i, k]];
            let bki = b[[i, k]];
            for j in (k + 1)..=i {
                a[[i, j]] -= aki * b[[j, k]] + bki * a[[j, k]];
            }
        }

        for i in (k + 1)..end {
            a[[i, k]] += ct * b[[i, k]];
        }

        for i in (k + 1)..end {
            let diag = b[[i, i]];
            if diag == 0.0 {
                return Err(Error::Numerical(
                    "dsygst: singular triangular matrix".to_string(),
                ));
            }
            let mut value = a[[i, k]];
            for j in (k + 1)..i {
                value -= b[[i, j]] * a[[j, k]];
            }
            a[[i, k]] = value / diag;
        }
    }

    Ok(())
}

#[allow(dead_code)]
pub(crate) fn dsygs2_itype1_lower_in_place(a: &mut Array2<Real>, b: &Array2<Real>) -> Result<()> {
    validate_inputs(a, b, "dsygs2")?;
    dsygs2_itype1_lower_range_in_place(a, b, 0, a.nrows())
}

fn dsygs2_itype2_3_upper_range_in_place(
    a: &mut Array2<Real>,
    b: &Array2<Real>,
    start: usize,
    n: usize,
    work: &mut Vec<Real>,
) -> Result<()> {
    for kk in 0..n {
        let k = start + kk;
        let akk = a[[k, k]];
        let bkk = b[[k, k]];
        work.resize(kk, 0.0);
        let column = &mut work[..kk];
        for i in start..k {
            column[i - start] = a[[i, k]];
        }

        for i in start..k {
            let mut value = 0.0;
            for j in i..k {
                value += b[[i, j]] * column[j - start];
            }
            a[[i, k]] = value;
        }

        let ct = 0.5 * akk;
        for i in start..k {
            a[[i, k]] += ct * b[[i, k]];
        }

        for i in start..k {
            let aki = a[[i, k]];
            let bki = b[[i, k]];
            for j in i..k {
                a[[i, j]] += aki * b[[j, k]] + bki * a[[j, k]];
            }
        }

        for i in start..k {
            a[[i, k]] += ct * b[[i, k]];
        }
        for i in start..k {
            a[[i, k]] *= bkk;
        }
        a[[k, k]] = akk * bkk * bkk;
    }

    Ok(())
}

#[allow(dead_code)]
pub(crate) fn dsygs2_itype2_3_upper_in_place(a: &mut Array2<Real>, b: &Array2<Real>) -> Result<()> {
    validate_inputs(a, b, "dsygs2")?;
    let mut work = Vec::new();
    dsygs2_itype2_3_upper_range_in_place(a, b, 0, a.nrows(), &mut work)
}

fn dsygs2_itype2_3_lower_range_in_place(
    a: &mut Array2<Real>,
    b: &Array2<Real>,
    start: usize,
    n: usize,
    work: &mut Vec<Real>,
) -> Result<()> {
    for kk in 0..n {
        let k = start + kk;
        let akk = a[[k, k]];
        let bkk = b[[k, k]];
        work.resize(kk, 0.0);
        let row = &mut work[..kk];
        for i in start..k {
            row[i - start] = a[[k, i]];
        }

        for i in start..k {
            let mut value = 0.0;
            for j in i..k {
                value += b[[j, i]] * row[j - start];
            }
            a[[k, i]] = value;
        }

        let ct = 0.5 * akk;
        for i in start..k {
            a[[k, i]] += ct * b[[k, i]];
        }

        for i in start..k {
            let aki = a[[k, i]];
            let bki = b[[k, i]];
            for j in start..=i {
                a[[i, j]] += aki * b[[k, j]] + bki * a[[k, j]];
            }
        }

        for i in start..k {
            a[[k, i]] += ct * b[[k, i]];
        }
        for i in start..k {
            a[[k, i]] *= bkk;
        }
        a[[k, k]] = akk * bkk * bkk;
    }

    Ok(())
}

#[allow(dead_code)]
pub(crate) fn dsygs2_itype2_3_lower_in_place(a: &mut Array2<Real>, b: &Array2<Real>) -> Result<()> {
    validate_inputs(a, b, "dsygs2")?;
    let mut work = Vec::new();
    dsygs2_itype2_3_lower_range_in_place(a, b, 0, a.nrows(), &mut work)
}

fn trsm_left_upper_transpose_nonunit_in_place(
    a: &mut Array2<Real>,
    row_start: usize,
    row_count: usize,
    col_start: usize,
    col_count: usize,
    b: &Array2<Real>,
    scratch: &mut TrsmBlockedScratch,
) -> Result<()> {
    solve_left_upper_nonunit_packed_in_place_with_scratch(
        b.slice(s![
            row_start..(row_start + row_count),
            row_start..(row_start + row_count)
        ]),
        a.slice_mut(s![
            row_start..(row_start + row_count),
            col_start..(col_start + col_count)
        ]),
        true,
        None,
        scratch,
    )
}

fn trsm_right_upper_nonunit_in_place(
    a: &mut Array2<Real>,
    row_start: usize,
    row_count: usize,
    col_start: usize,
    col_count: usize,
    b: &Array2<Real>,
) -> Result<()> {
    if row_count == 0 || col_count == 0 {
        return Ok(());
    }

    for col in col_start..(col_start + col_count) {
        if b[[col, col]] == 0.0 {
            return Err(Error::Numerical(
                "dsygst: singular triangular matrix".to_string(),
            ));
        }
    }

    let total_work = row_count
        .saturating_mul(col_count)
        .saturating_mul(col_count.max(1))
        / 2;
    let thread_count = thread_count_from_env(
        "TB_DSYGST_THREADS",
        row_count,
        total_work,
        DSYGST_PANEL_MIN_WORK_PER_THREAD,
    );

    if thread_count > 1 {
        let row_work = vec![col_count.saturating_mul(col_count.max(1)); row_count];
        let ranges = balanced_ranges(&row_work, thread_count);
        if ranges.len() > 1 {
            let a_ptr = a.as_mut_ptr() as usize;
            let b_ptr = b.as_ptr() as usize;
            let a_row_stride = a.strides()[0];
            let a_col_stride = a.strides()[1];
            let b_row_stride = b.strides()[0];
            let b_col_stride = b.strides()[1];

            parallel_for(ranges.len(), |worker| {
                let range = ranges[worker].clone();
                let begin = range.start;
                let end = range.end;
                unsafe {
                    let a_base = a_ptr as *mut Real;
                    let b_base = b_ptr as *const Real;
                    for row_off in begin..end {
                        let row = row_start + row_off;
                        for col_off in 0..col_count {
                            let col = col_start + col_off;
                            let diag = *b_base
                                .offset(col as isize * b_row_stride + col as isize * b_col_stride);
                            let mut value = *a_base
                                .offset(row as isize * a_row_stride + col as isize * a_col_stride);
                            for p in col_start..col {
                                let left = *a_base.offset(
                                    row as isize * a_row_stride + p as isize * a_col_stride,
                                );
                                let right = *b_base.offset(
                                    p as isize * b_row_stride + col as isize * b_col_stride,
                                );
                                value -= left * right;
                            }
                            *a_base.offset(
                                row as isize * a_row_stride + col as isize * a_col_stride,
                            ) = value / diag;
                        }
                    }
                }
            });
            return Ok(());
        }
    }

    for row in row_start..(row_start + row_count) {
        for col_off in 0..col_count {
            let col = col_start + col_off;
            let diag = b[[col, col]];
            let mut value = a[[row, col]];
            for p in col_start..col {
                value -= a[[row, p]] * b[[p, col]];
            }
            a[[row, col]] = value / diag;
        }
    }
    Ok(())
}

fn symm_left_upper_accumulate(
    a: &mut Array2<Real>,
    a11_start: usize,
    row_start: usize,
    row_count: usize,
    col_start: usize,
    col_count: usize,
    b: &Array2<Real>,
    alpha: Real,
    work: &mut Vec<Real>,
) {
    if row_count == 0 || col_count == 0 || alpha == 0.0 {
        return;
    }

    let total_work = row_count
        .saturating_mul(row_count)
        .saturating_mul(col_count);
    let thread_count = thread_count_from_env(
        "TB_DSYGST_THREADS",
        row_count,
        total_work,
        DSYGST_PANEL_MIN_WORK_PER_THREAD,
    );

    if thread_count > 1 {
        let row_work = vec![row_count.saturating_mul(col_count); row_count];
        let ranges = balanced_ranges(&row_work, thread_count);
        if ranges.len() > 1 {
            let mut a11 = vec![0.0; row_count * row_count];
            for row_off in 0..row_count {
                let row = row_start + row_off;
                for p_off in 0..row_count {
                    let p = a11_start + p_off;
                    a11[row_off * row_count + p_off] = sym_upper(a, row, p);
                }
            }

            let a_ptr = a.as_mut_ptr() as usize;
            let b_ptr = b.as_ptr() as usize;
            let a11_ptr = a11.as_ptr() as usize;
            let a_row_stride = a.strides()[0];
            let a_col_stride = a.strides()[1];
            let b_row_stride = b.strides()[0];
            let b_col_stride = b.strides()[1];

            parallel_for(ranges.len(), |worker| {
                let range = ranges[worker].clone();
                let begin = range.start;
                let end = range.end;
                unsafe {
                    let a_base = a_ptr as *mut Real;
                    let b_base = b_ptr as *const Real;
                    let a11_base = a11_ptr as *const Real;
                    for row_off in begin..end {
                        let row = row_start + row_off;
                        for col_off in 0..col_count {
                            let col = col_start + col_off;
                            let mut sum = 0.0;
                            for p_off in 0..row_count {
                                let p = a11_start + p_off;
                                let ap = *a11_base.add(row_off * row_count + p_off);
                                let bp = *b_base.offset(
                                    p as isize * b_row_stride + col as isize * b_col_stride,
                                );
                                sum += ap * bp;
                            }
                            let cell = a_base
                                .offset(row as isize * a_row_stride + col as isize * a_col_stride);
                            *cell += alpha * sum;
                        }
                    }
                }
            });
            return;
        }
    }

    work.resize(col_count, 0.0);
    for row_off in 0..row_count {
        let row = row_start + row_off;
        work[..col_count].fill(0.0);
        for p_off in 0..row_count {
            let p = a11_start + p_off;
            let ap = sym_upper(a, row, p);
            for col_off in 0..col_count {
                work[col_off] += ap * b[[p, col_start + col_off]];
            }
        }
        for col_off in 0..col_count {
            let col = col_start + col_off;
            a[[row, col]] += alpha * work[col_off];
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn try_syr2k_panel_update_threaded(
    a: &mut Array2<Real>,
    c_start: usize,
    c_count: usize,
    a12_start: usize,
    k_count: usize,
    b: &Array2<Real>,
    alpha: Real,
    upper: bool,
    transposed: bool,
) -> bool {
    if c_count == 0 || k_count == 0 || alpha == 0.0 {
        return true;
    }

    let total_work = c_count.saturating_mul(c_count).saturating_mul(k_count);
    let thread_count = thread_count_from_env(
        "TB_DSYGST_THREADS",
        c_count,
        total_work,
        DSYGST_UPDATE_MIN_WORK_PER_THREAD,
    );
    if thread_count <= 1 {
        return false;
    }

    let row_work: Vec<usize> = if upper {
        (0..c_count).map(|row| c_count - row).collect()
    } else {
        (0..c_count).map(|row| row + 1).collect()
    };
    let ranges = balanced_ranges(&row_work, thread_count);
    if ranges.len() <= 1 {
        return false;
    }

    let mut panel_a = vec![0.0; c_count * k_count];
    let mut panel_b = vec![0.0; c_count * k_count];

    if transposed {
        // Input panels are k-by-c blocks: A(p, i), B(p, i).
        for p_off in 0..k_count {
            let p = a12_start + p_off;
            let base = p_off * c_count;
            for i_off in 0..c_count {
                let i = c_start + i_off;
                panel_a[base + i_off] = a[[p, i]];
                panel_b[base + i_off] = b[[p, i]];
            }
        }
    } else {
        // Input panels are c-by-k blocks: A(i, p), B(i, p).
        for i_off in 0..c_count {
            let i = c_start + i_off;
            let base = i_off * k_count;
            for p_off in 0..k_count {
                let p = a12_start + p_off;
                panel_a[base + p_off] = a[[i, p]];
                panel_b[base + p_off] = b[[i, p]];
            }
        }
    }

    let a_ptr = a.as_mut_ptr() as usize;
    let pa_ptr = panel_a.as_ptr() as usize;
    let pb_ptr = panel_b.as_ptr() as usize;
    let a_row_stride = a.strides()[0];
    let a_col_stride = a.strides()[1];

    parallel_for(ranges.len(), |worker| {
        let range = ranges[worker].clone();
        let begin = range.start;
        let end = range.end;
        unsafe {
            let a_base = a_ptr as *mut Real;
            let pa = pa_ptr as *const Real;
            let pb = pb_ptr as *const Real;

            for i_off in begin..end {
                let j_begin = if upper { i_off } else { 0 };
                let j_end = if upper { c_count } else { i_off + 1 };

                for j_off in j_begin..j_end {
                    let mut sum = 0.0;
                    if transposed {
                        for p_off in 0..k_count {
                            let base = p_off * c_count;
                            let ai = *pa.add(base + i_off);
                            let aj = *pa.add(base + j_off);
                            let bi = *pb.add(base + i_off);
                            let bj = *pb.add(base + j_off);
                            sum += ai * bj + bi * aj;
                        }
                    } else {
                        let ibase = i_off * k_count;
                        let jbase = j_off * k_count;
                        for p_off in 0..k_count {
                            let ai = *pa.add(ibase + p_off);
                            let aj = *pa.add(jbase + p_off);
                            let bi = *pb.add(ibase + p_off);
                            let bj = *pb.add(jbase + p_off);
                            sum += ai * bj + bi * aj;
                        }
                    }

                    let i = c_start + i_off;
                    let j = c_start + j_off;
                    let cell = a_base.offset(i as isize * a_row_stride + j as isize * a_col_stride);
                    *cell += alpha * sum;
                }
            }
        }
    });

    true
}

fn syr2k_upper_transpose_in_place(
    a: &mut Array2<Real>,
    c_start: usize,
    c_count: usize,
    a12_start: usize,
    k_count: usize,
    b: &Array2<Real>,
    alpha: Real,
    work: &mut Vec<Real>,
) {
    if try_syr2k_panel_update_threaded(
        a, c_start, c_count, a12_start, k_count, b, alpha, true, true,
    ) {
        return;
    }

    work.resize(c_count, 0.0);
    for i_off in 0..c_count {
        let i = c_start + i_off;
        work[i_off..c_count].fill(0.0);
        for p_off in 0..k_count {
            let p = a12_start + p_off;
            let api = a[[p, i]];
            let bpi = b[[p, i]];
            for j_off in i_off..c_count {
                let j = c_start + j_off;
                work[j_off] += api * b[[p, j]] + bpi * a[[p, j]];
            }
        }
        for j_off in i_off..c_count {
            let j = c_start + j_off;
            a[[i, j]] += alpha * work[j_off];
        }
    }
}

#[inline]
fn sym_lower(matrix: &Array2<Real>, i: usize, j: usize) -> Real {
    if i >= j {
        matrix[[i, j]]
    } else {
        matrix[[j, i]]
    }
}

/// Solve X * L^T = B where L is lower triangular (Right, Lower, Transpose).
/// Forward substitution per row: L * x_i = b_i.
fn trsm_right_lower_transpose_nonunit_in_place(
    a: &mut Array2<Real>,
    row_start: usize,
    row_count: usize,
    col_start: usize,
    col_count: usize,
    b: &Array2<Real>,
) -> Result<()> {
    for row_off in 0..row_count {
        let row = row_start + row_off;
        for p_off in 0..col_count {
            let p = col_start + p_off;
            let diag = b[[p, p]];
            if diag == 0.0 {
                return Err(Error::Numerical(
                    "dsygst: singular triangular matrix".to_string(),
                ));
            }
            let mut value = a[[row, p]];
            for q in col_start..p {
                value -= a[[row, q]] * b[[p, q]];
            }
            a[[row, p]] = value / diag;
        }
    }
    Ok(())
}

/// Solve L * X = B where L is lower triangular (Left, Lower, No transpose).
/// Forward substitution per column: L * x_j = b_j.
fn trsm_left_lower_nonunit_in_place(
    a: &mut Array2<Real>,
    row_start: usize,
    row_count: usize,
    col_start: usize,
    col_count: usize,
    b: &Array2<Real>,
) -> Result<()> {
    for col_off in 0..col_count {
        let col = col_start + col_off;
        for i_off in 0..row_count {
            let i = row_start + i_off;
            let diag = b[[i, i]];
            if diag == 0.0 {
                return Err(Error::Numerical(
                    "dsygst: singular triangular matrix".to_string(),
                ));
            }
            let mut value = a[[i, col]];
            for p in row_start..i {
                value -= b[[i, p]] * a[[p, col]];
            }
            a[[i, col]] = value / diag;
        }
    }
    Ok(())
}

/// DSYMM('Right', 'L'): panel += alpha * B_panel * A_diag (A stored lower).
fn symm_right_lower_accumulate(
    a: &mut Array2<Real>,
    a11_start: usize,
    row_start: usize,
    row_count: usize,
    col_start: usize,
    col_count: usize,
    b: &Array2<Real>,
    alpha: Real,
) {
    for row_off in 0..row_count {
        let row = row_start + row_off;
        for col_off in 0..col_count {
            let col = col_start + col_off;
            let mut sum = 0.0;
            for p_off in 0..col_count {
                let p = a11_start + p_off;
                sum += b[[row, p]] * sym_lower(a, p, col);
            }
            a[[row, col]] += alpha * sum;
        }
    }
}

/// DSYMM('Right', 'U'): panel += alpha * B_panel * A_diag (A stored upper).
fn symm_right_upper_accumulate(
    a: &mut Array2<Real>,
    a11_start: usize,
    row_start: usize,
    row_count: usize,
    col_start: usize,
    col_count: usize,
    b: &Array2<Real>,
    alpha: Real,
) {
    for row_off in 0..row_count {
        let row = row_start + row_off;
        for col_off in 0..col_count {
            let col = col_start + col_off;
            let mut sum = 0.0;
            for p_off in 0..col_count {
                let p = a11_start + p_off;
                sum += b[[row, p]] * sym_upper(a, p, col);
            }
            a[[row, col]] += alpha * sum;
        }
    }
}

/// DSYMM('Left', 'L'): panel += alpha * A_diag * B_panel (A stored lower).
fn symm_left_lower_accumulate(
    a: &mut Array2<Real>,
    a11_start: usize,
    row_start: usize,
    row_count: usize,
    col_start: usize,
    col_count: usize,
    b: &Array2<Real>,
    alpha: Real,
) {
    for row_off in 0..row_count {
        let row = row_start + row_off;
        for col_off in 0..col_count {
            let col = col_start + col_off;
            let mut sum = 0.0;
            for p_off in 0..row_count {
                let p = a11_start + p_off;
                sum += sym_lower(a, row, p) * b[[p, col]];
            }
            a[[row, col]] += alpha * sum;
        }
    }
}

/// DSYR2K('L', 'N'): C += alpha * (A * B^T + B * A^T), C lower.
fn syr2k_lower_notrans_in_place(
    a: &mut Array2<Real>,
    c_start: usize,
    c_count: usize,
    a12_start: usize,
    k_count: usize,
    b: &Array2<Real>,
    alpha: Real,
) {
    if try_syr2k_panel_update_threaded(
        a, c_start, c_count, a12_start, k_count, b, alpha, false, false,
    ) {
        return;
    }

    for i_off in 0..c_count {
        let i = c_start + i_off;
        for j_off in 0..=i_off {
            let j = c_start + j_off;
            let mut sum = 0.0;
            for p_off in 0..k_count {
                let p = a12_start + p_off;
                sum += a[[i, p]] * b[[j, p]] + b[[i, p]] * a[[j, p]];
            }
            a[[i, j]] += alpha * sum;
        }
    }
}

/// DSYR2K('U', 'N'): C += alpha * (A * B^T + B * A^T), C upper.
fn syr2k_upper_notrans_in_place(
    a: &mut Array2<Real>,
    c_start: usize,
    c_count: usize,
    a12_start: usize,
    k_count: usize,
    b: &Array2<Real>,
    alpha: Real,
) {
    if try_syr2k_panel_update_threaded(
        a, c_start, c_count, a12_start, k_count, b, alpha, true, false,
    ) {
        return;
    }

    for i_off in 0..c_count {
        let i = c_start + i_off;
        for j_off in i_off..c_count {
            let j = c_start + j_off;
            let mut sum = 0.0;
            for p_off in 0..k_count {
                let p = a12_start + p_off;
                sum += a[[i, p]] * b[[j, p]] + b[[i, p]] * a[[j, p]];
            }
            a[[i, j]] += alpha * sum;
        }
    }
}

/// DSYR2K('L', 'T'): C += alpha * (A^T * B + B^T * A), C lower.
fn syr2k_lower_trans_in_place(
    a: &mut Array2<Real>,
    c_start: usize,
    c_count: usize,
    a12_start: usize,
    k_count: usize,
    b: &Array2<Real>,
    alpha: Real,
) {
    if try_syr2k_panel_update_threaded(
        a, c_start, c_count, a12_start, k_count, b, alpha, false, true,
    ) {
        return;
    }

    for i_off in 0..c_count {
        let i = c_start + i_off;
        for j_off in 0..=i_off {
            let j = c_start + j_off;
            let mut sum = 0.0;
            for p_off in 0..k_count {
                let p = a12_start + p_off;
                sum += a[[p, i]] * b[[p, j]] + b[[p, i]] * a[[p, j]];
            }
            a[[i, j]] += alpha * sum;
        }
    }
}

/// DTRMM('Left', 'U', 'N'): panel = U * panel (U upper triangular).
fn trmm_left_upper_nonunit_in_place(
    a: &mut Array2<Real>,
    row_start: usize,
    row_count: usize,
    col_start: usize,
    col_count: usize,
    b: &Array2<Real>,
) {
    for col_off in 0..col_count {
        let col = col_start + col_off;
        for row_off in 0..row_count {
            let row = row_start + row_off;
            let mut value = 0.0;
            for p_off in row_off..row_count {
                let p = row_start + p_off;
                value += b[[row, p]] * a[[p, col]];
            }
            a[[row, col]] = value;
        }
    }
}

/// DTRMM('Right', 'U', 'T'): panel = panel * U^T (U upper triangular).
fn trmm_right_upper_transpose_nonunit_in_place(
    a: &mut Array2<Real>,
    row_start: usize,
    row_count: usize,
    col_start: usize,
    col_count: usize,
    b: &Array2<Real>,
) {
    for row_off in 0..row_count {
        let row = row_start + row_off;
        for col_off in 0..col_count {
            let col = col_start + col_off;
            let mut value = 0.0;
            for p_off in col_off..col_count {
                let p = col_start + p_off;
                value += a[[row, p]] * b[[col, p]];
            }
            a[[row, col]] = value;
        }
    }
}

/// DTRMM('Right', 'L', 'N'): panel = panel * L (L lower triangular).
fn trmm_right_lower_nonunit_in_place(
    a: &mut Array2<Real>,
    row_start: usize,
    row_count: usize,
    col_start: usize,
    col_count: usize,
    b: &Array2<Real>,
) {
    for row_off in 0..row_count {
        let row = row_start + row_off;
        for col_off in 0..col_count {
            let col = col_start + col_off;
            let mut value = 0.0;
            for p_off in col_off..col_count {
                let p = col_start + p_off;
                value += a[[row, p]] * b[[p, col]];
            }
            a[[row, col]] = value;
        }
    }
}

/// DTRMM('Left', 'L', 'T'): panel = L^T * panel (L lower triangular).
fn trmm_left_lower_transpose_nonunit_in_place(
    a: &mut Array2<Real>,
    row_start: usize,
    row_count: usize,
    col_start: usize,
    col_count: usize,
    b: &Array2<Real>,
) {
    for col_off in 0..col_count {
        let col = col_start + col_off;
        for row_off in 0..row_count {
            let row = row_start + row_off;
            let mut value = 0.0;
            for p_off in row_off..row_count {
                let p = row_start + p_off;
                value += b[[p, row]] * a[[p, col]];
            }
            a[[row, col]] = value;
        }
    }
}

fn apply_itype1_upper_trailing_update(
    a: &mut Array2<Real>,
    k: usize,
    kb: usize,
    trailing: usize,
    b: &Array2<Real>,
    work: &mut Vec<Real>,
) {
    symm_left_upper_accumulate(a, k, k, kb, k + kb, trailing, b, -0.5, work);
    syr2k_upper_transpose_in_place(a, k + kb, trailing, k, kb, b, -1.0, work);
    symm_left_upper_accumulate(a, k, k, kb, k + kb, trailing, b, -0.5, work);
}

fn apply_itype1_lower_trailing_update(
    a: &mut Array2<Real>,
    k: usize,
    kb: usize,
    trailing: usize,
    b: &Array2<Real>,
) {
    symm_right_lower_accumulate(a, k, k + kb, trailing, k, kb, b, -0.5);
    syr2k_lower_notrans_in_place(a, k + kb, trailing, k, kb, b, -1.0);
    symm_right_lower_accumulate(a, k, k + kb, trailing, k, kb, b, -0.5);
}

fn apply_itype2_3_upper_leading_update(
    a: &mut Array2<Real>,
    k: usize,
    kb: usize,
    b: &Array2<Real>,
) {
    symm_right_upper_accumulate(a, k, 0, k, k, kb, b, 0.5);
    syr2k_upper_notrans_in_place(a, 0, k, k, kb, b, 1.0);
    symm_right_upper_accumulate(a, k, 0, k, k, kb, b, 0.5);
}

fn apply_itype2_3_lower_leading_update(
    a: &mut Array2<Real>,
    k: usize,
    kb: usize,
    b: &Array2<Real>,
) {
    symm_left_lower_accumulate(a, k, k, kb, 0, k, b, 0.5);
    syr2k_lower_trans_in_place(a, 0, k, k, kb, b, 1.0);
    symm_left_lower_accumulate(a, k, k, kb, 0, k, b, 0.5);
}

pub(crate) fn dsygst_itype1_upper_in_place(a: &mut Array2<Real>, b: &Array2<Real>) -> Result<()> {
    validate_inputs(a, b, "dsygst")?;
    let n = a.nrows();
    if !use_blocked(n) {
        return dsygs2_itype1_upper_range_in_place(a, b, 0, n);
    }
    let mut scratch = DsygstScratch::new();
    dsygst_itype1_upper_blocked_checked(a, b, &mut scratch)
}

#[allow(dead_code)]
pub(crate) fn dsygst_itype1_upper_in_place_with_scratch(
    a: &mut Array2<Real>,
    b: &Array2<Real>,
    scratch: &mut DsygstScratch,
) -> Result<()> {
    validate_inputs(a, b, "dsygst")?;

    let n = a.nrows();
    if !use_blocked(n) {
        return dsygs2_itype1_upper_range_in_place(a, b, 0, n);
    }

    dsygst_itype1_upper_blocked_checked(a, b, scratch)
}

fn dsygst_itype1_upper_blocked_checked(
    a: &mut Array2<Real>,
    b: &Array2<Real>,
    scratch: &mut DsygstScratch,
) -> Result<()> {
    let n = a.nrows();
    for k in (0..n).step_by(DSYGST_BLOCK_SIZE) {
        let kb = (n - k).min(DSYGST_BLOCK_SIZE);
        dsygs2_itype1_upper_range_in_place(a, b, k, kb)?;

        let trailing = n - (k + kb);
        if trailing == 0 {
            continue;
        }

        trsm_left_upper_transpose_nonunit_in_place(
            a,
            k,
            kb,
            k + kb,
            trailing,
            b,
            &mut scratch.trsm,
        )?;
        apply_itype1_upper_trailing_update(a, k, kb, trailing, b, &mut scratch.unblocked_work);
        trsm_right_upper_nonunit_in_place(a, k, kb, k + kb, trailing, b)?;
    }

    Ok(())
}

#[allow(dead_code)]
pub(crate) fn dsygst_itype1_lower_blocked_in_place(
    a: &mut Array2<Real>,
    b: &Array2<Real>,
) -> Result<()> {
    validate_inputs(a, b, "dsygst")?;
    let n = a.nrows();
    if !use_blocked(n) {
        return dsygs2_itype1_lower_range_in_place(a, b, 0, n);
    }
    let mut scratch = DsygstScratch::new();
    dsygst_itype1_lower_blocked_checked(a, b, &mut scratch)
}

#[allow(dead_code)]
pub(crate) fn dsygst_itype1_lower_blocked_in_place_with_scratch(
    a: &mut Array2<Real>,
    b: &Array2<Real>,
    scratch: &mut DsygstScratch,
) -> Result<()> {
    validate_inputs(a, b, "dsygst")?;

    let n = a.nrows();
    if !use_blocked(n) {
        return dsygs2_itype1_lower_range_in_place(a, b, 0, n);
    }

    dsygst_itype1_lower_blocked_checked(a, b, scratch)
}

fn dsygst_itype1_lower_blocked_checked(
    a: &mut Array2<Real>,
    b: &Array2<Real>,
    _scratch: &mut DsygstScratch,
) -> Result<()> {
    let n = a.nrows();
    for k in (0..n).step_by(DSYGST_BLOCK_SIZE) {
        let kb = (n - k).min(DSYGST_BLOCK_SIZE);
        dsygs2_itype1_lower_range_in_place(a, b, k, kb)?;

        let trailing = n - (k + kb);
        if trailing == 0 {
            continue;
        }

        trsm_right_lower_transpose_nonunit_in_place(a, k + kb, trailing, k, kb, b)?;
        apply_itype1_lower_trailing_update(a, k, kb, trailing, b);
        trsm_left_lower_nonunit_in_place(a, k + kb, trailing, k, kb, b)?;
    }

    Ok(())
}

#[allow(dead_code)]
pub(crate) fn dsygst_itype2_3_upper_blocked_in_place(
    a: &mut Array2<Real>,
    b: &Array2<Real>,
) -> Result<()> {
    validate_inputs(a, b, "dsygst")?;
    let n = a.nrows();
    if !use_blocked(n) {
        let mut work = Vec::new();
        return dsygs2_itype2_3_upper_range_in_place(a, b, 0, n, &mut work);
    }
    let mut scratch = DsygstScratch::new();
    dsygst_itype2_3_upper_blocked_checked(a, b, &mut scratch)
}

#[allow(dead_code)]
pub(crate) fn dsygst_itype2_3_upper_blocked_in_place_with_scratch(
    a: &mut Array2<Real>,
    b: &Array2<Real>,
    scratch: &mut DsygstScratch,
) -> Result<()> {
    validate_inputs(a, b, "dsygst")?;

    let n = a.nrows();
    if !use_blocked(n) {
        return dsygs2_itype2_3_upper_range_in_place(a, b, 0, n, &mut scratch.unblocked_work);
    }

    dsygst_itype2_3_upper_blocked_checked(a, b, scratch)
}

fn dsygst_itype2_3_upper_blocked_checked(
    a: &mut Array2<Real>,
    b: &Array2<Real>,
    scratch: &mut DsygstScratch,
) -> Result<()> {
    let n = a.nrows();
    for k in (0..n).step_by(DSYGST_BLOCK_SIZE) {
        let kb = (n - k).min(DSYGST_BLOCK_SIZE);

        if k > 0 {
            trmm_left_upper_nonunit_in_place(a, 0, k, k, kb, b);
            apply_itype2_3_upper_leading_update(a, k, kb, b);
            trmm_right_upper_transpose_nonunit_in_place(a, 0, k, k, kb, b);
        }

        dsygs2_itype2_3_upper_range_in_place(a, b, k, kb, &mut scratch.unblocked_work)?;
    }

    Ok(())
}

#[allow(dead_code)]
pub(crate) fn dsygst_itype2_3_lower_blocked_in_place(
    a: &mut Array2<Real>,
    b: &Array2<Real>,
) -> Result<()> {
    validate_inputs(a, b, "dsygst")?;
    let n = a.nrows();
    if !use_blocked(n) {
        let mut work = Vec::new();
        return dsygs2_itype2_3_lower_range_in_place(a, b, 0, n, &mut work);
    }
    let mut scratch = DsygstScratch::new();
    dsygst_itype2_3_lower_blocked_checked(a, b, &mut scratch)
}

#[allow(dead_code)]
pub(crate) fn dsygst_itype2_3_lower_blocked_in_place_with_scratch(
    a: &mut Array2<Real>,
    b: &Array2<Real>,
    scratch: &mut DsygstScratch,
) -> Result<()> {
    validate_inputs(a, b, "dsygst")?;

    let n = a.nrows();
    if !use_blocked(n) {
        return dsygs2_itype2_3_lower_range_in_place(a, b, 0, n, &mut scratch.unblocked_work);
    }

    dsygst_itype2_3_lower_blocked_checked(a, b, scratch)
}

fn dsygst_itype2_3_lower_blocked_checked(
    a: &mut Array2<Real>,
    b: &Array2<Real>,
    scratch: &mut DsygstScratch,
) -> Result<()> {
    let n = a.nrows();
    for k in (0..n).step_by(DSYGST_BLOCK_SIZE) {
        let kb = (n - k).min(DSYGST_BLOCK_SIZE);

        if k > 0 {
            trmm_right_lower_nonunit_in_place(a, k, kb, 0, k, b);
            apply_itype2_3_lower_leading_update(a, k, kb, b);
            trmm_left_lower_transpose_nonunit_in_place(a, k, kb, 0, k, b);
        }

        dsygs2_itype2_3_lower_range_in_place(a, b, k, kb, &mut scratch.unblocked_work)?;
    }

    Ok(())
}

pub(crate) fn dsygst_itype1_lower_in_place(a: &mut Array2<Real>, b: &Array2<Real>) -> Result<()> {
    validate_inputs(a, b, "dsygst")?;
    let n = a.nrows();
    if !use_blocked(n) {
        return dsygs2_itype1_lower_range_in_place(a, b, 0, n);
    }
    let mut scratch = DsygstScratch::new();
    dsygst_itype1_lower_blocked_checked(a, b, &mut scratch)
}

#[allow(dead_code)]
pub(crate) fn dsygst_itype1_lower_in_place_with_scratch(
    a: &mut Array2<Real>,
    b: &Array2<Real>,
    scratch: &mut DsygstScratch,
) -> Result<()> {
    validate_inputs(a, b, "dsygst")?;

    let n = a.nrows();
    if !use_blocked(n) {
        return dsygs2_itype1_lower_range_in_place(a, b, 0, n);
    }

    dsygst_itype1_lower_blocked_checked(a, b, scratch)
}

pub(crate) fn dsygst_itype2_3_upper_in_place(a: &mut Array2<Real>, b: &Array2<Real>) -> Result<()> {
    validate_inputs(a, b, "dsygst")?;
    let n = a.nrows();
    if !use_blocked(n) {
        let mut work = Vec::new();
        return dsygs2_itype2_3_upper_range_in_place(a, b, 0, n, &mut work);
    }
    let mut scratch = DsygstScratch::new();
    dsygst_itype2_3_upper_blocked_checked(a, b, &mut scratch)
}

#[allow(dead_code)]
pub(crate) fn dsygst_itype2_3_upper_in_place_with_scratch(
    a: &mut Array2<Real>,
    b: &Array2<Real>,
    scratch: &mut DsygstScratch,
) -> Result<()> {
    validate_inputs(a, b, "dsygst")?;

    let n = a.nrows();
    if !use_blocked(n) {
        return dsygs2_itype2_3_upper_range_in_place(a, b, 0, n, &mut scratch.unblocked_work);
    }

    dsygst_itype2_3_upper_blocked_checked(a, b, scratch)
}

pub(crate) fn dsygst_itype2_3_lower_in_place(a: &mut Array2<Real>, b: &Array2<Real>) -> Result<()> {
    validate_inputs(a, b, "dsygst")?;
    let n = a.nrows();
    if !use_blocked(n) {
        let mut work = Vec::new();
        return dsygs2_itype2_3_lower_range_in_place(a, b, 0, n, &mut work);
    }
    let mut scratch = DsygstScratch::new();
    dsygst_itype2_3_lower_blocked_checked(a, b, &mut scratch)
}

#[allow(dead_code)]
pub(crate) fn dsygst_itype2_3_lower_in_place_with_scratch(
    a: &mut Array2<Real>,
    b: &Array2<Real>,
    scratch: &mut DsygstScratch,
) -> Result<()> {
    validate_inputs(a, b, "dsygst")?;

    let n = a.nrows();
    if !use_blocked(n) {
        return dsygs2_itype2_3_lower_range_in_place(a, b, 0, n, &mut scratch.unblocked_work);
    }

    dsygst_itype2_3_lower_blocked_checked(a, b, scratch)
}

#[cfg(test)]
mod tests {
    use super::{
        dsygs2_itype1_lower_in_place, dsygs2_itype1_upper_in_place, dsygs2_itype2_3_lower_in_place,
        dsygs2_itype2_3_upper_in_place, dsygst_itype1_lower_blocked_in_place,
        dsygst_itype1_lower_in_place, dsygst_itype1_upper_in_place,
        dsygst_itype2_3_lower_blocked_in_place, dsygst_itype2_3_lower_in_place,
        dsygst_itype2_3_upper_blocked_in_place, dsygst_itype2_3_upper_in_place,
        trmm_left_lower_transpose_nonunit_in_place, trmm_left_upper_nonunit_in_place,
        trmm_right_lower_nonunit_in_place, trmm_right_upper_transpose_nonunit_in_place,
        trsm_left_upper_transpose_nonunit_in_place, trsm_right_upper_nonunit_in_place,
        DSYGST_BLOCK_SIZE,
    };
    use crate::lapack::{
        cholesky_lower_in_place, cholesky_upper_in_place, reduce_generalized_to_standard,
        solve_left_triangular, solve_left_upper_triangular, trsm_blocked::TrsmBlockedScratch,
    };
    use crate::Real;
    use ndarray::{s, Array2};

    fn symmetric_hamiltonian(n: usize) -> Array2<Real> {
        let mut h = Array2::zeros((n, n));
        for i in 0..n {
            for j in i..n {
                let value = if i == j {
                    5.0 + 0.07 * i as Real
                } else {
                    (((i + 2) * (j + 5)) as Real).sin() * 0.04
                        + (((i + j + 3) as Real) * 0.09).cos() * 0.03
                };
                h[[i, j]] = value;
                h[[j, i]] = value;
            }
        }
        h
    }

    fn cholesky_upper_factor(n: usize) -> Array2<Real> {
        let mut s = Array2::zeros((n, n));
        for i in 0..n {
            for j in i..n {
                let value = if i == j {
                    1.3 + 0.02 * i as Real
                } else {
                    (((i + 4) * (j + 1)) as Real).cos() * 0.005
                };
                s[[i, j]] = value;
                s[[j, i]] = value;
            }
        }
        cholesky_upper_in_place(&mut s).unwrap();
        s
    }

    fn cholesky_lower_factor(n: usize) -> Array2<Real> {
        let mut s = Array2::zeros((n, n));
        for i in 0..n {
            for j in i..n {
                let value = if i == j {
                    1.3 + 0.02 * i as Real
                } else {
                    (((i + 4) * (j + 1)) as Real).cos() * 0.005
                };
                s[[i, j]] = value;
                s[[j, i]] = value;
            }
        }
        cholesky_lower_in_place(&mut s).unwrap();
        s
    }

    fn full_from_upper(matrix: &Array2<Real>) -> Array2<Real> {
        let n = matrix.nrows();
        Array2::from_shape_fn((n, n), |(i, j)| {
            if i <= j {
                matrix[[i, j]]
            } else {
                matrix[[j, i]]
            }
        })
    }

    #[test]
    fn trsm_left_upper_transpose_panel_matches_reference() {
        let n = 12usize;
        let row_start = 3usize;
        let row_count = 4usize;
        let col_start = 8usize;
        let col_count = n - col_start;
        let b = cholesky_upper_factor(n);
        let mut panel = symmetric_hamiltonian(n);
        let expected = solve_left_upper_triangular(
            &b.slice(s![
                row_start..(row_start + row_count),
                row_start..(row_start + row_count)
            ])
            .to_owned(),
            &panel
                .slice(s![row_start..(row_start + row_count), col_start..n])
                .to_owned(),
            true,
        )
        .unwrap();

        trsm_left_upper_transpose_nonunit_in_place(
            &mut panel,
            row_start,
            row_count,
            col_start,
            col_count,
            &b,
            &mut TrsmBlockedScratch::new(),
        )
        .unwrap();

        for i in 0..row_count {
            for j in 0..col_count {
                assert!((panel[[row_start + i, col_start + j]] - expected[[i, j]]).abs() < 1.0e-12);
            }
        }
    }

    #[test]
    fn trsm_right_upper_panel_matches_reference() {
        let n = 12usize;
        let row_start = 2usize;
        let row_count = 5usize;
        let col_start = 7usize;
        let col_count = n - col_start;
        let b = cholesky_upper_factor(n);
        let mut panel = symmetric_hamiltonian(n);
        let expected_t = solve_left_upper_triangular(
            &b.slice(s![col_start..n, col_start..n]).to_owned(),
            &panel
                .slice(s![row_start..(row_start + row_count), col_start..n])
                .t()
                .to_owned(),
            true,
        )
        .unwrap();
        let expected = expected_t.t().to_owned();

        trsm_right_upper_nonunit_in_place(
            &mut panel, row_start, row_count, col_start, col_count, &b,
        )
        .unwrap();

        for i in 0..row_count {
            for j in 0..col_count {
                assert!((panel[[row_start + i, col_start + j]] - expected[[i, j]]).abs() < 1.0e-12);
            }
        }
    }

    #[test]
    fn trmm_itype2_3_upper_panels_match_dense_products() {
        let n = 12usize;
        let row_count = 5usize;
        let col_start = 7usize;
        let col_count = 3usize;
        let b = cholesky_upper_factor(n);
        let mut panel = symmetric_hamiltonian(n);

        let expected_left = b
            .slice(s![0..row_count, 0..row_count])
            .dot(&panel.slice(s![0..row_count, col_start..(col_start + col_count)]));
        trmm_left_upper_nonunit_in_place(&mut panel, 0, row_count, col_start, col_count, &b);
        for i in 0..row_count {
            for j in 0..col_count {
                assert!((panel[[i, col_start + j]] - expected_left[[i, j]]).abs() < 1.0e-12);
            }
        }

        let mut panel = symmetric_hamiltonian(n);
        let expected_right = panel
            .slice(s![0..row_count, col_start..(col_start + col_count)])
            .dot(
                &b.slice(s![
                    col_start..(col_start + col_count),
                    col_start..(col_start + col_count)
                ])
                .t(),
            );
        trmm_right_upper_transpose_nonunit_in_place(
            &mut panel, 0, row_count, col_start, col_count, &b,
        );
        for i in 0..row_count {
            for j in 0..col_count {
                assert!((panel[[i, col_start + j]] - expected_right[[i, j]]).abs() < 1.0e-12);
            }
        }
    }

    #[test]
    fn trmm_itype2_3_lower_panels_match_dense_products() {
        let n = 12usize;
        let row_start = 7usize;
        let row_count = 3usize;
        let col_count = 5usize;
        let b = cholesky_lower_factor(n);
        let mut panel = symmetric_hamiltonian(n);

        let expected_right = panel
            .slice(s![row_start..(row_start + row_count), 0..col_count])
            .dot(&b.slice(s![0..col_count, 0..col_count]));
        trmm_right_lower_nonunit_in_place(&mut panel, row_start, row_count, 0, col_count, &b);
        for i in 0..row_count {
            for j in 0..col_count {
                assert!((panel[[row_start + i, j]] - expected_right[[i, j]]).abs() < 1.0e-12);
            }
        }

        let mut panel = symmetric_hamiltonian(n);
        let expected_left = b
            .slice(s![
                row_start..(row_start + row_count),
                row_start..(row_start + row_count)
            ])
            .t()
            .dot(&panel.slice(s![row_start..(row_start + row_count), 0..col_count]));
        trmm_left_lower_transpose_nonunit_in_place(
            &mut panel, row_start, row_count, 0, col_count, &b,
        );
        for i in 0..row_count {
            for j in 0..col_count {
                assert!((panel[[row_start + i, j]] - expected_left[[i, j]]).abs() < 1.0e-12);
            }
        }
    }

    #[test]
    fn blocked_dsygst_matches_reference() {
        for &n in &[
            DSYGST_BLOCK_SIZE,
            DSYGST_BLOCK_SIZE + 1,
            2 * DSYGST_BLOCK_SIZE,
        ] {
            let mut h = symmetric_hamiltonian(n);
            let s = cholesky_upper_factor(n);
            let expected = reduce_generalized_to_standard(&h, &s).unwrap();

            dsygst_itype1_upper_in_place(&mut h, &s).unwrap();
            for col in 0..n {
                for row in (col + 1)..n {
                    h[[row, col]] = h[[col, row]];
                }
            }

            for i in 0..n {
                for j in 0..n {
                    assert!((h[[i, j]] - expected[[i, j]]).abs() < 1.0e-10);
                }
            }
        }
    }

    #[test]
    fn unblocked_dsygs2_matches_reference() {
        let n = 12usize;
        let mut h = symmetric_hamiltonian(n);
        let s = cholesky_upper_factor(n);
        let expected = reduce_generalized_to_standard(&h, &s).unwrap();

        dsygs2_itype1_upper_in_place(&mut h, &s).unwrap();
        for col in 0..n {
            for row in (col + 1)..n {
                h[[row, col]] = h[[col, row]];
            }
        }

        for i in 0..n {
            for j in 0..n {
                assert!((h[[i, j]] - expected[[i, j]]).abs() < 1.0e-10);
            }
        }
    }

    #[test]
    fn unblocked_dsygs2_itype1_lower_matches_dense_transform() {
        let n = 12usize;
        let mut h = symmetric_hamiltonian(n);
        let l = cholesky_lower_factor(n);
        let left_solved = solve_left_triangular(&l, &h, false, false).unwrap();
        let expected_t =
            solve_left_triangular(&l, &left_solved.t().to_owned(), false, false).unwrap();
        let expected = expected_t.t().to_owned();

        dsygs2_itype1_lower_in_place(&mut h, &l).unwrap();

        for i in 0..n {
            for j in 0..=i {
                assert!((h[[i, j]] - expected[[i, j]]).abs() < 1.0e-10);
            }
        }
    }

    #[test]
    fn unblocked_dsygs2_itype2_3_upper_matches_dense_transform() {
        let n = 12usize;
        let mut h = symmetric_hamiltonian(n);
        let s = cholesky_upper_factor(n);
        let expected = s.dot(&full_from_upper(&h)).dot(&s.t());

        dsygs2_itype2_3_upper_in_place(&mut h, &s).unwrap();

        for i in 0..n {
            for j in i..n {
                assert!((h[[i, j]] - expected[[i, j]]).abs() < 1.0e-10);
            }
        }
    }

    #[test]
    fn unblocked_dsygs2_itype2_3_lower_matches_dense_transform() {
        let n = 12usize;
        let mut h = symmetric_hamiltonian(n);
        let l = cholesky_lower_factor(n);
        let expected = l.t().dot(&full_from_upper(&h)).dot(&l);

        dsygs2_itype2_3_lower_in_place(&mut h, &l).unwrap();

        for i in 0..n {
            for j in 0..=i {
                assert!((h[[i, j]] - expected[[i, j]]).abs() < 1.0e-10);
            }
        }
    }

    #[test]
    fn dsygst_itype2_3_upper_matches_dense_transform() {
        let n = DSYGST_BLOCK_SIZE + 3;
        let mut h = symmetric_hamiltonian(n);
        let s = cholesky_upper_factor(n);
        let expected = s.dot(&full_from_upper(&h)).dot(&s.t());

        dsygst_itype2_3_upper_in_place(&mut h, &s).unwrap();

        for i in 0..n {
            for j in i..n {
                assert!((h[[i, j]] - expected[[i, j]]).abs() < 1.0e-9);
            }
        }
    }

    #[test]
    fn dsygst_lower_paths_match_dense_transforms() {
        let n = DSYGST_BLOCK_SIZE + 3;
        let l = cholesky_lower_factor(n);

        let mut h1 = symmetric_hamiltonian(n);
        let left_solved = solve_left_triangular(&l, &h1, false, false).unwrap();
        let expected_t =
            solve_left_triangular(&l, &left_solved.t().to_owned(), false, false).unwrap();
        let expected1 = expected_t.t().to_owned();
        dsygst_itype1_lower_in_place(&mut h1, &l).unwrap();

        let mut h23 = symmetric_hamiltonian(n);
        let expected23 = l.t().dot(&full_from_upper(&h23)).dot(&l);
        dsygst_itype2_3_lower_in_place(&mut h23, &l).unwrap();

        for i in 0..n {
            for j in 0..=i {
                assert!((h1[[i, j]] - expected1[[i, j]]).abs() < 1.0e-9);
                assert!((h23[[i, j]] - expected23[[i, j]]).abs() < 1.0e-9);
            }
        }
    }

    #[test]
    fn blocked_dsygst_missing_branches_match_dense_transforms() {
        let n = DSYGST_BLOCK_SIZE + 3;

        let l = cholesky_lower_factor(n);
        let mut h1_lower = symmetric_hamiltonian(n);
        let left_solved = solve_left_triangular(&l, &h1_lower, false, false).unwrap();
        let expected_t =
            solve_left_triangular(&l, &left_solved.t().to_owned(), false, false).unwrap();
        let expected1_lower = expected_t.t().to_owned();
        dsygst_itype1_lower_blocked_in_place(&mut h1_lower, &l).unwrap();

        let u = cholesky_upper_factor(n);
        let mut h23_upper = symmetric_hamiltonian(n);
        let expected23_upper = u.dot(&full_from_upper(&h23_upper)).dot(&u.t());
        dsygst_itype2_3_upper_blocked_in_place(&mut h23_upper, &u).unwrap();

        let mut h23_lower = symmetric_hamiltonian(n);
        let expected23_lower = l.t().dot(&full_from_upper(&h23_lower)).dot(&l);
        dsygst_itype2_3_lower_blocked_in_place(&mut h23_lower, &l).unwrap();

        for i in 0..n {
            for j in 0..=i {
                assert!((h1_lower[[i, j]] - expected1_lower[[i, j]]).abs() < 1.0e-9);
                assert!((h23_lower[[i, j]] - expected23_lower[[i, j]]).abs() < 1.0e-9);
            }
            for j in i..n {
                assert!((h23_upper[[i, j]] - expected23_upper[[i, j]]).abs() < 1.0e-9);
            }
        }
    }
}
