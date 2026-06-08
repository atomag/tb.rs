//! DSYTRD: reduce a real symmetric matrix to tridiagonal form.
//!
//! Translated from LAPACK's `dsytrd.f`.

use crate::{Error, Real, Result};
use ndarray::Array2;

use super::dlatrd::{dlatrd_with_scratch, DlatrdScratch};
use super::dsytd2::dsytd2;
use super::ilaenv::ilaenv;
use super::support::{lsame, xerbla};

const ZERO: Real = 0.0;

pub(crate) struct DsytrdScratch {
    work: Array2<Real>,
    sub_a: Array2<Real>,
    dlatrd: DlatrdScratch,
}

impl DsytrdScratch {
    pub(crate) fn new() -> Self {
        Self {
            work: Array2::zeros((0, 0)),
            sub_a: Array2::zeros((0, 0)),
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
            n - ((n - nx + nb - 1) / nb) * nb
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
                    syr2k_update_from_panel(a, &scratch.work, 'U', 0, 0, i, 0, 0, update_n, nb)?;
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

    let a_cols = a.ncols();
    let work_cols = work.ncols();
    let a_data = a
        .as_slice_memory_order_mut()
        .expect("DSYTRD: matrix storage must be contiguous");
    let work_data = work
        .as_slice_memory_order()
        .expect("DSYTRD: work storage must be contiguous");

    if lsame(uplo, 'U') {
        for row in 0..n {
            let v_row_base = (v_row_offset + row) * a_cols + v_col_offset;
            let w_row_base = (w_row_offset + row) * work_cols + w_col_offset;
            let c_row_base = (c_offset + row) * a_cols + c_offset;
            for col in row..n {
                let v_col_base = (v_row_offset + col) * a_cols + v_col_offset;
                let w_col_base = (w_row_offset + col) * work_cols + w_col_offset;
                let update = panel_dot_pair(
                    &a_data[v_row_base..v_row_base + k],
                    &work_data[w_row_base..w_row_base + k],
                    &a_data[v_col_base..v_col_base + k],
                    &work_data[w_col_base..w_col_base + k],
                );
                a_data[c_row_base + col] -= update;
            }
        }
    } else {
        for row in 0..n {
            let v_row_base = (v_row_offset + row) * a_cols + v_col_offset;
            let w_row_base = (w_row_offset + row) * work_cols + w_col_offset;
            let c_row_base = (c_offset + row) * a_cols + c_offset;
            for col in 0..=row {
                let v_col_base = (v_row_offset + col) * a_cols + v_col_offset;
                let w_col_base = (w_row_offset + col) * work_cols + w_col_offset;
                let update = panel_dot_pair(
                    &a_data[v_row_base..v_row_base + k],
                    &work_data[w_row_base..w_row_base + k],
                    &a_data[v_col_base..v_col_base + k],
                    &work_data[w_col_base..w_col_base + k],
                );
                a_data[c_row_base + col] -= update;
            }
        }
    }

    Ok(())
}

#[inline(always)]
fn panel_dot_pair(v_row: &[Real], w_row: &[Real], v_col: &[Real], w_col: &[Real]) -> Real {
    debug_assert_eq!(v_row.len(), w_row.len());
    debug_assert_eq!(v_row.len(), v_col.len());
    debug_assert_eq!(v_row.len(), w_col.len());

    let mut sum = ZERO;
    let mut idx = 0usize;
    let len = v_row.len();
    while idx + 4 <= len {
        sum += v_row[idx] * w_col[idx] + w_row[idx] * v_col[idx];
        sum += v_row[idx + 1] * w_col[idx + 1] + w_row[idx + 1] * v_col[idx + 1];
        sum += v_row[idx + 2] * w_col[idx + 2] + w_row[idx + 2] * v_col[idx + 2];
        sum += v_row[idx + 3] * w_col[idx + 3] + w_row[idx + 3] * v_col[idx + 3];
        idx += 4;
    }
    while idx < len {
        sum += v_row[idx] * w_col[idx] + w_row[idx] * v_col[idx];
        idx += 1;
    }
    sum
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
