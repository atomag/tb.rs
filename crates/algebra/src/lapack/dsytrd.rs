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
    panel_v: Vec<Real>,
    panel_w: Vec<Real>,
    dlatrd: DlatrdScratch,
}

impl DsytrdScratch {
    pub(crate) fn new() -> Self {
        Self {
            work: Array2::zeros((0, 0)),
            sub_a: Array2::zeros((0, 0)),
            panel_v: Vec::new(),
            panel_w: Vec::new(),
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
                    syr2k_update_from_panel_packed(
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
                        &mut scratch.panel_v,
                        &mut scratch.panel_w,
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
                syr2k_update_from_panel_packed(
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
                    &mut scratch.panel_v,
                    &mut scratch.panel_w,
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
fn syr2k_update_from_panel_packed(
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
    panel_v: &mut Vec<Real>,
    panel_w: &mut Vec<Real>,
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

    pack_panel_rows(a, v_row_offset, v_col_offset, n, k, panel_v)?;
    pack_panel_rows(work, w_row_offset, w_col_offset, n, k, panel_w)?;

    if lsame(uplo, 'U') {
        syr2k_update_upper_packed(a, c_offset, n, k, panel_v, panel_w);
    } else {
        syr2k_update_lower_packed(a, c_offset, n, k, panel_v, panel_w);
    }

    Ok(())
}

fn pack_panel_rows(
    src: &Array2<Real>,
    row_offset: usize,
    col_offset: usize,
    rows: usize,
    cols: usize,
    out: &mut Vec<Real>,
) -> Result<()> {
    out.resize(rows * cols, ZERO);
    let src_cols = src.ncols();
    let src_data = src
        .as_slice_memory_order()
        .expect("DSYTRD: matrix storage must be contiguous");
    for row in 0..rows {
        let src_base = (row_offset + row) * src_cols + col_offset;
        let dst_base = row * cols;
        out[dst_base..(dst_base + cols)].copy_from_slice(&src_data[src_base..(src_base + cols)]);
    }
    Ok(())
}

fn syr2k_update_upper_packed(
    a: &mut Array2<Real>,
    c_offset: usize,
    n: usize,
    k: usize,
    panel_v: &[Real],
    panel_w: &[Real],
) {
    let a_cols = a.ncols();
    let a_data = a
        .as_slice_memory_order_mut()
        .expect("DSYTRD: matrix storage must be contiguous");
    for row in 0..n {
        let c_row_base = (c_offset + row) * a_cols + c_offset;
        update_packed_row_8(a_data, c_row_base, row, row, n, k, panel_v, panel_w);
    }
}

fn syr2k_update_lower_packed(
    a: &mut Array2<Real>,
    c_offset: usize,
    n: usize,
    k: usize,
    panel_v: &[Real],
    panel_w: &[Real],
) {
    let a_cols = a.ncols();
    let a_data = a
        .as_slice_memory_order_mut()
        .expect("DSYTRD: matrix storage must be contiguous");
    for row in 0..n {
        let c_row_base = (c_offset + row) * a_cols + c_offset;
        update_packed_row_8(a_data, c_row_base, row, 0, row + 1, k, panel_v, panel_w);
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn update_packed_row_8(
    a_data: &mut [Real],
    c_row_base: usize,
    row: usize,
    col_start: usize,
    col_end: usize,
    k: usize,
    panel_v: &[Real],
    panel_w: &[Real],
) {
    debug_assert!(panel_v.len() >= col_end.saturating_mul(k));
    debug_assert!(panel_w.len() >= col_end.saturating_mul(k));
    debug_assert!(a_data.len() >= c_row_base + col_end);
    let row_base = row * k;
    let v_ptr = panel_v.as_ptr();
    let w_ptr = panel_w.as_ptr();
    let a_ptr = a_data.as_mut_ptr();
    let mut col = col_start;
    while col + 8 <= col_end {
        let col0 = col * k;
        let col1 = col0 + k;
        let col2 = col1 + k;
        let col3 = col2 + k;
        let col4 = col3 + k;
        let col5 = col4 + k;
        let col6 = col5 + k;
        let col7 = col6 + k;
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
                let v_row = *v_ptr.add(row_base + p);
                let w_row = *w_ptr.add(row_base + p);
                sum0 += v_row * *w_ptr.add(col0 + p) + w_row * *v_ptr.add(col0 + p);
                sum1 += v_row * *w_ptr.add(col1 + p) + w_row * *v_ptr.add(col1 + p);
                sum2 += v_row * *w_ptr.add(col2 + p) + w_row * *v_ptr.add(col2 + p);
                sum3 += v_row * *w_ptr.add(col3 + p) + w_row * *v_ptr.add(col3 + p);
                sum4 += v_row * *w_ptr.add(col4 + p) + w_row * *v_ptr.add(col4 + p);
                sum5 += v_row * *w_ptr.add(col5 + p) + w_row * *v_ptr.add(col5 + p);
                sum6 += v_row * *w_ptr.add(col6 + p) + w_row * *v_ptr.add(col6 + p);
                sum7 += v_row * *w_ptr.add(col7 + p) + w_row * *v_ptr.add(col7 + p);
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
        let col0 = col * k;
        let col1 = col0 + k;
        let col2 = col1 + k;
        let col3 = col2 + k;
        let mut sum0 = ZERO;
        let mut sum1 = ZERO;
        let mut sum2 = ZERO;
        let mut sum3 = ZERO;
        for p in 0..k {
            unsafe {
                let v_row = *v_ptr.add(row_base + p);
                let w_row = *w_ptr.add(row_base + p);
                sum0 += v_row * *w_ptr.add(col0 + p) + w_row * *v_ptr.add(col0 + p);
                sum1 += v_row * *w_ptr.add(col1 + p) + w_row * *v_ptr.add(col1 + p);
                sum2 += v_row * *w_ptr.add(col2 + p) + w_row * *v_ptr.add(col2 + p);
                sum3 += v_row * *w_ptr.add(col3 + p) + w_row * *v_ptr.add(col3 + p);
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
        let col_base = col * k;
        let mut sum = ZERO;
        for p in 0..k {
            unsafe {
                sum += *v_ptr.add(row_base + p) * *w_ptr.add(col_base + p)
                    + *w_ptr.add(row_base + p) * *v_ptr.add(col_base + p);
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

    #[test]
    fn dsytrd_packed_panel_update_matches_scalar_reference() {
        let n = 9usize;
        let k = 4usize;
        let mut a = Array2::from_shape_fn((n + 3, n + k + 2), |(i, j)| {
            (((i + 3) * (j + 11)) as Real).sin() * 0.11 + 0.01 * (i + 2 * j) as Real
        });
        let work = Array2::from_shape_fn((n + 2, k + 1), |(i, j)| {
            (((i + 5) * (j + 7)) as Real).cos() * 0.19 - 0.02 * j as Real
        });
        let mut expected = a.clone();
        let mut v_pack = Vec::new();
        let mut w_pack = Vec::new();

        for row in 0..n {
            for col in row..n {
                let mut update = ZERO;
                for p in 0..k {
                    update +=
                        a[[row, 2 + p]] * work[[1 + col, p]] + work[[1 + row, p]] * a[[col, 2 + p]];
                }
                expected[[row, col]] -= update;
            }
        }

        syr2k_update_from_panel_packed(
            &mut a,
            &work,
            'U',
            0,
            0,
            2,
            1,
            0,
            n,
            k,
            &mut v_pack,
            &mut w_pack,
        )
        .unwrap();

        for row in 0..n {
            for col in row..n {
                assert!(
                    (a[[row, col]] - expected[[row, col]]).abs() < 1.0e-12,
                    "upper update mismatch at ({row},{col})"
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
