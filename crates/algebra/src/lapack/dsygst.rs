use crate::{Error, Real, Result};
use ndarray::{s, Array2};

use super::trsm_blocked::{
    solve_left_upper_nonunit_packed_in_place_with_scratch, TrsmBlockedScratch,
};

pub(crate) const DSYGST_BLOCK_SIZE: usize = 32;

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

pub(crate) fn dsygs2_itype1_lower_in_place(a: &mut Array2<Real>, b: &Array2<Real>) -> Result<()> {
    validate_inputs(a, b, "dsygs2")?;
    dsygs2_itype1_lower_range_in_place(a, b, 0, a.nrows())
}

fn dsygs2_itype2_3_upper_range_in_place(
    a: &mut Array2<Real>,
    b: &Array2<Real>,
    start: usize,
    n: usize,
) -> Result<()> {
    for kk in 0..n {
        let k = start + kk;
        let akk = a[[k, k]];
        let bkk = b[[k, k]];
        let mut column = vec![0.0; kk];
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

pub(crate) fn dsygs2_itype2_3_upper_in_place(a: &mut Array2<Real>, b: &Array2<Real>) -> Result<()> {
    validate_inputs(a, b, "dsygs2")?;
    dsygs2_itype2_3_upper_range_in_place(a, b, 0, a.nrows())
}

fn dsygs2_itype2_3_lower_range_in_place(
    a: &mut Array2<Real>,
    b: &Array2<Real>,
    start: usize,
    n: usize,
) -> Result<()> {
    for kk in 0..n {
        let k = start + kk;
        let akk = a[[k, k]];
        let bkk = b[[k, k]];
        let mut row = vec![0.0; kk];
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

pub(crate) fn dsygs2_itype2_3_lower_in_place(a: &mut Array2<Real>, b: &Array2<Real>) -> Result<()> {
    validate_inputs(a, b, "dsygs2")?;
    dsygs2_itype2_3_lower_range_in_place(a, b, 0, a.nrows())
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
    for row in row_start..(row_start + row_count) {
        for col_off in 0..col_count {
            let col = col_start + col_off;
            let diag = b[[col, col]];
            if diag == 0.0 {
                return Err(Error::Numerical(
                    "dsygst: singular triangular matrix".to_string(),
                ));
            }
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
) {
    for row_off in 0..row_count {
        let row = row_start + row_off;
        for col_off in 0..col_count {
            let col = col_start + col_off;
            let mut sum = 0.0;
            for p_off in 0..row_count {
                let p = a11_start + p_off;
                sum += sym_upper(a, row, p) * b[[p, col]];
            }
            a[[row, col]] += alpha * sum;
        }
    }
}

fn syr2k_upper_transpose_in_place(
    a: &mut Array2<Real>,
    c_start: usize,
    c_count: usize,
    a12_start: usize,
    k_count: usize,
    b: &Array2<Real>,
    alpha: Real,
) {
    for i_off in 0..c_count {
        let i = c_start + i_off;
        for j_off in i_off..c_count {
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

pub(crate) fn dsygst_itype1_upper_in_place(a: &mut Array2<Real>, b: &Array2<Real>) -> Result<()> {
    validate_inputs(a, b, "dsygst")?;

    let n = a.nrows();
    if n <= 1 || DSYGST_BLOCK_SIZE <= 1 || DSYGST_BLOCK_SIZE >= n {
        return dsygs2_itype1_upper_in_place(a, b);
    }

    let mut trsm_scratch = TrsmBlockedScratch::new();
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
            &mut trsm_scratch,
        )?;
        symm_left_upper_accumulate(a, k, k, kb, k + kb, trailing, b, -0.5);
        syr2k_upper_transpose_in_place(a, k + kb, trailing, k, kb, b, -1.0);
        symm_left_upper_accumulate(a, k, k, kb, k + kb, trailing, b, -0.5);
        trsm_right_upper_nonunit_in_place(a, k, kb, k + kb, trailing, b)?;
    }

    Ok(())
}

pub(crate) fn dsygst_itype1_lower_in_place(a: &mut Array2<Real>, b: &Array2<Real>) -> Result<()> {
    validate_inputs(a, b, "dsygst")?;
    dsygs2_itype1_lower_in_place(a, b)
}

pub(crate) fn dsygst_itype2_3_upper_in_place(a: &mut Array2<Real>, b: &Array2<Real>) -> Result<()> {
    validate_inputs(a, b, "dsygst")?;
    dsygs2_itype2_3_upper_in_place(a, b)
}

pub(crate) fn dsygst_itype2_3_lower_in_place(a: &mut Array2<Real>, b: &Array2<Real>) -> Result<()> {
    validate_inputs(a, b, "dsygst")?;
    dsygs2_itype2_3_lower_in_place(a, b)
}

#[cfg(test)]
mod tests {
    use super::{
        dsygs2_itype1_lower_in_place, dsygs2_itype1_upper_in_place, dsygs2_itype2_3_lower_in_place,
        dsygs2_itype2_3_upper_in_place, dsygst_itype1_lower_in_place, dsygst_itype1_upper_in_place,
        dsygst_itype2_3_lower_in_place, dsygst_itype2_3_upper_in_place,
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
}
