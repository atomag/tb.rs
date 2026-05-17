//! DLAED0: divide-and-conquer eigensolver for symmetric tridiagonal matrices.
//!
//! Translated from LAPACK's `dlaed0.f` for the `ICOMPQ = 2` vector path used
//! by `DSTEDC('I')`.

use crate::{Error, Real, Result};
use ndarray::{s, Array2};

use super::dlaed1::dlaed1;
use super::dsteqr::dsteqr;
use super::ilaenv::ilaenv;
use super::support::xerbla;

#[allow(dead_code)]
pub(crate) fn dlaed0(
    icompq: i32,
    qsiz: usize,
    n: usize,
    d: &mut [Real],
    e: &mut [Real],
    q: &mut Array2<Real>,
    qstore: &mut Array2<Real>,
) -> Result<()> {
    let mut info = 0;
    if !(0..=2).contains(&icompq) {
        info = -1;
    } else if icompq == 1 && qsiz < n {
        info = -2;
    } else if q.nrows() < n || q.ncols() < n {
        info = -7;
    } else if icompq == 1 && (qstore.nrows() < n || qstore.ncols() < n) {
        info = -9;
    }
    if info != 0 {
        return Err(xerbla("DLAED0", info));
    }
    if d.len() < n {
        return Err(Error::InvalidInput(
            "DLAED0: D length must be at least N".to_string(),
        ));
    }
    if e.len() < n.saturating_sub(1) {
        return Err(Error::InvalidInput(
            "DLAED0: E length must be at least N-1".to_string(),
        ));
    }

    if icompq != 2 {
        return Err(Error::InvalidInput(
            "DLAED0: only the ICOMPQ=2 DSTEDC vector path is translated".to_string(),
        ));
    }

    if n == 0 {
        return Ok(());
    }

    let smlsiz = ilaenv(9, "DLAED0", " ", 0, 0, 0, 0) as usize;

    // Determine the size and placement of the submatrices, mirroring IWORK.
    let mut iwork = vec![0usize; (3 + 5 * n).max(1)];
    iwork[0] = n;
    let mut subpbs = 1usize;
    let mut tlvls = 0usize;
    while iwork[subpbs - 1] > smlsiz {
        for j in (1..=subpbs).rev() {
            let matsiz = iwork[j - 1];
            iwork[2 * j - 1] = (matsiz + 1) / 2;
            iwork[2 * j - 2] = matsiz / 2;
        }
        tlvls += 1;
        subpbs *= 2;
    }
    for j in 1..subpbs {
        iwork[j] += iwork[j - 1];
    }

    // Divide the matrix into SUBPBS submatrices using rank-1 modifications.
    let spm1 = subpbs - 1;
    for i in 0..spm1 {
        let submat = iwork[i];
        let smm1 = submat - 1;
        d[smm1] -= e[smm1].abs();
        d[submat] -= e[smm1].abs();
    }

    // Solve each submatrix eigenproblem at the bottom of the tree.
    q.fill(0.0);
    let mut indxq = vec![0usize; n];
    for i in 0..=spm1 {
        let (submat, matsiz) = if i == 0 {
            (0usize, iwork[0])
        } else {
            (iwork[i - 1], iwork[i] - iwork[i - 1])
        };
        solve_leaf_submatrix(submat, matsiz, d, e, q)?;
        for k in 0..matsiz {
            indxq[submat + k] = k;
        }
    }

    // Successively merge adjacent eigensystems into larger subproblems.
    let mut curlvl = 1usize;
    while subpbs > 1 {
        let spm2 = subpbs - 2;
        for i in (0..=spm2).step_by(2) {
            let (submat, matsiz, msd2) = if i == 0 {
                (0usize, iwork[1], iwork[0])
            } else {
                let submat = iwork[i - 1];
                let matsiz = iwork[i + 1] - iwork[i - 1];
                (submat, matsiz, matsiz / 2)
            };

            merge_submatrix(submat, matsiz, msd2, d, e, q, &mut indxq)?;
            iwork[i / 2] = iwork[i + 1];
        }
        subpbs /= 2;
        curlvl += 1;
    }

    debug_assert_eq!(curlvl, tlvls + 1);
    apply_index_permutation(n, d, q, &indxq);
    Ok(())
}

fn solve_leaf_submatrix(
    submat: usize,
    matsiz: usize,
    d: &mut [Real],
    e: &mut [Real],
    q: &mut Array2<Real>,
) -> Result<()> {
    let mut q_sub = Array2::<Real>::zeros((matsiz, matsiz));
    dsteqr(
        'I',
        &mut d[submat..submat + matsiz],
        &mut e[submat..submat + matsiz.saturating_sub(1)],
        &mut q_sub,
    )?;
    q.slice_mut(s![submat..submat + matsiz, submat..submat + matsiz])
        .assign(&q_sub);
    Ok(())
}

fn merge_submatrix(
    submat: usize,
    matsiz: usize,
    msd2: usize,
    d: &mut [Real],
    e: &mut [Real],
    q: &mut Array2<Real>,
    indxq: &mut [usize],
) -> Result<()> {
    let end = submat + matsiz;
    let mut d_sub = d[submat..end].to_vec();
    let mut q_sub = q.slice(s![submat..end, submat..end]).to_owned();
    let mut indxq_sub = indxq[submat..end].to_vec();
    let rho = e[submat + msd2 - 1];

    dlaed1(matsiz, &mut d_sub, &mut q_sub, &mut indxq_sub, rho, msd2)?;

    d[submat..end].copy_from_slice(&d_sub);
    q.slice_mut(s![submat..end, submat..end]).assign(&q_sub);
    indxq[submat..end].copy_from_slice(&indxq_sub);
    Ok(())
}

fn apply_index_permutation(n: usize, d: &mut [Real], q: &mut Array2<Real>, indxq: &[usize]) {
    let d_old = d[..n].to_vec();
    let q_old = q.clone();
    for j in 0..n {
        let source = indxq[j];
        d[j] = d_old[source];
        for i in 0..n {
            q[[i, j]] = q_old[[i, source]];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::dlaed0;
    use crate::Real;
    use ndarray::Array2;

    fn max_abs(values: &Array2<Real>) -> Real {
        values.iter().map(|value| value.abs()).fold(0.0, Real::max)
    }

    #[test]
    fn dlaed0_solves_large_coupled_tridiagonal() {
        let n = 26;
        let mut d = vec![2.0; n];
        let mut e = vec![0.1; n - 1];
        let d_original = d.clone();
        let e_original = e.clone();
        let mut q = Array2::<Real>::zeros((n, n));

        let mut qstore = Array2::<Real>::zeros((n, n));
        dlaed0(2, n, n, &mut d, &mut e, &mut q, &mut qstore).unwrap();

        for pair in d.windows(2) {
            assert!(pair[0] <= pair[1]);
        }
        let ortho = q.t().dot(&q) - Array2::<Real>::eye(n);
        assert!(max_abs(&ortho) < 1e-10);

        let t = Array2::<Real>::from_shape_fn((n, n), |(i, j)| {
            if i == j {
                d_original[i]
            } else if i + 1 == j {
                e_original[i]
            } else if j + 1 == i {
                e_original[j]
            } else {
                0.0
            }
        });
        let lhs = t.dot(&q);
        let mut rhs = q.clone();
        for j in 0..n {
            for i in 0..n {
                rhs[[i, j]] *= d[j];
            }
        }
        assert!(max_abs(&(lhs - rhs)) < 1e-9);
    }
}
