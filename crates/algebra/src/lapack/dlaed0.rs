//! DLAED0: divide-and-conquer eigensolver for symmetric tridiagonal matrices.
//!
//! Translated from LAPACK's `dlaed0.f`. All three ICOMPQ modes are supported:
//! 0: eigenvalues only; 1: dense eigenvectors; 2: tridiagonal eigenvectors.

use crate::{Error, Real, Result};
use ndarray::{s, ArrayRef2, ArrayViewMut2, ShapeBuilder};

use super::dgemm::dgemm_view;
use super::dlaed1::dlaed1_with_scratch_vector_limit;
use super::dlaed7::dlaed7_with_scratch;
use super::dsteqr::dsteqr;
use super::ilaenv::ilaenv;
use super::scratch::{ScratchFrame, ScratchPool};
use super::support::xerbla;

const ZERO: Real = 0.0;
const ONE: Real = 1.0;

#[allow(dead_code)]
pub(crate) fn dlaed0(
    icompq: i32,
    qsiz: usize,
    n: usize,
    d: &mut [Real],
    e: &mut [Real],
    q: &mut ArrayRef2<Real>,
    qstore: &mut ArrayRef2<Real>,
) -> Result<()> {
    let mut pool = ScratchPool::new();
    let frame = pool.frame();
    dlaed0_with_scratch_vector_limit(icompq, qsiz, n, d, e, q, qstore, n, &frame)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn dlaed0_with_scratch_vector_limit(
    icompq: i32,
    qsiz: usize,
    n: usize,
    d: &mut [Real],
    e: &mut [Real],
    q: &mut ArrayRef2<Real>,
    qstore: &mut ArrayRef2<Real>,
    vector_limit: usize,
    frame: &ScratchFrame<'_>,
) -> Result<()> {
    let mut info = 0;
    if !(0..=2).contains(&icompq) {
        info = -1;
    } else if icompq == 1 && qsiz < n {
        info = -2;
    } else if icompq == 1 && (q.nrows() < qsiz || q.ncols() < n) {
        info = -7;
    } else if icompq == 2 && (q.nrows() < n || q.ncols() < n) {
        info = -7;
    } else if icompq == 1 && (qstore.nrows() < qsiz || qstore.ncols() < n) {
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
    if n == 0 {
        return Ok(());
    }
    let vector_limit = vector_limit.min(n);
    let smlsiz = ilaenv(9, "DLAED0", " ", 0, 0, 0, 0) as usize;

    // Determine the size and placement of submatrices, mirroring IWORK.
    let mut iwork = frame.zeros::<usize>((3 + 5 * n).max(1));
    iwork[0] = n;
    let mut subpbs = 1usize;
    let mut tlvls = 0usize;
    while iwork[subpbs - 1] > smlsiz {
        for j in (1..=subpbs).rev() {
            let matsiz = iwork[j - 1];
            iwork[2 * j - 1] = matsiz.div_ceil(2);
            iwork[2 * j - 2] = matsiz / 2;
        }
        tlvls += 1;
        subpbs *= 2;
    }
    for j in 1..subpbs {
        iwork[j] += iwork[j - 1];
    }
    for i in 0..subpbs - 1 {
        let submat = iwork[i];
        d[submat - 1] -= e[submat - 1].abs();
        d[submat] -= e[submat - 1].abs();
    }

    // Modes 0/1 retain the permutation/rotation tree and flat eigenblocks.
    // Mode 2 needs only IWORK and INDXQ; zero-length Vecs allocate nothing.
    let lgn = (usize::BITS - n.saturating_sub(1).leading_zeros()) as usize;
    let ptr_sz = if icompq != 2 {
        n * lgn + subpbs + 32
    } else {
        0
    };
    let giv_sz = if icompq != 2 { (2 * n * lgn).max(1) } else { 0 };
    let mut prmptr = frame.zeros::<usize>(ptr_sz);
    let mut perm = frame.zeros::<usize>(ptr_sz);
    let mut givptr = frame.zeros::<usize>(ptr_sz);
    let mut qptr = frame.zeros::<usize>(ptr_sz);
    let mut givcol = frame.zeros::<[usize; 2]>(giv_sz);
    let mut givnum = frame.zeros::<[Real; 2]>(giv_sz);
    let flat_len = if icompq != 2 {
        n * n + 2 * n * lgn + 32
    } else {
        0
    };
    let mut qstore_flat = frame.zeros::<Real>(flat_len);
    let mut indxq = frame.zeros::<usize>(n);
    if icompq == 2 {
        q.fill(ZERO);
    }

    // Solve leaves directly in their destination. Only storage layout changes;
    // DSTEQR keeps the same rotations and per-element arithmetic order.
    for leaf in 0..subpbs {
        let submat = if leaf == 0 { 0 } else { iwork[leaf - 1] };
        let end = iwork[leaf];
        let matsiz = end - submat;
        if icompq == 2 {
            dsteqr(
                'I',
                &mut d[submat..end],
                &mut e[submat..end - 1],
                &mut q.slice_mut(s![submat..end, submat..end]),
            )?;
        } else {
            let off = qptr[leaf];
            let stop = off + matsiz * matsiz;
            let block = qstore_flat.get_mut(off..stop).ok_or_else(|| {
                Error::InvalidInput(
                    "DLAED0: QSTORE flat offset exceeds workspace length".to_string(),
                )
            })?;
            let mut eigenblock = ArrayViewMut2::from_shape((matsiz, matsiz).f(), block)
                .expect("DLAED0: exact leaf storage");
            dsteqr(
                'I',
                &mut d[submat..end],
                &mut e[submat..end - 1],
                &mut eigenblock,
            )?;
            if icompq == 1 {
                dgemm_view(
                    'N',
                    'N',
                    qsiz,
                    matsiz,
                    matsiz,
                    ONE,
                    q.slice(s![..qsiz, submat..end]),
                    eigenblock.view(),
                    ZERO,
                    qstore.slice_mut(s![..qsiz, submat..end]),
                )?;
            }
            qptr[leaf + 1] = stop;
        }
        for k in 0..matsiz {
            indxq[submat + k] = k;
        }
    }

    // Successively merge adjacent eigensystems. Submatrix views eliminate the
    // old copy-out/copy-back owners and mem::take borrow workarounds.
    let mut curlvl = 1usize;
    while subpbs > 1 {
        for i in (0..subpbs).step_by(2) {
            let (submat, matsiz, msd2) = if i == 0 {
                (0, iwork[1], iwork[0])
            } else {
                let sm = iwork[i - 1];
                let ms = iwork[i + 1] - sm;
                (sm, ms, ms / 2)
            };
            let end = submat + matsiz;
            let mut rho = e[submat + msd2 - 1];
            if icompq == 2 {
                let limit = if subpbs == 2 {
                    vector_limit.min(matsiz)
                } else {
                    matsiz
                };
                dlaed1_with_scratch_vector_limit(
                    matsiz,
                    &mut d[submat..end],
                    &mut q.slice_mut(s![submat..end, submat..end]),
                    &mut indxq[submat..end],
                    rho,
                    msd2,
                    limit,
                    frame,
                )?;
            } else {
                let mut merge_q = if icompq == 1 {
                    qstore.slice_mut(s![..qsiz, submat..end])
                } else {
                    q.view_mut()
                };
                let ldq7 = if icompq == 1 { qsiz } else { 1 };
                dlaed7_with_scratch(
                    icompq,
                    matsiz,
                    qsiz,
                    tlvls,
                    curlvl,
                    i / 2,
                    &mut d[submat..end],
                    &mut merge_q,
                    ldq7,
                    &mut indxq[submat..end],
                    &mut rho,
                    msd2,
                    &mut qstore_flat,
                    &mut qptr,
                    &mut prmptr,
                    &mut perm,
                    &mut givptr,
                    &mut givcol,
                    &mut givnum,
                    frame,
                )?;
            }
            iwork[i / 2] = iwork[i + 1];
        }
        subpbs /= 2;
        curlvl += 1;
    }
    debug_assert_eq!(curlvl, tlvls + 1);

    if icompq == 2 {
        apply_index_permutation(n, d, q, &indxq, frame);
        if vector_limit < n {
            q.slice_mut(s![..n, vector_limit..n]).fill(ZERO);
        }
    } else {
        let mut values = frame.zeros::<Real>(n);
        values.copy_from_slice(&d[..n]);
        for i in 0..n {
            let j = indxq[i];
            d[i] = values[j];
            if icompq == 1 {
                for row in 0..qsiz {
                    q[[row, i]] = qstore[[row, j]];
                }
            }
        }
    }
    Ok(())
}

fn apply_index_permutation(
    n: usize,
    d: &mut [Real],
    q: &mut ArrayRef2<Real>,
    indxq: &[usize],
    frame: &ScratchFrame<'_>,
) {
    let mut dest_of_source = frame.zeros::<usize>(n);
    for dest in 0..n {
        dest_of_source[indxq[dest]] = dest;
    }
    let mut visited = frame.zeros::<bool>(n);
    let mut column = frame.zeros::<Real>(n);
    for start in 0..n {
        if visited[start] {
            continue;
        }
        let mut current = start;
        let mut d_value = d[start];
        for row in 0..n {
            column[row] = q[[row, start]];
        }
        loop {
            visited[current] = true;
            let dest = dest_of_source[current];
            if dest == start {
                d[dest] = d_value;
                for row in 0..n {
                    q[[row, dest]] = column[row];
                }
                break;
            }
            std::mem::swap(&mut d_value, &mut d[dest]);
            for row in 0..n {
                std::mem::swap(&mut column[row], &mut q[[row, dest]]);
            }
            current = dest;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{dlaed0, dlaed0_with_scratch_vector_limit, ScratchPool};
    use crate::Real;
    use ndarray::{s, Array2};

    fn max_abs(values: &Array2<Real>) -> Real {
        values.iter().map(|value| value.abs()).fold(0.0, Real::max)
    }

    fn tridiagonal_matrix(d: &[Real], e: &[Real]) -> Array2<Real> {
        let n = d.len();
        Array2::<Real>::from_shape_fn((n, n), |(i, j)| {
            if i == j {
                d[i]
            } else if i + 1 == j {
                e[i]
            } else if j + 1 == i {
                e[j]
            } else {
                0.0
            }
        })
    }

    #[test]
    fn dlaed0_icompq2_solves_large_coupled_tridiagonal() {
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

        let t = tridiagonal_matrix(&d_original, &e_original);
        let lhs = t.dot(&q);
        let mut rhs = q.clone();
        for j in 0..n {
            for i in 0..n {
                rhs[[i, j]] *= d[j];
            }
        }
        assert!(max_abs(&(lhs - rhs)) < 1e-9);
    }

    #[test]
    fn dlaed0_icompq2_root_limit_matches_full_prefix_bitwise() {
        let n = 76;
        let limit = 50;
        let d_original = (0..n)
            .map(|i| 1.5 + 0.013 * i as Real + 0.001 * (i % 7) as Real)
            .collect::<Vec<_>>();
        let e_original = (0..n - 1)
            .map(|i| 0.07 + 0.002 * (i % 5) as Real)
            .collect::<Vec<_>>();

        let mut d_full = d_original.clone();
        let mut e_full = e_original.clone();
        let mut q_full = Array2::<Real>::zeros((n, n));
        let mut qstore_full = Array2::<Real>::zeros((n, n));
        dlaed0(
            2,
            n,
            n,
            &mut d_full,
            &mut e_full,
            &mut q_full,
            &mut qstore_full,
        )
        .unwrap();

        let mut d_limited = d_original.clone();
        let mut e_limited = e_original.clone();
        let mut q_limited = Array2::<Real>::zeros((n, n));
        let mut qstore_limited = Array2::<Real>::zeros((n, n));
        let mut scratch = ScratchPool::new();
        dlaed0_with_scratch_vector_limit(
            2,
            n,
            n,
            &mut d_limited,
            &mut e_limited,
            &mut q_limited,
            &mut qstore_limited,
            limit,
            &scratch.frame(),
        )
        .unwrap();

        assert!(d_limited
            .iter()
            .zip(&d_full)
            .all(|(actual, expected)| actual.to_bits() == expected.to_bits()));
        for row in 0..n {
            for col in 0..limit {
                assert_eq!(
                    q_limited[[row, col]].to_bits(),
                    q_full[[row, col]].to_bits()
                );
            }
            for col in limit..n {
                assert_eq!(q_limited[[row, col]], 0.0);
            }
        }

        let prefix = q_limited.slice(s![.., ..limit]);
        let ortho = prefix.t().dot(&prefix) - Array2::<Real>::eye(limit);
        assert!(max_abs(&ortho) < 1.0e-9);
        let t = tridiagonal_matrix(&d_original, &e_original);
        let mut rhs = prefix.to_owned();
        for col in 0..limit {
            rhs.column_mut(col)
                .mapv_inplace(|value| value * d_limited[col]);
        }
        assert!(max_abs(&(t.dot(&prefix) - rhs)) < 1.0e-8);
    }

    #[test]
    fn dlaed0_icompq0_eigenvalues_only() {
        let n = 26;
        let mut d = vec![2.0; n];
        let mut e = vec![0.1; n - 1];
        let d_orig = d.clone();
        let e_orig = e.clone();

        let mut q = Array2::<Real>::zeros((1, 1));
        let mut qstore = Array2::<Real>::zeros((1, 1));

        dlaed0(0, n, n, &mut d, &mut e, &mut q, &mut qstore).unwrap();

        // Eigenvalues must be sorted.
        for pair in d.windows(2) {
            assert!(pair[0] <= pair[1]);
        }

        // Compare with ICOMPQ=2 eigenvalues.
        let mut d2 = d_orig.clone();
        let mut e2 = e_orig.clone();
        let mut q2 = Array2::<Real>::zeros((n, n));
        let mut qs2 = Array2::<Real>::zeros((n, n));
        dlaed0(2, n, n, &mut d2, &mut e2, &mut q2, &mut qs2).unwrap();
        for i in 0..n {
            assert!(
                (d[i] - d2[i]).abs() < 1e-12,
                "ICOMPQ=0 vs 2 eigenvalue mismatch at {i}: {} vs {}",
                d[i],
                d2[i]
            );
        }
    }

    #[test]
    fn dlaed0_icompq1_dense_eigenvectors() {
        let n = 26;
        let mut d = vec![2.0; n];
        let mut e = vec![0.1; n - 1];
        let d_orig = d.clone();
        let e_orig = e.clone();

        // For ICOMPQ=1, Q contains Householder vectors. Identity here means
        // the original matrix IS the tridiagonal one (no reduction needed).
        let mut q = Array2::<Real>::eye(n);
        let mut qstore = Array2::<Real>::zeros((n, n));

        dlaed0(1, n, n, &mut d, &mut e, &mut q, &mut qstore).unwrap();

        // Eigenvalues must be sorted.
        for pair in d.windows(2) {
            assert!(pair[0] <= pair[1]);
        }

        // Eigenvectors in Q must be orthonormal.
        let ortho = q.t().dot(&q) - Array2::<Real>::eye(n);
        assert!(
            max_abs(&ortho) < 1e-10,
            "Q orthogonality check failed: {}",
            max_abs(&ortho)
        );

        // Check residual: T Q = Q diag(d)
        let t = tridiagonal_matrix(&d_orig, &e_orig);
        let lhs = t.dot(&q);
        let mut rhs = q.clone();
        for j in 0..n {
            for i in 0..n {
                rhs[[i, j]] *= d[j];
            }
        }
        let residual = max_abs(&(lhs - rhs));
        assert!(
            residual < 1e-9,
            "ICOMPQ=1 residual check failed: {}",
            residual
        );

        // Eigenvalue parity with ICOMPQ=2.
        let mut d2 = d_orig.clone();
        let mut e2 = e_orig.clone();
        let mut q2 = Array2::<Real>::zeros((n, n));
        let mut qs2 = Array2::<Real>::zeros((n, n));
        dlaed0(2, n, n, &mut d2, &mut e2, &mut q2, &mut qs2).unwrap();
        for i in 0..n {
            assert!(
                (d[i] - d2[i]).abs() < 1e-12,
                "ICOMPQ=1 vs 2 eigenvalue mismatch at {i}: {} vs {}",
                d[i],
                d2[i]
            );
        }
    }

    #[test]
    fn dlaed0_icompq0_and_1_match_icompq2_for_two_merge_levels() {
        let n = 76;
        let d_orig = vec![2.0; n];
        let e_orig = vec![0.1; n - 1];

        let mut d_ref = d_orig.clone();
        let mut e_ref = e_orig.clone();
        let mut q_ref = Array2::<Real>::zeros((n, n));
        let mut qstore_ref = Array2::<Real>::zeros((n, n));
        dlaed0(2, n, n, &mut d_ref, &mut e_ref, &mut q_ref, &mut qstore_ref).unwrap();

        let mut d_values = d_orig.clone();
        let mut e_values = e_orig.clone();
        let mut q_dummy = Array2::<Real>::zeros((1, 1));
        let mut qstore_dummy = Array2::<Real>::zeros((1, 1));
        dlaed0(
            0,
            n,
            n,
            &mut d_values,
            &mut e_values,
            &mut q_dummy,
            &mut qstore_dummy,
        )
        .unwrap();

        let mut d_dense = d_orig.clone();
        let mut e_dense = e_orig.clone();
        let mut q_dense = Array2::<Real>::eye(n);
        let mut qstore_dense = Array2::<Real>::zeros((n, n));
        dlaed0(
            1,
            n,
            n,
            &mut d_dense,
            &mut e_dense,
            &mut q_dense,
            &mut qstore_dense,
        )
        .unwrap();

        for i in 0..n {
            assert!((d_values[i] - d_ref[i]).abs() < 1e-11);
            assert!((d_dense[i] - d_ref[i]).abs() < 1e-11);
        }

        let ortho = q_dense.t().dot(&q_dense) - Array2::<Real>::eye(n);
        assert!(max_abs(&ortho) < 1e-9);

        let t = tridiagonal_matrix(&d_orig, &e_orig);
        let lhs = t.dot(&q_dense);
        let mut rhs = q_dense.clone();
        for j in 0..n {
            for i in 0..n {
                rhs[[i, j]] *= d_dense[j];
            }
        }
        assert!(max_abs(&(lhs - rhs)) < 1e-8);
    }
}
