//! DLAED0: divide-and-conquer eigensolver for symmetric tridiagonal matrices.
//!
//! Translated from LAPACK's `dlaed0.f`.  All three ICOMPQ modes are supported:
//!   ICOMPQ = 0  eigenvalues only
//!   ICOMPQ = 1  eigenvalues + eigenvectors of dense symmetric matrix
//!   ICOMPQ = 2  eigenvalues + eigenvectors of tridiagonal matrix

use crate::{Error, Real, Result};
use ndarray::{s, Array2, ArrayView2, ShapeBuilder};

use super::dgemm::dgemm_view;
use super::dlaed1::{dlaed1_with_scratch_vector_limit, Dlaed1Scratch};
use super::dlaed7::{dlaed7_with_scratch, Dlaed7Scratch};
use super::dsteqr::dsteqr;
use super::ilaenv::ilaenv;
use super::support::xerbla;

const ZERO: Real = 0.0;
const ONE: Real = 1.0;

pub(crate) struct Dlaed0Scratch {
    iwork: Vec<usize>,
    prmptr: Vec<usize>,
    perm: Vec<usize>,
    givptr: Vec<usize>,
    qptr: Vec<usize>,
    givcol: Vec<[usize; 2]>,
    givnum: Vec<[Real; 2]>,
    qstore_flat: Vec<Real>,
    indxq: Vec<usize>,
    dest_of_source: Vec<usize>,
    visited: Vec<bool>,
    column: Vec<Real>,
    d_sub: Vec<Real>,
    indxq_sub: Vec<usize>,
    final_work: Vec<Real>,
    d_old: Vec<Real>,
    q_sub: Array2<Real>,
    leaf_q: Array2<Real>,
    q_dlaed7: Array2<Real>,
    dlaed1: Dlaed1Scratch,
    dlaed7: Dlaed7Scratch,
}

impl Dlaed0Scratch {
    pub(crate) fn new() -> Self {
        Self {
            iwork: Vec::new(),
            prmptr: Vec::new(),
            perm: Vec::new(),
            givptr: Vec::new(),
            qptr: Vec::new(),
            givcol: Vec::new(),
            givnum: Vec::new(),
            qstore_flat: Vec::new(),
            indxq: Vec::new(),
            dest_of_source: Vec::new(),
            visited: Vec::new(),
            column: Vec::new(),
            d_sub: Vec::new(),
            indxq_sub: Vec::new(),
            final_work: Vec::new(),
            d_old: Vec::new(),
            q_sub: Array2::zeros((0, 0)),
            leaf_q: Array2::zeros((0, 0)),
            q_dlaed7: Array2::zeros((0, 0)),
            dlaed1: Dlaed1Scratch::new(),
            dlaed7: Dlaed7Scratch::new(),
        }
    }
}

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
    let mut scratch = Dlaed0Scratch::new();
    dlaed0_with_scratch(icompq, qsiz, n, d, e, q, qstore, &mut scratch)
}

#[allow(dead_code)]
pub(crate) fn dlaed0_with_scratch(
    icompq: i32,
    qsiz: usize,
    n: usize,
    d: &mut [Real],
    e: &mut [Real],
    q: &mut Array2<Real>,
    qstore: &mut Array2<Real>,
    scratch: &mut Dlaed0Scratch,
) -> Result<()> {
    dlaed0_with_scratch_vector_limit(icompq, qsiz, n, d, e, q, qstore, n, scratch)
}

#[allow(dead_code)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn dlaed0_with_scratch_vector_limit(
    icompq: i32,
    qsiz: usize,
    n: usize,
    d: &mut [Real],
    e: &mut [Real],
    q: &mut Array2<Real>,
    qstore: &mut Array2<Real>,
    vector_limit: usize,
    scratch: &mut Dlaed0Scratch,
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

    // Determine the size and placement of the submatrices, mirroring IWORK.
    resize_and_zero_usize(&mut scratch.iwork, (3 + 5 * n).max(1));
    scratch.iwork[0] = n;
    let mut subpbs = 1usize;
    let mut tlvls = 0usize;
    while scratch.iwork[subpbs - 1] > smlsiz {
        for j in (1..=subpbs).rev() {
            let matsiz = scratch.iwork[j - 1];
            scratch.iwork[2 * j - 1] = matsiz.div_ceil(2);
            scratch.iwork[2 * j - 2] = matsiz / 2;
        }
        tlvls += 1;
        subpbs *= 2;
    }
    for j in 1..subpbs {
        scratch.iwork[j] += scratch.iwork[j - 1];
    }

    // Divide the matrix into SUBPBS submatrices using rank-1 modifications.
    let spm1 = subpbs - 1;
    for i in 0..spm1 {
        let submat = scratch.iwork[i];
        let smm1 = submat - 1;
        d[smm1] -= e[smm1].abs();
        d[submat] -= e[smm1].abs();
    }

    // Allocate pointer arrays for ICOMPQ=0/1.
    let lgn = if icompq != 2 {
        64 - n.saturating_sub(1).leading_zeros() as usize
    } else {
        0
    };
    let ptr_sz = n * lgn + subpbs + 32; // generous upper bound for levels + subproblems
    let givcol_sz = if icompq != 2 { 2 * n * lgn } else { 0 };
    if icompq != 2 {
        resize_and_zero_usize(&mut scratch.prmptr, ptr_sz);
        resize_and_zero_usize(&mut scratch.perm, ptr_sz);
        resize_and_zero_usize(&mut scratch.givptr, ptr_sz);
        resize_and_zero_usize(&mut scratch.qptr, ptr_sz);
        resize_and_zero_pair_usize(&mut scratch.givcol, givcol_sz.max(1));
        resize_and_zero_pair_real(&mut scratch.givnum, givcol_sz.max(1));
    } else {
        scratch.prmptr.clear();
        scratch.perm.clear();
        scratch.givptr.clear();
        scratch.qptr.clear();
        scratch.givcol.clear();
        scratch.givnum.clear();
    }

    // Initialize PRMPTR and GIVPTR pointers (Fortran: set to 1, 0-based 0).
    if icompq != 2 {
        for i in 0..=subpbs {
            scratch.prmptr[i] = 0;
            scratch.givptr[i] = 0;
        }
        scratch.qptr[0] = 0;
    }

    // Allocate flat eigenblock storage for ICOMPQ=0/1.
    // Fortran: WORK(IQ) where IQ = 1 + 2*N*LGN, size N*N + rest.
    let qstore_flat_sz = if icompq != 2 {
        n * n + 2 * n * lgn + 32
    } else {
        0
    };
    if icompq != 2 {
        resize_and_zero_real(&mut scratch.qstore_flat, qstore_flat_sz.max(1));
    } else {
        scratch.qstore_flat.clear();
    }

    // --- Solve each submatrix eigenproblem at the bottom of the tree.
    resize_and_zero_usize(&mut scratch.indxq, n);
    let mut curr = 0usize; // Fortran CURR for ICOMPQ=0/1 leaf solves

    if icompq == 2 {
        // Original ICOMPQ=2 path: solve leaves directly into Q.
        q.fill(0.0);
        for i in 0..=spm1 {
            let (submat, matsiz) = if i == 0 {
                (0usize, scratch.iwork[0])
            } else {
                (
                    scratch.iwork[i - 1],
                    scratch.iwork[i] - scratch.iwork[i - 1],
                )
            };
            solve_leaf_submatrix(submat, matsiz, d, e, q, scratch)?;
            for k in 0..matsiz {
                scratch.indxq[submat + k] = k;
            }
        }
    } else {
        // ICOMPQ=0/1: solve leaves into flat eigenblock storage.
        for i in 0..=spm1 {
            let (submat, matsiz) = if i == 0 {
                (0usize, scratch.iwork[0])
            } else {
                (
                    scratch.iwork[i - 1],
                    scratch.iwork[i] - scratch.iwork[i - 1],
                )
            };

            // DSTEQR into flat storage at qptr[curr].
            let off = scratch.qptr[curr];
            let flat_len = scratch.qstore_flat.len();
            if off > flat_len {
                return Err(Error::InvalidInput(
                    "DLAED0: QSTORE flat offset exceeds workspace length".to_string(),
                ));
            }
            solve_leaf_into_flat(
                submat,
                matsiz,
                d,
                e,
                &mut scratch.qstore_flat[off..],
                matsiz,
                &mut scratch.leaf_q,
            )?;

            if icompq == 1 {
                // DGEMM: QSTORE(:, SUBMAT:SUBMAT+MATSIZ-1) =
                //        Q(:, SUBMAT:SUBMAT+MATSIZ-1) * eigenblock
                let eig_block =
                    flat_col_major_view(&scratch.qstore_flat, matsiz, matsiz, matsiz, off)?;
                dgemm_view(
                    'N',
                    'N',
                    qsiz,
                    matsiz,
                    matsiz,
                    ONE,
                    q.slice(s![..qsiz, submat..submat + matsiz]),
                    eig_block.view(),
                    ZERO,
                    qstore.slice_mut(s![..qsiz, submat..submat + matsiz]),
                )?;
            }

            scratch.qptr[curr + 1] = scratch.qptr[curr] + matsiz * matsiz;
            curr += 1;

            for k in 0..matsiz {
                scratch.indxq[submat + k] = k;
            }
        }
    }

    // --- Successively merge adjacent eigensystems into larger subproblems.
    let mut curlvl = 1usize;

    while subpbs > 1 {
        let spm2 = subpbs - 2;
        for i in (0..=spm2).step_by(2) {
            let (submat, matsiz, msd2) = if i == 0 {
                (0usize, scratch.iwork[1], scratch.iwork[0])
            } else {
                let sm = scratch.iwork[i - 1];
                let ms = scratch.iwork[i + 1] - scratch.iwork[i - 1];
                (sm, ms, ms / 2)
            };

            if icompq == 2 {
                let merge_vector_limit = if subpbs == 2 {
                    vector_limit.min(matsiz)
                } else {
                    matsiz
                };
                let mut indxq = std::mem::take(&mut scratch.indxq);
                if subpbs == 2 && submat == 0 && matsiz == n {
                    let rho = e[msd2 - 1];
                    dlaed1_with_scratch_vector_limit(
                        n,
                        d,
                        q,
                        &mut indxq[..n],
                        rho,
                        msd2,
                        merge_vector_limit,
                        &mut scratch.dlaed1,
                    )?;
                } else {
                    merge_submatrix_dlaed1(
                        submat,
                        matsiz,
                        msd2,
                        d,
                        e,
                        q,
                        &mut indxq,
                        merge_vector_limit,
                        scratch,
                    )?;
                }
                scratch.indxq = indxq;
            } else {
                let curprb = i / 2;

                // ICOMPQ=0/1 merge via DLAED7.
                let ldq7 = if icompq == 1 {
                    ensure_matrix(&mut scratch.q_dlaed7, qsiz, matsiz);
                    copy_qstore_cols_into(qstore, submat, matsiz, qsiz, &mut scratch.q_dlaed7);
                    scratch.q_dlaed7.nrows()
                } else {
                    ensure_matrix(&mut scratch.q_dlaed7, 1, 1);
                    1
                };

                let mut rho = e[submat + msd2 - 1];

                dlaed7_with_scratch(
                    icompq,
                    matsiz,
                    qsiz,
                    tlvls,
                    curlvl,
                    curprb,
                    &mut d[submat..submat + matsiz],
                    &mut scratch.q_dlaed7,
                    ldq7,
                    &mut scratch.indxq[submat..submat + matsiz],
                    &mut rho,
                    msd2,
                    &mut scratch.qstore_flat,
                    &mut scratch.qptr,
                    &mut scratch.prmptr,
                    &mut scratch.perm,
                    &mut scratch.givptr,
                    &mut scratch.givcol,
                    &mut scratch.givnum,
                    &mut scratch.dlaed7,
                )?;

                if icompq == 1 {
                    copy_array2_to_qstore_cols(&scratch.q_dlaed7, qstore, submat, matsiz, qsiz);
                }
            }

            scratch.iwork[i / 2] = scratch.iwork[i + 1];
        }
        subpbs /= 2;
        curlvl += 1;
    }

    debug_assert_eq!(curlvl, tlvls + 1);

    // --- Final permutation.
    if icompq == 1 {
        scratch.final_work.resize(n, ZERO);
        for i in 0..n {
            let j = scratch.indxq[i];
            scratch.final_work[i] = d[j];
            for ii in 0..qsiz {
                q[[ii, i]] = qstore[[ii, j]];
            }
        }
        d[..n].copy_from_slice(&scratch.final_work[..n]);
    } else if icompq == 2 {
        let indxq = std::mem::take(&mut scratch.indxq);
        apply_index_permutation(n, d, q, &indxq, scratch);
        if vector_limit < n {
            q.slice_mut(s![..n, vector_limit..n]).fill(ZERO);
        }
        scratch.indxq = indxq;
    } else {
        // ICOMPQ=0: permute D only.
        scratch.d_old.resize(n, ZERO);
        scratch.d_old[..n].copy_from_slice(&d[..n]);
        for j in 0..n {
            d[j] = scratch.d_old[scratch.indxq[j]];
        }
    }

    Ok(())
}

// ---------------------------------------------------------------------------
// ICOMPQ=2 leaf solver (existing path)
// ---------------------------------------------------------------------------

fn solve_leaf_submatrix(
    submat: usize,
    matsiz: usize,
    d: &mut [Real],
    e: &mut [Real],
    q: &mut Array2<Real>,
    scratch: &mut Dlaed0Scratch,
) -> Result<()> {
    ensure_square(&mut scratch.leaf_q, matsiz);
    scratch.leaf_q.fill(ZERO);
    dsteqr(
        'I',
        &mut d[submat..submat + matsiz],
        &mut e[submat..submat + matsiz.saturating_sub(1)],
        &mut scratch.leaf_q,
    )?;
    q.slice_mut(s![submat..submat + matsiz, submat..submat + matsiz])
        .assign(&scratch.leaf_q);
    Ok(())
}

// ---------------------------------------------------------------------------
// ICOMPQ=0/1 leaf solver: DSTEQR into flat column-major storage
// ---------------------------------------------------------------------------

fn solve_leaf_into_flat(
    submat: usize,
    matsiz: usize,
    d: &mut [Real],
    e: &mut [Real],
    flat: &mut [Real],
    ld: usize,
    leaf_q: &mut Array2<Real>,
) -> Result<()> {
    let d_sub = &mut d[submat..submat + matsiz];
    let e_sub = &mut e[submat..submat + matsiz.saturating_sub(1)];
    ensure_square(leaf_q, matsiz);
    leaf_q.fill(ZERO);
    dsteqr('I', d_sub, e_sub, leaf_q)?;
    for j in 0..matsiz {
        for i in 0..matsiz {
            flat[i + j * ld] = leaf_q[[i, j]];
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// ICOMPQ=2 merge path (existing)
// ---------------------------------------------------------------------------

fn merge_submatrix_dlaed1(
    submat: usize,
    matsiz: usize,
    msd2: usize,
    d: &mut [Real],
    e: &mut [Real],
    q: &mut Array2<Real>,
    indxq: &mut [usize],
    vector_limit: usize,
    scratch: &mut Dlaed0Scratch,
) -> Result<()> {
    let end = submat + matsiz;
    scratch.d_sub.resize(matsiz, ZERO);
    scratch.d_sub.copy_from_slice(&d[submat..end]);
    ensure_square(&mut scratch.q_sub, matsiz);
    for row in 0..matsiz {
        for col in 0..matsiz {
            scratch.q_sub[[row, col]] = q[[submat + row, submat + col]];
        }
    }
    scratch.indxq_sub.resize(matsiz, 0);
    scratch.indxq_sub.copy_from_slice(&indxq[submat..end]);
    let rho = e[submat + msd2 - 1];

    dlaed1_with_scratch_vector_limit(
        matsiz,
        &mut scratch.d_sub,
        &mut scratch.q_sub,
        &mut scratch.indxq_sub,
        rho,
        msd2,
        vector_limit,
        &mut scratch.dlaed1,
    )?;

    d[submat..end].copy_from_slice(&scratch.d_sub);
    q.slice_mut(s![submat..end, submat..end])
        .assign(&scratch.q_sub);
    indxq[submat..end].copy_from_slice(&scratch.indxq_sub);
    Ok(())
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn ensure_square(matrix: &mut Array2<Real>, n: usize) {
    if matrix.dim() != (n, n) {
        *matrix = Array2::zeros((n, n));
    }
}

fn ensure_matrix(matrix: &mut Array2<Real>, rows: usize, cols: usize) {
    if matrix.dim() != (rows, cols) {
        *matrix = Array2::zeros((rows, cols));
    }
}

fn resize_and_zero_usize(values: &mut Vec<usize>, len: usize) {
    values.resize(len, 0);
    values.fill(0);
}

fn resize_and_zero_real(values: &mut Vec<Real>, len: usize) {
    values.resize(len, ZERO);
    values.fill(ZERO);
}

fn resize_and_zero_pair_usize(values: &mut Vec<[usize; 2]>, len: usize) {
    values.resize(len, [0, 0]);
    values.fill([0, 0]);
}

fn resize_and_zero_pair_real(values: &mut Vec<[Real; 2]>, len: usize) {
    values.resize(len, [ZERO, ZERO]);
    values.fill([ZERO, ZERO]);
}

fn apply_index_permutation(
    n: usize,
    d: &mut [Real],
    q: &mut Array2<Real>,
    indxq: &[usize],
    scratch: &mut Dlaed0Scratch,
) {
    scratch.dest_of_source.resize(n, 0);
    for dest in 0..n {
        scratch.dest_of_source[indxq[dest]] = dest;
    }

    scratch.visited.resize(n, false);
    scratch.visited.fill(false);
    scratch.column.resize(n, ZERO);
    for start in 0..n {
        if scratch.visited[start] {
            continue;
        }
        let mut current = start;
        let mut d_value = d[start];
        for row in 0..n {
            scratch.column[row] = q[[row, start]];
        }

        loop {
            scratch.visited[current] = true;
            let dest = scratch.dest_of_source[current];
            if dest == start {
                d[dest] = d_value;
                for row in 0..n {
                    q[[row, dest]] = scratch.column[row];
                }
                break;
            }

            std::mem::swap(&mut d_value, &mut d[dest]);
            for row in 0..n {
                std::mem::swap(&mut scratch.column[row], &mut q[[row, dest]]);
            }
            current = dest;
        }
    }
}

fn flat_col_major_view(
    flat: &[Real],
    rows: usize,
    cols: usize,
    ld: usize,
    offset: usize,
) -> Result<ArrayView2<'_, Real>> {
    if rows == 0 || cols == 0 {
        return ArrayView2::from_shape((rows, cols).strides((1, ld.max(1))), &[])
            .map_err(|err| Error::InvalidInput(format!("DLAED0: invalid empty view: {err}")));
    }
    let needed = offset + (cols - 1) * ld + rows;
    if flat.len() < needed {
        return Err(Error::InvalidInput(format!(
            "DLAED0: Fortran workspace view needs {needed} values, got {}",
            flat.len()
        )));
    }
    ArrayView2::from_shape((rows, cols).strides((1, ld)), &flat[offset..])
        .map_err(|err| Error::InvalidInput(format!("DLAED0: invalid workspace view: {err}")))
}

/// Copy QSTORE columns into a row-major Array2 scratch matrix.
fn copy_qstore_cols_into(
    qstore: &Array2<Real>,
    submat: usize,
    matsiz: usize,
    qsiz: usize,
    out: &mut Array2<Real>,
) {
    for j in 0..matsiz {
        for i in 0..qsiz {
            out[[i, j]] = qstore[[i, submat + j]];
        }
    }
}

/// Copy a row-major Array2 back into QSTORE columns.
fn copy_array2_to_qstore_cols(
    q: &Array2<Real>,
    qstore: &mut Array2<Real>,
    submat: usize,
    matsiz: usize,
    qsiz: usize,
) {
    for j in 0..matsiz {
        for i in 0..qsiz {
            qstore[[i, submat + j]] = q[[i, j]];
        }
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::{dlaed0, dlaed0_with_scratch_vector_limit, Dlaed0Scratch};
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
        let mut scratch = Dlaed0Scratch::new();
        dlaed0_with_scratch_vector_limit(
            2,
            n,
            n,
            &mut d_limited,
            &mut e_limited,
            &mut q_limited,
            &mut qstore_limited,
            limit,
            &mut scratch,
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
