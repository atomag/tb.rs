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
        // The private solve only consumes this prefix. SYGVD clears the
        // public output tail after the back-transform.
        apply_index_permutation(n, d, q, &indxq, vector_limit, frame);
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
    vector_limit: usize,
    frame: &ScratchFrame<'_>,
) {
    let Some(first) = indxq.iter().enumerate().position(|(i, &source)| i != source) else {
        return;
    };
    // The complete spectrum determines occupations. Only requested columns
    // need to move. Gather a row before overwriting any of its sources.
    let mut scratch = frame.zeros::<Real>(n - first);
    scratch.copy_from_slice(&d[first..n]);
    for i in first..n {
        d[i] = scratch[indxq[i] - first];
    }
    if first < vector_limit {
        let sources = &indxq[first..vector_limit];
        let values = &mut scratch[..sources.len()];
        for mut row in q.rows_mut().into_iter().take(n) {
            for (value, &source) in values.iter_mut().zip(sources) {
                *value = row[source];
            }
            for (dst, &value) in row.slice_mut(s![first..vector_limit]).iter_mut().zip(values.iter()) {
                *dst = value;
            }
        }
    }
}
