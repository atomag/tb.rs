//! DLAED3: update eigenvalues/eigenvectors for the rank-one modified
//! tridiagonal divide-and-conquer step.
//!
//! Translated from LAPACK's `dlaed3.f`.

use crate::parallel::{parallel_for, thread_count};
use crate::{Error, Real, Result};
use ndarray::{s, ArrayRef2, ArrayView2, ArrayViewMut2, Axis, ShapeBuilder};
use std::cell::UnsafeCell;

use super::dcopy::dcopy;
use super::dgemm::dgemm_view;
use super::dlaed4::dlaed4;
use super::dnrm2::dnrm2;
use super::scratch::{ScratchFrame, ScratchPool};
use super::support::xerbla;

const ZERO: Real = 0.0;
const ONE: Real = 1.0;

// Root solution, secular-weight formation, and eigenvector reconstruction
// each have O(K) independent outputs with O(K) work per output. Measurements
// on Apple Silicon put the parallel crossover below the second merge level of
// the 660-order caffeine10 eigensystem.
#[cfg(all(target_arch = "aarch64", target_os = "macos"))]
const DLAED3_COLUMN_MIN_WORK_PER_THREAD: usize = 40_000;
#[cfg(not(all(target_arch = "aarch64", target_os = "macos")))]
const DLAED3_COLUMN_MIN_WORK_PER_THREAD: usize = 120_000;
const DLAED3_COLUMN_MIN_K: usize = 256;

#[cfg(target_arch = "aarch64")]
const CACHE_LINE_REALS: usize = 128 / std::mem::size_of::<Real>();
#[cfg(not(target_arch = "aarch64"))]
const CACHE_LINE_REALS: usize = 64 / std::mem::size_of::<Real>();

#[allow(dead_code)]
pub(crate) fn dlaed3(
    k: usize,
    n: usize,
    n1: usize,
    d: &mut [Real],
    q: &mut ArrayRef2<Real>,
    rho: Real,
    d_lambda: &[Real],
    q2: &[Real],
    indx: &[usize],
    ctot: &[usize],
    w: &mut [Real],
    s: &mut [Real],
) -> Result<()> {
    let mut scratch = ScratchPool::new();
    dlaed3_with_scratch(
        k,
        n,
        n1,
        d,
        q,
        rho,
        d_lambda,
        q2,
        indx,
        ctot,
        w,
        s,
        &mut scratch,
    )
}

#[allow(dead_code)]
pub(crate) fn dlaed3_with_scratch(
    k: usize,
    n: usize,
    n1: usize,
    d: &mut [Real],
    q: &mut ArrayRef2<Real>,
    rho: Real,
    d_lambda: &[Real],
    q2: &[Real],
    indx: &[usize],
    ctot: &[usize],
    w: &mut [Real],
    s: &mut [Real],
    scratch: &mut ScratchPool,
) -> Result<()> {
    let frame = scratch.frame();
    dlaed3_with_scratch_vector_limit(
        k, d, q, rho, d_lambda, q2, indx, ctot, w, Some(s), k, None, n, n1, &frame,
    )
}

#[allow(dead_code)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn dlaed3_with_scratch_vector_limit(
    k: usize,
    d: &mut [Real],
    q: &mut ArrayRef2<Real>,
    rho: Real,
    d_lambda: &[Real],
    q2: &[Real],
    indx: &[usize],
    ctot: &[usize],
    w: &mut [Real],
    supplied: Option<&mut [Real]>,
    vector_limit: usize,
    select_count: Option<&mut dyn FnMut(&[Real]) -> Result<usize>>,
    n: usize,
    n1: usize,
    scratch: &ScratchFrame<'_>,
) -> Result<()> {
    let n2 = n
        .checked_sub(n1)
        .ok_or_else(|| Error::InvalidInput("DLAED3: N1 must not exceed N".to_string()))?;

    let mut info = 0i32;
    if n < k {
        info = -2;
    } else if n < n1 {
        info = -3;
    } else if q.nrows() < n.max(1) {
        info = -6;
    } else if q.ncols() < k {
        info = -6;
    }
    if info != 0 {
        return Err(xerbla("DLAED3", info));
    }

    if k == 0 {
        return Ok(());
    }
    let max_vectors = vector_limit.min(k);

    if d.len() < k {
        return Err(Error::InvalidInput(
            "DLAED3: D must have length at least K".to_string(),
        ));
    }
    if d_lambda.len() < k {
        return Err(Error::InvalidInput(
            "DLAED3: DLAMBDA must have length at least K".to_string(),
        ));
    }
    if w.len() < k {
        return Err(Error::InvalidInput(
            "DLAED3: W must have length at least K".to_string(),
        ));
    }
    if supplied.as_ref().is_some_and(|s| s.len() < k) {
        return Err(Error::InvalidInput(
            "DLAED3: S must have length at least K".to_string(),
        ));
    }
    if indx.len() < k {
        return Err(Error::InvalidInput(
            "DLAED3: INDX must have length at least K".to_string(),
        ));
    }
    if ctot.len() < 4 {
        return Err(Error::InvalidInput(
            "DLAED3: CTOT must have length at least 4".to_string(),
        ));
    }

    if ctot[..4].iter().sum::<usize>() > n {
        return Err(Error::InvalidInput(
            "DLAED3: CTOT entries exceed N".to_string(),
        ));
    }

    let n12 = ctot[0] + ctot[1];
    let n23 = ctot[1] + ctot[2];
    if n12 > n || n23 > n {
        return Err(Error::InvalidInput(
            "DLAED3: CTOT-derived block sizes exceed N".to_string(),
        ));
    }

    if let Some(s) = supplied.as_ref() {
        let workspace_len = k.max(k.saturating_mul(max_vectors));
        if s.len() < workspace_len {
            return Err(Error::InvalidInput(format!(
                "DLAED3: S must have length at least {workspace_len}"
            )));
        }
    }

    let q2_size = n1
        .saturating_mul(n12)
        .saturating_add(n2.saturating_mul(n23));
    if q2.len() < q2_size {
        return Err(Error::InvalidInput(format!(
            "DLAED3: Q2 must have length at least {}",
            q2_size
        )));
    }

    for &index in &indx[..k] {
        if index >= k {
            return Err(Error::InvalidInput(
                "DLAED3: INDX contains an entry outside 0..K-1".to_string(),
            ));
        }
    }

    // Every secular root is required because the complete eigenvalue spectrum
    // determines occupations and the final DLAED1 merge order. Deflated
    // columns in the requested prefix already have their eigenvectors.
    let column_workers = dlaed3_column_thread_count(k);
    solve_secular_roots(k, d, q, rho, d_lambda, &w[..k], scratch, column_workers)?;
    let vector_count = match select_count {
        Some(select) => select(d)?,
        None => max_vectors,
    };
    if vector_count > max_vectors {
        return Err(Error::InvalidInput(
            "DLAED3: selected vector count exceeds the requested limit".to_string(),
        ));
    }
    #[cfg(test)]
    super::tests::LAST_SECULAR_MERGE.set(Some((n, k, vector_count)));

    if vector_count > 0 {
        // The merge needs one column per selected active root. Its first
        // column also holds the signs until reconstruction starts.
        let mut storage;
        let s = match supplied {
            Some(s) => s,
            None => {
                storage = scratch.zeros::<Real>(k * vector_count);
                &mut storage[..]
            }
        };
        // K == 1 uses the DLAED4 column directly.  K == 2 only needs the INDX
        // permutation.  Larger problems form the complete W vector because
        // every requested secular column depends on all K entries.
        if k > 2 {
            dcopy(k, w, 1, s, 1);
            update_secular_weights(k, q, d_lambda, w, s, column_workers);
            reconstruct_secular_vectors(k, vector_count, q, w, indx, s, scratch, column_workers)?;
        } else if k == 2 {
            for j in 0..vector_count {
                let column = &mut s[j * k..(j + 1) * k];
                column[0] = q[[indx[0], j]];
                column[1] = q[[indx[1], j]];
            }
        } else {
            s[0] = q[[0, 0]];
        }

        let iq2 = n1 * n12;
        if n23 != 0 {
            let a = fortran_matrix_view(q2, n2, n23, n2, iq2)?;
            let b = fortran_matrix_view(s, n23, vector_count, k, ctot[0])?;
            dgemm_view(
                'N',
                'N',
                n2,
                vector_count,
                n23,
                ONE,
                a,
                b,
                ZERO,
                q.slice_mut(s![n1..n1 + n2, 0..vector_count]),
            )?;
        } else {
            q.slice_mut(s![n1..n1 + n2, 0..vector_count]).fill(ZERO);
        }

        if n12 != 0 {
            let a = fortran_matrix_view(q2, n1, n12, n1, 0)?;
            let b = fortran_matrix_view(s, n12, vector_count, k, 0)?;
            dgemm_view(
                'N',
                'N',
                n1,
                vector_count,
                n12,
                ONE,
                a,
                b,
                ZERO,
                q.slice_mut(s![0..n1, 0..vector_count]),
            )?;
        } else {
            q.slice_mut(s![0..n1, 0..vector_count]).fill(ZERO);
        }
    }

    Ok(())
}

#[inline]
fn dlaed3_column_thread_count(k: usize) -> usize {
    if k < DLAED3_COLUMN_MIN_K {
        return 1;
    }
    thread_count(k, k.saturating_mul(k), DLAED3_COLUMN_MIN_WORK_PER_THREAD)
}

#[allow(clippy::too_many_arguments)]
fn solve_secular_roots(
    k: usize,
    d: &mut [Real],
    q: &mut ArrayRef2<Real>,
    rho: Real,
    d_lambda: &[Real],
    w: &[Real],
    scratch: &ScratchFrame<'_>,
    workers: usize,
) -> Result<()> {
    debug_assert!(workers > 0 && workers <= k);
    if workers == 1 {
        let mut storage = scratch.zeros::<Real>(k);
        let delta = &mut storage[..];
        for j in 0..k {
            let dlam = dlaed4(k, j, d_lambda, w, delta, rho)?;
            d[j] = dlam;
            for i in 0..k {
                q[[i, j]] = delta[i];
            }
        }
        return Ok(());
    }

    // A full cache-line gap prevents private DLAED4 work vectors from sharing
    // a line even when the Vec allocation itself is not cache-line aligned.
    let delta_stride = k
        .checked_add(CACHE_LINE_REALS)
        .ok_or_else(|| Error::InvalidInput("DLAED3: root scratch stride overflow".to_string()))?;
    let delta_len = workers
        .checked_mul(delta_stride)
        .ok_or_else(|| Error::InvalidInput("DLAED3: root scratch size overflow".to_string()))?;
    let mut storage = scratch.zeros::<Real>(delta_len);

    let roots_per_worker = k.div_ceil(workers);
    let mut tiles = Vec::with_capacity(workers);
    let mut root_start = 0usize;
    let mut rest_d = &mut d[..k];
    let mut rest_q = q.view_mut();
    let mut rest_delta = &mut storage[..];
    while root_start < k {
        let root_count = roots_per_worker.min(k - root_start);
        let (tile_d, next_d) = rest_d.split_at_mut(root_count);
        let (tile_q, next_q) = rest_q.split_at(Axis(1), root_count);
        let (tile_delta, next_delta) = rest_delta.split_at_mut(delta_stride);
        tiles.push(UnsafeCell::new(Dlaed3RootTile {
            root_start,
            d: tile_d,
            q: tile_q,
            delta: &mut tile_delta[..k],
            error: None,
        }));
        root_start += root_count;
        rest_d = next_d;
        rest_q = next_q;
        rest_delta = next_delta;
    }

    let tiles = DisjointTiles(tiles);
    parallel_for(tiles.len(), |worker| {
        // SAFETY: each worker index is claimed once. D, Q columns, and DELTA
        // were split into non-overlapping mutable regions before publication.
        let tile = unsafe { &mut *tiles.claim(worker) };
        for local_j in 0..tile.d.len() {
            let j = tile.root_start + local_j;
            match dlaed4(k, j, d_lambda, w, tile.delta, rho) {
                Ok(dlam) => {
                    tile.d[local_j] = dlam;
                    for i in 0..k {
                        tile.q[[i, local_j]] = tile.delta[i];
                    }
                }
                Err(error) => {
                    tile.error = Some(error);
                    break;
                }
            }
        }
    });

    for tile in tiles.into_inner() {
        if let Some(error) = tile.error {
            return Err(error);
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn update_secular_weights(
    k: usize,
    q: &ArrayRef2<Real>,
    d_lambda: &[Real],
    w: &mut [Real],
    signs: &[Real],
    workers: usize,
) {
    if workers == 1 {
        for j in 0..k {
            w[j] = q[[j, j]];
        }
        for j in 0..k {
            for i in 0..j {
                w[i] *= q[[i, j]] / (d_lambda[i] - d_lambda[j]);
            }
            for i in (j + 1)..k {
                w[i] *= q[[i, j]] / (d_lambda[i] - d_lambda[j]);
            }
        }
        for i in 0..k {
            w[i] = (-w[i]).sqrt().copysign(signs[i]);
        }
        return;
    }

    let chunk_len = k.div_ceil(workers);
    let mut tiles = Vec::with_capacity(workers);
    let mut start = 0usize;
    let mut rest_w = &mut w[..k];
    while start < k {
        let len = chunk_len.min(k - start);
        let (tile_w, next_w) = rest_w.split_at_mut(len);
        tiles.push(UnsafeCell::new(Dlaed3WeightTile {
            start,
            values: tile_w,
        }));
        start += len;
        rest_w = next_w;
    }

    let tiles = DisjointTiles(tiles);
    parallel_for(tiles.len(), |worker| {
        // SAFETY: W was split into disjoint ranges and every worker index is
        // claimed once. Q, DLAMBDA, and SIGNS are immutable.
        let tile = unsafe { &mut *tiles.claim(worker) };
        for (local_i, value) in tile.values.iter_mut().enumerate() {
            let i = tile.start + local_i;
            let mut product = q[[i, i]];
            // Preserve the original per-W(i) multiplication order: J rises
            // from zero through I-1, skips I, then rises through K-1.
            for j in 0..i {
                product *= q[[i, j]] / (d_lambda[i] - d_lambda[j]);
            }
            for j in (i + 1)..k {
                product *= q[[i, j]] / (d_lambda[i] - d_lambda[j]);
            }
            *value = (-product).sqrt().copysign(signs[i]);
        }
    });
}

#[allow(clippy::too_many_arguments)]
fn reconstruct_secular_vectors(
    k: usize,
    vector_count: usize,
    q: &ArrayRef2<Real>,
    w: &[Real],
    indx: &[usize],
    output: &mut [Real],
    scratch: &ScratchFrame<'_>,
    workers: usize,
) -> Result<()> {
    let vector_count = vector_count.min(k);
    if vector_count == 0 {
        return Ok(());
    }
    let output_len = k
        .checked_mul(vector_count)
        .ok_or_else(|| Error::InvalidInput("DLAED3: secular output size overflow".to_string()))?;
    if output.len() < output_len {
        return Err(Error::InvalidInput(format!(
            "DLAED3: secular output needs {output_len} values"
        )));
    }

    let workers = workers.min(vector_count);
    if workers == 1 {
        let mut storage = scratch.zeros::<Real>(k);
        let work = &mut storage[..];
        for j in 0..vector_count {
            for (i, (work_i, &w_i)) in work.iter_mut().zip(w).take(k).enumerate() {
                *work_i = w_i / q[[i, j]];
            }
            let temp = dnrm2(k, work, 1);
            if temp == ZERO {
                return Err(Error::Numerical(
                    "DLAED3: zero-norm eigenvector encountered while reconstructing vectors"
                        .to_string(),
                ));
            }
            let column = &mut output[j * k..(j + 1) * k];
            for (i, &source_i) in indx.iter().take(k).enumerate() {
                column[i] = work[source_i] / temp;
            }
        }
        return Ok(());
    }

    let delta_stride = k
        .checked_add(CACHE_LINE_REALS)
        .ok_or_else(|| Error::InvalidInput("DLAED3: vector scratch stride overflow".to_string()))?;
    let delta_len = workers
        .checked_mul(delta_stride)
        .ok_or_else(|| Error::InvalidInput("DLAED3: vector scratch size overflow".to_string()))?;
    let mut storage = scratch.zeros::<Real>(delta_len);

    let columns_per_worker = vector_count.div_ceil(workers);
    let mut tiles = Vec::with_capacity(workers);
    let mut rest_q = q.slice(s![..k, 0..vector_count]);
    let mut rest_output = &mut output[..output_len];
    let mut rest_delta = &mut storage[..];
    let mut columns_left = vector_count;
    while columns_left > 0 {
        let column_count = columns_per_worker.min(columns_left);
        let (tile_q, next_q) = rest_q.split_at(Axis(1), column_count);
        let (tile_output, next_output) = rest_output.split_at_mut(column_count * k);
        let (tile_delta, next_delta) = rest_delta.split_at_mut(delta_stride);
        tiles.push(UnsafeCell::new(Dlaed3VectorTile {
            q: tile_q,
            output: tile_output,
            delta: &mut tile_delta[..k],
            error: None,
        }));
        columns_left -= column_count;
        rest_q = next_q;
        rest_output = next_output;
        rest_delta = next_delta;
    }

    let tiles = DisjointTiles(tiles);
    parallel_for(tiles.len(), |worker| {
        // SAFETY: output column ranges and DELTA workspaces are disjoint, and
        // each worker index is claimed once. Q, W, and INDX are immutable.
        let tile = unsafe { &mut *tiles.claim(worker) };
        for local_j in 0..tile.q.ncols() {
            for (i, (delta_i, &w_i)) in tile.delta.iter_mut().zip(w).take(k).enumerate() {
                *delta_i = w_i / tile.q[[i, local_j]];
            }
            let temp = dnrm2(k, tile.delta, 1);
            if temp == ZERO {
                tile.error = Some(Error::Numerical(
                    "DLAED3: zero-norm eigenvector encountered while reconstructing vectors"
                        .to_string(),
                ));
                break;
            }
            let column = &mut tile.output[local_j * k..(local_j + 1) * k];
            for (i, &source_i) in indx.iter().take(k).enumerate() {
                column[i] = tile.delta[source_i] / temp;
            }
        }
    });

    for tile in tiles.into_inner() {
        if let Some(error) = tile.error {
            return Err(error);
        }
    }
    Ok(())
}

struct Dlaed3WeightTile<'a> {
    start: usize,
    values: &'a mut [Real],
}

struct Dlaed3VectorTile<'a> {
    q: ArrayView2<'a, Real>,
    output: &'a mut [Real],
    delta: &'a mut [Real],
    error: Option<Error>,
}

struct Dlaed3RootTile<'a> {
    root_start: usize,
    d: &'a mut [Real],
    q: ArrayViewMut2<'a, Real>,
    delta: &'a mut [Real],
    error: Option<Error>,
}

/// Mutable work partitions published to the persistent cohort.
struct DisjointTiles<T>(Vec<UnsafeCell<T>>);

// SAFETY: callers construct T from pairwise-disjoint mutable views and the
// cohort invokes every worker index exactly once before `parallel_for` returns.
unsafe impl<T: Send> Sync for DisjointTiles<T> {}

impl<T> DisjointTiles<T> {
    fn len(&self) -> usize {
        self.0.len()
    }

    fn claim(&self, worker: usize) -> *mut T {
        self.0[worker].get()
    }

    fn into_inner(self) -> impl Iterator<Item = T> {
        self.0.into_iter().map(UnsafeCell::into_inner)
    }
}

fn fortran_matrix_view(
    source: &[Real],
    rows: usize,
    cols: usize,
    ld: usize,
    offset: usize,
) -> Result<ArrayView2<'_, Real>> {
    if rows == 0 || cols == 0 {
        return ArrayView2::from_shape((rows, cols).strides((1, ld.max(1))), &[])
            .map_err(|err| Error::InvalidInput(format!("DLAED3: invalid empty view: {err}")));
    }
    let needed = offset + (cols - 1) * ld + rows;
    if source.len() < needed {
        return Err(Error::InvalidInput(format!(
            "DLAED3: Fortran workspace view needs {needed} values, got {}",
            source.len()
        )));
    }
    ArrayView2::from_shape((rows, cols).strides((1, ld)), &source[offset..])
        .map_err(|err| Error::InvalidInput(format!("DLAED3: invalid workspace view: {err}")))
}
