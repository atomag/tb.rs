//! Packed lower-triangle GEMM for square output matrices.
//!
//! This is an algorithmic reduction, not a scalar triangular loop. Each
//! 32-row band asks the existing `matrixmultiply` packed microkernel to produce
//! only columns `0..band_end`. The union contains the whole lower triangle and
//! at most one band-width of superdiagonal elements, reducing an `n x n x k`
//! product to approximately half its multiply-add work.

use crate::parallel;
use crate::Real;
use ndarray::linalg::general_mat_mul;
use ndarray::{s, ArrayView2, ArrayViewMut2, Axis};
use std::cell::UnsafeCell;

/// Large enough to amortize one packed GEMM call, while leaving 25 independent
/// bands for the 792-AO performance case. The original 64-row experiment left
/// only 13 uneven tasks for 11 workers, making its 40-million-operation tail
/// the critical path and erasing the triangular work reduction.
const ROW_BAND: usize = 32;

/// Keep the same measured work-per-worker policy as full parallel DGEMM.
const WORK_PER_WORKER: usize = 300_000;

struct Band<'a> {
    end: usize,
    work: usize,
    a: ArrayView2<'a, Real>,
    b: ArrayView2<'a, Real>,
    c: ArrayViewMut2<'a, Real>,
}

struct WorkerBands<'a>(Vec<UnsafeCell<Vec<Band<'a>>>>);

// SAFETY: each worker index is claimed exactly once by `parallel_for`. Bands
// were made by splitting C along rows, so mutable views are disjoint both
// within and across worker buckets. A and B are immutable shared views.
unsafe impl Sync for WorkerBands<'_> {}

impl<'a> WorkerBands<'a> {
    fn claim(&self, worker: usize) -> *mut Vec<Band<'a>> {
        self.0[worker].get()
    }
}

pub(super) fn execute(
    a: ArrayView2<'_, Real>,
    b: ArrayView2<'_, Real>,
    mut c: ArrayViewMut2<'_, Real>,
) {
    let n = a.nrows();
    let k = a.ncols();
    if n == 0 {
        return;
    }
    if k == 0 {
        for row in 0..n {
            c.slice_mut(s![row, ..=row]).fill(0.0);
        }
        return;
    }

    let band_count = n.div_ceil(ROW_BAND);
    let mut bands = Vec::with_capacity(band_count);
    let mut rest_a = a;
    let mut rest_c = c;
    let mut start = 0usize;
    while start < n {
        let rows = ROW_BAND.min(n - start);
        let end = start + rows;
        let (head_a, tail_a) = rest_a.split_at(Axis(0), rows);
        let (head_c, tail_c) = rest_c.split_at(Axis(0), rows);
        rest_a = tail_a;
        rest_c = tail_c;
        bands.push(Band {
            end,
            work: rows.saturating_mul(end).saturating_mul(k),
            a: head_a,
            b,
            c: head_c,
        });
        start = end;
    }

    let total_work = bands
        .iter()
        .fold(0usize, |sum, band| sum.saturating_add(band.work));
    let workers = parallel::gemm_thread_count(band_count, total_work, WORK_PER_WORKER);

    // Largest-processing-time assignment keeps the triangular band costs
    // balanced without requiring contiguous row ranges per worker.
    let mut buckets = (0..workers)
        .map(|_| Vec::<Band<'_>>::new())
        .collect::<Vec<_>>();
    let mut loads = vec![0usize; workers];
    for band in bands.into_iter().rev() {
        let worker = loads
            .iter()
            .enumerate()
            .min_by_key(|&(worker, load)| (*load, worker))
            .map(|(worker, _)| worker)
            .expect("lower DGEMM always has at least one worker");
        loads[worker] = loads[worker].saturating_add(band.work);
        buckets[worker].push(band);
    }

    let buckets = WorkerBands(buckets.into_iter().map(UnsafeCell::new).collect());
    parallel::parallel_for(workers, |worker| {
        // SAFETY: `parallel_for` invokes each worker index exactly once and
        // waits for it to finish. See the `Sync` proof above.
        let bands = unsafe { &mut *buckets.claim(worker) };
        for band in bands {
            let b_prefix = band.b.slice(s![.., ..band.end]);
            let mut c_prefix = band.c.slice_mut(s![.., ..band.end]);
            general_mat_mul(1.0, &band.a, &b_prefix, 0.0, &mut c_prefix);
        }
    });
}
