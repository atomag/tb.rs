pub(crate) use algebra::threading::{
    balanced_ranges, parallel_for, requested_thread_budget, with_parallel_subteam,
};

/// Select a worker count using the shared `TB_THREADS` policy.
///
/// Serial without `TB_THREADS`, below `min_work_per_thread`, and inside an
/// existing parallel region (nested regions would run serially anyway).
#[inline]
pub(crate) fn thread_count(
    work_items: usize,
    total_work: usize,
    min_work_per_thread: usize,
) -> usize {
    algebra::threading::worker_count(work_items, total_work, min_work_per_thread)
}

/// Bounds `c n / chunks .. (c + 1) n / chunks` of fixed chunk `c` of `0..n`.
///
/// The chunks depend only on `n` and `chunks`, never on the thread count, so a
/// reduction over per-chunk partials in chunk order gives the same bits for
/// every `TB_THREADS`.
#[inline]
pub(crate) fn chunk_range(n: usize, chunks: usize, chunk: usize) -> std::ops::Range<usize> {
    debug_assert!(chunk < chunks);
    chunk * n / chunks..(chunk + 1) * n / chunks
}

/// Apply `f(index, item)` to every item on up to `workers` cohort threads and
/// return the results in item order.
///
/// Items are claimed dynamically, so uneven items and slower cores balance
/// out; each call runs on one thread, so the results do not depend on the
/// worker count. Nested kernels inside `f` run serially.
pub(crate) fn map_dynamic<I, R, F>(items: Vec<I>, workers: usize, f: F) -> Vec<R>
where
    I: Send,
    R: Send,
    F: Fn(usize, I) -> R + Sync,
{
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Mutex, PoisonError};

    let count = items.len();
    let workers = workers.min(count);
    if workers <= 1 {
        return items
            .into_iter()
            .enumerate()
            .map(|(index, item)| f(index, item))
            .collect();
    }
    let inputs: Vec<Mutex<Option<I>>> = items.into_iter().map(|i| Mutex::new(Some(i))).collect();
    let outputs: Vec<Mutex<Option<R>>> = (0..count).map(|_| Mutex::new(None)).collect();
    let next = AtomicUsize::new(0);
    parallel_for(workers, |_| loop {
        let index = next.fetch_add(1, Ordering::Relaxed);
        if index >= count {
            break;
        }
        let item = inputs[index]
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take()
            .expect("map_dynamic item claimed once");
        let result = f(index, item);
        *outputs[index]
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = Some(result);
    });
    outputs
        .into_iter()
        .map(|slot| {
            slot.into_inner()
                .unwrap_or_else(PoisonError::into_inner)
                .expect("map_dynamic item completed")
        })
        .collect()
}

/// [`map_dynamic`] over the fixed chunks `0..chunks` of a loop.
#[inline]
pub(crate) fn map_chunks<R, F>(chunks: usize, workers: usize, f: F) -> Vec<R>
where
    R: Send,
    F: Fn(usize) -> R + Sync,
{
    map_dynamic((0..chunks).collect(), workers, |_, chunk| f(chunk))
}

/// Execute two closures concurrently on the persistent worker cohort when
/// `TB_THREADS > 1`, or sequentially when single-threaded.
#[inline]
pub(crate) fn join_pair<A, B, FA, FB>(fa: FA, fb: FB) -> (A, B)
where
    A: Send,
    B: Send,
    FA: FnOnce() -> A + Send,
    FB: FnOnce() -> B + Send,
{
    if thread_count(2, 2, 1) > 1 {
        let fa_cell = std::sync::Mutex::new(Some(fa));
        let fb_cell = std::sync::Mutex::new(Some(fb));
        let out_a = std::sync::Mutex::new(None);
        let out_b = std::sync::Mutex::new(None);
        parallel_for(2, |worker| {
            if worker == 0 {
                if let Some(f) = fa_cell
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .take()
                {
                    *out_a
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(f());
                }
            } else if let Some(f) = fb_cell
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .take()
            {
                *out_b
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(f());
            }
        });
        let a = out_a
            .into_inner()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .expect("join_pair worker 0 completed");
        let b = out_b
            .into_inner()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .expect("join_pair worker 1 completed");
        (a, b)
    } else {
        (fa(), fb())
    }
}

/// Fill every row of a fresh standard-layout `matrix` with `row(index, values)`
/// over 64 fixed row chunks. Each entry is computed on its own, so the bits do
/// not depend on the worker count; the first error in row order is returned.
pub(crate) fn fill_rows<E: Send>(
    matrix: &mut ndarray::Array2<f64>,
    min_elements_per_worker: usize,
    row: impl Fn(usize, &mut [f64]) -> Result<(), E> + Sync,
) -> Result<(), E> {
    const ROW_CHUNKS: usize = 64;
    let (nrows, ncols) = matrix.dim();
    let chunks = ROW_CHUNKS.min(nrows).max(1);
    let workers = thread_count(chunks, nrows * ncols, min_elements_per_worker);
    let mut rest = matrix.as_slice_mut().expect("fresh matrices are standard layout");
    let mut parts = Vec::with_capacity(chunks);
    for chunk in 0..chunks {
        let rows = chunk_range(nrows, chunks, chunk);
        let (head, tail) = std::mem::take(&mut rest).split_at_mut(rows.len() * ncols);
        parts.push((rows, head));
        rest = tail;
    }
    map_dynamic(parts, workers, |_, (rows, values)| {
        for (index, values) in rows.zip(values.chunks_mut(ncols.max(1))) {
            row(index, values)?;
        }
        Ok(())
    })
    .into_iter()
    .collect()
}

/// Copy the lower triangle of a square matrix onto its upper triangle.
///
/// Rows run over 64 fixed chunks. The owner of row `r` reads `(r, c)` and
/// writes `(c, r)` for `c < r`; no other chunk touches either element, so the
/// pass is race-free and copies the same bits for every worker count.
pub(crate) fn reflect_lower_to_upper(matrix: &mut ndarray::Array2<f64>) {
    struct Base(*mut f64);
    // SAFETY: chunks write disjoint elements (see above) and finish before the
    // borrowed matrix expires.
    unsafe impl Sync for Base {}
    const ROW_CHUNKS: usize = 64;
    const COLUMN_TILE: usize = 64;
    const ELEMENTS_PER_WORKER: usize = 1 << 18;
    let n = matrix.nrows();
    assert_eq!(n, matrix.ncols(), "reflection needs a square matrix");
    let [row_stride, col_stride] = *matrix.strides() else { unreachable!("rank-two array") };
    let base = Base(matrix.as_mut_ptr());
    let base = &base;
    let chunks = ROW_CHUNKS.min(n).max(1);
    map_chunks(chunks, thread_count(chunks, n * n, ELEMENTS_PER_WORKER), |chunk| {
        let rows = chunk_range(n, chunks, chunk);
        // Column tiles keep the transposed writes of the chunk's rows in cache.
        for tile in (0..rows.end).step_by(COLUMN_TILE) {
            for row in rows.clone() {
                for col in tile..(tile + COLUMN_TILE).min(row) {
                    // SAFETY: row, col < n index the matrix, and the pair
                    // `(row, col)`, `(col, row)` belongs to this chunk alone.
                    unsafe {
                        let value = *base.0.offset(row as isize * row_stride + col as isize * col_stride);
                        *base.0.offset(col as isize * row_stride + row as isize * col_stride) = value;
                    }
                }
            }
        }
    });
}
