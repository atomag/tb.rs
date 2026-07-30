//! Parallel DGEMM by output tiling.
//!
//! # Why this is bit-for-bit identical to the serial path
//!
//! Every worker calls exactly the same `general_mat_mul` (and therefore the
//! same `matrixmultiply::dgemm`) as the serial path; the only thing that
//! changes is *which rows or columns of C* it is asked to produce. The
//! contraction index `K` is never partitioned, so no output element is ever
//! assembled from partial sums computed on different threads.
//!
//! That alone is not quite enough: the summation order inside `matrixmultiply`
//! must also be independent of `M` and `N`. It is. `gemm_loop` splits `n` by
//! `K::nc()`, then `k` by `K::kc()`, then `m` by `K::mc()`, and all three block
//! sizes are architecture constants that do not depend on the problem
//! dimensions. Each output element therefore accumulates over the same
//! `ceil(k / kc)` chunks in the same order no matter how C is carved up, and
//! within a chunk the microkernel keeps an independent scalar accumulator per
//! element of its `MR x NR` register tile (no cross-lane reduction). Splitting
//! C along `M` or `N` cannot perturb a single rounding.
//!
//! Those block sizes differ between targets, but that does not make the result
//! platform-dependent in any new way: on a given target the serial and the
//! parallel path use the same kernel with the same constants, so they agree
//! bit for bit, and the module contains no `cfg` branch of its own. The split
//! granularities below are single portable values, and the worker count — the
//! only thing that varies with the machine — provably does not affect the
//! arithmetic, which is exactly what the tests assert.
//!
//! `gemm_matches_serial_bitwise` in the tests below pins this down.
//!
//! # What is *not* done here
//!
//! Per-worker persistent packing scratch. `matrixmultiply` allocates its own
//! packing buffer inside `gemm_loop` and offers no way to hand it one, and
//! reimplementing the packing loop would mean reimplementing the microkernel,
//! which would forfeit the bitwise identity above. The parallel path therefore
//! pays `threads` packing allocations per call where the serial path paid one.
//! That cost is bounded by the dispatch threshold below, which is set from a
//! measured crossover and so already prices it in.

use crate::parallel;
use crate::Real;
use ndarray::linalg::general_mat_mul;
use ndarray::{ArrayView2, ArrayViewMut2, Axis};
use std::cell::UnsafeCell;

/// Smallest `m * n * k` worth splitting at all.
///
/// Measured with `gemm_crossover_measurement` (run it with
/// `cargo test --release -p algebra -- --ignored --nocapture gemm_crossover`),
/// which sweeps every worker count from 2 to `available_parallelism()` for a
/// range of shapes and prints the speedup over the serial call. On a 16-thread
/// machine the best achievable speedup crosses 1.0 between 4.4e5 and 1.0e6
/// work units:
///
/// ```text
///        shape        work  serial_us   best speedup over 2..=16 workers
///     64x64x32      131072        5.2   0.47  (never wins)
///     96x96x48      442368       17.7   0.98  (never wins)
///   128x128x64     1048576       42.1   2.07  (wins from 2 workers up)
///  200x200x100     4000000      154.0   3.28
///    792x8x776     4916736      282.0   4.80
///    776x792x8     4916736      245.5   3.97
///  396x667x396   104596272     3947.5   6.65
/// ```
///
/// 9.0e5 sits inside that gap with margin on the losing side. This matters:
/// a 288-atom g-xTB gradient issues ~875k GEMMs below 1e6 work units (22% of
/// all GEMM work, and 0.47x if threaded), so the floor has to keep every one of
/// them serial.
const MIN_TOTAL_WORK: usize = 900_000;

/// Work each additional worker must be given.
///
/// From the same sweep, the speedup peaks near `work / 3e5` workers for the
/// small and mid shapes and then plateaus, so the worker count ramps with the
/// problem instead of always grabbing the whole machine. Small regions that
/// only justify three or four workers must not wake sixteen.
const WORK_PER_WORKER: usize = 300_000;

/// Row split granularity.
///
/// `matrixmultiply`'s `MR` is 8 for both its AVX and its NEON double-precision
/// kernels and 4 for the portable fallback, so a multiple of 8 keeps every
/// worker's block aligned to the microkernel tile on all of them. This is a
/// tuning constant only: correctness and the bitwise result do not depend on
/// it, which is why it is a single portable value rather than a per-target one.
const ROW_GRAIN: usize = 8;

/// Column split granularity.
///
/// 16 doubles is 128 bytes, at least one cache line on every target this runs
/// on, so adjacent workers never share a line of C when the split is by column.
const COL_GRAIN: usize = 16;

/// A decided partition of the output matrix.
pub(crate) struct Plan {
    split_rows: bool,
    /// `bounds.len() - 1` disjoint pieces; piece `w` is `bounds[w]..bounds[w + 1]`.
    bounds: Vec<usize>,
}

/// Decide whether `C(m, n) = alpha * A(m, k) * B(k, n) + beta * C` is worth
/// splitting across the cohort, and along which axis.
pub(crate) fn plan(m: usize, n: usize, k: usize) -> Option<Plan> {
    let work = m.checked_mul(n)?.checked_mul(k)?;
    // Cheap rejection first: this runs on every GEMM in the program, and the
    // overwhelming majority of them are far below the floor.
    if work < MIN_TOTAL_WORK {
        return None;
    }

    let row_tiles = m / ROW_GRAIN;
    let col_tiles = n / COL_GRAIN;
    if row_tiles < 2 && col_tiles < 2 {
        return None;
    }

    // `usize::MAX` because the axis choice below, not the item count, is what
    // caps the worker count here.
    let wanted = parallel::gemm_thread_count(usize::MAX, work, WORK_PER_WORKER);
    if wanted < 2 {
        return None;
    }

    // Prefer splitting rows: C is normally row-major, so row blocks are
    // contiguous, and A is then read as disjoint slabs instead of being shared.
    // Fall back to columns only when there are not enough row tiles to go round.
    let split_rows = row_tiles >= wanted || row_tiles >= col_tiles;
    let (axis_len, grain, tiles) = if split_rows {
        (m, ROW_GRAIN, row_tiles)
    } else {
        (n, COL_GRAIN, col_tiles)
    };
    if tiles < 2 {
        return None;
    }

    let workers = wanted.min(tiles);
    if workers < 2 {
        return None;
    }

    Some(Plan {
        split_rows,
        bounds: grain_bounds(axis_len, grain, tiles, workers),
    })
}

/// Split `0..len` into `workers` pieces whose interior boundaries are multiples
/// of `grain`, distributing whole grains as evenly as possible.
fn grain_bounds(len: usize, grain: usize, tiles: usize, workers: usize) -> Vec<usize> {
    debug_assert!(tiles >= workers && workers >= 2);
    let mut bounds = Vec::with_capacity(workers + 1);
    bounds.push(0);
    for worker in 1..workers {
        bounds.push(tiles * worker / workers * grain);
    }
    bounds.push(len);
    debug_assert!(bounds.windows(2).all(|pair| pair[0] < pair[1]));
    bounds
}

struct Tile<'a> {
    a: ArrayView2<'a, Real>,
    b: ArrayView2<'a, Real>,
    c: ArrayViewMut2<'a, Real>,
}

struct Tiles<'a>(Vec<UnsafeCell<Tile<'a>>>);

// SAFETY: the cohort invokes worker `w` exactly once, on exactly one thread,
// and worker `w` touches only `self.0[w]`. The tiles were built by repeated
// `split_at`, so their `c` views are provably disjoint.
unsafe impl Sync for Tiles<'_> {}

impl<'a> Tiles<'a> {
    /// Raw pointer to worker `worker`'s tile.
    ///
    /// Returns a pointer rather than `&mut` so the aliasing obligation stays
    /// visible at the call site: nothing here can prove uniqueness, only the
    /// cohort's one-call-per-worker contract can.
    ///
    /// # Safety
    ///
    /// The caller must ensure at most one live mutable borrow per `worker`.
    fn claim(&self, worker: usize) -> *mut Tile<'a> {
        self.0[worker].get()
    }
}

/// Execute `C = alpha * A * B + beta * C` with the output carved up per `plan`.
pub(crate) fn execute(
    plan: &Plan,
    alpha: Real,
    a: ArrayView2<'_, Real>,
    b: ArrayView2<'_, Real>,
    beta: Real,
    c: ArrayViewMut2<'_, Real>,
) {
    let workers = plan.bounds.len() - 1;
    let mut tiles = Vec::with_capacity(workers);

    if plan.split_rows {
        let mut rest_a = a;
        let mut rest_c = c;
        for worker in 0..workers {
            let rows = plan.bounds[worker + 1] - plan.bounds[worker];
            let (head_a, tail_a) = rest_a.split_at(Axis(0), rows);
            let (head_c, tail_c) = rest_c.split_at(Axis(0), rows);
            rest_a = tail_a;
            rest_c = tail_c;
            tiles.push(UnsafeCell::new(Tile {
                a: head_a,
                b,
                c: head_c,
            }));
        }
    } else {
        let mut rest_b = b;
        let mut rest_c = c;
        for worker in 0..workers {
            let cols = plan.bounds[worker + 1] - plan.bounds[worker];
            let (head_b, tail_b) = rest_b.split_at(Axis(1), cols);
            let (head_c, tail_c) = rest_c.split_at(Axis(1), cols);
            rest_b = tail_b;
            rest_c = tail_c;
            tiles.push(UnsafeCell::new(Tile {
                a,
                b: head_b,
                c: head_c,
            }));
        }
    }

    let tiles = Tiles(tiles);
    let tiles = &tiles;
    parallel::parallel_for(workers, |worker| {
        // SAFETY: see the `Sync` impl above. The cohort invokes each worker
        // index exactly once on exactly one thread, so this is the only live
        // borrow of `tiles.0[worker]`, and the tiles' `c` views are disjoint.
        let tile = unsafe { &mut *tiles.claim(worker) };
        general_mat_mul(alpha, &tile.a, &tile.b, beta, &mut tile.c);
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array2;

    fn filled(rows: usize, cols: usize, seed: u64) -> Array2<Real> {
        // A cheap deterministic LCG; the values only need to be "messy" enough
        // that a reordered summation would change the low bits.
        let mut state = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        Array2::from_shape_fn((rows, cols), |_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let unit = ((state >> 11) as f64) / ((1u64 << 53) as f64);
            unit * 2.0 - 1.0
        })
    }

    fn serial(
        alpha: Real,
        a: &Array2<Real>,
        b: &Array2<Real>,
        beta: Real,
        c: &Array2<Real>,
    ) -> Array2<Real> {
        let mut out = c.clone();
        general_mat_mul(alpha, a, b, beta, &mut out);
        out
    }

    /// The load-bearing test: output tiling must not perturb a single bit.
    #[test]
    fn gemm_matches_serial_bitwise() {
        // Shapes chosen to hit every awkward case: M and N smaller than the
        // worker count, dimensions that are not multiples of the split grain
        // (8 rows / 16 columns) nor of the microkernel tile (MR=8, NR=4), the
        // thin panel shapes that dominate the eigensolve, and a K that is not a
        // multiple of matrixmultiply's KC=256.
        let shapes = [
            (1usize, 1usize, 1usize),
            (3, 5, 7),
            (8, 8, 8),
            (17, 13, 19),
            (64, 64, 32),
            (97, 4, 300),
            (4, 97, 300),
            (123, 456, 257),
            (396, 667, 396),
            (255, 255, 255),
            (792, 8, 776),
            (776, 792, 8),
            (513, 129, 1024),
        ];

        for (m, n, k) in shapes {
            let a = filled(m, k, (m * 31 + k) as u64);
            let b = filled(k, n, (k * 17 + n) as u64);
            let c0 = filled(m, n, (m * 7 + n) as u64);

            for (alpha, beta) in [(1.0, 0.0), (1.0, 1.0), (-0.75, 0.25), (2.5, -1.5)] {
                let expected = serial(alpha, &a, &b, beta, &c0);

                for threads in [1usize, 2, 3, 4, 7, 8, 16, 31] {
                    // Force a partition of exactly `threads` pieces along each
                    // axis where that is representable, ignoring the work
                    // thresholds so that even tiny shapes get exercised.
                    for split_rows in [true, false] {
                        let axis_len = if split_rows { m } else { n };
                        let grain = if split_rows { ROW_GRAIN } else { COL_GRAIN };
                        let tiles = axis_len / grain;
                        if tiles < 2 || threads < 2 {
                            continue;
                        }
                        let workers = threads.min(tiles);
                        if workers < 2 {
                            continue;
                        }
                        let plan = Plan {
                            split_rows,
                            bounds: grain_bounds(axis_len, grain, tiles, workers),
                        };

                        let mut actual = c0.clone();
                        execute(&plan, alpha, a.view(), b.view(), beta, actual.view_mut());

                        for ((row, col), &value) in actual.indexed_iter() {
                            assert_eq!(
                                value.to_bits(),
                                expected[[row, col]].to_bits(),
                                "bitwise mismatch at ({row}, {col}) for \
                                 m={m} n={n} k={k} alpha={alpha} beta={beta} \
                                 workers={workers} split_rows={split_rows}"
                            );
                        }
                    }
                }
            }
        }
    }

    /// The same guarantee through the real entry point, with whatever partition
    /// `plan` actually chooses on this machine.
    #[test]
    fn planned_gemm_matches_serial_bitwise() {
        let shapes = [
            (396usize, 667usize, 396usize),
            (792, 8, 776),
            (776, 792, 8),
            (1001, 999, 257),
            (37, 1024, 1024),
        ];

        for (m, n, k) in shapes {
            let a = filled(m, k, (m + k) as u64);
            let b = filled(k, n, (k + n) as u64);
            let c0 = filled(m, n, (m + n) as u64);
            let expected = serial(0.5, &a, &b, -2.0, &c0);

            let Some(plan) = plan(m, n, k) else {
                continue;
            };
            let mut actual = c0.clone();
            execute(&plan, 0.5, a.view(), b.view(), -2.0, actual.view_mut());

            for ((row, col), &value) in actual.indexed_iter() {
                assert_eq!(
                    value.to_bits(),
                    expected[[row, col]].to_bits(),
                    "bitwise mismatch at ({row}, {col}) for m={m} n={n} k={k}"
                );
            }
        }
    }

    /// Transposed and otherwise non-standard-layout operands take the same
    /// `matrixmultiply` path, so they must stay bitwise identical too.
    #[test]
    fn gemm_matches_serial_bitwise_for_transposed_views() {
        let (m, n, k) = (301usize, 407usize, 259usize);
        let a_t = filled(k, m, 1);
        let b_t = filled(n, k, 2);
        let c0 = filled(m, n, 3);
        let (a, b) = (a_t.t(), b_t.t());

        let mut expected = c0.clone();
        general_mat_mul(1.0, &a, &b, 0.5, &mut expected);

        for workers in [2usize, 5, 9] {
            for split_rows in [true, false] {
                let axis_len = if split_rows { m } else { n };
                let grain = if split_rows { ROW_GRAIN } else { COL_GRAIN };
                let tiles = axis_len / grain;
                let workers = workers.min(tiles);
                let plan = Plan {
                    split_rows,
                    bounds: grain_bounds(axis_len, grain, tiles, workers),
                };

                let mut actual = c0.clone();
                execute(&plan, 1.0, a, b, 0.5, actual.view_mut());
                for ((row, col), &value) in actual.indexed_iter() {
                    assert_eq!(value.to_bits(), expected[[row, col]].to_bits());
                }
            }
        }
    }

    #[test]
    fn plan_declines_small_products() {
        assert!(plan(1, 1, 1).is_none());
        // The two shapes the g-xTB exchange build issues ~22k times each; both
        // measured well under 1.0x speedup at every worker count.
        assert!(plan(64, 64, 32).is_none());
        assert!(plan(96, 96, 48).is_none());
        assert!(plan(0, 1000, 1000).is_none());
        // No axis long enough to carve up, however much work there is.
        assert!(plan(4, 4, 1_000_000).is_none());
    }

    #[test]
    fn plan_covers_the_whole_axis() {
        for (m, n, k) in [
            (1001usize, 999usize, 257usize),
            (792, 8, 776),
            (37, 1024, 1024),
        ] {
            let Some(plan) = plan(m, n, k) else { continue };
            let axis_len = if plan.split_rows { m } else { n };
            assert_eq!(plan.bounds[0], 0);
            assert_eq!(*plan.bounds.last().unwrap(), axis_len);
            assert!(plan.bounds.windows(2).all(|pair| pair[0] < pair[1]));
        }
    }

    #[test]
    #[ignore = "measurement, not a correctness check"]
    fn gemm_crossover_measurement() {
        use std::time::Instant;

        // Shapes spanning the whole range a g-xTB gradient actually issues,
        // from the 64x64x32 exchange blocks (~19k calls) up to the fat
        // 396x667x396 products, plus the two thin eigensolve panel families.
        let shapes = [
            (64usize, 64usize, 32usize),
            (96, 96, 48),
            (128, 128, 64),
            (160, 160, 80),
            (200, 200, 100),
            (256, 256, 128),
            (320, 320, 160),
            (396, 667, 396),
            (792, 8, 200),
            (792, 8, 400),
            (792, 8, 776),
            (200, 792, 8),
            (400, 792, 8),
            (776, 792, 8),
            (792, 792, 792),
        ];

        let capacity = parallel::cohort::capacity();
        println!(
            "{:>16} {:>11} {:>10}   speedup by worker count (2..={capacity})",
            "shape", "work", "serial_us"
        );
        for (m, n, k) in shapes {
            let a = filled(m, k, 11);
            let b = filled(k, n, 22);
            let c0 = filled(m, n, 33);
            let work = m * n * k;
            let reps = (600_000_000 / work).clamp(5, 4000);

            let mut c = c0.clone();
            let start = Instant::now();
            for _ in 0..reps {
                general_mat_mul(1.0, &a, &b, 1.0, &mut c);
            }
            let serial_us = start.elapsed().as_secs_f64() * 1e6 / reps as f64;

            let split_rows = m / ROW_GRAIN >= capacity || m / ROW_GRAIN >= n / COL_GRAIN;
            let axis_len = if split_rows { m } else { n };
            let grain = if split_rows { ROW_GRAIN } else { COL_GRAIN };
            let tiles = axis_len / grain;

            print!(
                "{:>16} {:>11} {:>10.1}  ",
                format!("{m}x{n}x{k}"),
                work,
                serial_us
            );
            for workers in 2..=capacity {
                if workers > tiles {
                    print!("     -");
                    continue;
                }
                let plan = Plan {
                    split_rows,
                    bounds: grain_bounds(axis_len, grain, tiles, workers),
                };
                let mut c = c0.clone();
                let start = Instant::now();
                for _ in 0..reps {
                    execute(&plan, 1.0, a.view(), b.view(), 1.0, c.view_mut());
                }
                let par_us = start.elapsed().as_secs_f64() * 1e6 / reps as f64;
                print!(" {:5.2}", serial_us / par_us);
            }
            println!(" [{}]", if split_rows { "rows" } else { "cols" });
        }
    }
}
