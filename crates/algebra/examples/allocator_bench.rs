//! Reproducible allocator-refactor baseline: N VECTORS REPETITIONS.
//! Build both revisions identically and run frozen executables in reversed order.
use algebra::lapack::{GeneralizedEigenAlgorithm, GeneralizedEigenSolver};
use ndarray::{Array1, Array2};
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed};
use std::time::Instant;

struct Counted;
static TRACK: AtomicBool = AtomicBool::new(false);
static ALLOCS: AtomicUsize = AtomicUsize::new(0);
static BYTES: AtomicUsize = AtomicUsize::new(0);
#[global_allocator]
static ALLOCATOR: Counted = Counted;

fn record(bytes: usize) {
    if TRACK.load(Relaxed) {
        ALLOCS.fetch_add(1, Relaxed);
        BYTES.fetch_add(bytes, Relaxed);
    }
}
unsafe impl GlobalAlloc for Counted {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        record(layout.size());
        unsafe { System.alloc(layout) }
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        record(layout.size());
        unsafe { System.alloc_zeroed(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        record(size);
        unsafe { System.realloc(ptr, layout, size) }
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().collect();
    if args.len() != 4 {
        return Err("usage: allocator_bench N VECTORS REPETITIONS".into());
    }
    let n: usize = args[1].parse()?;
    let k: usize = args[2].parse()?;
    let repetitions: usize = args[3].parse()?;
    if n == 0 || k == 0 || k > n || repetitions < 2 {
        return Err("require N >= VECTORS > 0 and REPETITIONS >= 2".into());
    }
    let original = Array2::from_shape_fn((n, n), |(i, j)| {
        if i == j {
            1.0 + i as f64 / n as f64
        } else {
            (((i.min(j) * 37 + i.max(j) * 19 + 11) % 97) as f64 - 48.0) * 2e-4
        }
    });
    let overlap = Array2::eye(n);
    let mut solver = GeneralizedEigenSolver::new(n, GeneralizedEigenAlgorithm::Sygvd)?;
    solver.prepare_overlap(&overlap)?;
    let mut matrix = original.clone();
    let mut values = Array1::zeros(n);
    let mut vectors = Array2::zeros((n, n));
    for repetition in 0..repetitions {
        matrix.assign(&original);
        ALLOCS.store(0, Relaxed);
        BYTES.store(0, Relaxed);
        TRACK.store(true, Relaxed);
        let start = Instant::now();
        let outcome = if k == n {
            solver.solve_into_prepared_in_place(&mut matrix, &mut values, &mut vectors)
        } else {
            solver.solve_values_up_to_prepared_in_place(&mut matrix, &mut values, k)
        };
        let wall_s = start.elapsed().as_secs_f64();
        TRACK.store(false, Relaxed);
        let allocations = ALLOCS.load(Relaxed);
        let bytes = BYTES.load(Relaxed);
        outcome?;
        let result = if k == n { &vectors } else { &matrix };
        let mut hash = 0xcbf29ce484222325_u64;
        let selected = result.slice(ndarray::s![.., ..k]);
        for value in values.iter().chain(selected.iter()) {
            if !value.is_finite() {
                return Err("nonfinite eigensolution".into());
            }
            hash = (hash ^ value.to_bits()).wrapping_mul(0x100000001b3);
        }
        // Check spread-out columns, outside the timed/allocation-counted region.
        let mut residual = 0.0_f64;
        let mut norm_error = 0.0_f64;
        for col in [0, k / 2, k - 1] {
            let mut norm = 0.0;
            for row in 0..n {
                let mut product = 0.0;
                for inner in 0..n {
                    product += original[[row, inner]] * result[[inner, col]];
                }
                residual = residual.max((product - values[col] * result[[row, col]]).abs());
                norm += result[[row, col]] * result[[row, col]];
            }
            norm_error = norm_error.max((norm - 1.0).abs());
        }
        if residual > 1e-10 || norm_error > 1e-10 {
            return Err(format!("residual={residual:e}, norm_error={norm_error:e}").into());
        }
        println!("{{\"n\":{n},\"k\":{k},\"repetition\":{repetition},\"wall_s\":{wall_s},\"allocations\":{allocations},\"allocated_bytes\":{bytes},\"hash\":\"{hash:016x}\",\"residual\":{residual},\"norm_error\":{norm_error}}}");
    }
    Ok(())
}
