//! DGEMM shape microbenchmark for the dense backends.
//!
//! Run: `TB_THREADS=1 cargo run --release -p algebra --example gemm_shapes`.
//! Columns are GFLOP/s (2mnk per product, best of several timed batches):
//! `mm` ndarray/matrixmultiply serial, `faer1` faer `Par::Seq`, `faerN`
//! faer on `TB_THREADS` rayon workers, `faerAll` faer on every rayon worker
//! (faer's default global parallelism), `dgemm` the crate's `gemm_view`, and
//! `gemm2` the crate's `gemm2` (lower shapes: `gemm_lower_into`).

use algebra::blas;
use ndarray::linalg::general_mat_mul;
use ndarray::{s, Array2, ArrayView2, ArrayViewMut2};
use std::time::Instant;

fn matrix(rows: usize, cols: usize, seed: u64) -> Array2<f64> {
    let mut state = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    Array2::from_shape_fn((rows, cols), |_| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 11) as f64 / (1u64 << 53) as f64 - 0.5
    })
}

fn faer(par: faer::Par, a: ArrayView2<'_, f64>, b: ArrayView2<'_, f64>, mut c: ArrayViewMut2<'_, f64>) {
    // SAFETY: ndarray views describe valid, non-aliased storage.
    unsafe {
        faer::linalg::matmul::matmul(
            faer::MatMut::from_raw_parts_mut(
                c.as_mut_ptr(),
                c.nrows(),
                c.ncols(),
                c.strides()[0],
                c.strides()[1],
            ),
            faer::Accum::Replace,
            faer::MatRef::from_raw_parts(a.as_ptr(), a.nrows(), a.ncols(), a.strides()[0], a.strides()[1]),
            faer::MatRef::from_raw_parts(b.as_ptr(), b.nrows(), b.ncols(), b.strides()[0], b.strides()[1]),
            1.0,
            par,
        );
    }
}

/// Best GFLOP/s over 5 batches; each batch repeats `run` for >= 40 ms.
fn rate(flops: f64, mut run: impl FnMut()) -> f64 {
    run();
    let start = Instant::now();
    let mut reps = 0usize;
    while start.elapsed().as_secs_f64() < 0.04 {
        run();
        reps += 1;
    }
    let mut best = f64::INFINITY;
    for _ in 0..5 {
        let start = Instant::now();
        for _ in 0..reps {
            run();
        }
        best = best.min(start.elapsed().as_secs_f64() / reps as f64);
    }
    flops / best * 1e-9
}

#[derive(Clone, Copy)]
enum Op {
    N,
    T,
}

fn operand(storage: &Array2<f64>, op: Op) -> ArrayView2<'_, f64> {
    match op {
        Op::N => storage.view(),
        Op::T => storage.t(),
    }
}

fn main() {
    let threads: usize = std::env::var("TB_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or(1);
    let par_n = if threads > 1 { faer::Par::rayon(threads) } else { faer::Par::Seq };
    println!(
        "TB_THREADS={threads} rayon_threads={} backend dgemm",
        rayon::current_num_threads()
    );
    println!(
        "{:<28} {:>8} {:>8} {:>8} {:>8} {:>8} {:>8}",
        "shape (m x n x k, ops)", "mm", "faer1", "faerN", "faerAll", "dgemm", "gemm2"
    );
    let shapes: &[(usize, usize, usize, Op, Op)] = &[
        (330, 330, 330, Op::N, Op::N),
        (330, 330, 330, Op::T, Op::N),
        (330, 330, 330, Op::N, Op::T),
        (792, 792, 792, Op::N, Op::N),
        (792, 792, 792, Op::T, Op::N),
        (792, 792, 792, Op::N, Op::T),
        (2700, 2700, 2700, Op::N, Op::N),
        (2700, 2700, 2700, Op::T, Op::N),
        (300, 300, 16, Op::N, Op::N),
        (300, 300, 16, Op::N, Op::T),
        (300, 16, 300, Op::N, Op::N),
        (16, 300, 300, Op::T, Op::N),
        (300, 300, 10, Op::N, Op::T),
        (792, 792, 16, Op::N, Op::T),
        (64, 64, 64, Op::N, Op::N),
        (32, 32, 32, Op::N, Op::N),
        (128, 128, 128, Op::N, Op::N),
        (400, 400, 400, Op::N, Op::N),
        (500, 500, 500, Op::N, Op::N),
        (600, 600, 600, Op::N, Op::N),
        (1000, 1000, 1000, Op::N, Op::N),
        (2772, 2772, 2772, Op::N, Op::N),
        (2772, 2772, 1500, Op::N, Op::T),
    ];
    for &(m, n, k, opa, opb) in shapes {
        let a_store = match opa {
            Op::N => matrix(m, k, 1),
            Op::T => matrix(k, m, 1),
        };
        let b_store = match opb {
            Op::N => matrix(k, n, 2),
            Op::T => matrix(n, k, 2),
        };
        let a = operand(&a_store, opa);
        let b = operand(&b_store, opb);
        let mut c = Array2::<f64>::zeros((m, n));
        let flops = 2.0 * (m * n * k) as f64;
        let mm = rate(flops, || general_mat_mul(1.0, &a, &b, 0.0, &mut c));
        let f1 = rate(flops, || faer(faer::Par::Seq, a, b, c.view_mut()));
        let fn_ = rate(flops, || faer(par_n, a, b, c.view_mut()));
        let fall = rate(flops, || faer(faer::Par::rayon(0), a, b, c.view_mut()));
        let dg = rate(flops, || blas::gemm_view(1.0, a, b, 0.0, c.view_mut()).unwrap());
        let tra = if matches!(opa, Op::T) { "T" } else { "N" };
        let trb = if matches!(opb, Op::T) { "T" } else { "N" };
        let g2 = rate(flops, || blas::gemm2(&a_store, &b_store, &mut c, 1.0, 0.0, tra, trb).unwrap());
        println!(
            "{:<28} {mm:>8.2} {f1:>8.2} {fn_:>8.2} {fall:>8.2} {dg:>8.2} {g2:>8.2}",
            format!("{m}x{n}x{k} {tra}{trb}")
        );
    }

    // Strided operands: square diagonal blocks of a larger matrix (block AO
    // products), and the lower-triangle Gram product A * A^T.
    for &(big, size) in &[(792usize, 300usize), (2700, 330)] {
        let lhs = matrix(big, big, 3);
        let rhs = matrix(big, big, 4);
        let mut out = Array2::<f64>::zeros((big, big));
        let a = lhs.slice(s![10..10 + size, 10..10 + size]);
        let b = rhs.slice(s![10..10 + size, 10..10 + size]);
        let flops = 2.0 * (size * size * size) as f64;
        let mm = rate(flops, || {
            general_mat_mul(1.0, &a, &b, 0.0, &mut out.slice_mut(s![10..10 + size, 10..10 + size]))
        });
        let f1 = rate(flops, || faer(faer::Par::Seq, a, b, out.slice_mut(s![10..10 + size, 10..10 + size])));
        let fn_ = rate(flops, || faer(par_n, a, b, out.slice_mut(s![10..10 + size, 10..10 + size])));
        let fall = rate(flops, || faer(faer::Par::rayon(0), a, b, out.slice_mut(s![10..10 + size, 10..10 + size])));
        let dg = rate(flops, || {
            blas::gemm_view(1.0, a, b, 0.0, out.slice_mut(s![10..10 + size, 10..10 + size])).unwrap()
        });
        println!(
            "{:<28} {mm:>8.2} {f1:>8.2} {fn_:>8.2} {fall:>8.2} {dg:>8.2} {:>8}",
            format!("{size}^3 strided in {big}"),
            "-"
        );
    }
    for &(n, k) in &[(330usize, 330usize), (792, 792), (792, 16), (2700, 2700)] {
        let a = matrix(n, k, 5);
        let mut c = Array2::<f64>::zeros((n, n));
        let flops = (n * n * k) as f64; // lower half of 2n^2k
        let full = rate(flops, || blas::gemm_view(1.0, a.view(), a.t(), 0.0, c.view_mut()).unwrap());
        let lower = rate(flops, || blas::gemm_lower_into(a.view(), a.t(), c.view_mut()).unwrap());
        println!(
            "{:<28} {:>8} {:>8} {:>8} {:>8} {full:>8.2} {lower:>8.2}",
            format!("lower {n}x{n}x{k} NT"),
            "-",
            "-",
            "-",
            "-"
        );
    }
}
