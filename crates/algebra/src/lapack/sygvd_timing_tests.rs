//! Per-call timing of the prepared SYGVD overlap preparation and
//! occupied-vector solve. Ignored by default; run with
//!
//! ```text
//! SYGVD_TIMING_DIR=<dir with F_<n>_*.bin and S_<n>_*.bin> SYGVD_TIMING_NOCC_792=444 \
//!   cargo test --release --offline -p algebra --lib sygvd_occupied_timing -- --ignored --nocapture
//! ```
//!
//! Each `.bin` file holds an `n x n` row-major little-endian `f64` matrix.
//! Without a directory, `SYGVD_TIMING_SIZES=792,2772` times synthetic pencils
//! (a Kac-Murdock-Szego overlap and a random symmetric Fock matrix); the
//! reduction to tridiagonal form, which dominates, costs the same for them.

use super::*;
use crate::timing::Timer;
use std::path::Path;

fn read_matrix(path: &Path) -> Array2<Real> {
    let bytes = std::fs::read(path).expect("matrix file");
    let values = bytes
        .chunks_exact(8)
        .map(|chunk| Real::from_le_bytes(chunk.try_into().unwrap()))
        .collect::<Vec<_>>();
    let n = (values.len() as f64).sqrt() as usize;
    assert_eq!(n * n, values.len(), "{path:?} is not square");
    Array2::from_shape_vec((n, n), values).unwrap()
}

fn find(dir: &Path, prefix: &str) -> Vec<std::path::PathBuf> {
    let mut paths = std::fs::read_dir(dir)
        .unwrap()
        .filter_map(|entry| entry.ok().map(|entry| entry.path()))
        .filter(|path| {
            path.file_name()
                .and_then(|name| name.to_str())
                .is_some_and(|name| name.starts_with(prefix) && name.ends_with(".bin"))
        })
        .collect::<Vec<_>>();
    paths.sort();
    paths
}

fn synthetic_pencil(n: usize) -> (Array2<Real>, Array2<Real>) {
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    let raw = Array2::from_shape_fn((n, n), |_| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 11) as Real / (1u64 << 53) as Real - 0.5
    });
    let mut fock = &raw + &raw.t();
    for i in 0..n {
        fock[[i, i]] += 4.0 * i as Real / n as Real;
    }
    let overlap = Array2::from_shape_fn((n, n), |(i, j)| 0.6_f64.powi(i.abs_diff(j) as i32));
    (fock, overlap)
}

fn timing_pencils() -> Vec<(String, Array2<Real>, Array2<Real>)> {
    if let Some(dir) = std::env::var_os("SYGVD_TIMING_DIR") {
        let dir = Path::new(&dir);
        return find(dir, "F_")
            .into_iter()
            .map(|f_path| {
                let name = f_path.file_name().unwrap().to_str().unwrap().to_string();
                let n: usize = name.split('_').nth(1).unwrap().parse().unwrap();
                let s_path = find(dir, &format!("S_{n}_"))
                    .into_iter()
                    .next()
                    .expect("matching overlap");
                (name, read_matrix(&f_path), read_matrix(&s_path))
            })
            .collect();
    }
    std::env::var("SYGVD_TIMING_SIZES")
        .unwrap_or_default()
        .split(',')
        .filter_map(|size| size.trim().parse::<usize>().ok())
        .map(|n| {
            let (fock, overlap) = synthetic_pencil(n);
            (format!("synthetic_{n}"), fock, overlap)
        })
        .collect()
}

#[test]
#[ignore = "timing harness; needs SYGVD_TIMING_DIR or SYGVD_TIMING_SIZES"]
fn sygvd_occupied_timing() {
    let reps: usize = std::env::var("SYGVD_TIMING_REPS")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(3);
    for (name, fock, overlap) in timing_pencils() {
        let n = fock.nrows();
        let nocc: usize = std::env::var(format!("SYGVD_TIMING_NOCC_{n}"))
            .ok()
            .and_then(|value| value.parse().ok())
            .unwrap_or(n * 37 / 66);

        let mut solver = SygvdSolver::new(n).unwrap();
        let mut prepare_ms = f64::INFINITY;
        for _ in 0..reps {
            let started = Timer::start();
            solver.prepare_overlap(&overlap).unwrap();
            prepare_ms = prepare_ms.min(started.elapsed_ms());
        }

        // Reference: full eigensystem.
        let mut full = fock.clone();
        let mut full_values = Array1::zeros(n);
        solver
            .solve_values_into_prepared_in_place(&mut full, &mut full_values)
            .unwrap();
        let reference_density = full
            .slice(s![.., ..nocc])
            .dot(&full.slice(s![.., ..nocc]).t());

        let mut best = f64::INFINITY;
        let mut limited = fock.clone();
        let mut values = Array1::zeros(n);
        for _ in 0..reps {
            limited.assign(&fock);
            let started = Timer::start();
            solver
                .solve_values_up_to_prepared_in_place(&mut limited, &mut values, nocc)
                .unwrap();
            best = best.min(started.elapsed_ms());
        }

        let occupied = limited.slice(s![.., ..nocc]);
        let density = occupied.dot(&occupied.t());
        let density_error = (&density - &reference_density)
            .iter()
            .fold(0.0_f64, |acc, value| acc.max(value.abs()));
        let value_error = (&values - &full_values)
            .iter()
            .fold(0.0_f64, |acc, value| acc.max(value.abs()));
        // C^T S C = I and F C = S C E over the occupied block.
        let sc = overlap.dot(&occupied);
        let gram = occupied.t().dot(&sc);
        let orthogonality = (&gram - &Array2::<Real>::eye(nocc))
            .iter()
            .fold(0.0_f64, |acc, value| acc.max(value.abs()));
        let mut residual = fock.dot(&occupied);
        for (col, mut column) in residual.columns_mut().into_iter().enumerate() {
            column.scaled_add(-values[col], &sc.column(col));
        }
        let residual = residual
            .iter()
            .fold(0.0_f64, |acc, value| acc.max(value.abs()));
        eprintln!(
            "SYGVD_TIMING n={n} nocc={nocc} prepare_ms={prepare_ms:.2} best_ms={best:.2} \
             max|dP|={density_error:.2e} max|dE|={value_error:.2e} orth={orthogonality:.2e} \
             resid={residual:.2e} file={name}"
        );
    }
}
