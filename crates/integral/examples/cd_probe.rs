//! Pivoted-Cholesky probe for the AO-pair ERI supermatrix.
//!
//! Measures, per molecule and per stopping criterion `δ`, the rank `r`, the
//! ratio `r/nao`, the `f64` bytes of the Cholesky factor `L`, and the one-time
//! build time. It times replay (`z = Lᵀ x`, `y = L z`) against the direct
//! screened contraction.
//!
//! ```text
//! cargo run --release --example cd_probe                  # benzene + caffeine
//! cargo run --release --example cd_probe benzene          # one molecule
//! cargo run --release --example cd_probe caffeine
//! cargo run --release --example cd_probe caffeine --delta 1e-10 --no-span
//! ```
//!
//! The basis is def2-SVP (contractions from the Basis Set Exchange data shipped
//! with qc.rs), each contraction rescaled to unit self-overlap exactly as the
//! qc.rs BSE loader does.

#[path = "cd_probe_fixtures.rs"]
mod fixtures;

use std::time::Instant;

use integral::{Basis, CholeskyEriOptions, EriBuilder, Shell};

const BOHR_PER_ANGSTROM: f64 = 1.0 / 0.529_177_210_903;
const SCREEN_TAU: f64 = 1e-12;
const REPLAY_REPS: usize = 5;

fn main() {
    let mut molecules: Vec<String> = Vec::new();
    let mut deltas: Vec<f64> = Vec::new();
    let mut with_span_sweep = true;
    let mut arguments = std::env::args().skip(1);
    while let Some(argument) = arguments.next() {
        match argument.as_str() {
            "--no-span" => with_span_sweep = false,
            "--delta" => {
                let value = arguments.next().expect("--delta needs a value");
                deltas.push(value.parse().expect("--delta value must be a float"));
            }
            other => molecules.push(other.to_string()),
        }
    }
    if deltas.is_empty() {
        deltas = vec![1e-8, 1e-10, 1e-12];
    }
    if molecules.is_empty() {
        molecules = vec!["benzene".into(), "caffeine".into()];
    }

    let threads = std::thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .unwrap_or(1);
    println!("# pivoted-Cholesky ERI probe — def2-SVP, f64, {threads} threads");

    for molecule in &molecules {
        let geometry = match molecule.as_str() {
            "benzene" => fixtures::BENZENE,
            "caffeine" => fixtures::CAFFEINE,
            other => {
                eprintln!("unknown molecule `{other}` (expected benzene or caffeine)");
                std::process::exit(2);
            }
        };
        probe(molecule, geometry, threads, &deltas, with_span_sweep);
    }
}

fn probe(
    label: &str,
    geometry: &[(&str, [f64; 3])],
    threads: usize,
    deltas: &[f64],
    with_span_sweep: bool,
) {
    let basis = build_basis(geometry);
    let nao = basis.nao();
    let n_pair = nao * (nao + 1) / 2;
    let bounds = basis.schwarz_bounds();
    let builder = EriBuilder::new(&basis);

    println!();
    println!(
        "## {label}: {} atoms, {} shells, nao = {nao}, n_pair = {n_pair}",
        geometry.len(),
        basis.shells().len()
    );

    // A physically-shaped, symmetric test density: a normalized Gaussian-decay
    // model built from the overlap matrix, so the replay contracts something
    // with realistic magnitudes rather than random noise.
    let density = model_density(&basis);

    // --- reference: fully direct screened contraction ----------------------
    let direct_start = Instant::now();
    let (direct_j, direct_stats) = builder
        .contract_coulomb_screened(&density, &bounds, SCREEN_TAU)
        .expect("direct screened Coulomb");
    let direct_seconds = direct_start.elapsed().as_secs_f64();
    println!(
        "direct screened replay: {direct_seconds:.3} s  (skipped {:.1}% of shell-pair products, tau = {SCREEN_TAU:e})",
        100.0 * direct_stats.skipped_fraction()
    );

    println!();
    println!(
        "{:>8}  {:>7}  {:>7}  {:>11}  {:>9}  {:>9}  {:>9}  {:>9}  {:>10}  {:>11}",
        "delta",
        "rank",
        "r/nao",
        "L bytes",
        "build s",
        "select s",
        "gather s",
        "solve s",
        "replay s",
        "|dJ|_inf"
    );

    for &delta in deltas {
        // The reference is the direct build screened at SCREEN_TAU, so the
        // published certificate has to be widened to delta + SCREEN_TAU. The
        // previous probe compared a delta + tau_CD bound against a
        // differently-screened reference.
        let options = CholeskyEriOptions::new(delta)
            .threads(threads)
            .reference_screen_tau(SCREEN_TAU);
        let factor = match builder.cholesky_decompose(&bounds, &options) {
            Ok(factor) => factor,
            Err(error) => {
                println!("{delta:>8.0e}  failed: {error}");
                continue;
            }
        };
        let stats = factor.stats();

        let packed = factor.pack_density(&density).expect("packed density");
        // Warm, then time.
        let _ = factor.contract_packed(&packed, threads).expect("replay");
        let replay_start = Instant::now();
        for _ in 0..REPLAY_REPS {
            let _ = factor.contract_packed(&packed, threads).expect("replay");
        }
        let replay_seconds = replay_start.elapsed().as_secs_f64() / REPLAY_REPS as f64;

        let cd_j = factor
            .contract_coulomb(&density, threads)
            .expect("Cholesky Coulomb");
        let deviation = max_abs_deviation(&cd_j, &direct_j);
        let bound = factor
            .coulomb_error_bound(&packed)
            .expect("certified factor publishes a bound");

        println!(
            "{delta:>8.0e}  {:>7}  {:>7.2}  {:>11}  {:>9.3}  {:>9.3}  {:>9.3}  {:>9.3}  {:>10.4}  {deviation:>11.3e}",
            stats.rank,
            stats.rank_over_nao(),
            stats.storage_bytes(),
            stats.total_seconds,
            stats.selection_seconds,
            stats.projection_seconds,
            stats.solve_seconds,
            replay_seconds,
        );
        println!(
            "{:>8}  residual diag {:.3e} <= delta, analytic bound |dJ|_inf <= {bound:.3e}, \
             quartets select {} / gather {} in {} blocks, L = {:.3} GiB",
            "",
            stats.max_residual_diagonal,
            stats.selection_quartets,
            stats.projection_quartets,
            stats.selection_blocks,
            stats.storage_bytes() as f64 / (1024.0 * 1024.0 * 1024.0),
        );
        assert!(
            deviation <= bound,
            "{label} delta {delta:e}: |dJ|_inf = {deviation:e} exceeded the analytic bound {bound:e}"
        );

        drop(factor);
    }

    if !with_span_sweep {
        return;
    }
    // A span sweep at the middle threshold, to separate the blocked-pivot
    // heuristic from the decomposition itself.
    println!();
    println!("span sweep at delta = 1e-10 (span = 1 is strict greedy pivoting):");
    for &span in &[1.0_f64, 1e-1, 1e-2, 1e-4] {
        let options = CholeskyEriOptions::new(1e-10).threads(threads).span(span);
        match builder.cholesky_decompose(&bounds, &options) {
            Ok(factor) => {
                let stats = factor.stats();
                println!(
                    "  span {span:>7.0e}: rank {:>6}  r/nao {:>6.2}  blocks {:>6}  \
                     quartets {:>10}  build {:>8.3} s",
                    stats.rank,
                    stats.rank_over_nao(),
                    stats.selection_blocks,
                    stats.selection_quartets + stats.projection_quartets,
                    stats.total_seconds
                );
            }
            Err(error) => println!("  span {span:>7.0e}: failed: {error}"),
        }
    }
}

/// def2-SVP basis for a geometry given in angstrom, with each contraction
/// rescaled to unit self-overlap (the qc.rs BSE loader's convention).
fn build_basis(geometry: &[(&str, [f64; 3])]) -> Basis {
    let mut shells = Vec::new();
    for &(symbol, position) in geometry {
        let center = [
            position[0] * BOHR_PER_ANGSTROM,
            position[1] * BOHR_PER_ANGSTROM,
            position[2] * BOHR_PER_ANGSTROM,
        ];
        let element = match symbol {
            "H" => fixtures::DEF2_SVP_H,
            "C" => fixtures::DEF2_SVP_C,
            "N" => fixtures::DEF2_SVP_N,
            "O" => fixtures::DEF2_SVP_O,
            other => panic!("no def2-SVP data for element {other}"),
        };
        for &(l, spherical, exponents, coefficients) in element {
            let normalized = normalize(l, spherical, exponents, coefficients);
            let shell = if spherical {
                Shell::new_spherical(l, center, exponents.to_vec(), normalized)
            } else {
                Shell::new(l, center, exponents.to_vec(), normalized)
            }
            .expect("def2-SVP shell");
            shells.push(shell);
        }
    }
    Basis::new(shells)
}

fn normalize(l: usize, spherical: bool, exponents: &[f64], coefficients: &[f64]) -> Vec<f64> {
    let probe = if spherical {
        Shell::new_spherical(l, [0.0; 3], exponents.to_vec(), coefficients.to_vec())
    } else {
        Shell::new(l, [0.0; 3], exponents.to_vec(), coefficients.to_vec())
    }
    .expect("normalization shell");
    let overlap = Basis::new(vec![probe]).overlap();
    let scale = 1.0 / overlap[0].sqrt();
    coefficients.iter().map(|value| value * scale).collect()
}

/// A symmetric, physically-scaled model density built from the overlap matrix
/// as `D = S · nao / tr(S)`.
///
/// Note what this does and does not give: `tr(D S) = nao · tr(S²) / tr(S)`, not
/// `nao`. The scaling only fixes the overall magnitude so the replay contracts
/// something with realistic size rather than random noise; it is not a
/// normalized density and no electron count should be read off it.
fn model_density(basis: &Basis) -> Vec<f64> {
    let overlap = basis.overlap();
    let nao = basis.nao();
    let trace: f64 = (0..nao).map(|mu| overlap[mu * nao + mu]).sum();
    let scale = nao as f64 / trace;
    overlap.iter().map(|value| value * scale).collect()
}

fn max_abs_deviation(left: &[f64], right: &[f64]) -> f64 {
    left.iter()
        .zip(right)
        .map(|(&a, &b)| (a - b).abs())
        .fold(0.0_f64, f64::max)
}
