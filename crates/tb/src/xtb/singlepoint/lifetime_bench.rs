//! Prediction-led lifetime benchmark for concrete g-xTB calculation sessions.
//!
//! This is ignored during ordinary tests. A run requires an explicit geometry:
//!
//! ```text
//! TB_GXTB_PIPELINE_BENCH_GEOMETRY=... \
//! cargo test --release --features webgpu --offline \
//!   gxtb_webgpu_lifetime_modes_follow_prediction -- --ignored --nocapture
//! ```

use crate::xtb::EnergyResult;
use crate::xtb::gxtb::scf::{GxtbExecutionPolicy, ScfGxtbScfPolicy};
use crate::xtb::gxtb::Gxtb;
use crate::ScfOptions;
use mctc::io::{read_structure, CoordinateUnit};
use serde::Serialize;
use std::path::Path;
use std::time::Instant;

#[derive(Debug, Clone, Copy, Serialize)]
#[serde(rename_all = "snake_case")]
enum LifetimeMode {
    ColdSession,
    PersistentFreshState,
    PersistentRestart,
}

#[derive(Debug, Serialize)]
struct LifetimeSample {
    experiment_id: &'static str,
    prediction_id: &'static str,
    mode: LifetimeMode,
    repetition: usize,
    wall_ms: f64,
    energy: f64,
    iterations: usize,
    converged: bool,
}

fn execution_policy() -> GxtbExecutionPolicy {
    GxtbExecutionPolicy {
        scf: ScfGxtbScfPolicy::WebGpuF32Required,
        ..GxtbExecutionPolicy::default()
    }
}

fn scf_options() -> ScfOptions {
    ScfOptions {
        max_iterations: std::env::var("TB_GXTB_PIPELINE_BENCH_MAX_ITER")
            .ok()
            .and_then(|value| value.parse().ok())
            .unwrap_or(400),
        ..ScfOptions::default()
    }
}

fn repetitions() -> usize {
    std::env::var("TB_GXTB_PIPELINE_BENCH_REPETITIONS")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(3)
        .max(2)
}

fn sample(
    mode: LifetimeMode,
    repetition: usize,
    elapsed: f64,
    result: &EnergyResult,
) -> LifetimeSample {
    LifetimeSample {
        experiment_id: "P1-LIFETIME-001",
        prediction_id: "P1.1/P1.2",
        mode,
        repetition,
        wall_ms: 1.0e3 * elapsed,
        energy: result.total,
        iterations: result.convergence.iterations,
        converged: result.convergence.converged,
    }
}

fn emit_sample(sample: &LifetimeSample) {
    eprintln!(
        "OBSERVATION {}",
        serde_json::to_string(sample).expect("serialize lifetime benchmark record")
    );
}

#[test]
#[ignore = "requires an explicitly selected WebGPU adapter and maintained geometry"]
fn gxtb_webgpu_lifetime_modes_follow_prediction() {
    let geometry = std::env::var("TB_GXTB_PIPELINE_BENCH_GEOMETRY")
        .expect("set TB_GXTB_PIPELINE_BENCH_GEOMETRY before this experiment");
    let charge: f64 = std::env::var("TB_GXTB_PIPELINE_BENCH_CHARGE")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(0.0);
    let unpaired: usize = std::env::var("TB_GXTB_PIPELINE_BENCH_UNPAIRED")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(0);
    let mut structure = read_structure(Path::new(&geometry), None, CoordinateUnit::Angstrom)
        .unwrap_or_else(|error| panic!("read lifetime benchmark geometry {geometry}: {error}"));
    structure.total_charge = charge;
    structure.num_unpaired = unpaired;
    let options = scf_options();
    let repeats = repetitions();

    eprintln!(
        "PREDICTION {{\"experiment_id\":\"P1-LIFETIME-001\",\
         \"prediction_id\":\"P1.1/P1.2\",\
         \"expected\":\"persistent fresh-state warm samples do not exceed cold-session warm latency by more than 10%; restart iterations do not exceed fresh-state iterations; all mode energies agree within 1e-6 Ha\",\
         \"repetitions\":{repeats}}}"
    );

    let mut all: Vec<(LifetimeMode, Vec<LifetimeSample>)> = Vec::new();

    let mut cold_samples = Vec::with_capacity(repeats);
    for repetition in 0..repeats {
        let started = Instant::now();
        let mut calculation = Gxtb::default()
            .with_execution(execution_policy())
            .with_max_iterations(options.max_iterations)
            .prepare(structure.clone())
            .expect("prepare cold g-xTB session");
        let result = calculation.energy(&options).expect("cold-session energy");
        let record = sample(
            LifetimeMode::ColdSession,
            repetition,
            started.elapsed().as_secs_f64(),
            &result,
        );
        emit_sample(&record);
        cold_samples.push(record);
    }
    all.push((LifetimeMode::ColdSession, cold_samples));

    let mut fresh_session = Gxtb::default()
        .with_execution(execution_policy())
        .with_max_iterations(options.max_iterations)
        .prepare(structure.clone())
        .expect("prepare persistent fresh-state session");
    let mut fresh_samples = Vec::with_capacity(repeats);
    for repetition in 0..repeats {
        fresh_session.reset_state();
        let started = Instant::now();
        let result = fresh_session
            .energy(&options)
            .expect("persistent fresh-state energy");
        let record = sample(
            LifetimeMode::PersistentFreshState,
            repetition,
            started.elapsed().as_secs_f64(),
            &result,
        );
        emit_sample(&record);
        fresh_samples.push(record);
    }
    all.push((LifetimeMode::PersistentFreshState, fresh_samples));

    let mut restart_session = Gxtb::default()
        .with_execution(execution_policy())
        .with_max_iterations(options.max_iterations)
        .prepare(structure)
        .expect("prepare persistent restart session");
    let mut restart_samples = Vec::with_capacity(repeats);
    for repetition in 0..repeats {
        let started = Instant::now();
        let result = restart_session
            .energy(&options)
            .expect("persistent restart energy");
        let record = sample(
            LifetimeMode::PersistentRestart,
            repetition,
            started.elapsed().as_secs_f64(),
            &result,
        );
        emit_sample(&record);
        restart_samples.push(record);
    }
    all.push((LifetimeMode::PersistentRestart, restart_samples));

    assert!(
        all.iter()
            .flat_map(|(_, samples)| samples)
            .all(|sample| sample.converged),
        "all lifetime benchmark modes must converge"
    );
    let reference_energy = all[0].1.last().expect("cold sample").energy;
    let max_energy_delta = all
        .iter()
        .flat_map(|(_, samples)| samples)
        .map(|sample| (sample.energy - reference_energy).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        max_energy_delta <= 1.0e-6,
        "lifetime benchmark modes changed energy by {max_energy_delta:.6e} Ha"
    );

    let cold_warm = all[0].1.last().expect("cold warm sample");
    let fresh_warm = all[1].1.last().expect("fresh warm sample");
    assert!(
        fresh_warm.wall_ms <= 1.10 * cold_warm.wall_ms,
        "persistent fresh-state latency {:.3} ms exceeded cold-session latency {:.3} ms by more than 10%",
        fresh_warm.wall_ms,
        cold_warm.wall_ms,
    );
    let restart_warm = all[2].1.last().expect("restart warm sample");
    assert!(
        restart_warm.iterations <= fresh_warm.iterations,
        "restart used {} iterations versus {} for a fresh state",
        restart_warm.iterations,
        fresh_warm.iterations,
    );
    eprintln!(
        "VERDICT {{\"experiment_id\":\"P1-LIFETIME-001\",\"verdict\":\"matched\",\"max_energy_delta_ha\":{max_energy_delta:.16e}}}"
    );
}
