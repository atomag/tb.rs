//! Prediction-led lifetime benchmark for the g-xTB WebGPU execution path.
//!
//! This is ignored during ordinary tests. A run requires an explicit geometry:
//!
//! ```text
//! TB_GXTB_PIPELINE_BENCH_GEOMETRY=... \
//! cargo test --release --features webgpu --offline \
//!   gxtb_webgpu_lifetime_modes_follow_prediction -- --ignored --nocapture
//! ```

use super::*;
use crate::xtb::calculator::PreparedCalculation;
use crate::xtb::gxtb::scf::{GxtbExecutionPolicy, ScfGxtbScfPolicy};
use mctc::io::{read_structure, CoordinateUnit};
use serde::Serialize;
use std::path::Path;
use std::time::Instant;

#[derive(Debug, Clone, Copy, Serialize)]
#[serde(rename_all = "snake_case")]
enum LifetimeMode {
    CalculatorOnly,
    PersistentRuntimeFreshWavefunction,
    PersistentRuntimeRestart,
    PublicSessionFreshWavefunction,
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

fn benchmark_options() -> AccuracySettings {
    AccuracySettings {
        max_iterations: std::env::var("TB_GXTB_PIPELINE_BENCH_MAX_ITER")
            .ok()
            .and_then(|value| value.parse().ok())
            .unwrap_or(400),
        gxtb_execution: GxtbExecutionPolicy {
            scf: ScfGxtbScfPolicy::WebGpuF32Required,
            ..GxtbExecutionPolicy::default()
        },
        ..AccuracySettings::default()
    }
}

fn repetitions() -> usize {
    std::env::var("TB_GXTB_PIPELINE_BENCH_REPETITIONS")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(3)
        .max(2)
}

fn emit_sample(mode: LifetimeMode, repetition: usize, elapsed: f64, result: &SinglepointResult) {
    let record = LifetimeSample {
        experiment_id: "P1-LIFETIME-001",
        prediction_id: "P1.1/P1.2",
        mode,
        repetition,
        wall_ms: 1.0e3 * elapsed,
        energy: result.energy,
        iterations: result.iterations,
        converged: result.converged,
    };
    eprintln!(
        "OBSERVATION {}",
        serde_json::to_string(&record).expect("serialize lifetime benchmark record")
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
    let options = benchmark_options();
    let repeats = repetitions();

    eprintln!(
        "PREDICTION {{\"experiment_id\":\"P1-LIFETIME-001\",\
         \"prediction_id\":\"P1.1/P1.2\",\
         \"expected\":\"persistent runtime fresh-wavefunction warm samples do not exceed calculator-only warm latency by more than 10%; restart iterations do not exceed fresh iterations; all mode energies agree within 1e-6 Ha\",\
         \"repetitions\":{repeats}}}"
    );

    let mut all: Vec<(LifetimeMode, Vec<LifetimeSample>)> = Vec::new();

    let calculator = XtbCalculator::gxtb(&structure).expect("build calculator-only benchmark");
    let mut calculator_samples = Vec::with_capacity(repeats);
    for repetition in 0..repeats {
        let mut wavefunction = Wavefunction::new(calculator.basis(), &structure)
            .expect("build calculator-only wavefunction");
        let started = Instant::now();
        let result = xtb_singlepoint(&structure, &calculator, &mut wavefunction, options.clone())
            .expect("calculator-only singlepoint");
        let elapsed = started.elapsed().as_secs_f64();
        emit_sample(LifetimeMode::CalculatorOnly, repetition, elapsed, &result);
        calculator_samples.push(LifetimeSample {
            experiment_id: "P1-LIFETIME-001",
            prediction_id: "P1.1/P1.2",
            mode: LifetimeMode::CalculatorOnly,
            repetition,
            wall_ms: 1.0e3 * elapsed,
            energy: result.energy,
            iterations: result.iterations,
            converged: result.converged,
        });
    }
    all.push((LifetimeMode::CalculatorOnly, calculator_samples));

    let calculator = XtbCalculator::gxtb(&structure).expect("build runtime benchmark");
    let mut runtime = SinglepointExecutionRuntime::default();
    let mut runtime_samples = Vec::with_capacity(repeats);
    for repetition in 0..repeats {
        let mut wavefunction = Wavefunction::new(calculator.basis(), &structure)
            .expect("build persistent-runtime fresh wavefunction");
        let started = Instant::now();
        let result = xtb_singlepoint_with_runtime(
            &structure,
            &calculator,
            &mut wavefunction,
            options.clone(),
            &mut runtime,
        )
        .expect("persistent-runtime fresh-wavefunction singlepoint");
        let elapsed = started.elapsed().as_secs_f64();
        emit_sample(
            LifetimeMode::PersistentRuntimeFreshWavefunction,
            repetition,
            elapsed,
            &result,
        );
        runtime_samples.push(LifetimeSample {
            experiment_id: "P1-LIFETIME-001",
            prediction_id: "P1.1/P1.2",
            mode: LifetimeMode::PersistentRuntimeFreshWavefunction,
            repetition,
            wall_ms: 1.0e3 * elapsed,
            energy: result.energy,
            iterations: result.iterations,
            converged: result.converged,
        });
    }
    all.push((
        LifetimeMode::PersistentRuntimeFreshWavefunction,
        runtime_samples,
    ));

    let calculator = XtbCalculator::gxtb(&structure).expect("build restart benchmark");
    let mut runtime = SinglepointExecutionRuntime::default();
    let mut wavefunction = Wavefunction::new(calculator.basis(), &structure)
        .expect("build persistent-runtime restart wavefunction");
    let mut restart_samples = Vec::with_capacity(repeats);
    for repetition in 0..repeats {
        let started = Instant::now();
        let result = xtb_singlepoint_with_runtime(
            &structure,
            &calculator,
            &mut wavefunction,
            options.clone(),
            &mut runtime,
        )
        .expect("persistent-runtime restart singlepoint");
        let elapsed = started.elapsed().as_secs_f64();
        emit_sample(
            LifetimeMode::PersistentRuntimeRestart,
            repetition,
            elapsed,
            &result,
        );
        restart_samples.push(LifetimeSample {
            experiment_id: "P1-LIFETIME-001",
            prediction_id: "P1.1/P1.2",
            mode: LifetimeMode::PersistentRuntimeRestart,
            repetition,
            wall_ms: 1.0e3 * elapsed,
            energy: result.energy,
            iterations: result.iterations,
            converged: result.converged,
        });
    }
    all.push((LifetimeMode::PersistentRuntimeRestart, restart_samples));

    let calculator = XtbCalculator::gxtb(&structure).expect("build public session benchmark");
    let mut session = PreparedCalculation::with_options(calculator, structure.clone(), options)
        .expect("build public persistent session");
    let mut public_samples = Vec::with_capacity(repeats);
    for repetition in 0..repeats {
        let started = Instant::now();
        let result = session
            .run_fresh_wavefunction()
            .expect("public-session fresh-wavefunction singlepoint");
        let elapsed = started.elapsed().as_secs_f64();
        emit_sample(
            LifetimeMode::PublicSessionFreshWavefunction,
            repetition,
            elapsed,
            &result,
        );
        public_samples.push(LifetimeSample {
            experiment_id: "P1-LIFETIME-001",
            prediction_id: "P1.1/P1.2",
            mode: LifetimeMode::PublicSessionFreshWavefunction,
            repetition,
            wall_ms: 1.0e3 * elapsed,
            energy: result.energy,
            iterations: result.iterations,
            converged: result.converged,
        });
    }
    all.push((LifetimeMode::PublicSessionFreshWavefunction, public_samples));

    assert!(
        all.iter()
            .flat_map(|(_, samples)| samples)
            .all(|sample| sample.converged),
        "all lifetime benchmark modes must converge"
    );
    let reference_energy = all[0].1.last().expect("calculator sample").energy;
    let max_energy_delta = all
        .iter()
        .flat_map(|(_, samples)| samples)
        .map(|sample| (sample.energy - reference_energy).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        max_energy_delta <= 1.0e-6,
        "lifetime benchmark modes changed energy by {max_energy_delta:.6e} Ha"
    );

    let calculator_warm = all[0].1.last().expect("calculator warm sample");
    let runtime_warm = all[1].1.last().expect("runtime warm sample");
    assert!(
        runtime_warm.wall_ms <= 1.10 * calculator_warm.wall_ms,
        "persistent runtime fresh-wavefunction latency {:.3} ms exceeded calculator-only latency {:.3} ms by more than 10%",
        runtime_warm.wall_ms,
        calculator_warm.wall_ms,
    );
    let fresh_iterations = runtime_warm.iterations;
    let restart_warm = all[2].1.last().expect("restart warm sample");
    assert!(
        restart_warm.iterations <= fresh_iterations,
        "restart used {} iterations versus {} for a fresh wavefunction",
        restart_warm.iterations,
        fresh_iterations,
    );
    eprintln!(
        "VERDICT {{\"experiment_id\":\"P1-LIFETIME-001\",\"verdict\":\"matched\",\"max_energy_delta_ha\":{max_energy_delta:.16e}}}"
    );
}
