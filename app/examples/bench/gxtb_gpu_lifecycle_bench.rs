use std::path::{Path, PathBuf};
use std::time::Instant;
use tb::xtb::gxtb;

use anyhow::{bail, Context, Result};
use mctc::env::Real;
use mctc::io::{read_structure, CoordinateUnit, Structure};
use serde_json::json;
use tb::scf::ScfEigensolver;

use tb::xtb::gxtb::ResponseLevel;
use tb::xtb::{EnergyResult, Gxtb, ScfOptions, StateReuse};

#[derive(Debug, Clone, Copy)]
enum Mode {
    FreshSession,
    PersistentRuntimeFreshState,
    PersistentRuntimeRestart,
    DeviceRestart,
    GeometryUpdate,
}

#[derive(Debug, Clone, Copy)]
enum PipelinePolicy {
    Cpu,
    WebGpuBridge,
    Fused,
    Overlap,
    Pipeline,
    Resident,
    Crossover,
}

impl PipelinePolicy {
    fn parse(value: &str) -> Result<Self> {
        match value {
            "cpu" => Ok(Self::Cpu),
            "bridge" => Ok(Self::WebGpuBridge),
            "fused" => Ok(Self::Fused),
            "overlap" => Ok(Self::Overlap),
            "pipeline" => Ok(Self::Pipeline),
            "resident" => Ok(Self::Resident),
            "crossover" => Ok(Self::Crossover),
            _ => bail!(
                "unknown SCF policy {value:?}; expected cpu, bridge, fused, overlap, pipeline, resident, or crossover"
            ),
        }
    }

    const fn label(self) -> &'static str {
        match self {
            Self::Cpu => "cpu_f64",
            Self::WebGpuBridge => "webgpu_bridge",
            Self::Fused => "fused_hybrid",
            Self::Overlap => "fused_hybrid_overlap",
            Self::Pipeline => "generation_pipeline",
            Self::Resident => "resident_scf",
            Self::Crossover => "measured_crossover",
        }
    }

    const fn one_electron_policy(self) -> gxtb::scf::OneElectronPolicy {
        match self {
            Self::Cpu => gxtb::scf::OneElectronPolicy::CpuF64,
            Self::WebGpuBridge | Self::Fused | Self::Overlap | Self::Pipeline | Self::Resident => {
                gxtb::scf::OneElectronPolicy::WebGpuF32Required
            }
            Self::Crossover => gxtb::scf::OneElectronPolicy::MeasuredCrossover,
        }
    }

    const fn scf_policy(self) -> gxtb::scf::IterationPolicy {
        match self {
            Self::Cpu => gxtb::scf::IterationPolicy::CpuF64,
            Self::WebGpuBridge => gxtb::scf::IterationPolicy::WebGpuF32Required,
            Self::Fused => gxtb::scf::IterationPolicy::WebGpuF32FusedHybridRequired,
            Self::Overlap => gxtb::scf::IterationPolicy::WebGpuF32FusedHybridOverlapRequired,
            Self::Pipeline => gxtb::scf::IterationPolicy::WebGpuF32GenerationPipelineRequired,
            Self::Resident => gxtb::scf::IterationPolicy::WebGpuF32ResidentScfRequired,
            Self::Crossover => gxtb::scf::IterationPolicy::MeasuredCrossover,
        }
    }
}

impl Mode {
    fn parse(value: &str) -> Result<Self> {
        match value {
            "fresh-session" => Ok(Self::FreshSession),
            "runtime-fresh" => Ok(Self::PersistentRuntimeFreshState),
            "runtime-restart" => Ok(Self::PersistentRuntimeRestart),
            "device-restart" => Ok(Self::DeviceRestart),
            "geometry-update" => Ok(Self::GeometryUpdate),
            _ => bail!(
                "unknown mode {value:?}; expected fresh-session, runtime-fresh, runtime-restart, device-restart, or geometry-update"
            ),
        }
    }

    const fn label(self) -> &'static str {
        match self {
            Self::FreshSession => "fresh_session",
            Self::PersistentRuntimeFreshState => "persistent_runtime_fresh_state",
            Self::PersistentRuntimeRestart => "persistent_runtime_restart",
            Self::DeviceRestart => "persistent_device_restart",
            Self::GeometryUpdate => "persistent_runtime_geometry_update_restart",
        }
    }
}

fn main() {
    if let Err(error) = run() {
        eprintln!("Error: {error:#}");
        std::process::exit(1);
    }
}

fn run() -> Result<()> {
    let args = std::env::args().collect::<Vec<_>>();
    if args.len() < 3 {
        bail!(
            "usage: {} <fresh-session|runtime-fresh|runtime-restart|device-restart|geometry-update> <geometry> [charge=0] [unpaired=0] [repeats=5] [geometry-delta-bohr=0.002] [cpu|bridge|fused|overlap|pipeline|resident|crossover] [max-iterations=250]",
            args.first()
                .map(String::as_str)
                .unwrap_or("gxtb-gpu-lifecycle-bench")
        );
    }
    let mode = Mode::parse(&args[1])?;
    let path = PathBuf::from(&args[2]);
    let charge = parse_or(&args, 3, 0.0_f64)?;
    let unpaired = parse_or(&args, 4, 0_usize)?;
    let repeats = parse_or(&args, 5, 5_usize)?;
    let geometry_delta = parse_or(&args, 6, 0.002_f64)?;
    let pipeline = args
        .get(7)
        .map(String::as_str)
        .map(PipelinePolicy::parse)
        .transpose()?
        .unwrap_or(PipelinePolicy::WebGpuBridge);
    if repeats == 0 {
        bail!("repeats must be positive");
    }

    let mut structure = read_structure(&path, None, coordinate_unit(&path))
        .with_context(|| format!("read geometry {}", path.display()))?;
    structure.total_charge = charge as Real;
    structure.num_unpaired = unpaired;
    let options = ScfOptions {
        eigensolver: benchmark_eigensolver(),
        max_iterations: parse_or(&args, 8, ScfOptions::default().max_iterations)?,
        ..ScfOptions::default()
    };

    println!(
        "{}",
        json!({
            "record": "prediction",
            "experiment_id": "P1",
            "mode": mode.label(),
            "pipeline": pipeline.label(),
            "max_iterations": options.max_iterations,
            "response_level": "energy",
            "mechanism": "concrete fresh/persistent sessions, explicit state restart and geometry replacement",
            "restart_restore_included_in_wall_ms": false,
            "first_observation_includes_device_initialization": matches!(mode, Mode::FreshSession),
            "gpu_byte_boundary": "API payloads; excludes physical bus traffic and private driver/wgpu staging allocations",
            "rss_boundary": "process peak RSS measured externally; not a per-operation allocation delta",
            "expected": {
                "device_requests_after_first_persistent_run": 0,
                "pipeline_compilations_after_warmup": 0,
                "fresh_state_repeat_outputs_identical": true,
                "restart_cycles": "measured under unchanged energy and density convergence thresholds"
            }
        })
    );

    match mode {
        Mode::FreshSession => run_fresh_sessions(&structure, options, repeats, pipeline),
        Mode::PersistentRuntimeFreshState => {
            run_persistent_fresh(&structure, options, repeats, pipeline)
        }
        Mode::PersistentRuntimeRestart | Mode::DeviceRestart => {
            run_persistent_restart(&structure, options, repeats, pipeline, mode)
        }
        Mode::GeometryUpdate => {
            run_geometry_updates(&structure, options, repeats, geometry_delta, pipeline)
        }
    }
}

fn benchmark_eigensolver() -> ScfEigensolver {
    match std::env::var("TB_GXTB_BENCH_EIGENSOLVER").as_deref() {
        Ok("sygvr") => ScfEigensolver::Sygvr,
        Ok("sygvd") | Err(_) => ScfEigensolver::Sygvd,
        Ok(value) => panic!("TB_GXTB_BENCH_EIGENSOLVER must be sygvd or sygvr, got {value:?}"),
    }
}

fn method(pipeline: PipelinePolicy) -> Gxtb {
    // Every mode measures energy; both backends request the same capability.
    Gxtb::default()
        .with_response_level(ResponseLevel::Energy)
        .with_execution(gxtb::scf::ExecutionPolicy {
            one_electron: pipeline.one_electron_policy(),
            scf: pipeline.scf_policy(),
        })
}

fn run_fresh_sessions(
    structure: &Structure,
    options: ScfOptions,
    repeats: usize,
    pipeline: PipelinePolicy,
) -> Result<()> {
    for repetition in 0..repeats {
        let started = Instant::now();
        let mut calculation = method(pipeline).prepare(structure.clone())?;
        let result = calculation.energy(&options)?;
        emit_observation(
            Mode::FreshSession,
            repetition,
            started.elapsed().as_secs_f64() * 1.0e3,
            &result,
            pipeline,
            false,
            calculation.gpu_telemetry(),
        );
    }
    Ok(())
}

fn run_persistent_fresh(
    structure: &Structure,
    options: ScfOptions,
    repeats: usize,
    pipeline: PipelinePolicy,
) -> Result<()> {
    let mut calculation = method(pipeline).prepare(structure.clone())?;
    for repetition in 0..repeats {
        let before = calculation.gpu_telemetry().unwrap_or_default();
        let started = Instant::now();
        calculation.reset_state();
        let result = calculation.energy(&options)?;
        emit_observation(
            Mode::PersistentRuntimeFreshState,
            repetition,
            started.elapsed().as_secs_f64() * 1.0e3,
            &result,
            pipeline,
            false,
            calculation
                .gpu_telemetry()
                .map(|after| after.delta_since(before)),
        );
    }
    Ok(())
}

fn run_persistent_restart(
    structure: &Structure,
    options: ScfOptions,
    repeats: usize,
    pipeline: PipelinePolicy,
    mode: Mode,
) -> Result<()> {
    let mut calculation = method(pipeline).prepare(structure.clone())?;
    let started = Instant::now();
    let first = calculation.energy(&options)?;
    emit_observation(
        mode,
        0,
        started.elapsed().as_secs_f64() * 1.0e3,
        &first,
        pipeline,
        false,
        calculation.gpu_telemetry(),
    );
    let frozen_restart = if matches!(mode, Mode::PersistentRuntimeRestart) {
        Some(
            calculation
                .state()?
                .expect("accepted state after warmup")
                .clone(),
        )
    } else {
        None
    };
    for repetition in 1..repeats {
        if let Some(state) = &frozen_restart {
            calculation.replace_state(state.clone())?;
        }
        let before = calculation.gpu_telemetry().unwrap_or_default();
        let started = Instant::now();
        let result = calculation.energy(&options)?;
        emit_observation(
            mode,
            repetition,
            started.elapsed().as_secs_f64() * 1.0e3,
            &result,
            pipeline,
            true,
            calculation
                .gpu_telemetry()
                .map(|after| after.delta_since(before)),
        );
    }
    audit_final_canonical_state(&calculation, &options)?;
    Ok(())
}

fn run_geometry_updates(
    structure: &Structure,
    options: ScfOptions,
    repeats: usize,
    geometry_delta: Real,
    pipeline: PipelinePolicy,
) -> Result<()> {
    if structure.natoms == 0 {
        bail!("geometry update benchmark requires at least one atom");
    }
    let mut calculation = method(pipeline).prepare(structure.clone())?;
    let warmup_started = Instant::now();
    let warmup = calculation.energy(&options)?;
    emit_observation(
        Mode::GeometryUpdate,
        0,
        warmup_started.elapsed().as_secs_f64() * 1.0e3,
        &warmup,
        pipeline,
        false,
        calculation.gpu_telemetry(),
    );

    for repetition in 0..repeats {
        let mut geometry = structure.clone();
        geometry.positions[0].x += geometry_delta * (repetition + 1) as Real;
        let before = calculation.gpu_telemetry().unwrap_or_default();
        let started = Instant::now();
        calculation.replace_structure(geometry, StateReuse::Preserve)?;
        let result = calculation.energy(&options)?;
        emit_observation(
            Mode::GeometryUpdate,
            repetition + 1,
            started.elapsed().as_secs_f64() * 1.0e3,
            &result,
            pipeline,
            true,
            calculation
                .gpu_telemetry()
                .map(|after| after.delta_since(before)),
        );
    }
    audit_final_canonical_state(&calculation, &options)?;
    Ok(())
}

/// Opt-in verification runs only after the complete energy-only trajectory.
/// A separate CPU preparation rebuilds F[P] and S in f64. The preceding
/// observations can be matched exactly against a run with this flag absent.
fn audit_final_canonical_state(
    calculation: &tb::xtb::GxtbCalculation,
    options: &ScfOptions,
) -> Result<()> {
    if std::env::var_os("TB_DEBUG_CANONICAL_FINAL_STATE").is_none() {
        return Ok(());
    }
    let before = calculation.gpu_telemetry().unwrap_or_default();
    let started = Instant::now();
    let state = calculation
        .state()?
        .context("canonical audit requires an accepted state")?;
    let materialize_ms = started.elapsed().as_secs_f64() * 1e3;
    let after = calculation.gpu_telemetry().unwrap_or_default();
    let repeat_before = calculation.gpu_telemetry().unwrap_or_default();
    let again = calculation
        .state()?
        .context("cached canonical state disappeared")?;
    let repeat_after = calculation.gpu_telemetry().unwrap_or_default();
    anyhow::ensure!(
        std::ptr::eq(state, again),
        "state materialization must be cached"
    );
    anyhow::ensure!(state.nspin == 1, "canonical trajectory audit is restricted");
    let reference = method(PipelinePolicy::Cpu).prepare(calculation.structure().clone())?;
    let matrices = reference
        .fixed_density_full_ledger_from_density(state.density[0].view(), options)?
        .matrices;
    let focks = matrices
        .hamiltonian
        .context("CPU fixed-density Fock missing")?;
    let c = &state.coeff[0];
    let p = &state.density[0];
    let n = c.ncols();
    // Certify orthogonality against the actual solver input S. The independently
    // generated f64 integral overlap is a separate cross-input diagnostic.
    let overlap = calculation.overlap()?;
    let sc = overlap.dot(c);
    let reference_metric = c.t().dot(&matrices.overlap.dot(c)) - ndarray::Array2::<f64>::eye(n);
    let fc = focks[0].dot(c);
    let metric = c.t().dot(&sc) - ndarray::Array2::<f64>::eye(n);
    let residual = &fc - &(&sc * &state.emo[0]);
    anyhow::ensure!(
        (state.nel[0] - state.nel[0].round()).abs() < 1e-8,
        "audit requires integer occupation"
    );
    let occupied = state.nel[0].round() as usize;
    let co = c.slice(ndarray::s![.., ..occupied]);
    let projector = 2.0 * co.dot(&co.t()) - p;
    let max_abs = |a: &ndarray::Array2<f64>| a.iter().map(|x| x.abs()).fold(0.0_f64, f64::max);
    let raw_residual = max_abs(&residual);
    let metric_error = max_abs(&metric);
    let projector_error = max_abs(&projector);
    let electrons = p
        .iter()
        .zip(overlap.t().iter())
        .map(|(&p, &s)| p * s)
        .sum::<f64>();
    let electron_error = (electrons - state.nel.iter().sum::<f64>()).abs();
    let finite = c
        .iter()
        .chain(p.iter())
        .chain(state.emo[0].iter())
        .chain(residual.iter())
        .chain(metric.iter())
        .chain(projector.iter())
        .all(|v| v.is_finite());
    let sorted = state.emo[0].windows(2).into_iter().all(|w| w[0] <= w[1]);
    let transfer = after.delta_since(before);
    let repeated = repeat_after.delta_since(repeat_before);
    let passed = finite
        && sorted
        && raw_residual <= 2e-5
        && metric_error <= 2e-6
        && projector_error <= 2e-6
        && electron_error <= 5e-5
        && repeated.readback_bytes == 0;
    println!(
        "{}",
        json!({"record":"canonical_final_audit","n":n,"passed":passed,
        "raw_residual":raw_residual,"metric_error":metric_error,"projector_error":projector_error,
        "electron_error":electron_error,"finite":finite,"sorted":sorted,"materialize_ms":materialize_ms,
        "alpha_electrons":state.nel[0],"occupied_columns":occupied,
        "independent_integral_metric_error":max_abs(&reference_metric),
        "materialize_buffer_bytes":transfer.buffer_bytes,"materialize_readback_bytes":transfer.readback_bytes,
        "repeated_readback_bytes":repeated.readback_bytes})
    );
    anyhow::ensure!(
        passed,
        "exact-trajectory canonical publication failed independent f64 verification"
    );
    Ok(())
}

fn emit_observation(
    mode: Mode,
    repetition: usize,
    wall_ms: f64,
    result: &EnergyResult,
    pipeline: PipelinePolicy,
    restart: bool,
    telemetry: Option<tb::WebGpuTelemetrySnapshot>,
) {
    let gpu = telemetry.map(|t| {
        json!({
            "device_requests": t.device_requests,
            "device_initialization_ms": t.device_initialization_ns as f64 * 1.0e-6,
            "pipeline_compilations": t.pipeline_compilations,
            "buffer_allocations": t.buffer_allocations,
            "buffer_bytes": t.buffer_bytes,
            "initialization_calls": t.initialization_calls,
            "initialization_bytes": t.initialization_bytes,
            "upload_calls": t.upload_calls,
            "upload_bytes": t.upload_bytes,
            "host_write_bytes": t.initialization_bytes.saturating_add(t.upload_bytes),
            "readback_calls": t.readback_calls,
            "readback_bytes": t.readback_bytes,
            "submissions": t.submissions,
            "dispatches": t.dispatches,
            "hard_waits": t.hard_waits,
            "staging_allocations": t.staging_allocations,
            "staging_reuses": t.staging_reuses,
            "staging_bytes": t.staging_bytes,
            "encode_ms": t.encode_ns as f64 * 1.0e-6,
            "wait_ms": t.wait_ns as f64 * 1.0e-6,
            "decode_ms": t.decode_ns as f64 * 1.0e-6,
        })
    });
    println!(
        "{}",
        json!({
            "record": "observation",
            "experiment_id": "P1",
            "mode": mode.label(),
            "pipeline": pipeline.label(),
            "repetition": repetition,
            "restart": restart,
            "wall_ms": wall_ms,
            "energy_hartree": result.total,
            "iterations": result.convergence.iterations,
            "converged": result.convergence.converged,
            "gpu": gpu
        })
    );
}

fn parse_or<T>(args: &[String], index: usize, default: T) -> Result<T>
where
    T: std::str::FromStr,
    T::Err: std::error::Error + Send + Sync + 'static,
{
    args.get(index)
        .map(|value| value.parse::<T>().map_err(anyhow::Error::from))
        .transpose()
        .map(|value| value.unwrap_or(default))
}

fn coordinate_unit(path: &Path) -> CoordinateUnit {
    match path.extension().and_then(|extension| extension.to_str()) {
        Some("coord") => CoordinateUnit::Bohr,
        _ => CoordinateUnit::Angstrom,
    }
}
