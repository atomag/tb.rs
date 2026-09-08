use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{bail, Context, Result};
use mctc::env::Real;
use mctc::io::{read_structure, CoordinateUnit, Structure};
use serde_json::json;
use tb::scf::ScfEigensolver;
use tb::xtb::gxtb::scf::{GxtbExecutionPolicy, ScfGxtbOneElectronPolicy, ScfGxtbScfPolicy};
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
    Legacy,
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
            "legacy" => Ok(Self::Legacy),
            "fused" => Ok(Self::Fused),
            "overlap" => Ok(Self::Overlap),
            "pipeline" => Ok(Self::Pipeline),
            "resident" => Ok(Self::Resident),
            "crossover" => Ok(Self::Crossover),
            _ => bail!(
                "unknown SCF policy {value:?}; expected cpu, legacy, fused, overlap, pipeline, resident, or crossover"
            ),
        }
    }

    const fn label(self) -> &'static str {
        match self {
            Self::Cpu => "cpu_f64",
            Self::Legacy => "legacy_bridge",
            Self::Fused => "fused_hybrid",
            Self::Overlap => "fused_hybrid_overlap",
            Self::Pipeline => "generation_pipeline",
            Self::Resident => "resident_scf",
            Self::Crossover => "measured_crossover",
        }
    }

    const fn one_electron_policy(self) -> ScfGxtbOneElectronPolicy {
        match self {
            Self::Cpu => ScfGxtbOneElectronPolicy::CpuF64,
            Self::Legacy | Self::Fused | Self::Overlap | Self::Pipeline | Self::Resident => {
                ScfGxtbOneElectronPolicy::WebGpuF32Required
            }
            Self::Crossover => ScfGxtbOneElectronPolicy::MeasuredCrossover,
        }
    }

    const fn scf_policy(self) -> ScfGxtbScfPolicy {
        match self {
            Self::Cpu => ScfGxtbScfPolicy::CpuF64,
            Self::Legacy => ScfGxtbScfPolicy::WebGpuF32Required,
            Self::Fused => ScfGxtbScfPolicy::WebGpuF32FusedHybridRequired,
            Self::Overlap => ScfGxtbScfPolicy::WebGpuF32FusedHybridOverlapRequired,
            Self::Pipeline => ScfGxtbScfPolicy::WebGpuF32GenerationPipelineRequired,
            Self::Resident => ScfGxtbScfPolicy::WebGpuF32ResidentScfRequired,
            Self::Crossover => ScfGxtbScfPolicy::MeasuredCrossover,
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
            "usage: {} <fresh-session|runtime-fresh|runtime-restart|device-restart|geometry-update> <geometry> [charge=0] [unpaired=0] [repeats=5] [geometry-delta-bohr=0.002] [cpu|legacy|fused|overlap|pipeline|resident|crossover] [max-iterations=250]",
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
        .unwrap_or(PipelinePolicy::Legacy);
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
    Gxtb::default().with_execution(GxtbExecutionPolicy {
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
        Some(calculation.state()?.expect("accepted state after warmup").clone())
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
