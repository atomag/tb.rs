use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{bail, Context, Result};
use mctc::env::Real;
use mctc::io::{read_structure, CoordinateUnit, Structure};
use serde_json::json;
use tb::scf::{ScfEigensolver, ScfExecutionPolicy, ScfGxtbOneElectronPolicy, ScfGxtbScfPolicy};
use tb::wavefunction::Wavefunction;
use tb::xtb::singlepoint::{xtb_singlepoint, CalculationOptions};
use tb::{ElectronicStateReuse, PreparedCalculation, XtbCalculator};

#[derive(Debug, Clone, Copy)]
enum Mode {
    CalculatorReuse,
    PersistentRuntimeFreshState,
    PersistentRuntimeRestart,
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
            "calculator" => Ok(Self::CalculatorReuse),
            "runtime-fresh" => Ok(Self::PersistentRuntimeFreshState),
            "runtime-restart" => Ok(Self::PersistentRuntimeRestart),
            "geometry-update" => Ok(Self::GeometryUpdate),
            _ => bail!(
                "unknown mode {value:?}; expected calculator, runtime-fresh, runtime-restart, or geometry-update"
            ),
        }
    }

    const fn label(self) -> &'static str {
        match self {
            Self::CalculatorReuse => "calculator_reuse_new_runtime_fresh_state",
            Self::PersistentRuntimeFreshState => "persistent_runtime_fresh_state",
            Self::PersistentRuntimeRestart => "persistent_runtime_restart",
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
            "usage: {} <calculator|runtime-fresh|runtime-restart|geometry-update> <geometry> [charge=0] [unpaired=0] [repeats=5] [geometry-delta-bohr=0.002] [cpu|legacy|fused|overlap|pipeline|resident|crossover]",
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
    let options = gpu_options(pipeline);

    println!(
        "{}",
        json!({
            "record": "prediction",
            "experiment_id": "P1",
            "mode": mode.label(),
            "pipeline": pipeline.label(),
            "mechanism": "separate calculator, runtime, restart, same-topology geometry reuse, and explicit SCF pipeline selection",
            "expected": {
                "device_requests_after_first_persistent_run": 0,
                "pipeline_compilations_after_warmup": 0,
                "fresh_state_iteration_delta_max": 1,
                "unchanged_geometry_restart_iterations": [1, 4]
            }
        })
    );

    match mode {
        Mode::CalculatorReuse => run_calculator_reuse(&structure, options, repeats, pipeline),
        Mode::PersistentRuntimeFreshState => {
            run_persistent_fresh(&structure, options, repeats, pipeline)
        }
        Mode::PersistentRuntimeRestart => {
            run_persistent_restart(&structure, options, repeats, pipeline)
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

fn gpu_options(pipeline: PipelinePolicy) -> CalculationOptions {
    CalculationOptions {
        eigensolver: benchmark_eigensolver(),
        execution: ScfExecutionPolicy {
            gxtb_one_electron: pipeline.one_electron_policy(),
            gxtb_scf: pipeline.scf_policy(),
            ..ScfExecutionPolicy::default()
        },
        ..CalculationOptions::default()
    }
}

fn run_calculator_reuse(
    structure: &Structure,
    options: CalculationOptions,
    repeats: usize,
    pipeline: PipelinePolicy,
) -> Result<()> {
    let calculator = XtbCalculator::gxtb(structure)?;
    for repetition in 0..repeats {
        let mut wavefunction = Wavefunction::new(calculator.basis(), structure)?;
        let started = Instant::now();
        let result = xtb_singlepoint(structure, &calculator, &mut wavefunction, options.clone())?;
        emit_observation(
            Mode::CalculatorReuse,
            repetition,
            started.elapsed().as_secs_f64() * 1.0e3,
            &result,
            pipeline,
            false,
        );
    }
    Ok(())
}

fn run_persistent_fresh(
    structure: &Structure,
    options: CalculationOptions,
    repeats: usize,
    pipeline: PipelinePolicy,
) -> Result<()> {
    let calculator = XtbCalculator::gxtb(structure)?;
    let mut calculation =
        PreparedCalculation::with_options(calculator, structure.clone(), options)?;
    for repetition in 0..repeats {
        let started = Instant::now();
        let result = calculation.run_with_fresh_electronic_state()?;
        emit_observation(
            Mode::PersistentRuntimeFreshState,
            repetition,
            started.elapsed().as_secs_f64() * 1.0e3,
            &result,
            pipeline,
            false,
        );
    }
    Ok(())
}

fn run_persistent_restart(
    structure: &Structure,
    options: CalculationOptions,
    repeats: usize,
    pipeline: PipelinePolicy,
) -> Result<()> {
    let calculator = XtbCalculator::gxtb(structure)?;
    let mut calculation =
        PreparedCalculation::with_options(calculator, structure.clone(), options)?;
    let started = Instant::now();
    let first = calculation.run()?;
    emit_observation(
        Mode::PersistentRuntimeRestart,
        0,
        started.elapsed().as_secs_f64() * 1.0e3,
        &first,
        pipeline,
        false,
    );
    let frozen_restart = calculation.wavefunction().clone();
    for repetition in 1..repeats {
        calculation.restore_electronic_state(&frozen_restart)?;
        let started = Instant::now();
        let result = calculation.run()?;
        emit_observation(
            Mode::PersistentRuntimeRestart,
            repetition,
            started.elapsed().as_secs_f64() * 1.0e3,
            &result,
            pipeline,
            true,
        );
    }
    Ok(())
}

fn run_geometry_updates(
    structure: &Structure,
    options: CalculationOptions,
    repeats: usize,
    geometry_delta: Real,
    pipeline: PipelinePolicy,
) -> Result<()> {
    if structure.natoms == 0 {
        bail!("geometry update benchmark requires at least one atom");
    }
    let calculator = XtbCalculator::gxtb(structure)?;
    let mut calculation =
        PreparedCalculation::with_options(calculator, structure.clone(), options)?;
    let warmup_started = Instant::now();
    let warmup = calculation.run()?;
    emit_observation(
        Mode::GeometryUpdate,
        0,
        warmup_started.elapsed().as_secs_f64() * 1.0e3,
        &warmup,
        pipeline,
        false,
    );

    for repetition in 0..repeats {
        let mut geometry = structure.clone();
        geometry.positions[0].x += geometry_delta * (repetition + 1) as Real;
        let started = Instant::now();
        calculation
            .update_structure_with_state(geometry, ElectronicStateReuse::PreserveCompatible)?;
        let result = calculation.run()?;
        emit_observation(
            Mode::GeometryUpdate,
            repetition + 1,
            started.elapsed().as_secs_f64() * 1.0e3,
            &result,
            pipeline,
            true,
        );
    }
    Ok(())
}

fn emit_observation(
    mode: Mode,
    repetition: usize,
    wall_ms: f64,
    result: &tb::CalculationResult,
    pipeline: PipelinePolicy,
    restart: bool,
) {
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
            "energy_hartree": result.energy,
            "iterations": result.iterations,
            "converged": result.converged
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
