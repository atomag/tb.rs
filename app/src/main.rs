//! ctb - Command-line interface for ctb.rs tight-binding calculations
//!
//! This is the main entry point for the ctb.rs quantum chemistry package,
//! implementing tight-binding calculations with GFN1-xTB, GFN2-xTB, and IPEA1-xTB methods.

use clap::{Parser, Subcommand, ValueEnum};
use nalgebra::Vector3;
use ndarray::{Array1, Array2};
use serde_json::json;
use std::io::{BufWriter, Write};
use std::path::PathBuf;

use anyhow::{anyhow, Context, Result};
use mctc::env::Real;
use mctc::io::{read_structure, write_structure, CoordinateUnit, PeriodicBoundary, Structure};
use tblite::calculator::Calculator;
use tblite::scf::{InitialGuess, MixerSettings, ResidualPreconditioner, ScfEigensolver};
use tblite::wavefunction::Wavefunction;
use tblite::xtb::calculator::XtbCalculator;
use tblite::xtb::optimization::{xtb_optimize, OptimizationSettings};
use tblite::xtb::singlepoint::{xtb_singlepoint, AccuracySettings, SinglepointResult};

/// ctb.rs - Extended Tight-Binding Quantum Chemistry
#[derive(Parser)]
#[command(name = "ctb")]
#[command(about = "Extended tight-binding quantum chemistry calculations")]
#[command(version)]
struct Cli {
    /// Subcommand to execute
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Run a tblite-compatible single-point workflow
    Run {
        /// Input geometry file
        #[arg(value_name = "FILE")]
        input: PathBuf,

        /// Method to use
        #[arg(short, long, value_enum, default_value = "gfn2")]
        method: Method,

        /// Charge of the system
        #[arg(short, long, default_value = "0")]
        charge: i32,

        /// Number of unpaired electrons
        #[arg(long = "spin", default_value = "0")]
        unpaired: usize,

        /// Use the spin-polarized xTB Hamiltonian
        #[arg(long)]
        spin_polarized: bool,

        /// SCF initial guess
        #[arg(long, value_enum, default_value = "sad")]
        guess: Guess,

        /// Maximum number of SCF iterations
        #[arg(long)]
        iterations: Option<usize>,

        /// Numeric tblite accuracy factor for SCF thresholds and integral cutoff
        #[arg(long, alias = "acc")]
        accuracy: Option<Real>,

        /// Override the xTB SCF Broyden mixer damping
        #[arg(long)]
        mixer_damping: Option<Real>,

        /// SCC mixer algorithm for experimental convergence tuning
        #[arg(long, value_enum, default_value = "broyden")]
        mixer: RunMixer,

        /// SCC mixer residual preconditioner
        #[arg(long, value_enum, default_value = "none")]
        mixer_preconditioner: RunPreconditioner,

        /// Mixer history length for Broyden/Pulay/DIIS variants
        #[arg(long)]
        mixer_memory: Option<usize>,

        /// Minimum adaptive mixer damping
        #[arg(long)]
        mixer_min_damping: Option<Real>,

        /// Maximum adaptive mixer damping
        #[arg(long)]
        mixer_max_damping: Option<Real>,

        /// Screening parameter for Kerker/Thomas-Fermi SCC residual preconditioning
        #[arg(long, default_value = "0.5")]
        mixer_screening: Real,

        /// Minimum residual scale for Kerker/Thomas-Fermi SCC residual preconditioning
        #[arg(long, default_value = "0.8")]
        mixer_min_scale: Real,

        /// Generalized eigensolver used for AO diagonalization
        #[arg(long, value_enum, default_value = "sygvd")]
        solver: Solver,

        /// Write tagged energy/gradient/virial output
        #[arg(long, num_args = 0..=1, value_name = "FILE", default_missing_value = "tblite.txt")]
        grad: Option<PathBuf>,

        /// Write JSON energy/gradient/virial output
        #[arg(long, num_args = 0..=1, value_name = "FILE", default_missing_value = "tblite.json")]
        json: Option<PathBuf>,

        /// Quiet output compatible with `tblite run -s`
        #[arg(short = 's', long)]
        silent: bool,
    },

    /// Perform a single-point energy calculation
    Energy {
        /// Input geometry file
        #[arg(value_name = "FILE")]
        input: PathBuf,

        /// Method to use
        #[arg(short, long, value_enum, default_value = "gfn2")]
        method: Method,

        /// Charge of the system
        #[arg(short, long, default_value = "0")]
        charge: i32,

        /// Number of unpaired electrons
        #[arg(short = 'U', long, default_value = "0")]
        unpaired: usize,

        /// Use the spin-polarized xTB Hamiltonian
        #[arg(long)]
        spin_polarized: bool,

        /// Accuracy level
        #[arg(short, long, value_enum, default_value = "normal")]
        accuracy: Accuracy,

        /// SCF initial guess
        #[arg(long, value_enum, default_value = "sad")]
        guess: Guess,

        /// Output file
        #[arg(short, long, value_name = "FILE")]
        output: Option<PathBuf>,
    },

    /// Perform a geometry optimization
    Optimize {
        /// Input geometry file
        #[arg(value_name = "FILE")]
        input: PathBuf,

        /// Method to use
        #[arg(short, long, value_enum, default_value = "gfn2")]
        method: Method,

        /// Charge of the system
        #[arg(short, long, default_value = "0")]
        charge: i32,

        /// Number of unpaired electrons
        #[arg(short = 'U', long, default_value = "0")]
        unpaired: usize,

        /// Use the spin-polarized xTB Hamiltonian
        #[arg(long)]
        spin_polarized: bool,

        /// Accuracy level
        #[arg(short, long, value_enum, default_value = "normal")]
        accuracy: Accuracy,

        /// SCF initial guess
        #[arg(long, value_enum, default_value = "sad")]
        guess: Guess,

        /// Maximum number of optimization cycles
        #[arg(long, default_value = "100")]
        max_cycles: usize,

        /// Convergence threshold
        #[arg(short, long, default_value = "0.001")]
        tolerance: f64,

        /// Keep the lattice fixed for periodic structures
        #[arg(long)]
        fixed_cell: bool,

        /// Output file
        #[arg(short, long, value_name = "FILE")]
        output: Option<PathBuf>,
    },

    /// Calculate finite-difference frequencies / Hessian
    Frequencies {
        /// Input geometry file
        #[arg(value_name = "FILE")]
        input: PathBuf,

        /// Method to use
        #[arg(short, long, value_enum, default_value = "gfn2")]
        method: Method,

        /// Numerical step size (Bohr)
        #[arg(short, long, default_value = "0.005")]
        step_size: f64,

        /// Output file
        #[arg(short, long, value_name = "FILE")]
        output: Option<PathBuf>,
    },

    /// Run a molecular dynamics simulation
    Dynamics {
        /// Input geometry file
        #[arg(value_name = "FILE")]
        input: PathBuf,

        /// Method to use
        #[arg(short, long, value_enum, default_value = "gfn2")]
        method: Method,

        /// Simulation time in picoseconds
        #[arg(short, long, default_value = "10.0")]
        time: f64,

        /// Simulation temperature in Kelvin
        #[arg(short, long, default_value = "300.0")]
        temperature: f64,

        /// Time step in femtoseconds
        #[arg(long, default_value = "1.0")]
        timestep: f64,

        /// Trajectory output file
        #[arg(short, long, value_name = "FILE")]
        trajectory: Option<PathBuf>,
    },
}

/// Available calculation methods
#[derive(Debug, Clone, Copy, ValueEnum)]
enum Method {
    /// GFN2-xTB method (default)
    Gfn2,
    /// GFN1-xTB method
    Gfn1,
    /// IPEA1-xTB method for ionization potentials and electron affinities
    Ipea1,
    /// CEH (Charge Extended Hückel) method
    Ceh,
}

/// Accuracy levels
#[derive(Debug, Clone, Copy, ValueEnum)]
enum Accuracy {
    /// Crude accuracy (fastest)
    Crude,
    /// Sloppy accuracy
    Sloppy,
    /// Loose accuracy
    Loose,
    /// Normal accuracy (default)
    Normal,
    /// Tight accuracy
    Tight,
    /// Very tight accuracy
    Vtight,
    /// Extreme accuracy (slowest)
    Extreme,
}

/// Available SCF initial guesses
#[derive(Debug, Clone, Copy, ValueEnum)]
enum Guess {
    /// Fortran-style SAD population guess
    Sad,
    /// EEQ charge-initialized SCC guess
    Eeq,
}

/// Generalized eigensolver backend
#[derive(Debug, Clone, Copy, ValueEnum)]
enum Solver {
    /// Rust SYGVD/DSYEVD divide-and-conquer path
    Sygvd,
    /// Rust SYGVR/partial eigensolver path
    Sygvr,
}

/// SCC mixer algorithm
#[derive(Debug, Clone, Copy, ValueEnum, PartialEq, Eq)]
enum RunMixer {
    /// Native tblite modified Broyden mixer
    Broyden,
    /// Modified Broyden mixer with residual-driven damping adjustment
    AdaptiveBroyden,
    /// Pulay mixer
    Pulay,
    /// DIIS alias for Pulay mixer
    Diis,
}

/// SCC residual preconditioner
#[derive(Debug, Clone, Copy, ValueEnum, PartialEq, Eq)]
enum RunPreconditioner {
    /// No residual preconditioner
    None,
    /// Kerker-like residual preconditioner
    Kerker,
    /// Thomas-Fermi-like residual preconditioner
    ThomasFermi,
}

fn main() {
    if let Err(err) = run() {
        eprintln!("Error: {err}");
        std::process::exit(1);
    }
}

fn run() -> Result<()> {
    let cli = Cli::parse();

    match cli.command {
        Commands::Run {
            input,
            method,
            charge,
            unpaired,
            spin_polarized,
            guess,
            iterations,
            accuracy,
            mixer_damping,
            mixer,
            mixer_preconditioner,
            mixer_memory,
            mixer_min_damping,
            mixer_max_damping,
            mixer_screening,
            mixer_min_scale,
            solver,
            grad,
            json,
            silent,
        } => {
            let mut structure = read_structure(&input, None, CoordinateUnit::Angstrom)
                .with_context(|| format!("failed to read input geometry {}", input.display()))?;
            apply_electronic_state(&mut structure, charge, unpaired);
            let calculator = build_calculator(method, &structure, spin_polarized)?;
            let mut settings = accuracy_settings(Accuracy::Normal);
            settings.initial_guess = Some(map_initial_guess(guess));
            settings.eigensolver = map_solver(solver);
            settings.mixer_damping = mixer_damping;
            apply_run_scf_controls(&mut settings, iterations, accuracy);
            apply_run_mixer_controls(
                &mut settings,
                mixer,
                mixer_preconditioner,
                mixer_memory,
                mixer_min_damping,
                mixer_max_damping,
                mixer_screening,
                mixer_min_scale,
            );
            let result =
                run_singlepoint(calculator.as_ref(), &structure, grad.is_some(), &settings)?;

            if let Some(path) = grad.as_ref() {
                write_tagged_run_output(path, &result)?;
            }
            if let Some(path) = json.as_ref() {
                write_json_run_output(path, &result)?;
            }
            if !silent {
                print_result_summary(&result, grad.is_some());
            }
        }

        Commands::Energy {
            input,
            method,
            charge,
            unpaired,
            spin_polarized,
            accuracy,
            guess,
            output,
        } => {
            println!("Running single-point energy calculation...");
            let mut structure = read_structure(&input, None, CoordinateUnit::Angstrom)
                .with_context(|| format!("failed to read input geometry {}", input.display()))?;
            apply_electronic_state(&mut structure, charge, unpaired);
            let calculator = build_calculator(method, &structure, spin_polarized)?;
            let mut settings = accuracy_settings(accuracy);
            settings.initial_guess = Some(map_initial_guess(guess));
            let result = run_singlepoint(calculator.as_ref(), &structure, false, &settings)?;
            print_result_summary(&result, false);
            if let Some(out) = output {
                write_energy_output(&out, &result)?;
            }
        }

        Commands::Optimize {
            input,
            method,
            charge,
            unpaired,
            spin_polarized,
            accuracy,
            guess,
            max_cycles,
            tolerance,
            fixed_cell,
            output,
        } => {
            println!("Running geometry optimization...");
            let mut structure = read_structure(&input, None, CoordinateUnit::Angstrom)
                .with_context(|| format!("failed to read input geometry {}", input.display()))?;
            apply_electronic_state(&mut structure, charge, unpaired);
            let calculator = build_calculator(method, &structure, spin_polarized)?;
            let mut optimization = OptimizationSettings {
                max_cycles,
                optimize_cell: structure.periodic != PeriodicBoundary::None && !fixed_cell,
                force_rms_tolerance: tolerance,
                force_max_tolerance: 2.0 * tolerance,
                cell_rms_tolerance: tolerance,
                cell_max_tolerance: 2.0 * tolerance,
                accuracy: accuracy_settings(accuracy),
                ..OptimizationSettings::default()
            };
            optimization.accuracy.initial_guess = Some(map_initial_guess(guess));
            let result = xtb_optimize(calculator.as_ref(), &mut structure, &optimization)
                .map_err(|err| anyhow!(err))?;
            println!(
                "Optimization finished: converged={} cycles={} force_rms={:.6e} cell_rms={:.6e}",
                result.converged,
                result.cycles,
                result.metrics.force_rms,
                result.metrics.cell_gradient_rms
            );
            print_result_summary(&result.final_singlepoint, true);
            if structure.periodic != PeriodicBoundary::None {
                println!(
                    "Cell gradient norm: {:.6e} (Hartree/bohr)",
                    result.final_cell_gradient_norm
                );
            }
            if let Some(out) = output {
                write_structure(&out, &structure, None, CoordinateUnit::Angstrom)?;
            }
        }

        Commands::Frequencies {
            input,
            method,
            step_size,
            output,
        } => {
            println!("Running frequency calculation (finite-difference Hessian)...");
            let structure = read_structure(&input, None, CoordinateUnit::Angstrom)
                .with_context(|| format!("failed to read input geometry {}", input.display()))?;
            if structure.periodic != PeriodicBoundary::None {
                return Err(anyhow!(
                    "frequency workflow is only implemented for non-periodic systems"
                ));
            }
            let calculator = build_calculator(method, &structure, false)?;
            let hessian = finite_difference_hessian(calculator.as_ref(), &structure, step_size)?;
            print_hessian_summary(&hessian);
            if let Some(out) = output {
                dump_matrix_text(&out, &hessian)?;
            }
        }

        Commands::Dynamics {
            input,
            method,
            time,
            temperature,
            timestep,
            trajectory,
        } => {
            println!("Running molecular dynamics simulation...");
            let mut structure = read_structure(&input, None, CoordinateUnit::Angstrom)
                .with_context(|| format!("failed to read input geometry {}", input.display()))?;
            if structure.periodic != PeriodicBoundary::None {
                return Err(anyhow!(
                    "MD is currently implemented only for non-periodic systems"
                ));
            }
            let calculator = build_calculator(method, &structure, false)?;
            run_molecular_dynamics(
                calculator.as_ref(),
                &mut structure,
                time,
                temperature,
                timestep,
                trajectory,
            )?;
        }
    }

    Ok(())
}

fn apply_electronic_state(structure: &mut Structure, charge: i32, unpaired: usize) {
    structure.total_charge = charge as Real;
    structure.num_unpaired = unpaired;
}

fn build_calculator(
    method: Method,
    structure: &Structure,
    spin_polarized: bool,
) -> Result<Box<dyn Calculator>> {
    match method {
        Method::Gfn2 => {
            let calc = XtbCalculator::new_gfn2(structure)
                .map_err(|err| anyhow!("failed to build GFN2-xTB calculator: {err}"))?;
            let calc = if spin_polarized {
                calc.with_spin_polarization(structure)
            } else {
                calc
            };
            Ok(Box::new(calc))
        }
        Method::Gfn1 => {
            let calc = XtbCalculator::new_gfn1(structure)
                .map_err(|err| anyhow!("failed to build GFN1-xTB calculator: {err}"))?;
            let calc = if spin_polarized {
                calc.with_spin_polarization(structure)
            } else {
                calc
            };
            Ok(Box::new(calc))
        }
        Method::Ipea1 => {
            let calc = XtbCalculator::new_ipea1(structure)
                .map_err(|err| anyhow!("failed to build IPEA1-xTB calculator: {err}"))?;
            let calc = if spin_polarized {
                calc.with_spin_polarization(structure)
            } else {
                calc
            };
            Ok(Box::new(calc))
        }
        Method::Ceh => {
            if spin_polarized {
                return Err(anyhow!("CEH method does not support spin polarization"));
            }
            let calc = tblite::ceh::CehCalculator::new(structure)
                .map_err(|err| anyhow!("failed to build CEH calculator: {err}"))?;
            Ok(Box::new(calc))
        }
    }
}

fn accuracy_settings(level: Accuracy) -> AccuracySettings {
    let mut settings = match level {
        Accuracy::Crude => AccuracySettings {
            energy_threshold: 1e-3,
            density_threshold: 1e-2,
            max_iterations: 60,
            compute_gradient: false,
            integral_cutoff: 1e-8,
            initial_guess: None,
            eigensolver: tblite::scf::ScfEigensolver::default(),
            ..AccuracySettings::default()
        },
        Accuracy::Sloppy => AccuracySettings {
            energy_threshold: 5e-4,
            density_threshold: 5e-3,
            max_iterations: 100,
            compute_gradient: false,
            integral_cutoff: 1e-8,
            initial_guess: None,
            eigensolver: tblite::scf::ScfEigensolver::default(),
            ..AccuracySettings::default()
        },
        Accuracy::Loose => AccuracySettings {
            energy_threshold: 1e-5,
            density_threshold: 5e-4,
            max_iterations: 150,
            compute_gradient: false,
            integral_cutoff: 1e-10,
            initial_guess: None,
            eigensolver: tblite::scf::ScfEigensolver::default(),
            ..AccuracySettings::default()
        },
        Accuracy::Normal => AccuracySettings {
            energy_threshold: 1e-6,
            density_threshold: 2e-5,
            max_iterations: 250,
            compute_gradient: false,
            integral_cutoff: 1e-10,
            initial_guess: None,
            eigensolver: tblite::scf::ScfEigensolver::default(),
            ..AccuracySettings::default()
        },
        Accuracy::Tight => AccuracySettings {
            energy_threshold: 1e-8,
            density_threshold: 1e-6,
            max_iterations: 400,
            compute_gradient: false,
            integral_cutoff: 1e-12,
            initial_guess: None,
            eigensolver: tblite::scf::ScfEigensolver::default(),
            ..AccuracySettings::default()
        },
        Accuracy::Vtight => AccuracySettings {
            energy_threshold: 1e-10,
            density_threshold: 5e-7,
            max_iterations: 600,
            compute_gradient: false,
            integral_cutoff: 1e-12,
            initial_guess: None,
            eigensolver: tblite::scf::ScfEigensolver::default(),
            ..AccuracySettings::default()
        },
        Accuracy::Extreme => AccuracySettings {
            energy_threshold: 1e-12,
            density_threshold: 1e-8,
            max_iterations: 1000,
            compute_gradient: false,
            integral_cutoff: 1e-12,
            initial_guess: None,
            eigensolver: tblite::scf::ScfEigensolver::default(),
            ..AccuracySettings::default()
        },
    };
    settings.compute_gradient = false;
    settings
}

fn map_initial_guess(guess: Guess) -> InitialGuess {
    match guess {
        Guess::Sad => InitialGuess::Sad,
        Guess::Eeq => InitialGuess::Eeq,
    }
}

fn map_solver(solver: Solver) -> ScfEigensolver {
    match solver {
        Solver::Sygvd => ScfEigensolver::Sygvd,
        Solver::Sygvr => ScfEigensolver::Sygvr,
    }
}

fn apply_run_scf_controls(
    settings: &mut AccuracySettings,
    iterations: Option<usize>,
    accuracy: Option<Real>,
) {
    if let Some(iterations) = iterations {
        settings.max_iterations = iterations;
    }
    if let Some(accuracy) = accuracy {
        settings.energy_threshold = 1.0e-6 * accuracy;
        settings.density_threshold = 2.0e-5 * accuracy;
        settings.integral_cutoff = accuracy;
    }
}

fn apply_run_mixer_controls(
    settings: &mut AccuracySettings,
    mixer: RunMixer,
    preconditioner: RunPreconditioner,
    memory: Option<usize>,
    min_damping: Option<Real>,
    max_damping: Option<Real>,
    screening: Real,
    min_scale: Real,
) {
    let has_explicit_damping = settings.mixer_damping.is_some();
    let damping = settings.mixer_damping.unwrap_or(0.4);
    let memory = memory.unwrap_or(settings.max_iterations);
    let mut mixer_settings = match mixer {
        RunMixer::Broyden => {
            if memory == settings.max_iterations {
                None
            } else {
                Some(MixerSettings::Broyden { memory, damping })
            }
        }
        RunMixer::AdaptiveBroyden => Some(MixerSettings::AdaptiveBroyden {
            memory,
            damping,
            min_damping: min_damping.unwrap_or(if has_explicit_damping { damping } else { 0.15 }),
            max_damping: max_damping.unwrap_or(damping),
            growth: 1.1,
            shrink: 0.5,
        }),
        RunMixer::Pulay | RunMixer::Diis => Some(MixerSettings::Pulay {
            max_vectors: memory.min(16).max(1),
            damping,
        }),
    };

    if preconditioner != RunPreconditioner::None {
        let inner = mixer_settings.unwrap_or(MixerSettings::Broyden { memory, damping });
        let preconditioner = match preconditioner {
            RunPreconditioner::None => unreachable!("handled above"),
            RunPreconditioner::Kerker => ResidualPreconditioner::Kerker {
                screening,
                min_scale,
            },
            RunPreconditioner::ThomasFermi => ResidualPreconditioner::ThomasFermi {
                screening,
                min_scale,
            },
        };
        mixer_settings = Some(MixerSettings::Preconditioned {
            inner: Box::new(inner),
            preconditioner,
        });
    }

    settings.mixer = mixer_settings;
}

fn run_singlepoint(
    calc: &dyn Calculator,
    structure: &Structure,
    compute_gradient: bool,
    settings: &AccuracySettings,
) -> Result<SinglepointResult> {
    let mut accuracy = settings.clone();
    accuracy.compute_gradient = compute_gradient;

    if let Some(xtb_calc) = calc.as_any().downcast_ref::<XtbCalculator>() {
        let mut wfn = Wavefunction::new(&xtb_calc.basis, structure)
            .map_err(|err| anyhow!("failed to initialize wavefunction: {err}"))?;
        return xtb_singlepoint(structure, xtb_calc, &mut wfn, accuracy)
            .map_err(|err| anyhow!("single-point calculation failed: {err}"));
    }

    // Use the Calculator trait's single_point method
    // This keeps non-xTB calculators on their existing generic path.
    let sp_result = calc
        .single_point(structure, None)
        .map_err(|err| anyhow!("single-point calculation failed: {err}"))?;

    // Convert SinglePointResult to SinglepointResult
    Ok(SinglepointResult {
        energy: sp_result.energy,
        energies: Array1::from(sp_result.results.energies.clone()),
        classical_energy: sp_result.classical_energy,
        scf_energy: sp_result.scf_energy,
        gradient: sp_result.results.gradient.clone(),
        stress: sp_result.results.stress.clone(),
        converged: sp_result.converged,
        iterations: sp_result.iterations,
        solvation_energy: sp_result.results.solvation_energy,
        solvation_model: sp_result.results.solvation_model.clone(),
        solvation_energy_elec: sp_result.results.solvation_energy_elec,
        solvation_energy_cds: sp_result.results.solvation_energy_cds,
        solvation_energy_cm5: sp_result.results.solvation_energy_cm5,
        solvation_energy_shift: sp_result.results.solvation_energy_shift,
    })
}

fn print_result_summary(result: &SinglepointResult, show_gradient: bool) {
    let ev = result.energy * 27.211_386_245_988;
    let kcal = result.energy * 627.509_608_030_592_7;
    println!("Total Energy: {:+.12} Ha", result.energy);
    println!("             {:>12.12} eV", ev);
    println!("             {:>12.12} kcal/mol", kcal);
    println!("SCF Energy:   {:+.12} Ha", result.scf_energy);
    println!("Classical:    {:+.12} Ha", result.classical_energy);
    println!("Converged: {}", result.converged);
    println!("Iterations: {}", result.iterations);

    if show_gradient {
        let norm = if let Some(gradient) = &result.gradient {
            (gradient.iter().map(|v| v * v).sum::<Real>()).sqrt()
        } else {
            0.0
        };
        println!("Gradient norm: {:.6e} (Hartree/bohr)", norm);
    }
}

fn write_energy_output(path: &PathBuf, result: &SinglepointResult) -> Result<()> {
    let output = format!(
        "total_energy_ha={:.16}\nscf_energy_ha={:.16}\nclassical_energy_ha={:.16}\nconverged={}\niterations={}\n",
        result.energy, result.scf_energy, result.classical_energy, result.converged, result.iterations
    );
    std::fs::write(path, output)
        .with_context(|| format!("failed to write energy output to {}", path.display()))
}

fn write_json_run_output(path: &PathBuf, result: &SinglepointResult) -> Result<()> {
    let mut payload = serde_json::Map::new();
    payload.insert("version".to_string(), json!(env!("CARGO_PKG_VERSION")));
    payload.insert("energy".to_string(), json!(result.energy));
    if let Some(stress) = &result.stress {
        payload.insert("virial".to_string(), json!(flatten_array2(stress)));
    }
    if let Some(gradient) = &result.gradient {
        payload.insert("gradient".to_string(), json!(flatten_array2(gradient)));
    }
    let content =
        serde_json::to_string_pretty(&payload).context("failed to serialize run JSON output")?;
    std::fs::write(path, format!("{content}\n"))
        .with_context(|| format!("failed to write JSON run output to {}", path.display()))
}

fn write_tagged_run_output(path: &PathBuf, result: &SinglepointResult) -> Result<()> {
    let file = std::fs::File::create(path)
        .with_context(|| format!("failed to create tagged run output {}", path.display()))?;
    let mut writer = BufWriter::new(file);
    write_tagged_scalar(&mut writer, "energy", result.energy)?;
    if let Some(gradient) = &result.gradient {
        write_tagged_matrix(&mut writer, "gradient", gradient)?;
    }
    if let Some(stress) = &result.stress {
        write_tagged_matrix(&mut writer, "virial", stress)?;
    }
    writer
        .flush()
        .with_context(|| format!("failed to flush tagged run output {}", path.display()))
}

fn write_tagged_scalar<W: Write>(writer: &mut W, name: &str, value: Real) -> Result<()> {
    writeln!(writer, "{name: <19}:real:0").context("failed to write tagged scalar header")?;
    writeln!(writer, "{value:24.16E}").context("failed to write tagged scalar value")?;
    Ok(())
}

fn write_tagged_matrix<W: Write>(writer: &mut W, name: &str, matrix: &Array2<Real>) -> Result<()> {
    writeln!(
        writer,
        "{name: <19}:real:2:{},{}",
        matrix.nrows(),
        matrix.ncols()
    )
    .context("failed to write tagged matrix header")?;
    for value in matrix.iter() {
        writeln!(writer, "{value:24.16E}").context("failed to write tagged matrix value")?;
    }
    Ok(())
}

fn flatten_array2(matrix: &Array2<Real>) -> Vec<Real> {
    matrix.iter().copied().collect()
}

fn finite_difference_hessian(
    calc: &dyn Calculator,
    structure: &Structure,
    step: f64,
) -> Result<Array2<Real>> {
    let nat = structure.natoms;
    let n = 3 * nat;
    let settings = accuracy_settings(Accuracy::Tight);
    let mut hessian = Array2::<Real>::zeros((n, n));
    let base = run_singlepoint(calc, structure, false, &settings)?.energy;

    for i in 0..n {
        let iat = i / 3;
        let axis = i % 3;
        let e_plus = displaced_energy(calc, structure, iat, axis, step, &settings)?;
        let e_minus = displaced_energy(calc, structure, iat, axis, -step, &settings)?;
        hessian[[i, i]] = (e_plus - 2.0 * base + e_minus) / (step * step);
    }

    for i in 0..n {
        for j in (i + 1)..n {
            let iat_i = i / 3;
            let axis_i = i % 3;
            let iat_j = j / 3;
            let axis_j = j % 3;

            let e_pp = displaced_energy2(
                calc,
                structure,
                (iat_i, axis_i, step),
                (iat_j, axis_j, step),
                &settings,
            )?;
            let e_pm = displaced_energy2(
                calc,
                structure,
                (iat_i, axis_i, step),
                (iat_j, axis_j, -step),
                &settings,
            )?;
            let e_mp = displaced_energy2(
                calc,
                structure,
                (iat_i, axis_i, -step),
                (iat_j, axis_j, step),
                &settings,
            )?;
            let e_mm = displaced_energy2(
                calc,
                structure,
                (iat_i, axis_i, -step),
                (iat_j, axis_j, -step),
                &settings,
            )?;
            let value = (e_pp - e_pm - e_mp + e_mm) / (4.0 * step * step);
            hessian[[i, j]] = value;
            hessian[[j, i]] = value;
        }
    }

    Ok(hessian)
}

fn displaced_energy(
    calc: &dyn Calculator,
    structure: &Structure,
    atom: usize,
    axis: usize,
    delta: Real,
    settings: &AccuracySettings,
) -> Result<Real> {
    let mut displaced = structure.clone();
    let pos = displaced
        .positions
        .get_mut(atom)
        .ok_or_else(|| anyhow!("invalid atom index {atom}"))?;
    match axis {
        0 => pos.x += delta,
        1 => pos.y += delta,
        2 => pos.z += delta,
        _ => return Err(anyhow!("invalid axis {axis}, expected 0,1,2")),
    };
    Ok(run_singlepoint(calc, &displaced, false, settings)?.energy)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use tempfile::tempdir;

    fn sample_result() -> SinglepointResult {
        SinglepointResult {
            energy: -1.25,
            energies: Array1::from(vec![-0.5, -0.75]),
            classical_energy: 0.25,
            scf_energy: -1.50,
            gradient: Some(
                Array2::from_shape_vec((2, 3), vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap(),
            ),
            stress: Some(
                Array2::from_shape_vec((3, 3), vec![1.0, 0.1, 0.2, 0.3, 2.0, 0.4, 0.5, 0.6, 3.0])
                    .unwrap(),
            ),
            converged: true,
            iterations: 7,
            solvation_energy: None,
            solvation_model: None,
            solvation_energy_elec: None,
            solvation_energy_cds: None,
            solvation_energy_cm5: None,
            solvation_energy_shift: None,
        }
    }

    #[test]
    fn test_write_json_run_output_matches_tblite_shape() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("tblite.json");
        let result = sample_result();

        write_json_run_output(&path, &result).unwrap();

        let parsed: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(&path).unwrap()).unwrap();
        assert_eq!(parsed["energy"].as_f64().unwrap(), -1.25);
        assert_eq!(parsed["gradient"].as_array().unwrap().len(), 6);
        assert_eq!(parsed["virial"].as_array().unwrap().len(), 9);
    }

    #[test]
    fn test_write_tagged_run_output_uses_tblite_headers() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("tblite.txt");
        let result = sample_result();

        write_tagged_run_output(&path, &result).unwrap();

        let text = fs::read_to_string(&path).unwrap();
        assert!(text.contains("energy             :real:0"));
        assert!(text.contains("gradient           :real:2:2,3"));
        assert!(text.contains("virial             :real:2:3,3"));
    }

    #[test]
    fn test_run_accepts_tblite_scf_controls() {
        let parsed = Cli::try_parse_from([
            "ctb",
            "run",
            "tests/parity_systems/CeCl3.xyz",
            "--iterations",
            "1000",
            "--accuracy",
            "0.001",
            "--mixer-damping",
            "0.165",
            "--mixer",
            "adaptive-broyden",
            "--mixer-preconditioner",
            "kerker",
            "--mixer-memory",
            "12",
        ]);

        let cli = parsed.unwrap_or_else(|err| {
            panic!("ctb run should accept tblite-style SCF control options: {err}")
        });

        match cli.command {
            Commands::Run {
                mixer_damping,
                mixer,
                mixer_preconditioner,
                mixer_memory,
                ..
            } => {
                assert_eq!(mixer_damping, Some(0.165));
                assert_eq!(mixer, RunMixer::AdaptiveBroyden);
                assert_eq!(mixer_preconditioner, RunPreconditioner::Kerker);
                assert_eq!(mixer_memory, Some(12));
            }
            _ => panic!("expected run command"),
        }
    }

    #[test]
    fn test_run_accepts_sygvd_solver_option() {
        let parsed = Cli::try_parse_from([
            "ctb",
            "run",
            "tests/parity_systems/CeCl3.xyz",
            "--solver",
            "sygvd",
        ]);

        if let Err(err) = parsed {
            panic!("ctb run should accept an explicit sygvd solver option: {err}");
        }
    }

    #[test]
    fn test_run_mixer_controls_keep_tblite_default_unset() {
        let mut settings = AccuracySettings::default();
        apply_run_mixer_controls(
            &mut settings,
            RunMixer::Broyden,
            RunPreconditioner::None,
            None,
            None,
            None,
            0.5,
            0.1,
        );

        assert!(settings.mixer.is_none());
    }

    #[test]
    fn test_run_mixer_controls_build_adaptive_preconditioned_mixer() {
        let mut settings = AccuracySettings::default();
        settings.mixer_damping = Some(0.165);
        apply_run_mixer_controls(
            &mut settings,
            RunMixer::AdaptiveBroyden,
            RunPreconditioner::ThomasFermi,
            Some(12),
            Some(0.02),
            Some(0.5),
            0.7,
            0.2,
        );

        match settings.mixer {
            Some(MixerSettings::Preconditioned {
                inner,
                preconditioner:
                    ResidualPreconditioner::ThomasFermi {
                        screening,
                        min_scale,
                    },
            }) => {
                assert_eq!(screening, 0.7);
                assert_eq!(min_scale, 0.2);
                match *inner {
                    MixerSettings::AdaptiveBroyden {
                        memory,
                        damping,
                        min_damping,
                        max_damping,
                        ..
                    } => {
                        assert_eq!(memory, 12);
                        assert_eq!(damping, 0.165);
                        assert_eq!(min_damping, 0.02);
                        assert_eq!(max_damping, 0.5);
                    }
                    other => panic!("expected adaptive broyden, got {other:?}"),
                }
            }
            other => panic!("expected preconditioned mixer, got {other:?}"),
        }
    }

    #[test]
    fn test_run_defaults_to_sygvd_solver() {
        let cli = Cli::try_parse_from(["ctb", "run", "tests/parity_systems/CeCl3.xyz"])
            .expect("ctb run default invocation should parse");

        match cli.command {
            Commands::Run { solver, .. } => assert!(matches!(solver, Solver::Sygvd)),
            _ => panic!("expected run command"),
        }
    }
}

fn displaced_energy2(
    calc: &dyn Calculator,
    structure: &Structure,
    displacement_a: (usize, usize, Real),
    displacement_b: (usize, usize, Real),
    settings: &AccuracySettings,
) -> Result<Real> {
    let mut displaced = structure.clone();
    for (atom, axis, delta) in [displacement_a, displacement_b] {
        let pos = displaced
            .positions
            .get_mut(atom)
            .ok_or_else(|| anyhow!("invalid atom index {atom}"))?;
        match axis {
            0 => pos.x += delta,
            1 => pos.y += delta,
            2 => pos.z += delta,
            _ => return Err(anyhow!("invalid axis {axis}, expected 0,1,2")),
        };
    }
    Ok(run_singlepoint(calc, &displaced, false, settings)?.energy)
}

fn print_hessian_summary(hessian: &Array2<Real>) {
    let max_abs = hessian.iter().fold(
        0.0_f64,
        |acc: Real, value| if value.abs() > acc { value.abs() } else { acc },
    );
    println!(
        "Computed Hessian: {} x {}",
        hessian.nrows(),
        hessian.ncols()
    );
    println!("Max |Hessian| = {max_abs:.6e} Ha/bohr^2");
}

fn dump_matrix_text(path: &PathBuf, matrix: &Array2<Real>) -> Result<()> {
    let mut output = String::new();
    output.push_str(&format!(
        "# Hessian (Hartree/bohr^2) {} x {}\n",
        matrix.nrows(),
        matrix.ncols()
    ));
    for row in matrix.rows() {
        for value in row {
            output.push_str(&format!("{:18.10} ", value));
        }
        output.push('\n');
    }
    std::fs::write(path, output)
        .with_context(|| format!("failed to write Hessian output to {}", path.display()))?;
    println!("Saved Hessian to {}", path.display());
    Ok(())
}

fn run_molecular_dynamics(
    calc: &dyn Calculator,
    structure: &mut Structure,
    total_time_ps: f64,
    temperature: f64,
    timestep_fs: f64,
    trajectory: Option<PathBuf>,
) -> Result<()> {
    if total_time_ps <= 0.0 {
        return Err(anyhow!("simulation time must be positive"));
    }
    if timestep_fs <= 0.0 {
        return Err(anyhow!("time step must be positive"));
    }

    let nsteps = (total_time_ps * 1000.0 / timestep_fs).round() as usize;
    if nsteps == 0 {
        return Err(anyhow!(
            "simulation has zero steps for given time/step values"
        ));
    }

    const FS_TO_AU: Real = 1.0 / 0.024_188_843_265_05;
    const AMU_TO_ME: Real = 1822.888_486_192;
    let dt = timestep_fs * FS_TO_AU;
    let masses: Vec<Real> = structure
        .elements
        .iter()
        .map(|element| element.mass() * AMU_TO_ME)
        .collect();
    let mut velocities = vec![Vector3::<Real>::zeros(); structure.natoms];
    let settings = {
        let mut settings = accuracy_settings(Accuracy::Normal);
        settings.compute_gradient = true;
        settings
    };

    let mut trajectory_writer = if let Some(traj) = trajectory {
        Some(BufWriter::new(
            std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(traj.clone())
                .with_context(|| format!("failed to open trajectory file {}", traj.display()))?,
        ))
    } else {
        None
    };
    println!("MD target temperature: {temperature:.1} K");

    for step in 0..nsteps {
        let current = run_singlepoint(calc, structure, true, &settings)?;
        let gradient = current
            .gradient
            .as_ref()
            .ok_or_else(|| anyhow!("gradient is unavailable for MD integration"))?;

        for (iat, velocity) in velocities.iter_mut().enumerate() {
            velocity.x -= 0.5 * dt * gradient[[iat, 0]] / masses[iat];
            velocity.y -= 0.5 * dt * gradient[[iat, 1]] / masses[iat];
            velocity.z -= 0.5 * dt * gradient[[iat, 2]] / masses[iat];

            structure.positions[iat].x += velocity.x * dt;
            structure.positions[iat].y += velocity.y * dt;
            structure.positions[iat].z += velocity.z * dt;
        }

        let next = run_singlepoint(calc, structure, true, &settings)?;
        let next_gradient = next
            .gradient
            .as_ref()
            .ok_or_else(|| anyhow!("gradient is unavailable for MD integration"))?;
        for (iat, velocity) in velocities.iter_mut().enumerate() {
            velocity.x -= 0.5 * dt * next_gradient[[iat, 0]] / masses[iat];
            velocity.y -= 0.5 * dt * next_gradient[[iat, 1]] / masses[iat];
            velocity.z -= 0.5 * dt * next_gradient[[iat, 2]] / masses[iat];
        }

        let kinetic = 0.5
            * velocities
                .iter()
                .zip(masses.iter())
                .map(|(v, m)| m * (v.x * v.x + v.y * v.y + v.z * v.z))
                .sum::<Real>();
        let time_fs = ((step + 1) as Real) * timestep_fs;
        println!(
            "MD step {:5}/{nsteps}: E = {:+.10} Ha, E_kin = {:+.10} Ha",
            step + 1,
            next.energy,
            kinetic,
        );

        if let Some(writer) = trajectory_writer.as_mut() {
            write_xyz_frame(writer, structure, time_fs, next.energy)?;
        }
    }

    Ok(())
}

fn write_xyz_frame(
    writer: &mut BufWriter<std::fs::File>,
    structure: &Structure,
    time_fs: Real,
    energy: Real,
) -> Result<()> {
    const BOHR_TO_ANGSTROM: Real = 0.529_177_210_92;
    writeln!(writer, "{}", structure.natoms)?;
    writeln!(
        writer,
        "ctb.rs MD step t={} fs E={:+.10} Ha",
        time_fs, energy
    )?;
    for (element, pos) in structure.elements.iter().zip(structure.positions.iter()) {
        writeln!(
            writer,
            "{:<2} {:>20.12} {:>20.12} {:>20.12}",
            element.symbol(),
            pos.x * BOHR_TO_ANGSTROM,
            pos.y * BOHR_TO_ANGSTROM,
            pos.z * BOHR_TO_ANGSTROM
        )?;
    }
    writer.flush()?;
    Ok(())
}
