//! tb - Command-line interface for tb.rs tight-binding calculations
//!
//! This is the main entry point for the tb.rs quantum chemistry package,
//! implementing tight-binding calculations with GFN1-xTB, GFN2-xTB, IPEA1-xTB, and g-xTB methods.

use clap::{
    builder::PossibleValuesParser, value_parser, Arg, ArgAction, ArgMatches, Command as ClapCommand,
};
use nalgebra::Vector3;
use ndarray::{Array1, Array2};
#[cfg(feature = "json-output")]
use serde_json::json;
use std::ffi::OsString;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

use anyhow::{anyhow, Context, Result};
use mctc::env::Real;
use mctc::io::{
    read_structure_from_str, write_structure, CoordinateUnit, FileType, PeriodicBoundary, Structure,
};
use tb::calculator::Calculator;
use tb::container::InteractionRole;
use tb::io::cube::CubeGridSettings;
use tb::localization::{
    parse_shell_localization_u_comment, ShellLocalizationU, ShellLocalizationUInput,
    SHELL_LOCALIZATION_U_HAMILTONIAN_KEY, SHELL_LOCALIZATION_U_STABILIZER_KEY,
};
use tb::properties::{
    AtomicPolarizabilityMethod, ExcitationMethod, ExcitationRequest, PolarizabilityMethod,
    PolarizabilityRequest, PropertyRequest, PropertyResult,
};
use tb::scf::{InitialGuess, MixerSettings, ScfEigensolver};
use tb::wavefunction::Wavefunction;
use tb::xtb::artifacts::{
    validate_output_path_collisions, CubeArtifactKind, CubeArtifactRequest, XtbArtifactRequest,
};
use tb::xtb::calculator::XtbCalculator;
use tb::xtb::execution::{ensure_shared_xtb_method, execute_xtb_singlepoint};
use tb::xtb::gxtb::GxtbDerivativeCapability;
use tb::xtb::optimization::{xtb_optimize, OptimizationSettings};
use tb::xtb::singlepoint::{
    xtb_singlepoint, AccuracySettings, ElectronicTemperature, ScfTemperatureAnneal,
    SinglepointResult, SCF_TEMPERATURE_ANNEAL_SPEC,
};

/// tb.rs - Extended Tight-Binding Quantum Chemistry
struct Cli {
    command: Commands,
}

enum Commands {
    Run {
        input: PathBuf,
        method: Method,
        charge: i32,
        unpaired: usize,
        spin_pol: bool,
        guess: Guess,
        iterations: Option<usize>,
        accuracy: Option<Real>,
        etemp: Option<Real>,
        temperature_anneal: Option<String>,
        mix_damp: Option<Real>,
        mixer: RunMixer,
        mix_mem: Option<usize>,
        mix_min: Option<Real>,
        mix_max: Option<Real>,
        solver: Solver,
        scf_symmetrize_blocks: bool,
        grad: Option<PathBuf>,
        restart: Option<PathBuf>,
        wfn: Option<PathBuf>,
        density: Option<PathBuf>,
        cube: Option<PathBuf>,
        molden: Option<PathBuf>,
        spin_density_cube: Option<PathBuf>,
        orbital_cubes: Vec<String>,
        cube_spacing: Real,
        cube_padding: Real,
        json: Option<PathBuf>,
        silent: bool,
    },

    Energy {
        input: PathBuf,
        method: Method,
        charge: i32,
        unpaired: usize,
        spin_pol: bool,
        accuracy: Accuracy,
        guess: Guess,
        output: Option<PathBuf>,
    },

    Optimize {
        input: PathBuf,
        method: Method,
        charge: i32,
        unpaired: usize,
        spin_pol: bool,
        accuracy: Accuracy,
        guess: Guess,
        max_cycles: usize,
        tolerance: f64,
        fixed_cell: bool,
        output: Option<PathBuf>,
    },

    Frequencies {
        input: PathBuf,
        method: Method,
        step_size: f64,
        output: Option<PathBuf>,
    },

    Property {
        input: PathBuf,
        method: Method,
        charge: i32,
        unpaired: usize,
        spin_pol: bool,
        kind: PropertyKind,
        field: Real,
        states: usize,
        stda_param_vtb: Option<PathBuf>,
        stda_param_xtb: Option<PathBuf>,
        output: Option<PathBuf>,
    },

    Dynamics {
        input: PathBuf,
        method: Method,
        time: f64,
        temperature: f64,
        timestep: f64,
        trajectory: Option<PathBuf>,
    },
}

/// Available calculation methods
#[derive(Debug, Clone, Copy)]
enum Method {
    /// GFN2-xTB method (default)
    Gfn2,
    /// GFN1-xTB method (ARCHIVED, unmaintained - results are not valid GFN1-xTB)
    Gfn1,
    /// IPEA1-xTB method (ARCHIVED, unmaintained - results are not valid IPEA1-xTB)
    Ipea1,
    /// g-xTB method
    Gxtb,
    /// CEH (Charge Extended Hückel) method
    Ceh,
}

/// Accuracy levels
#[derive(Debug, Clone, Copy)]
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
#[derive(Debug, Clone, Copy)]
enum Guess {
    /// Fortran-style SAD population guess
    Sad,
    /// EEQ charge-initialized SCC guess
    Eeq,
    /// CEH charge-initialized SCC guess
    Ceh,
}

/// Generalized eigensolver backend
#[derive(Debug, Clone, Copy)]
enum Solver {
    /// Rust SYGVD/DSYEVD divide-and-conquer path
    Sygvd,
    /// Rust SYGVR/partial eigensolver path
    Sygvr,
}

/// Optional response/analysis property selector.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PropertyKind {
    /// D4 reference atomic static polarizabilities.
    AtomicD4Polarizabilities,
    /// Molecular static polarizability from finite-field dipoles.
    MolecularPolarizability,
    /// Electronic excitation spectrum.
    Excitations,
}

/// SCC mixer algorithm
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RunMixer {
    /// Reference-matching native tblite Broyden defaults
    Auto,
    /// Native tblite modified Broyden mixer
    Broyden,
    /// Modified Broyden mixer with residual-driven damping adjustment
    AdaptiveBroyden,
    /// Pulay mixer
    Pulay,
    /// DIIS alias for Pulay mixer
    Diis,
}

impl Cli {
    fn parse() -> Self {
        Self::try_parse_from(std::env::args_os()).unwrap_or_else(|err| err.exit())
    }

    fn try_parse_from<I, T>(args: I) -> std::result::Result<Self, clap::Error>
    where
        I: IntoIterator<Item = T>,
        T: Into<OsString> + Clone,
    {
        let matches = cli_cmd().try_get_matches_from(args)?;
        Ok(Self::from_matches(&matches))
    }

    fn from_matches(matches: &ArgMatches) -> Self {
        let (command, matches) = matches
            .subcommand()
            .expect("clap requires a subcommand before dispatch");
        let command = match command {
            "run" => Commands::Run {
                input: path_arg(matches, "input"),
                method: Method::parse(str_arg(matches, "method")),
                charge: val_arg(matches, "charge"),
                unpaired: val_arg(matches, "unpaired"),
                spin_pol: matches.get_flag("spin_pol"),
                guess: Guess::parse(str_arg(matches, "guess")),
                iterations: opt_arg(matches, "iterations"),
                accuracy: opt_arg(matches, "accuracy"),
                etemp: opt_arg(matches, "etemp"),
                temperature_anneal: opt_string(matches, "temperature_anneal"),
                mix_damp: opt_arg(matches, "mix_damp"),
                mixer: RunMixer::parse(str_arg(matches, "mixer")),
                mix_mem: opt_arg(matches, "mix_mem"),
                mix_min: opt_arg(matches, "mix_min"),
                mix_max: opt_arg(matches, "mix_max"),
                solver: Solver::parse(str_arg(matches, "solver")),
                scf_symmetrize_blocks: matches.get_flag("scf_symmetrize_blocks"),
                grad: opt_path(matches, "grad"),
                restart: opt_path(matches, "restart"),
                wfn: opt_path(matches, "wfn"),
                density: opt_path(matches, "density"),
                cube: opt_path(matches, "cube"),
                molden: opt_path(matches, "molden"),
                spin_density_cube: opt_path(matches, "spin_density_cube"),
                orbital_cubes: string_values(matches, "orbital_cubes"),
                cube_spacing: val_arg(matches, "cube_spacing"),
                cube_padding: val_arg(matches, "cube_padding"),
                #[cfg(feature = "json-output")]
                json: opt_path(matches, "json"),
                #[cfg(not(feature = "json-output"))]
                json: None,
                silent: matches.get_flag("silent"),
            },
            "energy" => Commands::Energy {
                input: path_arg(matches, "input"),
                method: Method::parse(str_arg(matches, "method")),
                charge: val_arg(matches, "charge"),
                unpaired: val_arg(matches, "unpaired"),
                spin_pol: matches.get_flag("spin_pol"),
                accuracy: Accuracy::parse(str_arg(matches, "accuracy")),
                guess: Guess::parse(str_arg(matches, "guess")),
                output: opt_path(matches, "output"),
            },
            "optimize" => Commands::Optimize {
                input: path_arg(matches, "input"),
                method: Method::parse(str_arg(matches, "method")),
                charge: val_arg(matches, "charge"),
                unpaired: val_arg(matches, "unpaired"),
                spin_pol: matches.get_flag("spin_pol"),
                accuracy: Accuracy::parse(str_arg(matches, "accuracy")),
                guess: Guess::parse(str_arg(matches, "guess")),
                max_cycles: val_arg(matches, "max_cycles"),
                tolerance: val_arg(matches, "tolerance"),
                fixed_cell: matches.get_flag("fixed_cell"),
                output: opt_path(matches, "output"),
            },
            "frequencies" => Commands::Frequencies {
                input: path_arg(matches, "input"),
                method: Method::parse(str_arg(matches, "method")),
                step_size: val_arg(matches, "step_size"),
                output: opt_path(matches, "output"),
            },
            "property" => Commands::Property {
                input: path_arg(matches, "input"),
                method: Method::parse(str_arg(matches, "method")),
                charge: val_arg(matches, "charge"),
                unpaired: val_arg(matches, "unpaired"),
                spin_pol: matches.get_flag("spin_pol"),
                kind: PropertyKind::parse(str_arg(matches, "kind")),
                field: val_arg(matches, "field"),
                states: val_arg(matches, "states"),
                stda_param_vtb: opt_path(matches, "stda_param_vtb"),
                stda_param_xtb: opt_path(matches, "stda_param_xtb"),
                output: opt_path(matches, "output"),
            },
            "dynamics" => Commands::Dynamics {
                input: path_arg(matches, "input"),
                method: Method::parse(str_arg(matches, "method")),
                time: val_arg(matches, "time"),
                temperature: val_arg(matches, "temperature"),
                timestep: val_arg(matches, "timestep"),
                trajectory: opt_path(matches, "trajectory"),
            },
            other => unreachable!("unknown clap subcommand '{other}'"),
        };
        Self { command }
    }
}

impl Method {
    const VALUES: &'static [&'static str] = &["gfn2", "gfn1", "ipea1", "gxtb", "ceh"];

    fn parse(value: &str) -> Self {
        match value {
            "gfn2" => Self::Gfn2,
            "gfn1" => Self::Gfn1,
            "ipea1" => Self::Ipea1,
            "gxtb" => Self::Gxtb,
            "ceh" => Self::Ceh,
            _ => unreachable!("clap validated method value '{value}'"),
        }
    }
}

impl Accuracy {
    const VALUES: &'static [&'static str] = &[
        "crude", "sloppy", "loose", "normal", "tight", "vtight", "extreme",
    ];

    fn parse(value: &str) -> Self {
        match value {
            "crude" => Self::Crude,
            "sloppy" => Self::Sloppy,
            "loose" => Self::Loose,
            "normal" => Self::Normal,
            "tight" => Self::Tight,
            "vtight" => Self::Vtight,
            "extreme" => Self::Extreme,
            _ => unreachable!("clap validated accuracy value '{value}'"),
        }
    }
}

impl Guess {
    const VALUES: &'static [&'static str] = &["sad", "eeq", "ceh"];

    fn parse(value: &str) -> Self {
        match value {
            "sad" => Self::Sad,
            "eeq" => Self::Eeq,
            "ceh" => Self::Ceh,
            _ => unreachable!("clap validated guess value '{value}'"),
        }
    }
}

impl Solver {
    const VALUES: &'static [&'static str] = &["sygvd", "sygvr"];

    fn parse(value: &str) -> Self {
        match value {
            "sygvd" => Self::Sygvd,
            "sygvr" => Self::Sygvr,
            _ => unreachable!("clap validated solver value '{value}'"),
        }
    }
}

impl RunMixer {
    const VALUES: &'static [&'static str] =
        &["auto", "broyden", "adaptive-broyden", "pulay", "diis"];

    fn parse(value: &str) -> Self {
        match value {
            "auto" => Self::Auto,
            "broyden" => Self::Broyden,
            "adaptive-broyden" => Self::AdaptiveBroyden,
            "pulay" => Self::Pulay,
            "diis" => Self::Diis,
            _ => unreachable!("clap validated mixer value '{value}'"),
        }
    }
}

impl PropertyKind {
    const VALUES: &'static [&'static str] = &[
        "atomic-d4-polarizabilities",
        "molecular-polarizability",
        "excitations",
    ];

    fn parse(value: &str) -> Self {
        match value {
            "atomic-d4-polarizabilities" => Self::AtomicD4Polarizabilities,
            "molecular-polarizability" => Self::MolecularPolarizability,
            "excitations" => Self::Excitations,
            _ => unreachable!("clap validated property kind value '{value}'"),
        }
    }
}

fn cli_cmd() -> ClapCommand {
    ClapCommand::new("tb")
        .about("Extended tight-binding quantum chemistry calculations")
        .version(env!("CARGO_PKG_VERSION"))
        .subcommand_required(true)
        .arg_required_else_help(true)
        .subcommand(run_cmd())
        .subcommand(energy_cmd())
        .subcommand(opt_cmd())
        .subcommand(freq_cmd())
        .subcommand(property_cmd())
        .subcommand(md_cmd())
}

fn run_cmd() -> ClapCommand {
    let command = ClapCommand::new("run")
        .about("Run a tblite-compatible single-point workflow")
        .arg(input_arg())
        .arg(method_arg())
        .arg(charge_arg())
        .arg(
            Arg::new("unpaired")
                .long("spin")
                .alias("uhf")
                .alias("unpaired")
                .help("Number of unpaired electrons")
                .default_value("0")
                .value_parser(value_parser!(usize)),
        )
        .arg(spin_arg())
        .arg(guess_arg())
        .arg(
            Arg::new("iterations")
                .long("iterations")
                .help("Maximum number of SCF iterations")
                .value_parser(value_parser!(usize)),
        )
        .arg(
            Arg::new("accuracy")
                .long("accuracy")
                .alias("acc")
                .help("Numeric tblite accuracy factor for SCF thresholds and integral cutoff")
                .value_parser(value_parser!(Real)),
        )
        .arg(
            Arg::new("etemp")
                .long("electronic-temperature")
                .help("Electronic Fermi occupation temperature in Hartree")
                .value_parser(value_parser!(Real)),
        )
        .arg(
            Arg::new("temperature_anneal")
                .long("temperature-anneal")
                .alias("scf-temperature-anneal")
                .help(format!(
                    "Staged SCF electronic-temperature annealing: {SCF_TEMPERATURE_ANNEAL_SPEC}"
                ))
                .value_parser(value_parser!(String)),
        )
        .arg(
            Arg::new("mix_damp")
                .long("mixer-damping")
                .help("Override the xTB SCF Broyden mixer damping")
                .value_parser(value_parser!(Real)),
        )
        .arg(
            Arg::new("mixer")
                .long("mixer")
                .help("SCC mixer algorithm for experimental convergence tuning")
                .value_parser(value_names(RunMixer::VALUES))
                .default_value("auto"),
        )
        .arg(
            Arg::new("mix_mem")
                .long("mixer-memory")
                .help("Mixer history length for Broyden/Pulay/DIIS variants")
                .value_parser(value_parser!(usize)),
        )
        .arg(
            Arg::new("mix_min")
                .long("mixer-min-damping")
                .help("Minimum adaptive mixer damping")
                .value_parser(value_parser!(Real)),
        )
        .arg(
            Arg::new("mix_max")
                .long("mixer-max-damping")
                .help("Maximum adaptive mixer damping")
                .value_parser(value_parser!(Real)),
        )
        .arg(
            Arg::new("scf_symmetrize_blocks")
                .long("scf-symmetrize-blocks")
                .help("Project equivalent disconnected SCF AO-block state variables; env opt-in: TB_SCF_SYMMETRIZE_BLOCKS=1")
                .action(ArgAction::SetTrue),
        )
        .arg(solver_arg())
        .arg(
            Arg::new("grad")
                .long("grad")
                .help("Write tagged energy/gradient/virial output")
                .num_args(0..=1)
                .value_name("FILE")
                .default_missing_value("tblite.txt")
                .value_parser(value_parser!(PathBuf)),
        )
        .arg(
            Arg::new("restart")
                .long("restart")
                .help("Read and update a native HDF5 wavefunction archive (.npz/.json explicit compatibility formats)")
                .num_args(0..=1)
                .value_name("FILE")
                .default_missing_value("tblite-restart.h5")
                .value_parser(value_parser!(PathBuf)),
        )
        .arg(
            Arg::new("wfn")
                .long("wfn")
                .help("Write a native HDF5 wavefunction archive (.npz/.json explicit compatibility formats)")
                .num_args(0..=1)
                .value_name("FILE")
                .default_missing_value("tblite-restart.h5")
                .value_parser(value_parser!(PathBuf)),
        )
        .arg(
            Arg::new("density")
                .long("density")
                .help("Write final AO density and basis archive")
                .num_args(0..=1)
                .value_name("FILE")
                .default_missing_value("tblite-density.npz")
                .value_parser(value_parser!(PathBuf)),
        )
        .arg(
            Arg::new("cube")
                .long("cube")
                .help("Write final electron density as a Gaussian cube file")
                .num_args(0..=1)
                .value_name("FILE")
                .default_missing_value("density.cube")
                .value_parser(value_parser!(PathBuf)),
        )
        .arg(
            Arg::new("molden")
                .long("molden")
                .help("Write atoms, spherical basis, and final molecular orbitals in Molden format")
                .num_args(0..=1)
                .value_name("FILE")
                .default_missing_value("molden.input")
                .value_parser(value_parser!(PathBuf)),
        )
        .arg(
            Arg::new("spin_density_cube")
                .long("spin-density-cube")
                .help("Write alpha-minus-beta spin density as a Gaussian cube file")
                .num_args(0..=1)
                .value_name("FILE")
                .default_missing_value("spin-density.cube")
                .value_parser(value_parser!(PathBuf)),
        )
        .arg(
            Arg::new("orbital_cubes")
                .long("orbital-cube")
                .help("Write a selected orbital cube as SPIN:SELECTOR:FILE (repeatable)")
                .value_name("SPIN:SELECTOR:FILE")
                .action(ArgAction::Append)
                .value_parser(value_parser!(String)),
        )
        .arg(
            Arg::new("cube_spacing")
                .long("cube-spacing")
                .help("Cube grid spacing in Bohr")
                .default_value("0.4")
                .value_parser(value_parser!(Real)),
        )
        .arg(
            Arg::new("cube_padding")
                .long("cube-padding")
                .help("Cube grid padding around the molecular bounding box in Bohr")
                .default_value("4.0")
                .value_parser(value_parser!(Real)),
        )
        .arg(
            Arg::new("silent")
                .short('s')
                .long("silent")
                .help("Quiet output compatible with `tblite run -s`")
                .action(ArgAction::SetTrue),
        );

    #[cfg(feature = "json-output")]
    let command = command.arg(
        Arg::new("json")
            .long("json")
            .help("Write JSON energy/gradient/virial output")
            .num_args(0..=1)
            .value_name("FILE")
            .default_missing_value("tblite.json")
            .value_parser(value_parser!(PathBuf)),
    );

    command
}

fn energy_cmd() -> ClapCommand {
    ClapCommand::new("energy")
        .about("Perform a single-point energy calculation")
        .arg(input_arg())
        .arg(method_arg())
        .arg(charge_arg())
        .arg(unpaired_arg())
        .arg(spin_arg())
        .arg(accuracy_arg())
        .arg(guess_arg())
        .arg(output_arg())
}

fn opt_cmd() -> ClapCommand {
    ClapCommand::new("optimize")
        .about("Perform a geometry optimization")
        .arg(input_arg())
        .arg(method_arg())
        .arg(charge_arg())
        .arg(unpaired_arg())
        .arg(spin_arg())
        .arg(accuracy_arg())
        .arg(guess_arg())
        .arg(
            Arg::new("max_cycles")
                .long("max-cycles")
                .help("Maximum number of optimization cycles")
                .default_value("100")
                .value_parser(value_parser!(usize)),
        )
        .arg(
            Arg::new("tolerance")
                .short('t')
                .long("tolerance")
                .help("Convergence threshold")
                .default_value("0.001")
                .value_parser(value_parser!(f64)),
        )
        .arg(
            Arg::new("fixed_cell")
                .long("fixed-cell")
                .help("Keep the lattice fixed for periodic structures")
                .action(ArgAction::SetTrue),
        )
        .arg(output_arg())
}

fn freq_cmd() -> ClapCommand {
    ClapCommand::new("frequencies")
        .about("Calculate finite-difference frequencies / Hessian")
        .arg(input_arg())
        .arg(method_arg())
        .arg(
            Arg::new("step_size")
                .short('s')
                .long("step-size")
                .help("Numerical step size (Bohr)")
                .default_value("0.005")
                .value_parser(value_parser!(f64)),
        )
        .arg(output_arg())
}

fn property_cmd() -> ClapCommand {
    ClapCommand::new("property")
        .about("Compute optional response and analysis properties")
        .arg(input_arg())
        .arg(method_arg())
        .arg(charge_arg())
        .arg(unpaired_arg())
        .arg(spin_arg())
        .arg(
            Arg::new("kind")
                .long("kind")
                .help("Property to compute")
                .value_parser(value_names(PropertyKind::VALUES))
                .default_value("molecular-polarizability"),
        )
        .arg(
            Arg::new("field")
                .long("field")
                .help("Finite electric field strength in atomic units")
                .default_value("0.0001")
                .value_parser(value_parser!(Real)),
        )
        .arg(
            Arg::new("states")
                .long("states")
                .help("Number of excited states to request")
                .default_value("10")
                .value_parser(value_parser!(usize)),
        )
        .arg(
            Arg::new("stda_param_vtb")
                .long("stda-param-vtb")
                .alias("parv")
                .help("VTB parameter file for sTDA-xTB excitations")
                .value_name("FILE")
                .value_parser(value_parser!(PathBuf)),
        )
        .arg(
            Arg::new("stda_param_xtb")
                .long("stda-param-xtb")
                .alias("parx")
                .help("XTB parameter file for sTDA-xTB excitations")
                .value_name("FILE")
                .value_parser(value_parser!(PathBuf)),
        )
        .arg(output_arg())
}

fn md_cmd() -> ClapCommand {
    ClapCommand::new("dynamics")
        .about("Run a molecular dynamics simulation")
        .arg(input_arg())
        .arg(method_arg())
        .arg(
            Arg::new("time")
                .short('t')
                .long("time")
                .help("Simulation time in picoseconds")
                .default_value("10.0")
                .value_parser(value_parser!(f64)),
        )
        .arg(
            Arg::new("temperature")
                .long("temperature")
                .help("Simulation temperature in Kelvin")
                .default_value("300.0")
                .value_parser(value_parser!(f64)),
        )
        .arg(
            Arg::new("timestep")
                .long("timestep")
                .help("Time step in femtoseconds")
                .default_value("1.0")
                .value_parser(value_parser!(f64)),
        )
        .arg(
            Arg::new("trajectory")
                .long("trajectory")
                .help("Trajectory output file")
                .value_name("FILE")
                .value_parser(value_parser!(PathBuf)),
        )
}

fn input_arg() -> Arg {
    Arg::new("input")
        .help("Input geometry file")
        .value_name("FILE")
        .required(true)
        .value_parser(value_parser!(PathBuf))
}

/// Warn that an archived, unmaintained method was selected.
///
/// GFN1-xTB and IPEA1-xTB are retained for reference only. Their shell
/// electrostatics fall back to GFN2 tables (no GFN1/IPEA1 Hubbard tensor is
/// installed), so the energies they report are not valid results for those
/// methods. Only GFN2-xTB and g-xTB are maintained and validated here.
fn warn_archived_method(name: &str) {
    eprintln!(
        "warning: {name} is ARCHIVED and unmaintained in this project; its results are \
         not valid {name} energies. Use gfn2 or gxtb."
    );
}

fn method_arg() -> Arg {
    Arg::new("method")
        .short('m')
        .long("method")
        .help("Method to use (maintained: gfn2, gxtb; archived/unmaintained: gfn1, ipea1)")
        .value_parser(value_names(Method::VALUES))
        .default_value("gfn2")
}

fn charge_arg() -> Arg {
    Arg::new("charge")
        .short('c')
        .long("charge")
        .alias("chrg")
        .help("Charge of the system")
        .default_value("0")
        .allow_hyphen_values(true)
        .value_parser(value_parser!(i32))
}

fn unpaired_arg() -> Arg {
    Arg::new("unpaired")
        .short('U')
        .long("unpaired")
        .alias("uhf")
        .help("Number of unpaired electrons")
        .default_value("0")
        .value_parser(value_parser!(usize))
}

fn spin_arg() -> Arg {
    Arg::new("spin_pol")
        .long("spin-polarized")
        .help("Use the spin-polarized xTB Hamiltonian")
        .action(ArgAction::SetTrue)
}

fn accuracy_arg() -> Arg {
    Arg::new("accuracy")
        .short('a')
        .long("accuracy")
        .help("Accuracy level")
        .value_parser(value_names(Accuracy::VALUES))
        .default_value("normal")
}

fn guess_arg() -> Arg {
    Arg::new("guess")
        .long("guess")
        .help("SCF initial guess")
        .value_parser(value_names(Guess::VALUES))
        .default_value("sad")
}

fn solver_arg() -> Arg {
    Arg::new("solver")
        .long("solver")
        .help("Generalized eigensolver used for AO diagonalization")
        .value_parser(value_names(Solver::VALUES))
        .default_value("sygvd")
}

fn output_arg() -> Arg {
    Arg::new("output")
        .short('o')
        .long("output")
        .help("Output file")
        .value_name("FILE")
        .value_parser(value_parser!(PathBuf))
}

fn str_arg<'a>(matches: &'a ArgMatches, name: &str) -> &'a str {
    matches
        .get_one::<String>(name)
        .map(String::as_str)
        .expect("clap populated required string argument")
}

fn value_names(values: &'static [&'static str]) -> PossibleValuesParser {
    PossibleValuesParser::new(values.iter().copied())
}

fn val_arg<T>(matches: &ArgMatches, name: &str) -> T
where
    T: Copy + Send + Sync + 'static,
{
    *matches
        .get_one::<T>(name)
        .expect("clap populated required typed argument")
}

fn opt_arg<T>(matches: &ArgMatches, name: &str) -> Option<T>
where
    T: Copy + Send + Sync + 'static,
{
    matches.get_one::<T>(name).copied()
}

fn opt_string(matches: &ArgMatches, name: &str) -> Option<String> {
    matches.get_one::<String>(name).cloned()
}

fn path_arg(matches: &ArgMatches, name: &str) -> PathBuf {
    matches
        .get_one::<PathBuf>(name)
        .expect("clap populated required path argument")
        .clone()
}

fn opt_path(matches: &ArgMatches, name: &str) -> Option<PathBuf> {
    matches.get_one::<PathBuf>(name).cloned()
}

fn string_values(matches: &ArgMatches, name: &str) -> Vec<String> {
    matches
        .get_many::<String>(name)
        .map(|values| values.cloned().collect())
        .unwrap_or_default()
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
            spin_pol,
            guess,
            iterations,
            accuracy,
            etemp,
            temperature_anneal,
            mix_damp,
            mixer,
            mix_mem,
            mix_min,
            mix_max,
            solver,
            scf_symmetrize_blocks,
            grad,
            restart,
            wfn,
            density,
            cube,
            molden,
            spin_density_cube,
            orbital_cubes,
            cube_spacing,
            cube_padding,
            json,
            silent,
        } => {
            let orbital_cubes = orbital_cubes
                .iter()
                .map(|spec| parse_orbital_cube_spec(spec))
                .collect::<Result<Vec<_>>>()?;
            let restart_output = restart.as_ref().filter(|_| wfn.is_none());
            let wavefunction_output = wfn
                .as_ref()
                .map(|path| ("wfn", path.as_path()))
                .or_else(|| restart_output.map(|path| ("restart", path.as_path())));
            let mut output_paths = Vec::new();
            output_paths.extend(wavefunction_output);
            output_paths.extend(density.as_deref().map(|path| ("density", path)));
            output_paths.extend(cube.as_deref().map(|path| ("cube", path)));
            output_paths.extend(molden.as_deref().map(|path| ("molden", path)));
            output_paths.extend(
                spin_density_cube
                    .as_deref()
                    .map(|path| ("spin-density-cube", path)),
            );
            output_paths.extend(
                orbital_cubes
                    .iter()
                    .map(|request| ("orbital-cube", request.path.as_path())),
            );
            output_paths.extend(grad.as_deref().map(|path| ("grad", path)));
            output_paths.extend(json.as_deref().map(|path| ("json", path)));
            validate_output_path_collisions(output_paths).map_err(|err| anyhow!("{err}"))?;

            let has_cube_output =
                cube.is_some() || spin_density_cube.is_some() || !orbital_cubes.is_empty();
            let cube_grid_settings = has_cube_output
                .then(|| CubeGridSettings::new(cube_spacing, cube_padding))
                .transpose()
                .map_err(|err| anyhow!("{err}"))?
                .unwrap_or_default();
            let export_wavefunction = wavefunction_output.is_some()
                || density.is_some()
                || molden.is_some()
                || has_cube_output;
            let shared_features_requested =
                export_wavefunction || etemp.is_some() || temperature_anneal.is_some();

            let input_structure = read_input_structure_with_comment(&input)
                .with_context(|| format!("failed to read input geometry {}", input.display()))?;
            let u_input =
                parse_poscar_shell_localization_u_input(input_structure.comment.as_deref())?;
            let mut structure = input_structure.structure;
            apply_electronic_state(&mut structure, charge, unpaired);
            let derivative_capability =
                GxtbDerivativeCapability::for_nuclear_derivatives(grad.is_some());
            let calculator = build_calculator(
                method,
                &structure,
                spin_pol,
                &u_input,
                derivative_capability,
            )?;
            if shared_features_requested {
                let xtb_calculator = calculator
                    .as_any()
                    .downcast_ref::<XtbCalculator>()
                    .ok_or_else(|| {
                        anyhow!(
                            "wavefunction, density, Molden, and cube outputs require an xTB calculator"
                        )
                    })?;
                ensure_shared_xtb_method(xtb_calculator).map_err(|err| anyhow!("{err}"))?;
            }
            let mut settings = accuracy_settings(Accuracy::Normal);
            settings.initial_guess = Some(run_initial_guess(guess, restart.as_ref())?);
            settings.eigensolver = map_solver(solver);
            settings.mixer_damping = mix_damp;
            apply_scf_opts(&mut settings, iterations, accuracy);
            if let Some(kt) = etemp {
                settings.electronic_temperature =
                    ElectronicTemperature::explicit(kt).map_err(|err| anyhow!("{err}"))?;
            }
            let target_temperature = calculator
                .as_any()
                .downcast_ref::<XtbCalculator>()
                .map(|calculator| settings.electronic_temperature.resolve(calculator))
                .transpose()
                .map_err(|err| anyhow!("{err}"))?
                .unwrap_or(0.0);
            settings.temperature_anneal = ScfTemperatureAnneal::from_optional_spec(
                temperature_anneal.as_deref(),
                target_temperature,
            )
            .map_err(|err| anyhow!("{err}"))?;
            apply_mixer_opts(&mut settings, mixer, mix_mem, mix_min, mix_max);
            settings.symmetrize_blocks = scf_symmetrize_blocks;
            validate_poscar_shell_localization_u_for_singlepoint(&u_input, &settings)?;
            let singlepoint = run_singlepoint_detailed(
                calculator.as_ref(),
                &structure,
                grad.is_some(),
                &settings,
                export_wavefunction,
            )?;
            let SinglepointRun {
                result,
                wavefunction,
                ..
            } = singlepoint;

            if export_wavefunction {
                let xtb_calculator = calculator
                    .as_any()
                    .downcast_ref::<XtbCalculator>()
                    .expect("shared xTB output method was validated before execution");
                let wavefunction = wavefunction.as_ref().ok_or_else(|| {
                    anyhow!("shared xTB artifact output requires a final wavefunction")
                })?;
                let mut cubes = Vec::new();
                cubes.extend(cube.as_ref().map(|path| CubeArtifactRequest {
                    path: path.clone(),
                    kind: CubeArtifactKind::TotalDensity,
                }));
                cubes.extend(spin_density_cube.as_ref().map(|path| CubeArtifactRequest {
                    path: path.clone(),
                    kind: CubeArtifactKind::SpinDensity,
                }));
                for request in &orbital_cubes {
                    cubes.push(CubeArtifactRequest {
                        path: request.path.clone(),
                        kind: CubeArtifactKind::Orbital {
                            spin: request.spin,
                            orbital: request.selector.resolve(wavefunction, request.spin)?,
                        },
                    });
                }
                XtbArtifactRequest {
                    wavefunction: wavefunction_output.map(|(_, path)| path.to_path_buf()),
                    density_archive: density.clone(),
                    molden: molden.clone(),
                    cubes,
                    cube_grid: cube_grid_settings,
                }
                .write(xtb_calculator, &structure, wavefunction)
                .map_err(|err| anyhow!("failed to write shared xTB artifacts: {err}"))?;
            }

            if let Some(path) = grad.as_ref() {
                write_tagged(path, &result)?;
            }
            #[cfg(feature = "json-output")]
            if let Some(path) = json.as_ref() {
                write_json(path, &result)?;
            }
            #[cfg(not(feature = "json-output"))]
            let _ = json;
            if !silent {
                print_result_summary(&result, grad.is_some());
            }
        }

        Commands::Energy {
            input,
            method,
            charge,
            unpaired,
            spin_pol,
            accuracy,
            guess,
            output,
        } => {
            println!("Running single-point energy calculation...");
            let input_structure = read_input_structure_with_comment(&input)
                .with_context(|| format!("failed to read input geometry {}", input.display()))?;
            let u_input =
                parse_poscar_shell_localization_u_input(input_structure.comment.as_deref())?;
            let mut structure = input_structure.structure;
            apply_electronic_state(&mut structure, charge, unpaired);
            let mut settings = accuracy_settings(accuracy);
            settings.initial_guess = Some(map_initial_guess(guess));
            validate_poscar_shell_localization_u_for_singlepoint(&u_input, &settings)?;
            let calculator = build_calculator(
                method,
                &structure,
                spin_pol,
                &u_input,
                GxtbDerivativeCapability::EnergyOnly,
            )?;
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
            spin_pol,
            accuracy,
            guess,
            max_cycles,
            tolerance,
            fixed_cell,
            output,
        } => {
            println!("Running geometry optimization...");
            let input_structure = read_input_structure_with_comment(&input)
                .with_context(|| format!("failed to read input geometry {}", input.display()))?;
            let u_input =
                parse_poscar_shell_localization_u_input(input_structure.comment.as_deref())?;
            validate_poscar_shell_localization_u_for_gradient_workflow(&u_input, "optimize")?;
            let mut structure = input_structure.structure;
            apply_electronic_state(&mut structure, charge, unpaired);
            let calculator = build_calculator(
                method,
                &structure,
                spin_pol,
                &u_input,
                GxtbDerivativeCapability::NuclearDerivatives,
            )?;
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
            let input_structure = read_input_structure_with_comment(&input)
                .with_context(|| format!("failed to read input geometry {}", input.display()))?;
            let u_input =
                parse_poscar_shell_localization_u_input(input_structure.comment.as_deref())?;
            validate_poscar_shell_localization_u_for_gradient_workflow(&u_input, "frequencies")?;
            let structure = input_structure.structure;
            if structure.periodic != PeriodicBoundary::None {
                return Err(anyhow!(
                    "frequency workflow is only implemented for non-periodic systems"
                ));
            }
            let calculator = build_calculator(
                method,
                &structure,
                false,
                &u_input,
                GxtbDerivativeCapability::NuclearDerivatives,
            )?;
            let hessian = finite_difference_hessian(calculator.as_ref(), &structure, step_size)?;
            print_hessian_summary(&hessian);
            if let Some(out) = output {
                dump_matrix_text(&out, &hessian)?;
            }
        }

        Commands::Property {
            input,
            method,
            charge,
            unpaired,
            spin_pol,
            kind,
            field,
            states,
            stda_param_vtb,
            stda_param_xtb,
            output,
        } => {
            let input_structure = read_input_structure_with_comment(&input)
                .with_context(|| format!("failed to read input geometry {}", input.display()))?;
            let u_input =
                parse_poscar_shell_localization_u_input(input_structure.comment.as_deref())?;
            if u_input.has_stabilizer_terms() {
                return Err(anyhow!(
                    "POSCAR {} terms are SCF bootstrap-only and are not supported by property workflows",
                    SHELL_LOCALIZATION_U_STABILIZER_KEY
                ));
            }
            let mut structure = input_structure.structure;
            apply_electronic_state(&mut structure, charge, unpaired);
            let calculator = build_calculator(
                method,
                &structure,
                spin_pol,
                &u_input,
                GxtbDerivativeCapability::EnergyOnly,
            )?;
            let request = property_request(method, kind, field, states)?;
            let result = match request {
                PropertyRequest::Excitations(request)
                    if request.method == ExcitationMethod::StdaGxtb =>
                {
                    reject_gxtb_stda_parameters(
                        stda_param_vtb.as_deref(),
                        stda_param_xtb.as_deref(),
                    )?;
                    let gxtb = calculator
                        .as_any()
                        .downcast_ref::<XtbCalculator>()
                        .ok_or_else(|| {
                            anyhow!("g-xTB excitation route lost its concrete calculator boundary")
                        })?;
                    let ground_state = gxtb
                        .single_point(&structure, None)
                        .map_err(|err| anyhow!("g-xTB ground-state single point failed: {err}"))?;
                    stda::compute_gxtb_spectrum(&structure, gxtb, &ground_state, request)
                }
                PropertyRequest::Excitations(request)
                    if request.method == ExcitationMethod::StdaXtb =>
                {
                    match custom_stda_parameters(
                        stda_param_vtb.as_deref(),
                        stda_param_xtb.as_deref(),
                    )? {
                        Some(parameters) => {
                            stda::compute_spectrum_with_parameters(&structure, request, &parameters)
                        }
                        None => stda::compute_spectrum(&structure, request),
                    }
                }
                request => {
                    reject_unused_stda_parameters(
                        stda_param_vtb.as_deref(),
                        stda_param_xtb.as_deref(),
                    )?;
                    calculator.compute_property(&structure, request)
                }
            }
            .map_err(|err| anyhow!("failed to compute property: {err}"))?;
            let text = format_property_result_text(&structure, &result)?;
            if let Some(path) = output {
                std::fs::write(&path, text).with_context(|| {
                    format!("failed to write property output {}", path.display())
                })?;
            } else {
                print!("{text}");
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
            let input_structure = read_input_structure_with_comment(&input)
                .with_context(|| format!("failed to read input geometry {}", input.display()))?;
            let u_input =
                parse_poscar_shell_localization_u_input(input_structure.comment.as_deref())?;
            validate_poscar_shell_localization_u_for_gradient_workflow(&u_input, "dynamics")?;
            let mut structure = input_structure.structure;
            if structure.periodic != PeriodicBoundary::None {
                return Err(anyhow!(
                    "MD is currently implemented only for non-periodic systems"
                ));
            }
            let calculator = build_calculator(
                method,
                &structure,
                false,
                &u_input,
                GxtbDerivativeCapability::NuclearDerivatives,
            )?;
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

struct InputStructure {
    structure: Structure,
    comment: Option<String>,
}

fn read_input_structure_with_comment(path: &Path) -> Result<InputStructure> {
    let file_type = FileType::from_path(path).map_err(|err| anyhow!("{err}"))?;
    let content = std::fs::read_to_string(path)
        .with_context(|| format!("failed to read input file {}", path.display()))?;
    let comment = if matches!(file_type, FileType::Poscar) {
        content.lines().next().map(str::to_string)
    } else {
        None
    };
    let structure = read_structure_from_str(&content, file_type, input_coordinate_unit(file_type))
        .map_err(|err| anyhow!("{err}"))?;
    Ok(InputStructure { structure, comment })
}

fn input_coordinate_unit(file_type: FileType) -> CoordinateUnit {
    match file_type {
        FileType::Turbomole => CoordinateUnit::Bohr,
        _ => CoordinateUnit::Angstrom,
    }
}

fn parse_poscar_shell_localization_u_input(
    comment: Option<&str>,
) -> Result<ShellLocalizationUInput> {
    comment
        .map(parse_shell_localization_u_comment)
        .transpose()
        .map_err(|err| anyhow!("{err}"))
        .map(Option::unwrap_or_default)
}

fn validate_poscar_shell_localization_u_for_singlepoint(
    input: &ShellLocalizationUInput,
    settings: &AccuracySettings,
) -> Result<()> {
    if input.has_stabilizer_terms() && settings.temperature_anneal.is_none() {
        return Err(anyhow!(
            "POSCAR {} terms require --temperature-anneal because they are only active in bootstrap SCF stages; use {} for final Hamiltonian terms",
            SHELL_LOCALIZATION_U_STABILIZER_KEY,
            SHELL_LOCALIZATION_U_HAMILTONIAN_KEY
        ));
    }
    Ok(())
}

fn validate_poscar_shell_localization_u_for_gradient_workflow(
    input: &ShellLocalizationUInput,
    workflow: &str,
) -> Result<()> {
    if input.has_stabilizer_terms() {
        return Err(anyhow!(
            "POSCAR {} terms are SCF bootstrap-only and are not supported by {workflow} workflows; use {} for a final Hamiltonian term",
            SHELL_LOCALIZATION_U_STABILIZER_KEY,
            SHELL_LOCALIZATION_U_HAMILTONIAN_KEY
        ));
    }
    Ok(())
}

fn apply_electronic_state(structure: &mut Structure, charge: i32, unpaired: usize) {
    structure.total_charge = charge as Real;
    structure.num_unpaired = unpaired;
}

fn property_request(
    method: Method,
    kind: PropertyKind,
    field: Real,
    states: usize,
) -> Result<PropertyRequest> {
    match kind {
        PropertyKind::AtomicD4Polarizabilities => Ok(PropertyRequest::AtomicPolarizabilities(
            AtomicPolarizabilityMethod::D4Reference,
        )),
        PropertyKind::MolecularPolarizability => {
            if !field.is_finite() || field <= 0.0 {
                return Err(anyhow!(
                    "molecular polarizability requires a positive finite --field"
                ));
            }
            Ok(PropertyRequest::MolecularPolarizability(
                PolarizabilityRequest {
                    method: PolarizabilityMethod::FiniteFieldDipole { field_au: field },
                },
            ))
        }
        PropertyKind::Excitations => {
            if states == 0 {
                return Err(anyhow!("excitation requests require --states > 0"));
            }
            Ok(PropertyRequest::Excitations(ExcitationRequest {
                method: if matches!(method, Method::Gxtb) {
                    ExcitationMethod::StdaGxtb
                } else {
                    ExcitationMethod::StdaXtb
                },
                nstates: states,
                include_transition_vectors: false,
            }))
        }
    }
}

fn custom_stda_parameters(
    vtb_path: Option<&Path>,
    xtb_path: Option<&Path>,
) -> Result<Option<stda::StdaParameterSet>> {
    match (vtb_path, xtb_path) {
        (None, None) => Ok(None),
        (Some(vtb_path), Some(xtb_path)) => stda::StdaParameterSet::from_files(vtb_path, xtb_path)
            .map(Some)
            .map_err(|err| anyhow!("failed to read sTDA parameter files: {err}")),
        _ => Err(anyhow!(
            "custom sTDA parameters require both --stda-param-vtb and --stda-param-xtb"
        )),
    }
}

fn reject_unused_stda_parameters(vtb_path: Option<&Path>, xtb_path: Option<&Path>) -> Result<()> {
    if vtb_path.is_some() || xtb_path.is_some() {
        return Err(anyhow!(
            "--stda-param-vtb/--stda-param-xtb are only valid with --kind excitations"
        ));
    }
    Ok(())
}

fn reject_gxtb_stda_parameters(vtb_path: Option<&Path>, xtb_path: Option<&Path>) -> Result<()> {
    if vtb_path.is_some() || xtb_path.is_some() {
        return Err(anyhow!(
            "STDA-g-xTB consumes the converged g-xTB basis and orbitals; legacy --stda-param-vtb/--stda-param-xtb files are not applicable"
        ));
    }
    Ok(())
}

fn format_property_result_text(structure: &Structure, result: &PropertyResult) -> Result<String> {
    let mut output = String::new();
    match result {
        PropertyResult::AtomicPolarizabilities(values) => {
            if values.values_au.len() != structure.natoms {
                return Err(anyhow!(
                    "atomic polarizability count {} does not match natoms {}",
                    values.values_au.len(),
                    structure.natoms
                ));
            }
            output.push_str("# property: atomic_d4_reference_polarizability\n");
            output.push_str(&format!("# method: {}\n", values.calculator_method));
            output.push_str("# unit: au\n");
            output.push_str("# columns: atom symbol alpha_au\n");
            for (idx, value) in values.values_au.iter().enumerate() {
                output.push_str(&format!(
                    "{:>5} {:<3} {:>18.10}\n",
                    idx + 1,
                    structure.elements[idx].symbol(),
                    value
                ));
            }
        }
        PropertyResult::MolecularPolarizability(values) => {
            output.push_str("# property: molecular_polarizability\n");
            output.push_str("# method: finite_field_dipole\n");
            output.push_str("# unit: au\n");
            output.push_str(&format!("# field_au: {:.10e}\n", values.field_au));
            output.push_str(&format!("# isotropic_au: {:.10e}\n", values.isotropic_au));
            output.push_str(&format!("# anisotropy_au: {:.10e}\n", values.anisotropy_au));
            output.push_str(&format!(
                "# max_asymmetry_au: {:.10e}\n",
                values.max_asymmetry_au
            ));
            output.push_str("# tensor_au rows=x,y,z cols=field_x,field_y,field_z\n");
            for row in values.tensor_au {
                output.push_str(&format!(
                    "{:>18.10} {:>18.10} {:>18.10}\n",
                    row[0], row[1], row[2]
                ));
            }
        }
        PropertyResult::Excitations(spectrum) => {
            output.push_str("# property: excitations\n");
            output.push_str(&format!("# method: {:?}\n", spectrum.method));
            output
                .push_str("# columns: state energy_ev oscillator_strength transition_dipole_au\n");
            for (idx, state) in spectrum.states.iter().enumerate() {
                let osc = state.oscillator_strength.unwrap_or(f64::NAN);
                let dipole = state.transition_dipole_au.unwrap_or([f64::NAN; 3]);
                output.push_str(&format!(
                    "{:>5} {:>18.10} {:>18.10} {:>18.10} {:>18.10} {:>18.10}\n",
                    idx + 1,
                    state.energy_ev,
                    osc,
                    dipole[0],
                    dipole[1],
                    dipole[2]
                ));
            }
        }
        PropertyResult::TransitionResponse(response) => {
            output.push_str("# property: transition_response\n");
            output.push_str(&format!("# method: {:?}\n", response.method));
            output.push_str(&format!("# nstates: {}\n", response.nstates));
            output.push_str("# unit: au\n");
            for tensor in &response.tensors_au {
                output.push_str(&format!(
                    "# frequency_ev: {:.10e} isotropic_au: {:.10e} max_asymmetry_au: {:.10e}\n",
                    tensor.frequency_ev, tensor.isotropic_au, tensor.max_asymmetry_au
                ));
                for row in tensor.tensor_au {
                    output.push_str(&format!(
                        "{:>18.10} {:>18.10} {:>18.10}\n",
                        row[0], row[1], row[2]
                    ));
                }
            }
        }
    }
    Ok(output)
}

fn build_calculator(
    method: Method,
    structure: &Structure,
    spin_pol: bool,
    u_input: &ShellLocalizationUInput,
    derivative_capability: GxtbDerivativeCapability,
) -> Result<Box<dyn Calculator>> {
    match method {
        Method::Gfn2 => {
            let calc = XtbCalculator::new_gfn2(structure)
                .map_err(|err| anyhow!("failed to build GFN2-xTB calculator: {err}"))?;
            let calc = install_xtb_options(calc, "GFN2-xTB", structure, spin_pol, u_input)?;
            Ok(Box::new(calc))
        }
        Method::Gfn1 => {
            warn_archived_method("GFN1-xTB");
            let calc = XtbCalculator::new_gfn1(structure)
                .map_err(|err| anyhow!("failed to build GFN1-xTB calculator: {err}"))?;
            let calc = install_xtb_options(calc, "GFN1-xTB", structure, spin_pol, u_input)?;
            Ok(Box::new(calc))
        }
        Method::Ipea1 => {
            warn_archived_method("IPEA1-xTB");
            let calc = XtbCalculator::new_ipea1(structure)
                .map_err(|err| anyhow!("failed to build IPEA1-xTB calculator: {err}"))?;
            let calc = install_xtb_options(calc, "IPEA1-xTB", structure, spin_pol, u_input)?;
            Ok(Box::new(calc))
        }
        Method::Gxtb => {
            let calc =
                XtbCalculator::gxtb_with_derivative_capability(structure, derivative_capability)
                    .map_err(|err| anyhow!("failed to build g-xTB calculator: {err}"))?;
            let calc = if spin_pol {
                calc.with_spin_polarization(structure)
            } else {
                calc
            };
            Ok(Box::new(calc))
        }
        Method::Ceh => {
            if spin_pol {
                return Err(anyhow!("CEH method does not support spin polarization"));
            }
            if !u_input.is_empty() {
                return Err(anyhow!(
                    "CEH method does not support POSCAR shell-localization U terms"
                ));
            }
            let calc = tb::ceh::CehCalculator::new(structure)
                .map_err(|err| anyhow!("failed to build CEH calculator: {err}"))?;
            Ok(Box::new(calc))
        }
    }
}

fn install_xtb_options(
    mut calc: XtbCalculator,
    label: &str,
    structure: &Structure,
    spin_pol: bool,
    u_input: &ShellLocalizationUInput,
) -> Result<XtbCalculator> {
    if spin_pol {
        calc = calc.with_spin_polarization(structure);
    }
    if !u_input.hamiltonian.is_empty() {
        let interaction = ShellLocalizationU::with_role(
            structure,
            &calc.basis,
            u_input.hamiltonian.clone(),
            InteractionRole::Hamiltonian,
        )
        .map_err(|err| anyhow!("failed to install {label} shell-localization U: {err}"))?;
        calc = calc.with_interaction(Box::new(interaction));
    }
    if !u_input.stabilizer.is_empty() {
        let interaction = ShellLocalizationU::with_role(
            structure,
            &calc.basis,
            u_input.stabilizer.clone(),
            InteractionRole::ScfStabilizer,
        )
        .map_err(|err| {
            anyhow!("failed to install {label} shell-localization U stabilizer: {err}")
        })?;
        calc = calc.with_interaction(Box::new(interaction));
    }
    Ok(calc)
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
            eigensolver: tb::scf::ScfEigensolver::default(),
            ..AccuracySettings::default()
        },
        Accuracy::Sloppy => AccuracySettings {
            energy_threshold: 5e-4,
            density_threshold: 5e-3,
            max_iterations: 100,
            compute_gradient: false,
            integral_cutoff: 1e-8,
            initial_guess: None,
            eigensolver: tb::scf::ScfEigensolver::default(),
            ..AccuracySettings::default()
        },
        Accuracy::Loose => AccuracySettings {
            energy_threshold: 1e-5,
            density_threshold: 5e-4,
            max_iterations: 150,
            compute_gradient: false,
            integral_cutoff: 1e-10,
            initial_guess: None,
            eigensolver: tb::scf::ScfEigensolver::default(),
            ..AccuracySettings::default()
        },
        Accuracy::Normal => AccuracySettings {
            energy_threshold: 1e-6,
            density_threshold: 2e-5,
            max_iterations: 250,
            compute_gradient: false,
            integral_cutoff: 1e-10,
            initial_guess: None,
            eigensolver: tb::scf::ScfEigensolver::default(),
            ..AccuracySettings::default()
        },
        Accuracy::Tight => AccuracySettings {
            energy_threshold: 1e-8,
            density_threshold: 1e-6,
            max_iterations: 400,
            compute_gradient: false,
            integral_cutoff: 1e-12,
            initial_guess: None,
            eigensolver: tb::scf::ScfEigensolver::default(),
            ..AccuracySettings::default()
        },
        Accuracy::Vtight => AccuracySettings {
            energy_threshold: 1e-10,
            density_threshold: 5e-7,
            max_iterations: 600,
            compute_gradient: false,
            integral_cutoff: 1e-12,
            initial_guess: None,
            eigensolver: tb::scf::ScfEigensolver::default(),
            ..AccuracySettings::default()
        },
        Accuracy::Extreme => AccuracySettings {
            energy_threshold: 1e-12,
            density_threshold: 1e-8,
            max_iterations: 1000,
            compute_gradient: false,
            integral_cutoff: 1e-12,
            initial_guess: None,
            eigensolver: tb::scf::ScfEigensolver::default(),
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
        Guess::Ceh => InitialGuess::Ceh,
    }
}

fn run_initial_guess(guess: Guess, restart: Option<&PathBuf>) -> Result<InitialGuess> {
    if let Some(path) = restart {
        let path = path
            .to_str()
            .ok_or_else(|| anyhow!("restart path is not valid UTF-8: {}", path.display()))?;
        Ok(InitialGuess::Restart {
            path: path.to_string(),
        })
    } else {
        Ok(map_initial_guess(guess))
    }
}

fn map_solver(solver: Solver) -> ScfEigensolver {
    match solver {
        Solver::Sygvd => ScfEigensolver::Sygvd,
        Solver::Sygvr => ScfEigensolver::Sygvr,
    }
}

fn apply_scf_opts(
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

fn apply_mixer_opts(
    settings: &mut AccuracySettings,
    mixer: RunMixer,
    memory: Option<usize>,
    min_damping: Option<Real>,
    max_damping: Option<Real>,
) {
    let has_explicit_damping = settings.mixer_damping.is_some();
    let damping = settings.mixer_damping.unwrap_or(0.4);
    let memory = memory.unwrap_or(settings.max_iterations);
    let mixer_settings = match mixer {
        RunMixer::Auto => Some(MixerSettings::Auto { memory, damping }),
        RunMixer::Broyden => Some(MixerSettings::Broyden { memory, damping }),
        RunMixer::AdaptiveBroyden => Some(MixerSettings::AdaptiveBroyden {
            memory,
            damping,
            min_damping: min_damping.unwrap_or(if has_explicit_damping { damping } else { 0.15 }),
            max_damping: max_damping.unwrap_or(damping),
            growth: 1.1,
            shrink: 0.5,
        }),
        RunMixer::Pulay | RunMixer::Diis => Some(MixerSettings::Pulay {
            max_vectors: memory.clamp(1, 16),
            damping,
        }),
    };

    settings.mixer = mixer_settings;
}

struct SinglepointRun {
    result: SinglepointResult,
    wavefunction: Option<Wavefunction>,
}

fn run_singlepoint(
    calc: &dyn Calculator,
    structure: &Structure,
    compute_gradient: bool,
    settings: &AccuracySettings,
) -> Result<SinglepointResult> {
    Ok(run_singlepoint_detailed(calc, structure, compute_gradient, settings, false)?.result)
}

fn run_singlepoint_detailed(
    calc: &dyn Calculator,
    structure: &Structure,
    compute_gradient: bool,
    settings: &AccuracySettings,
    keep_wavefunction: bool,
) -> Result<SinglepointRun> {
    let mut accuracy = settings.clone();
    accuracy.compute_gradient = compute_gradient;
    let needs_xtb = keep_wavefunction || requires_xtb_calculator(settings);

    if let Some(xtb_calc) = calc.as_any().downcast_ref::<XtbCalculator>() {
        let requires_shared_method = keep_wavefunction
            || matches!(
                settings.electronic_temperature,
                ElectronicTemperature::Explicit(_)
            )
            || settings.temperature_anneal.is_some();
        if requires_shared_method {
            ensure_shared_xtb_method(xtb_calc).map_err(|err| anyhow!("{err}"))?;
        }
        let (result, wfn) = if xtb_calc.h0.is_gfn2() || xtb_calc.h0.is_gxtb() {
            let output = execute_xtb_singlepoint(xtb_calc, structure, None, accuracy)
                .map_err(|err| anyhow!("single-point calculation failed: {err}"))?;
            (output.result, output.wavefunction)
        } else {
            let mut wfn = Wavefunction::new(&xtb_calc.basis, structure)
                .map_err(|err| anyhow!("failed to initialize wavefunction: {err}"))?;
            let result = xtb_singlepoint(structure, xtb_calc, &mut wfn, accuracy)
                .map_err(|err| anyhow!("single-point calculation failed: {err}"))?;
            (result, wfn)
        };
        return Ok(SinglepointRun {
            result,
            wavefunction: keep_wavefunction.then_some(wfn),
        });
    }

    if needs_xtb {
        return Err(anyhow!(
            "--restart, --wfn, --density, --cube, and --temperature-anneal currently require an xTB calculator"
        ));
    }

    // Use the Calculator trait's single_point method
    // This keeps non-xTB calculators on their existing generic path.
    let sp_result = calc
        .single_point(structure, None)
        .map_err(|err| anyhow!("single-point calculation failed: {err}"))?;

    // Convert SinglePointResult to SinglepointResult
    Ok(SinglepointRun {
        result: SinglepointResult {
            energy: sp_result.energy,
            energies: Array1::from(sp_result.results.energies.clone()),
            classical_energy: sp_result.classical_energy,
            scf_energy: sp_result.scf_energy,
            gradient: sp_result.results.gradient.clone(),
            stress: sp_result.results.stress.clone(),
            converged: sp_result.converged,
            iterations: sp_result.iterations,
            scf_trah_steps: 0,
            scf_trah_accepted_steps: 0,
            solvation_energy: sp_result.results.solvation_energy,
            solvation_model: sp_result.results.solvation_model.clone(),
            solvation_energy_elec: sp_result.results.solvation_energy_elec,
            solvation_energy_cds: sp_result.results.solvation_energy_cds,
            solvation_energy_cm5: sp_result.results.solvation_energy_cm5,
            solvation_energy_shift: sp_result.results.solvation_energy_shift,
        },
        wavefunction: None,
    })
}

fn requires_xtb_calculator(settings: &AccuracySettings) -> bool {
    matches!(settings.initial_guess, Some(InitialGuess::Restart { .. }))
        || matches!(
            settings.electronic_temperature,
            ElectronicTemperature::Explicit(_)
        )
        || settings.temperature_anneal.is_some()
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

#[cfg(feature = "json-output")]
fn write_json(path: &PathBuf, result: &SinglepointResult) -> Result<()> {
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

fn write_tagged(path: &PathBuf, result: &SinglepointResult) -> Result<()> {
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

#[cfg(feature = "json-output")]
fn flatten_array2(matrix: &Array2<Real>) -> Vec<Real> {
    matrix.iter().copied().collect()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OrbitalSelector {
    OneBased(usize),
    HomoOffset(usize),
    LumoOffset(usize),
}

impl OrbitalSelector {
    fn resolve(self, wavefunction: &Wavefunction, spin: usize) -> Result<usize> {
        let occupations = wavefunction
            .focc
            .get(spin)
            .ok_or_else(|| anyhow!("orbital selector spin channel {spin} is out of range"))?;
        let orbitals = wavefunction
            .coeff
            .get(spin)
            .or_else(|| wavefunction.coeff.first())
            .map(|coefficients| coefficients.ncols())
            .ok_or_else(|| anyhow!("orbital selector requires MO coefficients"))?;
        match self {
            Self::OneBased(index) => {
                let index = index
                    .checked_sub(1)
                    .ok_or_else(|| anyhow!("orbital indices are one-based and must be positive"))?;
                (index < orbitals).then_some(index).ok_or_else(|| {
                    anyhow!("orbital index {} exceeds {orbitals} orbitals", index + 1)
                })
            }
            Self::HomoOffset(_) | Self::LumoOffset(_) => {
                let homo = occupations
                    .iter()
                    .take(orbitals)
                    .rposition(|occupation| *occupation > 0.5)
                    .ok_or_else(|| anyhow!("cannot resolve HOMO from empty occupations"))?;
                let index = match self {
                    Self::HomoOffset(offset) => homo.checked_sub(offset),
                    Self::LumoOffset(offset) => homo.checked_add(1 + offset),
                    Self::OneBased(_) => unreachable!(),
                }
                .filter(|index| *index < orbitals)
                .ok_or_else(|| anyhow!("orbital frontier selector is out of range"))?;
                Ok(index)
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct OrbitalCubeSpec {
    spin: usize,
    selector: OrbitalSelector,
    path: PathBuf,
}

fn parse_orbital_cube_spec(spec: &str) -> Result<OrbitalCubeSpec> {
    let mut fields = spec.splitn(3, ':');
    let spin = match fields
        .next()
        .unwrap_or_default()
        .trim()
        .to_ascii_lowercase()
        .as_str()
    {
        "alpha" | "a" | "0" => 0,
        "beta" | "b" | "1" => 1,
        value => {
            return Err(anyhow!(
                "invalid orbital-cube spin '{value}'; use alpha or beta"
            ))
        }
    };
    let selector_text = fields
        .next()
        .ok_or_else(|| anyhow!("orbital cube requires SPIN:SELECTOR:FILE"))?
        .trim()
        .to_ascii_lowercase();
    let path = fields
        .next()
        .filter(|path| !path.trim().is_empty())
        .map(PathBuf::from)
        .ok_or_else(|| anyhow!("orbital cube requires a non-empty output path"))?;
    let selector = if selector_text == "homo" {
        OrbitalSelector::HomoOffset(0)
    } else if selector_text == "lumo" {
        OrbitalSelector::LumoOffset(0)
    } else if let Some(offset) = selector_text.strip_prefix("homo-") {
        OrbitalSelector::HomoOffset(
            offset
                .parse()
                .map_err(|error| anyhow!("invalid HOMO offset '{offset}': {error}"))?,
        )
    } else if let Some(offset) = selector_text.strip_prefix("lumo+") {
        OrbitalSelector::LumoOffset(
            offset
                .parse()
                .map_err(|error| anyhow!("invalid LUMO offset '{offset}': {error}"))?,
        )
    } else {
        OrbitalSelector::OneBased(
            selector_text
                .parse()
                .map_err(|error| anyhow!("invalid orbital selector '{selector_text}': {error}"))?,
        )
    };
    Ok(OrbitalCubeSpec {
        spin,
        selector,
        path,
    })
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
        "tb.rs MD step t={} fs E={:+.10} Ha",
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::path::PathBuf;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_path(name: &str) -> PathBuf {
        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        if cfg!(target_arch = "wasm32") {
            PathBuf::from("/tmp").join(format!("tb-rs-{name}-{unique}"))
        } else {
            std::env::temp_dir().join(format!("tb-rs-{name}-{}-{unique}", std::process::id()))
        }
    }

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
            scf_trah_steps: 0,
            scf_trah_accepted_steps: 0,
            solvation_energy: None,
            solvation_model: None,
            solvation_energy_elec: None,
            solvation_energy_cds: None,
            solvation_energy_cm5: None,
            solvation_energy_shift: None,
        }
    }

    #[cfg(feature = "json-output")]
    #[test]
    fn json_shape() {
        let path = temp_path("tblite.json");
        let result = sample_result();

        write_json(&path, &result).unwrap();

        let parsed: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(&path).unwrap()).unwrap();
        let _ = fs::remove_file(&path);
        assert_eq!(parsed["energy"].as_f64().unwrap(), -1.25);
        assert_eq!(parsed["gradient"].as_array().unwrap().len(), 6);
        assert_eq!(parsed["virial"].as_array().unwrap().len(), 9);
    }

    #[cfg(not(feature = "json-output"))]
    #[test]
    fn json_needs_feature() {
        let parsed = Cli::try_parse_from(["tb", "run", "tests/parity_systems/CeCl3.xyz", "--json"]);

        assert!(parsed.is_err());
    }

    #[test]
    fn tagged_headers() {
        let path = temp_path("tblite.txt");
        let result = sample_result();

        write_tagged(&path, &result).unwrap();

        let text = fs::read_to_string(&path).unwrap();
        let _ = fs::remove_file(&path);
        assert!(text.contains("energy             :real:0"));
        assert!(text.contains("gradient           :real:2:2,3"));
        assert!(text.contains("virial             :real:2:3,3"));
    }

    #[test]
    fn poscar_comment_u_parser_accepts_shell_specs_and_ev_units() {
        let input = tb::localization::parse_shell_localization_u_comment(
            "NaCoO2 tb.u.hamiltonian=Co:d:0.50eV:0.764:0.05,Ni:p:0.01",
        )
        .expect("POSCAR tb.u.hamiltonian comment should parse");
        let terms = &input.hamiltonian;

        assert_eq!(terms.len(), 2);
        assert!(input.stabilizer.is_empty());
        assert_eq!(terms[0].atomic_number, 27);
        assert_eq!(terms[0].angular, 2);
        assert!(
            (terms[0].u - 0.50 / tb::localization::SHELL_LOCALIZATION_U_EV_PER_HARTREE).abs()
                < 1.0e-14
        );
        assert_eq!(terms[0].target_charge, 0.764);
        assert_eq!(terms[0].width, Some(0.05));
        assert_eq!(terms[1].atomic_number, 28);
        assert_eq!(terms[1].angular, 1);
        assert_eq!(terms[1].target_charge, 0.0);
    }

    #[test]
    fn poscar_stabilizer_u_allows_final_gradient_when_annealed() {
        let input = tb::localization::parse_shell_localization_u_comment(
            "NaCoO2 tb.u.stabilizer=Co:d:0.05:0.7:0.02",
        )
        .unwrap();
        let settings = AccuracySettings {
            temperature_anneal: ScfTemperatureAnneal::from_spec("auto", 0.0).unwrap(),
            ..AccuracySettings::default()
        };

        validate_poscar_shell_localization_u_for_singlepoint(&input, &settings).unwrap();
    }

    #[test]
    fn poscar_hamiltonian_u_allows_final_gradient() {
        let input = tb::localization::parse_shell_localization_u_comment(
            "NaCoO2 tb.u.hamiltonian=Co:d:0.05:0.7:0.02",
        )
        .unwrap();
        let settings = AccuracySettings::default();

        validate_poscar_shell_localization_u_for_singlepoint(&input, &settings).unwrap();
    }

    #[test]
    fn run_scf_opts() {
        let parsed = Cli::try_parse_from([
            "tb",
            "run",
            "tests/parity_systems/CeCl3.xyz",
            "--iterations",
            "1000",
            "--accuracy",
            "0.001",
            "--electronic-temperature",
            "0.005",
            "--temperature-anneal",
            "fallback:0.010:2:25",
            "--mixer-damping",
            "0.165",
            "--mixer",
            "adaptive-broyden",
            "--mixer-memory",
            "12",
            "--scf-symmetrize-blocks",
        ]);

        let cli = parsed.unwrap_or_else(|err| {
            panic!("tb run should accept tblite-style SCF control options: {err}")
        });

        match cli.command {
            Commands::Run {
                mix_damp,
                etemp,
                temperature_anneal,
                mixer,
                mix_mem,
                scf_symmetrize_blocks,
                ..
            } => {
                assert_eq!(mix_damp, Some(0.165));
                assert_eq!(etemp, Some(0.005));
                assert_eq!(temperature_anneal.as_deref(), Some("fallback:0.010:2:25"));
                assert_eq!(mixer, RunMixer::AdaptiveBroyden);
                assert_eq!(mix_mem, Some(12));
                assert!(scf_symmetrize_blocks);
            }
            _ => panic!("expected run command"),
        }
    }

    #[test]
    fn run_accepts_xtb_charge_and_uhf_aliases() {
        let cli = Cli::try_parse_from([
            "tb",
            "run",
            "tests/parity_systems/CeCl3.xyz",
            "--chrg",
            "-1",
            "--uhf",
            "1",
        ])
        .expect("tb run should accept xTB-style charge and UHF aliases");

        match cli.command {
            Commands::Run {
                charge, unpaired, ..
            } => {
                assert_eq!(charge, -1);
                assert_eq!(unpaired, 1);
            }
            _ => panic!("expected run command"),
        }
    }

    #[test]
    fn run_default_mixer() {
        let cli = Cli::try_parse_from(["tb", "run", "tests/parity_systems/CeCl3.xyz"])
            .expect("tb run should accept default SCF controls");

        match cli.command {
            Commands::Run { mixer, .. } => assert_eq!(mixer, RunMixer::Auto),
            _ => panic!("expected run command"),
        }
    }

    #[test]
    fn run_accepts_public_gxtb_method() {
        let cli = Cli::try_parse_from([
            "tb",
            "run",
            "tests/parity_systems/water.xyz",
            "--method",
            "gxtb",
        ])
        .expect("tb run should accept the public g-xTB method");

        match cli.command {
            Commands::Run { method, .. } => assert!(matches!(method, Method::Gxtb)),
            _ => panic!("expected run command"),
        }
    }

    #[test]
    fn cli_builder_preserves_requested_gxtb_derivative_capability() {
        use mctc::io::Element;
        use nalgebra::Point3;

        let structure = Structure::new(
            vec![Element::Hydrogen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.4, 0.0, 0.0)],
        )
        .unwrap();
        let calculator = build_calculator(
            Method::Gxtb,
            &structure,
            false,
            &ShellLocalizationUInput::default(),
            GxtbDerivativeCapability::EnergyOnly,
        )
        .expect("build energy-only CLI g-xTB calculator");
        let gxtb = calculator
            .as_any()
            .downcast_ref::<XtbCalculator>()
            .expect("CLI g-xTB builder must retain the concrete calculator");

        assert_eq!(
            gxtb.gxtb_derivative_capability(),
            Some(GxtbDerivativeCapability::EnergyOnly)
        );
    }

    #[test]
    fn coord_inputs_are_interpreted_as_bohr() {
        assert!(matches!(
            input_coordinate_unit(FileType::Turbomole),
            CoordinateUnit::Bohr
        ));
        assert!(matches!(
            input_coordinate_unit(FileType::Xyz),
            CoordinateUnit::Angstrom
        ));
    }

    #[test]
    fn property_command_parses_atomic_polarizability_contract() {
        let cli = Cli::try_parse_from([
            "tb",
            "property",
            "tests/parity_systems/BF3.xyz",
            "--kind",
            "atomic-d4-polarizabilities",
            "--output",
            "alpha.txt",
        ])
        .expect("tb property should accept atomic D4 polarizability requests");

        match cli.command {
            Commands::Property {
                kind,
                output,
                method,
                ..
            } => {
                assert!(matches!(kind, PropertyKind::AtomicD4Polarizabilities));
                assert_eq!(output, Some(PathBuf::from("alpha.txt")));
                assert!(matches!(method, Method::Gfn2));
            }
            _ => panic!("expected property command"),
        }
    }

    #[test]
    fn property_command_parses_custom_stda_parameter_files() {
        let cli = Cli::try_parse_from([
            "tb",
            "property",
            "tests/parity_systems/CeCl3.xyz",
            "--kind",
            "excitations",
            "--stda-param-vtb",
            "paramv.xtb",
            "--stda-param-xtb",
            "paramx.xtb",
        ])
        .expect("tb property should accept explicit sTDA parameter files");

        match cli.command {
            Commands::Property {
                stda_param_vtb,
                stda_param_xtb,
                ..
            } => {
                assert_eq!(stda_param_vtb, Some(PathBuf::from("paramv.xtb")));
                assert_eq!(stda_param_xtb, Some(PathBuf::from("paramx.xtb")));
            }
            _ => panic!("expected property command"),
        }
    }

    #[test]
    fn property_output_formats_atomic_polarizabilities_without_json() {
        use mctc::io::Element;
        use tb::properties::{AtomicPolarizabilities, AtomicPolarizabilityMethod, PropertyResult};

        let structure = Structure::new(
            vec![Element::Hydrogen, Element::Hydrogen],
            vec![
                nalgebra::Point3::new(0.0, 0.0, 0.0),
                nalgebra::Point3::new(1.4, 0.0, 0.0),
            ],
        )
        .unwrap();
        let result = PropertyResult::AtomicPolarizabilities(AtomicPolarizabilities {
            values_au: vec![4.0, 4.5],
            method: AtomicPolarizabilityMethod::D4Reference,
            calculator_method: "GFN2-xTB".to_string(),
        });

        let text = format_property_result_text(&structure, &result).unwrap();

        assert!(text.contains("# property: atomic_d4_reference_polarizability"));
        assert!(text.contains("# unit: au"));
        assert!(text.contains("1 H"));
        assert!(text.contains("2 H"));
        assert!(text.contains("4.0000000000"));
        assert!(text.contains("4.5000000000"));
    }

    #[test]
    fn property_request_builds_molecular_finite_field_request() {
        let request = property_request(
            Method::Gfn2,
            PropertyKind::MolecularPolarizability,
            2.0e-4,
            10,
        )
        .unwrap();

        match request {
            PropertyRequest::MolecularPolarizability(PolarizabilityRequest {
                method: PolarizabilityMethod::FiniteFieldDipole { field_au },
            }) => assert_eq!(field_au, 2.0e-4),
            other => panic!("expected molecular polarizability request, got {other:?}"),
        }
    }

    #[test]
    fn property_request_omits_unused_transition_vectors_for_text_output() {
        let request = property_request(Method::Gfn2, PropertyKind::Excitations, 2.0e-4, 4).unwrap();

        match request {
            PropertyRequest::Excitations(request) => {
                assert!(!request.include_transition_vectors);
            }
            other => panic!("expected excitation request, got {other:?}"),
        }
    }

    #[test]
    fn property_gxtb_excitation_request_selects_stda_gxtb() {
        let request = property_request(Method::Gxtb, PropertyKind::Excitations, 2.0e-4, 4).unwrap();

        let PropertyRequest::Excitations(request) = request else {
            panic!("expected an excitation request");
        };
        assert_eq!(request.method, ExcitationMethod::StdaGxtb);
    }

    #[test]
    fn property_gxtb_rejects_legacy_stda_parameter_files() {
        let error = reject_gxtb_stda_parameters(Some(Path::new("paramv.xtb")), None).unwrap_err();
        assert!(error.to_string().contains("not applicable"));
    }

    #[test]
    fn property_request_rejects_invalid_response_inputs() {
        assert!(
            property_request(Method::Gfn2, PropertyKind::MolecularPolarizability, 0.0, 10).is_err()
        );
        assert!(property_request(Method::Gfn2, PropertyKind::Excitations, 1.0e-4, 0).is_err());
    }

    #[test]
    fn custom_stda_parameters_require_both_files() {
        let err = custom_stda_parameters(Some(Path::new("paramv.xtb")), None).unwrap_err();

        assert!(err.to_string().contains("require both"));
    }

    #[test]
    fn custom_stda_parameters_are_rejected_for_non_excitation_properties() {
        let err = reject_unused_stda_parameters(Some(Path::new("paramv.xtb")), None).unwrap_err();

        assert!(err
            .to_string()
            .contains("only valid with --kind excitations"));
    }

    #[test]
    fn run_solver_flag() {
        let parsed = Cli::try_parse_from([
            "tb",
            "run",
            "tests/parity_systems/CeCl3.xyz",
            "--solver",
            "sygvd",
        ]);

        if let Err(err) = parsed {
            panic!("tb run should accept an explicit sygvd solver option: {err}");
        }
    }

    #[test]
    fn run_parses_shared_molden_spin_and_orbital_cube_outputs() {
        let cli = Cli::try_parse_from([
            "tb",
            "run",
            "tests/parity_systems/CeCl3.xyz",
            "--method",
            "gxtb",
            "--molden",
            "orbitals.molden",
            "--spin-density-cube",
            "spin.cube",
            "--orbital-cube",
            "alpha:homo:homo.cube",
            "--orbital-cube",
            "beta:lumo+1:beta-lumo.cube",
        ])
        .unwrap();

        match cli.command {
            Commands::Run {
                molden,
                spin_density_cube,
                orbital_cubes,
                ..
            } => {
                assert_eq!(molden, Some(PathBuf::from("orbitals.molden")));
                assert_eq!(spin_density_cube, Some(PathBuf::from("spin.cube")));
                assert_eq!(
                    orbital_cubes,
                    vec![
                        "alpha:homo:homo.cube".to_string(),
                        "beta:lumo+1:beta-lumo.cube".to_string(),
                    ]
                );
            }
            _ => panic!("expected run command"),
        }
    }

    #[test]
    fn orbital_cube_spec_supports_spin_frontier_offsets_and_one_based_indices() {
        let parsed = parse_orbital_cube_spec("beta:lumo+2:beta-lumo.cube").unwrap();
        assert_eq!(parsed.spin, 1);
        assert_eq!(parsed.selector, OrbitalSelector::LumoOffset(2));
        assert_eq!(parsed.path, PathBuf::from("beta-lumo.cube"));

        let indexed = parse_orbital_cube_spec("alpha:7:mo7.cube").unwrap();
        assert_eq!(indexed.spin, 0);
        assert_eq!(indexed.selector, OrbitalSelector::OneBased(7));
        assert!(parse_orbital_cube_spec("gamma:homo:bad.cube").is_err());
    }

    #[test]
    fn orbital_selector_resolves_against_the_final_spin_occupations() {
        let mut wavefunction = Wavefunction::default();
        wavefunction.focc = vec![
            Array1::from(vec![1.0, 1.0, 0.0, 0.0]),
            Array1::from(vec![1.0, 0.0, 0.0, 0.0]),
        ];
        wavefunction.coeff = vec![Array2::eye(4), Array2::eye(4)];

        assert_eq!(
            OrbitalSelector::HomoOffset(0)
                .resolve(&wavefunction, 0)
                .unwrap(),
            1
        );
        assert_eq!(
            OrbitalSelector::LumoOffset(1)
                .resolve(&wavefunction, 0)
                .unwrap(),
            3
        );
        assert_eq!(
            OrbitalSelector::HomoOffset(0)
                .resolve(&wavefunction, 1)
                .unwrap(),
            0
        );
        assert!(OrbitalSelector::LumoOffset(8)
            .resolve(&wavefunction, 1)
            .is_err());
    }

    #[test]
    fn run_wavefunction_export_flags() {
        let cli = Cli::try_parse_from([
            "tb",
            "run",
            "tests/parity_systems/CeCl3.xyz",
            "--wfn",
            "state.npz",
            "--density",
            "density.npz",
        ])
        .expect("tb run should accept wavefunction and density export options");

        match cli.command {
            Commands::Run { wfn, density, .. } => {
                assert_eq!(wfn, Some(PathBuf::from("state.npz")));
                assert_eq!(density, Some(PathBuf::from("density.npz")));
            }
            _ => panic!("expected run command"),
        }
    }

    #[test]
    fn run_wavefunction_default_file() {
        let cli = Cli::try_parse_from(["tb", "run", "tests/parity_systems/CeCl3.xyz", "--wfn"])
            .expect("tb run should accept an optional wavefunction path");

        match cli.command {
            Commands::Run { wfn, .. } => {
                assert_eq!(wfn, Some(PathBuf::from("tblite-restart.h5")))
            }
            _ => panic!("expected run command"),
        }
    }

    #[test]
    fn run_cube_export_flags() {
        let cli = Cli::try_parse_from([
            "tb",
            "run",
            "tests/parity_systems/CeCl3.xyz",
            "--cube",
            "density.cube",
            "--cube-spacing",
            "0.75",
            "--cube-padding",
            "3.0",
        ])
        .expect("tb run should accept cube export options");

        match cli.command {
            Commands::Run {
                cube,
                cube_spacing,
                cube_padding,
                ..
            } => {
                assert_eq!(cube, Some(PathBuf::from("density.cube")));
                assert_eq!(cube_spacing, 0.75);
                assert_eq!(cube_padding, 3.0);
            }
            _ => panic!("expected run command"),
        }
    }

    #[test]
    fn run_restart_flag() {
        let cli = Cli::try_parse_from([
            "tb",
            "run",
            "tests/parity_systems/CeCl3.xyz",
            "--restart",
            "state.npz",
        ])
        .expect("tb run should accept restart input options");

        match cli.command {
            Commands::Run { restart, .. } => assert_eq!(restart, Some(PathBuf::from("state.npz"))),
            _ => panic!("expected run command"),
        }
    }

    #[test]
    fn run_restart_default_file() {
        let cli = Cli::try_parse_from(["tb", "run", "tests/parity_systems/CeCl3.xyz", "--restart"])
            .expect("tb run should accept optional restart path");

        match cli.command {
            Commands::Run { restart, .. } => {
                assert_eq!(restart, Some(PathBuf::from("tblite-restart.h5")))
            }
            _ => panic!("expected run command"),
        }
    }

    #[test]
    fn run_restart_initial_guess_overrides_guess() {
        let restart = PathBuf::from("state.npz");
        let initial_guess = run_initial_guess(Guess::Eeq, Some(&restart)).unwrap();

        match initial_guess {
            InitialGuess::Restart { path } => assert_eq!(path, "state.npz"),
            other => panic!("expected restart initial guess, got {other:?}"),
        }
    }

    #[test]
    fn duplicate_run_output_paths_fail_before_work() {
        let path = PathBuf::from("same-output.npz");
        let err =
            validate_output_path_collisions([("wfn", path.as_path()), ("density", path.as_path())])
                .unwrap_err();

        assert!(err.to_string().contains("output path collision"));
        assert!(err.to_string().contains("wfn"));
        assert!(err.to_string().contains("density"));
    }

    #[test]
    fn restart_requires_xtb_calculator() {
        use mctc::io::Element;
        use nalgebra::Point3;

        let structure = Structure::new(
            vec![Element::Hydrogen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.0, 0.0, 0.0)],
        )
        .unwrap();
        let calc = tb::ceh::CehCalculator::new(&structure).unwrap();
        let mut settings = accuracy_settings(Accuracy::Normal);
        settings.initial_guess = Some(InitialGuess::Restart {
            path: "state.npz".to_string(),
        });

        let err = match run_singlepoint_detailed(&calc, &structure, false, &settings, false) {
            Ok(_) => panic!("CEH should not ignore restart settings"),
            Err(err) => err,
        };

        assert!(err.to_string().contains("restart"));
        assert!(err.to_string().contains("xTB"));
    }

    #[test]
    fn explicit_temperature_rejects_unmigrated_xtb_methods() {
        use mctc::io::Element;
        use nalgebra::Point3;

        let structure = Structure::new(
            vec![Element::Hydrogen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.4, 0.0, 0.0)],
        )
        .unwrap();
        let calculator = XtbCalculator::new_gfn1(&structure).unwrap();
        let mut settings = accuracy_settings(Accuracy::Loose);
        settings.electronic_temperature = ElectronicTemperature::explicit(1.0e-3).unwrap();

        let error = match run_singlepoint_detailed(&calculator, &structure, false, &settings, false)
        {
            Ok(_) => panic!("GFN1 must reject explicit shared electronic temperature"),
            Err(error) => error,
        };
        assert!(error.to_string().contains("GFN2-xTB and g-xTB"));
    }

    #[test]
    fn wavefunction_retention_keeps_the_final_shared_state() {
        use mctc::io::Element;
        use nalgebra::Point3;

        let structure = Structure::new(
            vec![Element::Hydrogen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(0.74, 0.0, 0.0)],
        )
        .unwrap();
        let calc = XtbCalculator::new_gfn2(&structure).unwrap();
        let mut settings = accuracy_settings(Accuracy::Loose);
        settings.max_iterations = 1;

        let run = run_singlepoint_detailed(&calc, &structure, false, &settings, true)
            .expect("xTB wavefunction retention should keep the final state");

        assert!(run.wavefunction.is_some());
    }

    #[test]
    fn run_ceh_guess() {
        let parsed = Cli::try_parse_from([
            "tb",
            "run",
            "tests/parity_systems/BF3.xyz",
            "--guess",
            "ceh",
        ]);

        if let Err(err) = parsed {
            panic!("tb run should accept the Fortran CEH guess option: {err}");
        }
    }

    #[test]
    fn mixer_broyden() {
        let mut settings = AccuracySettings::default();
        apply_mixer_opts(&mut settings, RunMixer::Broyden, None, None, None);

        match settings.mixer {
            Some(MixerSettings::Broyden { memory, damping }) => {
                assert_eq!(memory, settings.max_iterations);
                assert_eq!(damping, 0.4);
            }
            other => panic!("expected explicit Broyden mixer, got {other:?}"),
        }
    }

    #[test]
    fn mixer_adaptive() {
        let mut settings = AccuracySettings {
            mixer_damping: Some(0.165),
            ..AccuracySettings::default()
        };
        apply_mixer_opts(
            &mut settings,
            RunMixer::AdaptiveBroyden,
            Some(12),
            Some(0.02),
            Some(0.5),
        );

        match settings.mixer {
            Some(MixerSettings::AdaptiveBroyden {
                memory,
                damping,
                min_damping,
                max_damping,
                ..
            }) => {
                assert_eq!(memory, 12);
                assert_eq!(damping, 0.165);
                assert_eq!(min_damping, 0.02);
                assert_eq!(max_damping, 0.5);
            }
            other => panic!("expected adaptive broyden, got {other:?}"),
        }
    }

    #[test]
    fn run_default_solver() {
        let cli = Cli::try_parse_from(["tb", "run", "tests/parity_systems/CeCl3.xyz"])
            .expect("tb run default invocation should parse");

        match cli.command {
            Commands::Run { solver, .. } => assert!(matches!(solver, Solver::Sygvd)),
            _ => panic!("expected run command"),
        }
    }
}
