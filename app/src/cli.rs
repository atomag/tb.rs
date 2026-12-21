use super::*;

/// tb.rs - Extended Tight-Binding Quantum Chemistry
pub(super) struct Cli {
    pub(super) command: Commands,
    pub(super) gamma_exchange_radii: Option<[Real; 2]>,
}

pub(super) enum Commands {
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
        sph_target: Option<f64>,
        input: PathBuf,
        method: Method,
        backend: tb::xtb::gxtb::scf::ExecutionPolicy,
        output: Option<PathBuf>,
    },

    Property {
        input: PathBuf,
        method: Method,
        charge: i32,
        unpaired: usize,
        spin_pol: bool,
        kind: PropertyKind,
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
pub(super) enum Method {
    /// GFN2-xTB method (default)
    Gfn2,
    /// g-xTB method
    Gxtb,
    /// CEH (Charge Extended Hückel) method
    Ceh,
}

/// Accuracy levels
#[derive(Debug, Clone, Copy)]
pub(super) enum Accuracy {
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
pub(super) enum Guess {
    /// Fortran-style SAD population guess
    Sad,
    /// EEQ charge-initialized SCC guess
    Eeq,
    /// CEH charge-initialized SCC guess
    Ceh,
}

/// Generalized eigensolver backend
#[derive(Debug, Clone, Copy)]
pub(super) enum Solver {
    /// Rust SYGVD/DSYEVD divide-and-conquer path
    Sygvd,
    /// Rust SYGVR/partial eigensolver path
    Sygvr,
}

/// Optional response/analysis property selector.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum PropertyKind {
    /// D4 reference atomic static polarizabilities.
    AtomicD4Polarizabilities,
    /// Molecular static polarizability from the orbital response.
    MolecularPolarizability,
    /// Electronic excitation spectrum.
    Excitations,
}

/// SCC mixer algorithm
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum RunMixer {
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
    pub(super) fn parse() -> Self {
        Self::try_parse_from(std::env::args_os()).unwrap_or_else(|err| err.exit())
    }

    pub(super) fn try_parse_from<I, T>(args: I) -> std::result::Result<Self, clap::Error>
    where
        I: IntoIterator<Item = T>,
        T: Into<OsString> + Clone,
    {
        let matches = cli_cmd().try_get_matches_from(args)?;
        Ok(Self::from_matches(&matches))
    }

    pub(super) fn from_matches(matches: &ArgMatches) -> Self {
        let (command, matches) = matches
            .subcommand()
            .expect("clap requires a subcommand before dispatch");
        let gamma_exchange_radii = matches
            .get_many::<Real>("gamma_exchange_radii")
            .map(|values| {
                let values = values.copied().collect::<Vec<_>>();
                [values[0], values[1]]
            });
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
                sph_target: matches.get_flag("sph").then(|| {
                    matches.get_one::<f64>("sph-rmsd").copied().unwrap_or(0.10)
                }),
                input: path_arg(matches, "input"),
                method: Method::parse(str_arg(matches, "method")),
                backend: match str_arg(matches, "backend") {
                    "cpu" => tb::xtb::gxtb::scf::ExecutionPolicy::cpu_reference(),
                    "webgpu" | "resident-webgpu" => {
                        tb::xtb::gxtb::scf::ExecutionPolicy::resident_webgpu_required()
                    }
                    _ => unreachable!("clap validated frequency backend"),
                },
                output: opt_path(matches, "output"),
            },
            "property" => Commands::Property {
                input: path_arg(matches, "input"),
                method: Method::parse(str_arg(matches, "method")),
                charge: val_arg(matches, "charge"),
                unpaired: val_arg(matches, "unpaired"),
                spin_pol: matches.get_flag("spin_pol"),
                kind: PropertyKind::parse(str_arg(matches, "kind")),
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
        Self {
            command,
            gamma_exchange_radii,
        }
    }
}

impl Method {
    const VALUES: &'static [&'static str] = &["gfn2", "gxtb", "ceh"];

    pub(super) fn parse(value: &str) -> Self {
        match value {
            "gfn2" => Self::Gfn2,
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

    pub(super) fn parse(value: &str) -> Self {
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

    pub(super) fn parse(value: &str) -> Self {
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

    pub(super) fn parse(value: &str) -> Self {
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

    pub(super) fn parse(value: &str) -> Self {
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

    pub(super) fn parse(value: &str) -> Self {
        match value {
            "atomic-d4-polarizabilities" => Self::AtomicD4Polarizabilities,
            "molecular-polarizability" => Self::MolecularPolarizability,
            "excitations" => Self::Excitations,
            _ => unreachable!("clap validated property kind value '{value}'"),
        }
    }
}

pub(super) fn cli_cmd() -> ClapCommand {
    ClapCommand::new("tb")
        .about("Extended tight-binding quantum chemistry calculations")
        .version(env!("CARGO_PKG_VERSION"))
        .subcommand_required(true)
        .arg_required_else_help(true)
        .arg(Arg::new("gamma_exchange_radii")
            .long("gxtb-exchange-radii")
            .value_names(["RD_BOHR", "RC_BOHR"])
            .num_args(2)
            .value_parser(value_parser!(Real))
            .global(true)
            .help("Fixed Gamma exchange radii in bohr; converge with the periodic g-xTB supercell"))
        .subcommand(run_cmd())
        .subcommand(energy_cmd())
        .subcommand(opt_cmd())
        .subcommand(freq_cmd())
        .subcommand(property_cmd())
        .subcommand(md_cmd())
}

pub(super) fn run_cmd() -> ClapCommand {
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
                .help("Project equivalent disconnected SCF AO-block state variables")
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

pub(super) fn energy_cmd() -> ClapCommand {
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

pub(super) fn opt_cmd() -> ClapCommand {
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

pub(super) fn freq_cmd() -> ClapCommand {
    ClapCommand::new("frequencies")
        .about("Calculate the analytical nuclear Hessian")
        .arg(
            Arg::new("sph")
                .long("sph")
                .action(ArgAction::SetTrue)
                .help("Relax with an RMSD restraint and compute the biased Hessian (molecular g-xTB)"),
        )
        .arg(
            Arg::new("sph-rmsd")
                .long("sph-rmsd")
                .requires("sph")
                .value_name("ANGSTROM")
                .value_parser(value_parser!(f64))
                .help("Target aligned RMSD in Å for SPH (default 0.10)"),
        )
        .arg(input_arg())
        .arg(method_arg())
        .arg(
            Arg::new("backend")
                .long("backend")
                .value_parser(["cpu", "webgpu", "resident-webgpu"])
                .default_value("cpu")
                .help("Execution backend; g-xTB GPU requires a build with --features webgpu"),
        )
        .arg(output_arg())
}

pub(super) fn property_cmd() -> ClapCommand {
    ClapCommand::new("property")
        .about("Compute optional response and analysis properties")
        .arg(input_arg())
        .arg(method_arg().default_value("gxtb"))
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

pub(super) fn md_cmd() -> ClapCommand {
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

pub(super) fn input_arg() -> Arg {
    Arg::new("input")
        .help("Input geometry file")
        .value_name("FILE")
        .required(true)
        .value_parser(value_parser!(PathBuf))
}
pub(super) fn method_arg() -> Arg {
    Arg::new("method")
        .short('m')
        .long("method")
        .help("Method to use (gfn2, gxtb, or ceh)")
        .value_parser(value_names(Method::VALUES))
        .default_value("gfn2")
}

pub(super) fn charge_arg() -> Arg {
    Arg::new("charge")
        .short('c')
        .long("charge")
        .alias("chrg")
        .help("Charge of the system")
        .default_value("0")
        .allow_hyphen_values(true)
        .value_parser(value_parser!(i32))
}

pub(super) fn unpaired_arg() -> Arg {
    Arg::new("unpaired")
        .short('U')
        .long("unpaired")
        .alias("uhf")
        .help("Number of unpaired electrons")
        .default_value("0")
        .value_parser(value_parser!(usize))
}

pub(super) fn spin_arg() -> Arg {
    Arg::new("spin_pol")
        .long("spin-polarized")
        .help("Use the spin-polarized xTB Hamiltonian")
        .action(ArgAction::SetTrue)
}

pub(super) fn accuracy_arg() -> Arg {
    Arg::new("accuracy")
        .short('a')
        .long("accuracy")
        .help("Accuracy level")
        .value_parser(value_names(Accuracy::VALUES))
        .default_value("normal")
}

pub(super) fn guess_arg() -> Arg {
    Arg::new("guess")
        .long("guess")
        .help("SCF initial guess")
        .value_parser(value_names(Guess::VALUES))
        .default_value("sad")
}

pub(super) fn solver_arg() -> Arg {
    Arg::new("solver")
        .long("solver")
        .help("Generalized eigensolver used for AO diagonalization")
        .value_parser(value_names(Solver::VALUES))
        .default_value("sygvd")
}

pub(super) fn output_arg() -> Arg {
    Arg::new("output")
        .short('o')
        .long("output")
        .help("Output file")
        .value_name("FILE")
        .value_parser(value_parser!(PathBuf))
}

pub(super) fn str_arg<'a>(matches: &'a ArgMatches, name: &str) -> &'a str {
    matches
        .get_one::<String>(name)
        .map(String::as_str)
        .expect("clap populated required string argument")
}

pub(super) fn value_names(values: &'static [&'static str]) -> PossibleValuesParser {
    PossibleValuesParser::new(values.iter().copied())
}

pub(super) fn val_arg<T>(matches: &ArgMatches, name: &str) -> T
where
    T: Copy + Send + Sync + 'static,
{
    *matches
        .get_one::<T>(name)
        .expect("clap populated required typed argument")
}

pub(super) fn opt_arg<T>(matches: &ArgMatches, name: &str) -> Option<T>
where
    T: Copy + Send + Sync + 'static,
{
    matches.get_one::<T>(name).copied()
}

pub(super) fn opt_string(matches: &ArgMatches, name: &str) -> Option<String> {
    matches.get_one::<String>(name).cloned()
}

pub(super) fn path_arg(matches: &ArgMatches, name: &str) -> PathBuf {
    matches
        .get_one::<PathBuf>(name)
        .expect("clap populated required path argument")
        .clone()
}

pub(super) fn opt_path(matches: &ArgMatches, name: &str) -> Option<PathBuf> {
    matches.get_one::<PathBuf>(name).cloned()
}

pub(super) fn string_values(matches: &ArgMatches, name: &str) -> Vec<String> {
    matches
        .get_many::<String>(name)
        .map(|values| values.cloned().collect())
        .unwrap_or_default()
}
