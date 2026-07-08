//! Minimal g-xTB parity probe.
//!
//! This binary exists outside the public `tb` UX so parity scripts can compare
//! the reference `xtb --gxtb --sp --verbose` executable against the Rust
//! `XtbCalculator::gxtb` path with a stable key-value output.

use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use mctc::env::Real;
use mctc::io::{read_structure, CoordinateUnit, Structure};
use ndarray::{Array1, Array2, Array3};
use tblite::container::ContainerCache;
use tblite::disp::{D4Dispersion, DispersionType};
use tblite::scf::{
    gxtb_printed_component_layers, scf_dynamic_slot_source_fingerprints,
    scf_next_scf_dynamic_scalar_content_ownership, scf_next_scf_dynamic_scalar_slots, InitialGuess,
    ScfEigensolver, ScfProgressCallback,
};
use tblite::wavefunction::mulliken::get_mulliken_shell_charges;
use tblite::wavefunction::Wavefunction;
use tblite::xtb::acp::GxtbPbcAcpContraction;
use tblite::xtb::calculator::XtbCalculator;
use tblite::xtb::gxtb_aes::GxtbAnisotropicElectrostatics;
use tblite::xtb::gxtb_exchange::{
    gxtb_fock_charge_exchange_scaling_by_atom_shell,
    gxtb_get_kfock_hadamard_alias_inputs_from_pre_worker_stage, gxtb_kfock_hadamard_add_aliases,
    gxtb_kfock_pre_stage_symmetric_factor, GxtbKfockCluster1ScaleFields, GxtbMfxOfxDenseFock,
    GXTB_EXCHANGE_TRACE_ENV,
};
use tblite::xtb::gxtb_shell_tb::{GxtbShellTbRuntime, GXTB_SHELL_TB_POTENTIAL_TRACE_ENV};
use tblite::xtb::gxtb_spin::{GxtbSpinPolarization, GXTB_SPIN_TRACE_ENV};
use tblite::xtb::singlepoint::{
    xtb_gxtb_fixed_density_electronic_matrices, xtb_singlepoint,
    xtb_singlepoint_with_electronic_matrices, AccuracySettings,
};
use tblite::xtb::{GxtbModel, GxtbModelCache, GxtbRepulsionInput};
use tblite::Context as TbliteContext;

const STRICT_GXTB_COULOMB_BOUNDARY_ENV: &str = "TB_GXTB_STRICT_COULOMB_BOUNDARY";

#[derive(Debug, Clone)]
struct ProbeOptions {
    input: PathBuf,
    charge: i32,
    unpaired: usize,
    trace_scf: bool,
    trace_components: bool,
    trace_matrices: bool,
    trace_one_electron_matrices: bool,
    trace_one_electron_response: bool,
    trace_pbc_acp_variants: bool,
    trace_shell_tb_potentials: bool,
    trace_exchange: bool,
    trace_kfock_audit: bool,
    trace_xtbrestart_fixed_point: bool,
    trace_spin: bool,
    strict_coulomb_boundary: bool,
    start_from_xtbrestart: bool,
    prescf_only: bool,
    fixed_density_only: bool,
    xtbrestart: Option<PathBuf>,
    binary_log: Option<PathBuf>,
}

#[derive(Debug, Clone)]
struct XtbRestart {
    version: i64,
    method: i64,
    natoms: usize,
    nshells: usize,
    nelec: i64,
    uhf: i64,
    shell_charge: Vec<Real>,
    shell_spin: Vec<Real>,
    /// Recovery 2026-07-08:
    /// `xtbrestart` records 2 and 3 are the source-state CAMM buffers that the
    /// released binary feeds to `xtb_aespot_mp_setvsdq_` immediately before the
    /// two `addanisotropich1_` Fock insertion calls.  They must not be silently
    /// reconstructed from the serialized density record during closed-binary
    /// fixed-density replay: record 4 is a replay density state, while records
    /// 2/3 are the accepted `mpop2_/mcharge_` multipole source state.
    atomic_dipoles: Array2<Real>,
    atomic_quadrupoles: Array2<Real>,
    density: Vec<Array2<Real>>,
}

fn main() {
    if let Err(err) = run() {
        eprintln!("Error: {err:#}");
        std::process::exit(1);
    }
}

fn run() -> Result<()> {
    let args = std::env::args().collect::<Vec<_>>();
    if args.len() < 2 || args.iter().any(|arg| arg == "-h" || arg == "--help") {
        print_usage(&args[0]);
        if args.len() < 2 {
            std::process::exit(2);
        }
        return Ok(());
    }

    let options = parse_options(&args)?;
    if options.start_from_xtbrestart && options.xtbrestart.is_none() {
        return Err(anyhow::anyhow!(
            "--start-from-xtbrestart requires --xtbrestart <path>"
        ));
    }
    if options.fixed_density_only && options.xtbrestart.is_none() {
        return Err(anyhow::anyhow!(
            "--fixed-density-only requires --xtbrestart <path>"
        ));
    }
    if options.prescf_only && options.fixed_density_only {
        return Err(anyhow::anyhow!(
            "--prescf-only cannot be combined with --fixed-density-only"
        ));
    }

    if options.trace_components {
        // The SCF component printer is intentionally environment-gated in the
        // library. The probe exposes it as a stable parity CLI flag so reference
        // comparisons can capture `e_el`, shell-TB, MFX/OFX, spin, AES, and any
        // accidental dispersion coupling in one log.
        std::env::set_var("TB_DEBUG_ENERGY", "1");
        std::env::set_var("TB_DEBUG_CLASSICAL", "1");
    }
    if options.trace_shell_tb_potentials {
        // Emit per-component shell/atom potential vectors from the existing
        // g-xTB shell-TB runtime. This is intentionally a probe flag rather
        // than another one-off binary so matrix/potential parity work remains
        // centralized.
        std::env::set_var(GXTB_SHELL_TB_POTENTIAL_TRACE_ENV, "1");
    }
    if options.trace_exchange {
        // Split the dense exchange scalar into MFX and OFX pieces. This is the
        // binary-recovery target for the one-center local exchange residuals.
        std::env::set_var(GXTB_EXCHANGE_TRACE_ENV, "1");
    }
    if options.trace_spin {
        // Emit the g-xTB onsite spin energy and magnetization potential split.
        std::env::set_var(GXTB_SPIN_TRACE_ENV, "1");
    }
    if options.strict_coulomb_boundary {
        // Diagnostic parity mode for the recovered binary ownership boundary.
        // The default keeps the legacy stabilizer until the g-xTB TB2 potential
        // is matrix-parity clean for neutral organic molecules.
        std::env::set_var(STRICT_GXTB_COULOMB_BOUNDARY_ENV, "1");
    }

    let mut structure = read_structure(&options.input, None, input_coordinate_unit(&options.input))
        .with_context(|| format!("failed to read input geometry {}", options.input.display()))?;
    structure.total_charge = options.charge as Real;
    structure.num_unpaired = options.unpaired;

    let calc = XtbCalculator::gxtb(&structure).with_context(|| {
        format!(
            "failed to construct g-xTB calculator for {}",
            options.input.display()
        )
    })?;
    let gxtb_model = GxtbModel::from_gxtb_tables(&structure)?;
    let prepared_components = gxtb_model
        .prepare_pre_scf_components_with_gxtb_defaults(&structure, structure.total_charge)?;

    if options.prescf_only {
        println!("prescf_only=true");
        println!("input={}", options.input.display());
        println!("method=gxtb");
        println!("charge={}", options.charge);
        println!("unpaired={}", options.unpaired);
        println!("natoms={}", structure.natoms);
        println!(
            "nao_prescf={}",
            prepared_components.one_electron.hamiltonian.nrows()
        );
        println!(
            "ntranslations={}",
            prepared_components.state.translations().nrows()
        );
        println!(
            "prescf_qvszp_charges={:?}",
            prepared_components.state.qvszp_charges()
        );
        println!(
            "prescf_eeqbc_charges={:?}",
            prepared_components.state.eeqbc_charges()
        );
        println!(
            "prescf_eeqbc_cn={:?}",
            prepared_components.state.coordination_numbers().eeqbc()
        );
        println!(
            "prescf_qvszp_cn={:?}",
            prepared_components.state.coordination_numbers().qvszp()
        );
        println!(
            "prescf_qvszp_qeff={:?}",
            prepared_components.state.qvszp_effective_charges()
        );
        println!(
            "prescf_h0_qvszp_qeff={:?}",
            prepared_components.state.h0_qvszp_effective_charges()
        );
        if options.trace_one_electron_matrices {
            print_gxtb_one_electron_matrix_audit(&prepared_components)?;
        }
        if options.trace_pbc_acp_variants {
            print_gxtb_pbc_acp_variant_audit(&gxtb_model, &structure, &prepared_components)?;
        }
        return Ok(());
    }

    let mut wfn = Wavefunction::new(&calc.basis, &structure)?;
    initialize_reference_occupations_for_probe(&mut wfn, &calc, &structure);
    let mut settings = AccuracySettings {
        initial_guess: Some(InitialGuess::Sad),
        eigensolver: ScfEigensolver::Sygvd,
        ..AccuracySettings::default()
    };
    if options.start_from_xtbrestart || options.fixed_density_only {
        let path = options
            .xtbrestart
            .as_ref()
            .expect("validated xtbrestart path");
        let restart = read_xtbrestart(path)?;
        wfn.nuhf = options.unpaired as Real;
        let nspin = if options.unpaired > 0 { 2 } else { 1 };
        wfn.initialize_occupation(structure.nelectrons(), nspin);
        initialize_reference_occupations_for_probe(&mut wfn, &calc, &structure);
        let adapted_density = adapt_restart_density_to_wavefunction_spin(&restart, &wfn)?;
        wfn = build_restart_wavefunction_for_component_eval(&restart, &wfn, &adapted_density)?;
    }
    if options.fixed_density_only {
        let path = options
            .xtbrestart
            .as_ref()
            .expect("validated xtbrestart path");
        let restart = read_xtbrestart(path)?;
        let electronic_matrices =
            xtb_gxtb_fixed_density_electronic_matrices(&structure, &calc, &wfn, settings.clone())?;
        let components = calc.compute_gxtb_classical_energy_components(&structure)?;
        let d4_summary = calc.compute_gxtb_d4_summary_source_from_wavefunction(&structure, &wfn)?;

        println!("input={}", options.input.display());
        println!("method=gxtb");
        println!("charge={}", options.charge);
        println!("unpaired={}", options.unpaired);
        println!("trace_scf={}", options.trace_scf);
        println!("trace_components={}", options.trace_components);
        println!("trace_matrices={}", options.trace_matrices);
        println!(
            "trace_one_electron_matrices={}",
            options.trace_one_electron_matrices
        );
        println!(
            "trace_one_electron_response={}",
            options.trace_one_electron_response
        );
        println!("trace_pbc_acp_variants={}", options.trace_pbc_acp_variants);
        println!(
            "trace_shell_tb_potentials={}",
            options.trace_shell_tb_potentials
        );
        println!("trace_exchange={}", options.trace_exchange);
        println!("trace_kfock_audit={}", options.trace_kfock_audit);
        println!(
            "trace_xtbrestart_fixed_point={}",
            options.trace_xtbrestart_fixed_point
        );
        println!("trace_spin={}", options.trace_spin);
        println!(
            "strict_coulomb_boundary={}",
            options.strict_coulomb_boundary
        );
        println!("start_from_xtbrestart={}", options.start_from_xtbrestart);
        println!("prescf_only={}", options.prescf_only);
        println!("fixed_density_only={}", options.fixed_density_only);
        println!("xtbrestart_present={}", options.xtbrestart.is_some());
        println!("binary_log_present={}", options.binary_log.is_some());
        println!("natoms={}", structure.natoms);
        println!("nao={}", calc.nao());
        println!("nsh={}", calc.nsh());
        println!("nspin={}", wfn.nspin);
        println!("converged=fixed_density_only");
        println!("iterations=0");
        println!("total_energy_hartree=nan");
        println!("scf_energy_hartree=nan");
        println!("classical_energy_hartree=nan");
        println!(
            "component_atomic_increment_hartree={:.16e}",
            components.atomic_increment_energy
        );
        println!(
            "component_repulsion_prescf_hartree={:.16e}",
            components.repulsion_energy
        );
        println!(
            "component_dispersion_hartree={:.16e}",
            components.dispersion_energy
        );
        println!(
            "component_dispersion_scf_pair_hartree={:.16e}",
            d4_summary.two_body_pair_energy
        );
        println!(
            "component_dispersion_nonscf_atm_hartree={:.16e}",
            d4_summary.atm_three_body_energy
        );
        println!(
            "component_dispersion_summary_hartree={:.16e}",
            d4_summary.total_energy
        );
        println!(
            "component_interactions_hartree={:.16e}",
            components.interaction_energy
        );
        print_one_electron_energy("fixed_density", &prepared_components, &wfn.density)?;
        if options.trace_one_electron_matrices {
            print_gxtb_one_electron_matrix_audit(&prepared_components)?;
        }
        if options.trace_one_electron_response {
            print_gxtb_one_electron_response_audit(
                &gxtb_model,
                &structure,
                &prepared_components,
                &wfn,
                &wfn.density,
            )?;
        }
        if options.trace_pbc_acp_variants {
            print_gxtb_pbc_acp_variant_audit(&gxtb_model, &structure, &prepared_components)?;
        }
        if let Some(charges) = wfn.qat.first() {
            println!("qat_charge={}", join(charges.iter().copied()));
        }
        if wfn.qat.len() > 1 {
            println!("qat_spin={}", join(wfn.qat[1].iter().copied()));
        }
        if let Some(shell_charges) = wfn.qsh.first() {
            println!("qsh_charge={}", join(shell_charges.iter().copied()));
        }
        if wfn.qsh.len() > 1 {
            println!("qsh_spin={}", join(wfn.qsh[1].iter().copied()));
        }
        if options.trace_matrices {
            print_matrix_stats("overlap", &electronic_matrices.overlap);
            for (ispin, density) in wfn.density.iter().enumerate() {
                print_matrix_stats(&format!("density_spin{ispin}"), density);
            }
            if let Some(channels) = electronic_matrices.hamiltonian.as_ref() {
                println!("matrix_hamiltonian_spins={}", channels.len());
                for (ispin, hamiltonian) in channels.iter().enumerate() {
                    print_matrix_stats(&format!("hamiltonian_spin{ispin}"), hamiltonian);
                }
            }
        }
        print_xtbrestart_report(
            path,
            &restart,
            &structure,
            &calc,
            &wfn,
            &prepared_components,
            Some(&components),
            Some(&electronic_matrices.overlap),
            electronic_matrices.hamiltonian.as_deref(),
            options.trace_kfock_audit,
            options.trace_xtbrestart_fixed_point,
            options.binary_log.as_deref(),
        )?;
        return Ok(());
    }
    if options.trace_scf {
        settings.scf_progress = Some(ScfProgressCallback::new(|progress| {
            eprintln!(
                "TRACE_SCF iter={} max={} energy={:.16e} delta_e={:.6e} density_rmsd={:.6e} orbital_gradient={:.6e} status={:?}",
                progress.iteration,
                progress.max_iterations,
                progress.energy,
                progress.delta_e,
                progress.density_rmsd,
                progress.orbital_gradient,
                progress.status
            );
        }));
    }
    let needs_electronic_matrices = options.trace_matrices || options.xtbrestart.is_some();
    let (result, electronic_matrices) = if needs_electronic_matrices {
        let (result, matrices) = xtb_singlepoint_with_electronic_matrices(
            &structure,
            &calc,
            &mut wfn,
            settings,
            options.trace_matrices,
        )?;
        (result, Some(matrices))
    } else {
        (
            xtb_singlepoint(&structure, &calc, &mut wfn, settings)?,
            None,
        )
    };
    let components = calc.compute_gxtb_classical_energy_components(&structure)?;
    let d4_summary = calc.compute_gxtb_d4_summary_source_from_wavefunction(&structure, &wfn)?;

    println!("input={}", options.input.display());
    println!("method=gxtb");
    println!("charge={}", options.charge);
    println!("unpaired={}", options.unpaired);
    println!("trace_scf={}", options.trace_scf);
    println!("trace_components={}", options.trace_components);
    println!("trace_matrices={}", options.trace_matrices);
    println!(
        "trace_one_electron_matrices={}",
        options.trace_one_electron_matrices
    );
    println!(
        "trace_one_electron_response={}",
        options.trace_one_electron_response
    );
    println!("trace_pbc_acp_variants={}", options.trace_pbc_acp_variants);
    println!(
        "trace_shell_tb_potentials={}",
        options.trace_shell_tb_potentials
    );
    println!("trace_exchange={}", options.trace_exchange);
    println!("trace_kfock_audit={}", options.trace_kfock_audit);
    println!(
        "trace_xtbrestart_fixed_point={}",
        options.trace_xtbrestart_fixed_point
    );
    println!("trace_spin={}", options.trace_spin);
    println!(
        "strict_coulomb_boundary={}",
        options.strict_coulomb_boundary
    );
    println!("start_from_xtbrestart={}", options.start_from_xtbrestart);
    println!("prescf_only={}", options.prescf_only);
    println!("fixed_density_only={}", options.fixed_density_only);
    println!("xtbrestart_present={}", options.xtbrestart.is_some());
    println!("natoms={}", structure.natoms);
    println!("nao={}", calc.nao());
    println!("nsh={}", calc.nsh());
    println!("nspin={}", wfn.nspin);
    println!("converged={}", result.converged);
    println!("iterations={}", result.iterations);
    println!("total_energy_hartree={:.16e}", result.energy);
    println!("scf_energy_hartree={:.16e}", result.scf_energy);
    println!("classical_energy_hartree={:.16e}", result.classical_energy);
    println!(
        "component_atomic_increment_hartree={:.16e}",
        components.atomic_increment_energy
    );
    println!(
        "component_repulsion_prescf_hartree={:.16e}",
        components.repulsion_energy
    );
    println!(
        "component_dispersion_hartree={:.16e}",
        components.dispersion_energy
    );
    println!(
        "component_dispersion_scf_pair_hartree={:.16e}",
        d4_summary.two_body_pair_energy
    );
    println!(
        "component_dispersion_nonscf_atm_hartree={:.16e}",
        d4_summary.atm_three_body_energy
    );
    println!(
        "component_dispersion_summary_hartree={:.16e}",
        d4_summary.total_energy
    );
    println!(
        "component_interactions_hartree={:.16e}",
        components.interaction_energy
    );
    print_one_electron_energy("scf_density", &prepared_components, &wfn.density)?;
    if options.trace_one_electron_matrices {
        print_gxtb_one_electron_matrix_audit(&prepared_components)?;
    }
    if options.trace_one_electron_response {
        print_gxtb_one_electron_response_audit(
            &gxtb_model,
            &structure,
            &prepared_components,
            &wfn,
            &wfn.density,
        )?;
    }
    if options.trace_pbc_acp_variants {
        print_gxtb_pbc_acp_variant_audit(&gxtb_model, &structure, &prepared_components)?;
    }

    if let Some(charges) = wfn.qat.first() {
        println!("qat_charge={}", join(charges.iter().copied()));
    }
    if wfn.qat.len() > 1 {
        println!("qat_spin={}", join(wfn.qat[1].iter().copied()));
    }
    if let Some(shell_charges) = wfn.qsh.first() {
        println!("qsh_charge={}", join(shell_charges.iter().copied()));
    }
    if wfn.qsh.len() > 1 {
        println!("qsh_spin={}", join(wfn.qsh[1].iter().copied()));
    }

    if options.trace_matrices {
        if let Some(matrices) = electronic_matrices.as_ref() {
            print_matrix_stats("overlap", &matrices.overlap);
            for (ispin, density) in wfn.density.iter().enumerate() {
                print_matrix_stats(&format!("density_spin{ispin}"), density);
            }
            match matrices.hamiltonian.as_ref() {
                Some(channels) => {
                    println!("matrix_hamiltonian_spins={}", channels.len());
                    for (ispin, hamiltonian) in channels.iter().enumerate() {
                        print_matrix_stats(&format!("hamiltonian_spin{ispin}"), hamiltonian);
                    }
                }
                None => println!("matrix_hamiltonian_spins=0"),
            }
        }
    }

    if let Some(path) = options.xtbrestart.as_ref() {
        let restart = read_xtbrestart(path)?;
        let overlap = electronic_matrices
            .as_ref()
            .map(|matrices| &matrices.overlap);
        let hamiltonian = electronic_matrices
            .as_ref()
            .and_then(|matrices| matrices.hamiltonian.as_deref());
        print_xtbrestart_report(
            path,
            &restart,
            &structure,
            &calc,
            &wfn,
            &prepared_components,
            None,
            overlap,
            hamiltonian,
            options.trace_kfock_audit,
            options.trace_xtbrestart_fixed_point,
            options.binary_log.as_deref(),
        )?;
    }

    Ok(())
}

fn input_coordinate_unit(path: &Path) -> CoordinateUnit {
    match path
        .extension()
        .and_then(|ext| ext.to_str())
        .map(|ext| ext.to_ascii_lowercase())
    {
        Some(ext) if ext == "coord" => CoordinateUnit::Bohr,
        _ => CoordinateUnit::Angstrom,
    }
}

fn parse_options(args: &[String]) -> Result<ProbeOptions> {
    let mut positional = Vec::new();
    let mut trace_scf = false;
    let mut trace_components = false;
    let mut trace_matrices = false;
    let mut trace_one_electron_matrices = false;
    let mut trace_one_electron_response = false;
    let mut trace_pbc_acp_variants = false;
    let mut trace_shell_tb_potentials = false;
    let mut trace_exchange = false;
    let mut trace_kfock_audit = false;
    let mut trace_xtbrestart_fixed_point = false;
    let mut trace_spin = false;
    let mut strict_coulomb_boundary = false;
    let mut start_from_xtbrestart = false;
    let mut prescf_only = false;
    let mut fixed_density_only = false;
    let mut xtbrestart = None;
    let mut binary_log = None;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--trace-scf" => trace_scf = true,
            "--trace-components" => trace_components = true,
            "--trace-matrices" => trace_matrices = true,
            "--trace-one-electron-matrices" => trace_one_electron_matrices = true,
            "--trace-one-electron-response" => trace_one_electron_response = true,
            "--trace-pbc-acp-variants" => trace_pbc_acp_variants = true,
            "--trace-shell-tb-potentials" => trace_shell_tb_potentials = true,
            "--trace-exchange" => trace_exchange = true,
            "--trace-kfock-audit" => trace_kfock_audit = true,
            "--trace-xtbrestart-fixed-point" => trace_xtbrestart_fixed_point = true,
            "--trace-spin" => trace_spin = true,
            "--strict-coulomb-boundary" => strict_coulomb_boundary = true,
            "--start-from-xtbrestart" => start_from_xtbrestart = true,
            "--prescf-only" => prescf_only = true,
            "--fixed-density-only" => fixed_density_only = true,
            "--xtbrestart" => {
                i += 1;
                let path = args
                    .get(i)
                    .ok_or_else(|| anyhow::anyhow!("--xtbrestart requires a path"))?;
                xtbrestart = Some(PathBuf::from(path));
            }
            "--binary-log" => {
                i += 1;
                let path = args
                    .get(i)
                    .ok_or_else(|| anyhow::anyhow!("--binary-log requires a path"))?;
                binary_log = Some(PathBuf::from(path));
            }
            flag if flag.starts_with("--") => {
                return Err(anyhow::anyhow!("unknown g-xTB probe flag `{flag}`"));
            }
            value => positional.push(value.to_string()),
        }
        i += 1;
    }

    let input = positional
        .first()
        .map(PathBuf::from)
        .ok_or_else(|| anyhow::anyhow!("missing input geometry"))?;
    let charge = parse_positional(&positional, 1, 0_i32, "charge")?;
    let unpaired = parse_positional(&positional, 2, 0_usize, "unpaired")?;

    Ok(ProbeOptions {
        input,
        charge,
        unpaired,
        trace_scf,
        trace_components,
        trace_matrices,
        trace_one_electron_matrices,
        trace_one_electron_response,
        trace_pbc_acp_variants,
        trace_shell_tb_potentials,
        trace_exchange,
        trace_kfock_audit,
        trace_xtbrestart_fixed_point,
        trace_spin,
        strict_coulomb_boundary,
        start_from_xtbrestart,
        prescf_only,
        fixed_density_only,
        xtbrestart,
        binary_log,
    })
}

fn parse_positional<T>(args: &[String], index: usize, default: T, name: &str) -> Result<T>
where
    T: std::str::FromStr + Copy,
    T::Err: std::fmt::Display,
{
    match args.get(index) {
        Some(raw) => raw
            .parse::<T>()
            .map_err(|err| anyhow::anyhow!("failed to parse {name} `{raw}`: {err}")),
        None => Ok(default),
    }
}

fn read_xtbrestart(path: &Path) -> Result<XtbRestart> {
    let records = read_fortran_records(path)
        .with_context(|| format!("failed to read xtbrestart {}", path.display()))?;
    if records.len() < 5 {
        return Err(anyhow::anyhow!(
            "xtbrestart {} has {} Fortran records, expected at least 5",
            path.display(),
            records.len()
        ));
    }

    let header = read_i64_record(&records[0])?;
    if header.len() < 6 {
        return Err(anyhow::anyhow!(
            "xtbrestart {} header has {} int64 fields, expected at least 6",
            path.display(),
            header.len()
        ));
    }
    let natoms = usize::try_from(header[2])
        .map_err(|_| anyhow::anyhow!("invalid xtbrestart natoms {}", header[2]))?;
    let nshells = usize::try_from(header[3])
        .map_err(|_| anyhow::anyhow!("invalid xtbrestart nshells {}", header[3]))?;
    let shell_record = read_f64_record(&records[1])?;
    if shell_record.len() < nshells {
        return Err(anyhow::anyhow!(
            "xtbrestart {} shell record has {} doubles, expected at least {} shell charges",
            path.display(),
            shell_record.len(),
            nshells
        ));
    }
    let shell_charge = shell_record[..nshells].to_vec();
    let shell_spin = if shell_record.len() >= 2 * nshells {
        shell_record[nshells..2 * nshells].to_vec()
    } else {
        // Closed-shell/restricted g-xTB restart files store only the shell-charge
        // vector in this record. The unrestricted/open-shell writer appends
        // shell magnetizations after the charge block.
        vec![0.0; nshells]
    };
    let atomic_dipoles = decode_atom_major_matrix_record(&records[2], 3, natoms, "atomic dipoles")
        .with_context(|| {
            format!(
                "failed to decode xtbrestart {} record 2 as atom-major dipole source",
                path.display()
            )
        })?;
    let atomic_quadrupoles =
        decode_atom_major_matrix_record(&records[3], 6, natoms, "atomic quadrupoles")
            .with_context(|| {
                format!(
                    "failed to decode xtbrestart {} record 3 as atom-major quadrupole source",
                    path.display()
                )
            })?;
    let density_record = read_f64_record(&records[4])?;
    let density = decode_density_record(&density_record)?;

    Ok(XtbRestart {
        version: header[0],
        method: header[1],
        natoms,
        nshells,
        nelec: header[4],
        uhf: header[5],
        shell_charge,
        shell_spin,
        atomic_dipoles,
        atomic_quadrupoles,
        density,
    })
}

fn read_fortran_records(path: &Path) -> Result<Vec<Vec<u8>>> {
    let bytes = fs::read(path)?;
    let mut records = Vec::new();
    let mut offset = 0usize;
    while offset < bytes.len() {
        if bytes.len() - offset < 8 {
            return Err(anyhow::anyhow!(
                "trailing {} bytes after last Fortran record",
                bytes.len() - offset
            ));
        }
        let len = u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap()) as usize;
        let start = offset + 4;
        let end = start + len;
        if end + 4 > bytes.len() {
            return Err(anyhow::anyhow!(
                "Fortran record at byte {offset} declares length {len}, beyond file length {}",
                bytes.len()
            ));
        }
        let tail = u32::from_le_bytes(bytes[end..end + 4].try_into().unwrap()) as usize;
        if tail != len {
            return Err(anyhow::anyhow!(
                "Fortran record at byte {offset} has leading length {len} but trailing length {tail}"
            ));
        }
        records.push(bytes[start..end].to_vec());
        offset = end + 4;
    }
    Ok(records)
}

fn read_i64_record(record: &[u8]) -> Result<Vec<i64>> {
    if record.len() % 8 != 0 {
        return Err(anyhow::anyhow!(
            "int64 Fortran record byte length {} is not divisible by 8",
            record.len()
        ));
    }
    Ok(record
        .chunks_exact(8)
        .map(|chunk| i64::from_le_bytes(chunk.try_into().unwrap()))
        .collect())
}

fn read_f64_record(record: &[u8]) -> Result<Vec<Real>> {
    if record.len() % 8 != 0 {
        return Err(anyhow::anyhow!(
            "float64 Fortran record byte length {} is not divisible by 8",
            record.len()
        ));
    }
    Ok(record
        .chunks_exact(8)
        .map(|chunk| f64::from_le_bytes(chunk.try_into().unwrap()) as Real)
        .collect())
}

fn decode_atom_major_matrix_record(
    record: &[u8],
    nrow: usize,
    ncol: usize,
    label: &str,
) -> Result<Array2<Real>> {
    let values = read_f64_record(record)?;
    let expected = nrow * ncol;
    if values.len() < expected || values.len() % expected != 0 {
        return Err(anyhow::anyhow!(
            "xtbrestart {label} record has {} doubles, expected one or more {expected}-double CAMM channels for {ncol} atoms and {nrow} components",
            values.len()
        ));
    }

    // Open-shell restart files append a second spin-like CAMM channel after the
    // charge-density channel, analogous to the shell-charge/shell-spin record.
    // `xtb_aespot_mp_setvsdq_` receives the charge-density CAMM channel.
    let mut out = Array2::<Real>::zeros((nrow, ncol));
    for iat in 0..ncol {
        for irow in 0..nrow {
            out[[irow, iat]] = values[iat * nrow + irow];
        }
    }
    Ok(out)
}

fn decode_density_record(values: &[Real]) -> Result<Vec<Array2<Real>>> {
    if values.is_empty() {
        return Ok(Vec::new());
    }

    for nspin in [2usize, 1usize] {
        if values.len() % nspin != 0 {
            continue;
        }
        let per_spin = values.len() / nspin;
        let nao = integer_square_root(per_spin);
        if nao * nao != per_spin {
            continue;
        }
        let mut matrices = Vec::with_capacity(nspin);
        for ispin in 0..nspin {
            let start = ispin * per_spin;
            let stop = start + per_spin;
            matrices.push(
                Array2::from_shape_vec((nao, nao), values[start..stop].to_vec())
                    .map_err(|err| anyhow::anyhow!("invalid xtbrestart density shape: {err}"))?,
            );
        }
        return Ok(matrices);
    }

    Err(anyhow::anyhow!(
        "xtbrestart density record with {} doubles cannot be decoded as 1 or 2 square AO matrices",
        values.len()
    ))
}

fn integer_square_root(value: usize) -> usize {
    (value as f64).sqrt().round() as usize
}

fn print_gxtb_one_electron_matrix_audit(
    prepared_components: &tblite::xtb::GxtbPreparedPreScfComponents,
) -> Result<()> {
    let h_eht = &prepared_components.one_electron.h_eht;
    let h_h1_anisotropy = &prepared_components.one_electron.h_h1_anisotropy;
    let h_acp = &prepared_components.one_electron.h_acp;
    let h_total = &prepared_components.one_electron.hamiltonian;

    println!("gxtb_one_electron_matrix_audit=true");
    print_matrix_stats("gxtb_h0_eht", h_eht);
    print_matrix_stats("gxtb_h0_h1_anisotropy", h_h1_anisotropy);
    print_matrix_stats("gxtb_h0_acp", h_acp);
    print_matrix_stats("gxtb_h0_total", h_total);

    if h_eht.dim() == h_h1_anisotropy.dim() && h_eht.dim() == h_acp.dim() {
        let residual = h_total - h_eht - h_h1_anisotropy - h_acp;
        print_matrix_stats(
            "gxtb_h0_total_minus_eht_minus_h1_aniso_minus_acp",
            &residual,
        );
    } else {
        println!(
            "matrix_gxtb_h0_total_minus_eht_minus_h1_aniso_minus_acp_skipped=eht_shape_{:?}_h1_shape_{:?}_acp_shape_{:?}",
            h_eht.dim(),
            h_h1_anisotropy.dim(),
            h_acp.dim()
        );
    }

    Ok(())
}

fn print_gxtb_one_electron_response_audit(
    model: &GxtbModel,
    structure: &Structure,
    prepared_components: &tblite::xtb::GxtbPreparedPreScfComponents,
    wfn: &Wavefunction,
    density: &[Array2<Real>],
) -> Result<()> {
    let replay = model.one_electron_response_replay_from_wavefunction(
        structure,
        &prepared_components.state,
        wfn,
    )?;

    println!("gxtb_one_electron_response_audit=true");
    println!(
        "gxtb_one_electron_response_source={}",
        replay.source.label()
    );
    println!("gxtb_one_electron_response_state_policy=fixed_geometry_fixed_cn_changed_atom_charge");
    println!(
        "gxtb_one_electron_response_pre_basis_nao={}",
        prepared_components.one_electron.hamiltonian.nrows()
    );
    println!(
        "gxtb_one_electron_response_replay_basis_nao={}",
        replay.one_electron.hamiltonian.nrows()
    );
    println!(
        "gxtb_one_electron_response_h0_basis_nsh={}",
        replay.h0_basis.nsh
    );
    println!(
        "gxtb_one_electron_response_acp_basis_nsh={}",
        replay.acp_basis.nsh
    );

    print_vector_stats(
        "gxtb_one_electron_response_atom_charge",
        replay.state.qvszp_charges().iter().copied(),
    );
    print_vector_stats(
        "gxtb_one_electron_response_atom_charge_minus_prescf",
        replay
            .state
            .qvszp_charges()
            .iter()
            .zip(prepared_components.state.qvszp_charges())
            .map(|(after, before)| after - before),
    );
    print_vector_stats(
        "gxtb_one_electron_response_qvszp_qeff",
        replay.state.qvszp_effective_charges().iter().copied(),
    );
    print_vector_stats(
        "gxtb_one_electron_response_qvszp_qeff_minus_prescf",
        replay
            .state
            .qvszp_effective_charges()
            .iter()
            .zip(prepared_components.state.qvszp_effective_charges())
            .map(|(after, before)| after - before),
    );
    print_vector_stats(
        "gxtb_one_electron_response_h0_qvszp_qeff",
        replay.state.h0_qvszp_effective_charges().iter().copied(),
    );
    print_vector_stats(
        "gxtb_one_electron_response_h0_qvszp_qeff_minus_prescf",
        replay
            .state
            .h0_qvszp_effective_charges()
            .iter()
            .zip(prepared_components.state.h0_qvszp_effective_charges())
            .map(|(after, before)| after - before),
    );

    let delta_eht = &replay.one_electron.h_eht - &prepared_components.one_electron.h_eht;
    let delta_acp = &replay.one_electron.h_acp - &prepared_components.one_electron.h_acp;
    let delta_total =
        &replay.one_electron.hamiltonian - &prepared_components.one_electron.hamiltonian;
    print_matrix_stats("gxtb_one_electron_response_delta_eht", &delta_eht);
    print_matrix_stats("gxtb_one_electron_response_delta_acp", &delta_acp);
    print_matrix_stats("gxtb_one_electron_response_delta_total", &delta_total);

    let mut pre_eht = 0.0;
    let mut pre_h1 = 0.0;
    let mut pre_acp = 0.0;
    let mut pre_total = 0.0;
    let mut replay_eht = 0.0;
    let mut replay_h1 = 0.0;
    let mut replay_acp = 0.0;
    let mut replay_total = 0.0;
    for channel in density {
        let pre = prepared_components.one_electron.energy(channel.view())?;
        let after = replay.one_electron.energy(channel.view())?;
        pre_eht += pre.e_eht;
        pre_h1 += pre.e_h1_anisotropy;
        pre_acp += pre.e_acp;
        pre_total += pre.total;
        replay_eht += after.e_eht;
        replay_h1 += after.e_h1_anisotropy;
        replay_acp += after.e_acp;
        replay_total += after.total;
    }
    println!(
        "gxtb_one_electron_response_prescf_density_eht_hartree={:.16e}",
        pre_eht
    );
    println!(
        "gxtb_one_electron_response_prescf_density_h1_anisotropy_hartree={:.16e}",
        pre_h1
    );
    println!(
        "gxtb_one_electron_response_prescf_density_acp_hartree={:.16e}",
        pre_acp
    );
    println!(
        "gxtb_one_electron_response_prescf_density_total_hartree={:.16e}",
        pre_total
    );
    println!(
        "gxtb_one_electron_response_accepted_density_eht_hartree={:.16e}",
        replay_eht
    );
    println!(
        "gxtb_one_electron_response_accepted_density_h1_anisotropy_hartree={:.16e}",
        replay_h1
    );
    println!(
        "gxtb_one_electron_response_accepted_density_acp_hartree={:.16e}",
        replay_acp
    );
    println!(
        "gxtb_one_electron_response_accepted_density_total_hartree={:.16e}",
        replay_total
    );
    println!(
        "gxtb_one_electron_response_delta_eht_hartree={:.16e}",
        replay_eht - pre_eht
    );
    println!(
        "gxtb_one_electron_response_delta_h1_anisotropy_hartree={:.16e}",
        replay_h1 - pre_h1
    );
    println!(
        "gxtb_one_electron_response_delta_acp_hartree={:.16e}",
        replay_acp - pre_acp
    );
    println!(
        "gxtb_one_electron_response_delta_total_hartree={:.16e}",
        replay_total - pre_total
    );

    print_gxtb_one_electron_charge_source_split_audit(
        model,
        structure,
        prepared_components,
        wfn,
        density,
    )?;
    print_gxtb_acp_cn_source_audit(model, structure, prepared_components, density)?;
    print_gxtb_h0_shell_polynomial_mode_audit(model, structure, prepared_components, density)?;

    Ok(())
}

fn print_gxtb_one_electron_charge_source_split_audit(
    model: &GxtbModel,
    structure: &Structure,
    prepared_components: &tblite::xtb::GxtbPreparedPreScfComponents,
    wfn: &Wavefunction,
    density: &[Array2<Real>],
) -> Result<()> {
    let split_replays = model.one_electron_response_replay_charge_source_split_from_wavefunction(
        structure,
        &prepared_components.state,
        wfn,
    )?;

    println!("gxtb_one_electron_charge_source_split_audit=true");
    println!(
        "gxtb_one_electron_charge_source_split_count={}",
        split_replays.len()
    );
    println!(
        "gxtb_one_electron_charge_source_split_policy=fixed_geometry_fixed_cn_no_dynamic_rebase"
    );
    println!("gxtb_one_electron_charge_source_split_equation=SI_1.2_Eq28_qA_vs_qA_EEQBC");

    for replay in &split_replays {
        let label = replay.source.label();
        print_vector_stats(
            &format!("gxtb_one_electron_split_{label}_qvszp_qeff_minus_prescf"),
            replay
                .state
                .qvszp_effective_charges()
                .iter()
                .zip(prepared_components.state.qvszp_effective_charges())
                .map(|(after, before)| after - before),
        );
        print_vector_stats(
            &format!("gxtb_one_electron_split_{label}_h0_qvszp_qeff_minus_prescf"),
            replay
                .state
                .h0_qvszp_effective_charges()
                .iter()
                .zip(prepared_components.state.h0_qvszp_effective_charges())
                .map(|(after, before)| after - before),
        );

        let delta_eht = &replay.one_electron.h_eht - &prepared_components.one_electron.h_eht;
        let delta_acp = &replay.one_electron.h_acp - &prepared_components.one_electron.h_acp;
        let delta_total =
            &replay.one_electron.hamiltonian - &prepared_components.one_electron.hamiltonian;
        print_matrix_stats(
            &format!("gxtb_one_electron_split_{label}_delta_eht"),
            &delta_eht,
        );
        print_matrix_stats(
            &format!("gxtb_one_electron_split_{label}_delta_acp"),
            &delta_acp,
        );
        print_matrix_stats(
            &format!("gxtb_one_electron_split_{label}_delta_total"),
            &delta_total,
        );

        let (pre_eht, pre_h1, pre_acp, pre_total) =
            one_electron_matrix_energy(&prepared_components.one_electron, density)?;
        let (after_eht, after_h1, after_acp, after_total) =
            one_electron_matrix_energy(&replay.one_electron, density)?;
        println!(
            "gxtb_one_electron_split_{label}_delta_eht_hartree={:.16e}",
            after_eht - pre_eht
        );
        println!(
            "gxtb_one_electron_split_{label}_delta_h1_anisotropy_hartree={:.16e}",
            after_h1 - pre_h1
        );
        println!(
            "gxtb_one_electron_split_{label}_delta_acp_hartree={:.16e}",
            after_acp - pre_acp
        );
        println!(
            "gxtb_one_electron_split_{label}_delta_total_hartree={:.16e}",
            after_total - pre_total
        );
    }

    Ok(())
}

fn print_gxtb_acp_cn_source_audit(
    model: &GxtbModel,
    structure: &Structure,
    prepared_components: &tblite::xtb::GxtbPreparedPreScfComponents,
    density: &[Array2<Real>],
) -> Result<()> {
    println!("gxtb_acp_cn_source_audit=true");
    println!("gxtb_acp_cn_source_policy=fixed_descriptor_basis_vary_eq80_cn_coefficient");

    let sources = [
        (
            "eeqbc",
            prepared_components.state.coordination_numbers().eeqbc(),
        ),
        (
            "qvszp",
            prepared_components.state.coordination_numbers().qvszp(),
        ),
        (
            "internal",
            prepared_components.state.coordination_numbers().internal(),
        ),
        (
            "d4s_rev",
            prepared_components.state.coordination_numbers().d4s_rev(),
        ),
    ];
    let reference = &prepared_components.one_electron.h_acp;

    for (label, cn) in sources {
        let h_acp = model.acp_hamiltonian_from_basis_and_coordination_numbers(
            structure,
            &prepared_components.acp_basis,
            cn,
        )?;
        print_matrix_stats(&format!("gxtb_acp_cn_source_{label}"), &h_acp);
        let delta = &h_acp - reference;
        print_matrix_stats(
            &format!("gxtb_acp_cn_source_{label}_minus_internal_default"),
            &delta,
        );

        let mut energy = 0.0;
        let mut reference_energy = 0.0;
        for channel in density {
            for row in 0..h_acp.nrows() {
                for col in 0..h_acp.ncols() {
                    energy += h_acp[[row, col]] * channel[[row, col]];
                    reference_energy += reference[[row, col]] * channel[[row, col]];
                }
            }
        }
        println!(
            "gxtb_acp_cn_source_{label}_delta_energy_hartree={:.16e}",
            energy - reference_energy
        );
    }

    Ok(())
}

fn print_gxtb_h0_shell_polynomial_mode_audit(
    model: &GxtbModel,
    structure: &Structure,
    prepared_components: &tblite::xtb::GxtbPreparedPreScfComponents,
    density: &[Array2<Real>],
) -> Result<()> {
    println!("gxtb_h0_shell_polynomial_mode_audit=true");
    println!("gxtb_h0_shell_polynomial_call_path=prescf_only_no_scf_rebase");
    println!("gxtb_h0_shell_polynomial_default=binary_recovered_sqrt_linear_quadratic");
    println!("gxtb_h0_shell_polynomial_paper_mode=paper_linear_uses_recovered_shpoly2");

    let modes: [(&str, Option<&str>); 5] = [
        ("binary_recovered", None),
        ("off", Some("off")),
        ("paper_linear", Some("paper_linear")),
        ("sqrt_linear", Some("sqrt_linear")),
        ("linear_quad", Some("linear_quad")),
    ];
    let reference = &prepared_components.one_electron.h_eht;

    for (label, mode) in modes {
        let replay = with_temp_env_var("TB_GXTB_H0_SHPOLY_MODE", mode, || {
            Ok(
                model.one_electron_hamiltonian_from_pre_scf_state_with_acp_basis_and_translations(
                    structure,
                    &prepared_components.h0_basis,
                    prepared_components.integrals.clone(),
                    &prepared_components.acp_basis,
                    &prepared_components.state,
                    prepared_components.state.translations(),
                )?,
            )
        })?;
        print_matrix_stats(&format!("gxtb_h0_shpoly_mode_{label}_eht"), &replay.h_eht);
        let delta = &replay.h_eht - reference;
        print_matrix_stats(
            &format!("gxtb_h0_shpoly_mode_{label}_eht_minus_default"),
            &delta,
        );

        let (eht, _, _, _) = one_electron_matrix_energy(&replay, density)?;
        let (ref_eht, _, _, _) =
            one_electron_matrix_energy(&prepared_components.one_electron, density)?;
        println!(
            "gxtb_h0_shpoly_mode_{label}_delta_eht_hartree={:.16e}",
            eht - ref_eht
        );
    }

    Ok(())
}

fn one_electron_matrix_energy(
    one_electron: &tblite::xtb::GxtbOneElectronHamiltonian,
    density: &[Array2<Real>],
) -> Result<(Real, Real, Real, Real)> {
    let mut e_eht = 0.0;
    let mut e_h1 = 0.0;
    let mut e_acp = 0.0;
    let mut total = 0.0;
    for channel in density {
        let energy = one_electron.energy(channel.view())?;
        e_eht += energy.e_eht;
        e_h1 += energy.e_h1_anisotropy;
        e_acp += energy.e_acp;
        total += energy.total;
    }
    Ok((e_eht, e_h1, e_acp, total))
}

fn with_temp_env_var<T, F>(key: &str, value: Option<&str>, f: F) -> Result<T>
where
    F: FnOnce() -> Result<T>,
{
    let previous = std::env::var_os(key);
    match value {
        Some(value) => std::env::set_var(key, value),
        None => std::env::remove_var(key),
    }
    let result = f();
    match previous {
        Some(previous) => std::env::set_var(key, previous),
        None => std::env::remove_var(key),
    }
    result
}

fn print_gxtb_pbc_acp_variant_audit(
    model: &GxtbModel,
    structure: &Structure,
    prepared_components: &tblite::xtb::GxtbPreparedPreScfComponents,
) -> Result<()> {
    let translations = prepared_components.state.translations();

    println!("gxtb_pbc_acp_variant_audit=true");
    println!("gxtb_pbc_acp_translation_count={}", translations.nrows());
    println!("gxtb_pbc_acp_translation_columns={}", translations.ncols());

    let variants = [
        (
            "sum_overlap_then_contract",
            GxtbPbcAcpContraction::SumOverlapThenContract,
        ),
        (
            "sum_image_hamiltonians",
            GxtbPbcAcpContraction::SumImageHamiltonians,
        ),
        (
            "central_image_symmetric",
            GxtbPbcAcpContraction::CentralImageSymmetric,
        ),
        ("central_only", GxtbPbcAcpContraction::CentralOnly),
        (
            "binary_3d_stub_zero",
            GxtbPbcAcpContraction::Binary3dStubZero,
        ),
    ];

    let default_acp = &prepared_components.one_electron.h_acp;
    let h_eht = &prepared_components.one_electron.h_eht;
    let default_total = &prepared_components.one_electron.hamiltonian;

    for (label, contraction) in variants {
        let h_acp = model.acp_hamiltonian_from_pre_scf_state_with_translations_and_contraction(
            structure,
            &prepared_components.acp_basis,
            &prepared_components.state,
            translations,
            contraction,
        )?;
        print_matrix_stats(&format!("gxtb_h0_acp_variant_{label}"), &h_acp);
        if h_acp.dim() == default_acp.dim() {
            let residual = &h_acp - default_acp;
            print_matrix_stats(
                &format!("gxtb_h0_acp_variant_{label}_minus_default"),
                &residual,
            );
        }

        if h_acp.dim() == h_eht.dim() {
            let total = h_eht + &h_acp;
            print_matrix_stats(&format!("gxtb_h0_total_variant_{label}"), &total);
            if total.dim() == default_total.dim() {
                let residual = &total - default_total;
                print_matrix_stats(
                    &format!("gxtb_h0_total_variant_{label}_minus_default"),
                    &residual,
                );
            }
        }
    }

    Ok(())
}

fn densities_to_array3(densities: &[Array2<Real>]) -> Result<Array3<Real>> {
    let Some(first) = densities.first() else {
        return Ok(Array3::<Real>::zeros((0, 0, 0)));
    };
    let (nrow, ncol) = first.dim();
    let nspin = densities.len();
    let mut out = Array3::<Real>::zeros((nrow, ncol, nspin));
    for (ispin, density) in densities.iter().enumerate() {
        if density.dim() != (nrow, ncol) {
            return Err(anyhow::anyhow!(
                "density channel {ispin} has shape {:?}, expected {:?}",
                density.dim(),
                (nrow, ncol)
            ));
        }
        for row in 0..nrow {
            for col in 0..ncol {
                out[[row, col, ispin]] = density[[row, col]];
            }
        }
    }
    Ok(out)
}

fn initialize_reference_occupations_for_probe(
    wfn: &mut Wavefunction,
    calc: &XtbCalculator,
    structure: &Structure,
) {
    for value in &mut wfn.n0at {
        *value = 0.0;
    }
    for value in &mut wfn.n0sh {
        *value = 0.0;
    }

    for iat in 0..structure.natoms {
        let element = structure.elements[iat];
        let Some(type_i) = calc
            .h0
            .element_map
            .iter()
            .position(|&candidate| candidate == element)
        else {
            continue;
        };
        let is = calc.basis.ish_at.get(iat).copied().unwrap_or(0);
        let nsh_local = calc
            .basis
            .nsh_at
            .get(iat)
            .copied()
            .unwrap_or(0)
            .min(calc.h0.refocc.nrows());

        let mut atom_ref = 0.0;
        for local_ish in 0..nsh_local {
            let ref_occ = calc.h0.refocc[[local_ish, type_i]];
            if is + local_ish < wfn.n0sh.len() {
                wfn.n0sh[is + local_ish] = ref_occ;
            }
            atom_ref += ref_occ;
        }
        if iat < wfn.n0at.len() {
            wfn.n0at[iat] = atom_ref;
        }
    }
}

fn print_xtbrestart_report(
    path: &Path,
    restart: &XtbRestart,
    structure: &Structure,
    calc: &XtbCalculator,
    wfn: &Wavefunction,
    prepared_components: &tblite::xtb::GxtbPreparedPreScfComponents,
    classical_components: Option<&tblite::xtb::gxtb::GxtbClassicalEnergyComponents>,
    overlap: Option<&Array2<Real>>,
    hamiltonian: Option<&[Array2<Real>]>,
    trace_kfock_audit: bool,
    trace_xtbrestart_fixed_point: bool,
    binary_log: Option<&Path>,
) -> Result<()> {
    println!("xtbrestart_path={}", path.display());
    println!("xtbrestart_version={}", restart.version);
    println!("xtbrestart_method={}", restart.method);
    println!("xtbrestart_natoms={}", restart.natoms);
    println!("xtbrestart_nshells={}", restart.nshells);
    println!("xtbrestart_nelec={}", restart.nelec);
    println!("xtbrestart_uhf={}", restart.uhf);
    println!("xtbrestart_density_spins={}", restart.density.len());
    if let Some(first_density) = restart.density.first() {
        println!("xtbrestart_density_nao={}", first_density.nrows());
    }
    println!(
        "xtbrestart_qsh_charge={}",
        join(restart.shell_charge.iter().copied())
    );
    println!(
        "xtbrestart_qsh_spin={}",
        join(restart.shell_spin.iter().copied())
    );

    if let Some(qsh) = wfn.qsh.first() {
        println!(
            "xtbrestart_qsh_charge_rms_vs_scf={:.16e}",
            rms_difference(qsh.iter().copied(), restart.shell_charge.iter().copied())?
        );
        println!(
            "xtbrestart_qsh_charge_maxabs_vs_scf={:.16e}",
            max_abs_difference(qsh.iter().copied(), restart.shell_charge.iter().copied())?
        );
    }
    if wfn.qsh.len() > 1 {
        println!(
            "xtbrestart_qsh_spin_rms_vs_scf={:.16e}",
            rms_difference(
                wfn.qsh[1].iter().copied(),
                restart.shell_spin.iter().copied()
            )?
        );
        println!(
            "xtbrestart_qsh_spin_maxabs_vs_scf={:.16e}",
            max_abs_difference(
                wfn.qsh[1].iter().copied(),
                restart.shell_spin.iter().copied()
            )?
        );
    }

    for (ispin, density) in restart.density.iter().enumerate() {
        print_matrix_stats(&format!("xtbrestart_density_spin{ispin}"), density);
    }
    let adapted_density = adapt_restart_density_to_wavefunction_spin(restart, wfn)?;
    if let Some(overlap) = overlap {
        let pmat = densities_to_array3(&adapted_density)?;
        let derived_qsh = get_mulliken_shell_charges(
            &calc.basis,
            overlap,
            &pmat,
            &Array1::from_vec(wfn.n0sh.clone()),
        );
        if derived_qsh.ncols() > 0 {
            let charge = derived_qsh.column(0).to_owned();
            println!(
                "xtbrestart_density_derived_qsh_charge={}",
                join(charge.iter().copied())
            );
            println!(
                "xtbrestart_density_derived_qsh_charge_rms_vs_restart={:.16e}",
                rms_difference(charge.iter().copied(), restart.shell_charge.iter().copied())?
            );
            println!(
                "xtbrestart_density_derived_qsh_charge_maxabs_vs_restart={:.16e}",
                max_abs_difference(charge.iter().copied(), restart.shell_charge.iter().copied())?
            );
        }
        if derived_qsh.ncols() > 1 {
            let spin = derived_qsh.column(1).to_owned();
            println!(
                "xtbrestart_density_derived_qsh_spin={}",
                join(spin.iter().copied())
            );
            println!(
                "xtbrestart_density_derived_qsh_spin_rms_vs_restart={:.16e}",
                rms_difference(spin.iter().copied(), restart.shell_spin.iter().copied())?
            );
            println!(
                "xtbrestart_density_derived_qsh_spin_maxabs_vs_restart={:.16e}",
                max_abs_difference(spin.iter().copied(), restart.shell_spin.iter().copied())?
            );
        }
        for (ispin, density) in adapted_density.iter().enumerate() {
            if density.dim() == overlap.dim() {
                let electrons = density.dot(overlap).diag().sum();
                println!("xtbrestart_density_spin{ispin}_trace_ps={:.16e}", electrons);
            }
        }
    }
    if let Some(first) = adapted_density.first() {
        if first.dim() == (calc.nao(), calc.nao()) {
            print_one_electron_energy("xtbrestart_density", prepared_components, &adapted_density)?;
            let restart_wfn =
                build_restart_wavefunction_for_component_eval(restart, wfn, &adapted_density)?;
            print_xtbrestart_dynamic_slot_source_audit(&restart_wfn, overlap)?;
            let component_values = print_xtbrestart_component_energy(
                structure,
                prepared_components,
                &restart_wfn,
                overlap,
            )?;
            if let Some(binary_log) = binary_log {
                if let Some(classical_components) = classical_components {
                    print_fixed_density_binary_component_comparison(
                        binary_log,
                        classical_components,
                        &component_values,
                    )?;
                } else {
                    println!(
                        "binary_component_comparison_skipped=no_fixed_density_classical_components"
                    );
                }
            }
            if trace_xtbrestart_fixed_point {
                if let (Some(overlap), Some(hamiltonian)) = (overlap, hamiltonian) {
                    print_xtbrestart_fixed_point_residual(&adapted_density, overlap, hamiltonian)?;
                } else {
                    println!("xtbrestart_fixed_point_residual_skipped=no_overlap_or_hamiltonian_matrix_available");
                }
            }
            if trace_kfock_audit {
                if let Some(overlap) = overlap {
                    print_xtbrestart_recovered_kfock_audit(
                        structure,
                        &prepared_components.h0_basis,
                        &restart_wfn,
                        overlap,
                    )?;
                } else {
                    println!(
                        "xtbrestart_recovered_kfock_audit_skipped=no_overlap_matrix_available"
                    );
                }
            }
        } else {
            println!(
                "xtbrestart_one_electron_skipped=restart_density_shape_{:?}_does_not_match_calc_nao_{}",
                first.dim(),
                calc.nao()
            );
            println!(
                "xtbrestart_component_eval_skipped=restart_density_shape_{:?}_does_not_match_calc_nao_{}",
                first.dim(),
                calc.nao()
            );
        }
    }

    Ok(())
}

fn build_restart_wavefunction_for_component_eval(
    restart: &XtbRestart,
    template: &Wavefunction,
    adapted_density: &[Array2<Real>],
) -> Result<Wavefunction> {
    let mut out = template.clone();
    out.density = adapted_density.to_vec();

    if out.qsh.is_empty() || out.qat.is_empty() {
        return Err(anyhow::anyhow!(
            "wavefunction template has no shell/atom charge channel"
        ));
    }
    if restart.shell_charge.len() != out.qsh[0].len() {
        return Err(anyhow::anyhow!(
            "xtbrestart shell charge length {} does not match wavefunction shell count {}",
            restart.shell_charge.len(),
            out.qsh[0].len()
        ));
    }
    out.qsh[0] = Array1::from_vec(restart.shell_charge.clone());
    out.qat[0] =
        shell_to_atom_channel(&out.shell_to_atom, &restart.shell_charge, out.qat[0].len())?;

    if out.dpat.is_empty() || out.qpat.is_empty() {
        return Err(anyhow::anyhow!(
            "wavefunction template has no CAMM dipole/quadrupole source channel"
        ));
    }
    if restart.atomic_dipoles.dim() != out.dpat[0].dim() {
        return Err(anyhow::anyhow!(
            "xtbrestart dipole source shape {:?} does not match wavefunction dipole shape {:?}",
            restart.atomic_dipoles.dim(),
            out.dpat[0].dim()
        ));
    }
    if restart.atomic_quadrupoles.dim() != out.qpat[0].dim() {
        return Err(anyhow::anyhow!(
            "xtbrestart quadrupole source shape {:?} does not match wavefunction quadrupole shape {:?}",
            restart.atomic_quadrupoles.dim(),
            out.qpat[0].dim()
        ));
    }
    out.dpat[0].assign(&restart.atomic_dipoles);
    out.qpat[0].assign(&restart.atomic_quadrupoles);

    if out.qsh.len() > 1 {
        if restart.shell_spin.len() != out.qsh[1].len() {
            return Err(anyhow::anyhow!(
                "xtbrestart shell spin length {} does not match wavefunction shell count {}",
                restart.shell_spin.len(),
                out.qsh[1].len()
            ));
        }
        out.qsh[1] = Array1::from_vec(restart.shell_spin.clone());
        out.qat[1] =
            shell_to_atom_channel(&out.shell_to_atom, &restart.shell_spin, out.qat[1].len())?;
    }

    Ok(out)
}

fn shell_to_atom_channel(
    shell_to_atom: &[usize],
    shell_values: &[Real],
    natoms: usize,
) -> Result<Array1<Real>> {
    if shell_to_atom.len() != shell_values.len() {
        return Err(anyhow::anyhow!(
            "shell-to-atom map length {} does not match shell vector length {}",
            shell_to_atom.len(),
            shell_values.len()
        ));
    }
    let mut out = Array1::zeros(natoms);
    for (ish, &iat) in shell_to_atom.iter().enumerate() {
        if iat >= natoms {
            return Err(anyhow::anyhow!(
                "shell {ish} maps to atom {iat}, outside atom count {natoms}"
            ));
        }
        out[iat] += shell_values[ish];
    }
    Ok(out)
}

#[derive(Debug, Clone)]
struct FixedDensityComponentValues {
    one_electron_eht: Real,
    one_electron_h1_anisotropy: Real,
    one_electron_acp: Real,
    one_electron_total: Real,
    shell_tb1_onsite: Real,
    shell_tb1_offsite: Real,
    shell_tb2: Real,
    shell_tb3: Real,
    shell_tb4: Real,
    shell_tb_total: Real,
    spin: Real,
    aes_charge_dipole: Real,
    aes_dipole_dipole: Real,
    aes_charge_quadrupole: Real,
    aes_dipole_quadrupole: Real,
    aes_quadrupole_quadrupole: Real,
    aes_total: Real,
    exchange_mfx: Real,
    exchange_ofx: Real,
    exchange_recovered_kfock_hadamard: Real,
    exchange_total: Real,
    exchange_total_without_recovered_kfock: Real,
    exchange_available: bool,
    dynamic_dispersion_pair: Real,
    dynamic_dispersion_atm_nonscf: Real,
    dynamic_dispersion_object_total: Real,
    dynamic_repulsion_current_charge: Real,
    dynamic_repulsion_prescf_eeqbc: Real,
}

impl FixedDensityComponentValues {
    fn known_electronic_total(&self) -> Real {
        self.one_electron_total
            + self.shell_tb_total
            + self.spin
            + self.aes_total
            + self.exchange_total
    }

    fn known_electronic_without_recovered_kfock(&self) -> Real {
        self.one_electron_total
            + self.shell_tb_total
            + self.spin
            + self.aes_total
            + self.exchange_total_without_recovered_kfock
    }
}

#[derive(Debug, Clone, Default)]
struct BinaryComponentReference {
    core_increment: Option<Real>,
    dispersion: Option<Real>,
    electronic: Option<Real>,
    total: Option<Real>,
}

fn compute_xtbrestart_component_values(
    structure: &Structure,
    prepared_components: &tblite::xtb::GxtbPreparedPreScfComponents,
    restart_wfn: &Wavefunction,
    overlap: Option<&Array2<Real>>,
) -> Result<FixedDensityComponentValues> {
    let basis = &prepared_components.h0_basis;
    let coordination_numbers = prepared_components
        .state
        .coordination_numbers()
        .internal()
        .to_vec();

    let mut one_electron_eht = 0.0;
    let mut one_electron_h1_anisotropy = 0.0;
    let mut one_electron_acp = 0.0;
    let mut one_electron_total = 0.0;
    for density in &restart_wfn.density {
        let energy = prepared_components.one_electron.energy(density.view())?;
        one_electron_eht += energy.e_eht;
        one_electron_h1_anisotropy += energy.e_h1_anisotropy;
        one_electron_acp += energy.e_acp;
        one_electron_total += energy.total;
    }

    let mut shell_tb =
        GxtbShellTbRuntime::from_gxtb_tables(structure, basis, &coordination_numbers)?;
    let shell_tb_energy = shell_tb.energy(basis, restart_wfn)?;

    let spin = GxtbSpinPolarization::from_gxtb_tables(structure, basis)?;
    let spin_energy = spin.energy(restart_wfn)?;

    // Binary-source replay boundary:
    // `xtb_aespot_mp_setvsdq_` consumes the already accepted CAMM buffers
    // produced by `mpop2_/mcharge_`.  The density record in `xtbrestart` is kept
    // only for same-density matrix contractions; recomputing μ/Θ from that
    // record mixes source states and was the cause of the previous setvsdq
    // source-buffer mismatch.
    let aes = GxtbAnisotropicElectrostatics::from_gxtb_tables(structure)?;
    let aes_charges = restart_wfn
        .qat
        .first()
        .and_then(|charges| charges.as_slice())
        .ok_or_else(|| anyhow::anyhow!("restart wavefunction has no contiguous atomic charges"))?;
    let aes_dipoles = restart_wfn
        .dpat
        .first()
        .ok_or_else(|| anyhow::anyhow!("restart wavefunction has no atomic dipoles"))?;
    let aes_quadrupoles = restart_wfn
        .qpat
        .first()
        .ok_or_else(|| anyhow::anyhow!("restart wavefunction has no atomic quadrupoles"))?;
    print_aes_source_buffers(
        "xtbrestart_record",
        aes_charges,
        aes_dipoles,
        aes_quadrupoles,
    );

    let mut density_recomputed_aes_wfn = restart_wfn.clone();
    density_recomputed_aes_wfn
        .refresh_mulliken_atomic_multipoles_from_integrals(&prepared_components.integrals);
    if let (Some(recomputed_dipoles), Some(recomputed_quadrupoles)) = (
        density_recomputed_aes_wfn.dpat.first(),
        density_recomputed_aes_wfn.qpat.first(),
    ) {
        println!(
            "xtbrestart_density_recomputed_dipole_rms_vs_record={:.16e}",
            rms_difference(
                recomputed_dipoles.iter().copied(),
                aes_dipoles.iter().copied(),
            )?
        );
        println!(
            "xtbrestart_density_recomputed_dipole_max_abs_vs_record={:.16e}",
            max_abs_difference(
                recomputed_dipoles.iter().copied(),
                aes_dipoles.iter().copied(),
            )?
        );
        println!(
            "xtbrestart_density_recomputed_quadrupole_rms_vs_record={:.16e}",
            rms_difference(
                recomputed_quadrupoles.iter().copied(),
                aes_quadrupoles.iter().copied(),
            )?
        );
        println!(
            "xtbrestart_density_recomputed_quadrupole_max_abs_vs_record={:.16e}",
            max_abs_difference(
                recomputed_quadrupoles.iter().copied(),
                aes_quadrupoles.iter().copied(),
            )?
        );
    }

    let aes_energy = aes.energy_terms(structure, aes_charges, aes_dipoles, aes_quadrupoles)?;

    let mut values = FixedDensityComponentValues {
        one_electron_eht,
        one_electron_h1_anisotropy,
        one_electron_acp,
        one_electron_total,
        shell_tb1_onsite: shell_tb_energy.first_order_onsite,
        shell_tb1_offsite: shell_tb_energy.first_order_offsite,
        shell_tb2: shell_tb_energy.second_order,
        shell_tb3: shell_tb_energy.third_order,
        shell_tb4: shell_tb_energy.fourth_order,
        shell_tb_total: shell_tb_energy.total,
        spin: spin_energy,
        aes_charge_dipole: aes_energy.charge_dipole,
        aes_dipole_dipole: aes_energy.dipole_dipole,
        aes_charge_quadrupole: aes_energy.charge_quadrupole,
        aes_dipole_quadrupole: aes_energy.dipole_quadrupole,
        aes_quadrupole_quadrupole: aes_energy.quadrupole_quadrupole,
        aes_total: aes_energy.total(),
        exchange_mfx: 0.0,
        exchange_ofx: 0.0,
        exchange_recovered_kfock_hadamard: 0.0,
        exchange_total: 0.0,
        exchange_total_without_recovered_kfock: 0.0,
        exchange_available: false,
        dynamic_dispersion_pair: 0.0,
        dynamic_dispersion_atm_nonscf: 0.0,
        dynamic_dispersion_object_total: 0.0,
        dynamic_repulsion_current_charge: 0.0,
        dynamic_repulsion_prescf_eeqbc: prepared_components.repulsion_energy,
    };

    let d4_dispersion = D4Dispersion::from_gxtb_binary_wired(structure);
    let mut d4_cache = ContainerCache::new();
    d4_dispersion.update(structure, &mut d4_cache)?;
    values.dynamic_dispersion_pair = d4_dispersion.get_energy(
        &TbliteContext::default(),
        structure,
        &mut d4_cache,
        restart_wfn,
    )?;
    values.dynamic_dispersion_atm_nonscf =
        d4_dispersion.get_engrad_nonsc(&TbliteContext::default(), structure, &mut d4_cache)?;
    values.dynamic_dispersion_object_total =
        values.dynamic_dispersion_pair + values.dynamic_dispersion_atm_nonscf;

    let gxtb_model = GxtbModel::from_gxtb_tables(structure)?;
    let mut gxtb_cache = GxtbModelCache::new(structure.natoms);
    let current_atom_charges = restart_wfn
        .qat
        .first()
        .and_then(|charges| charges.as_slice())
        .ok_or_else(|| anyhow::anyhow!("restart wavefunction has no contiguous atom charges"))?;
    values.dynamic_repulsion_current_charge = gxtb_model.repulsion_energy(
        GxtbRepulsionInput {
            positions: prepared_components.state.positions(),
            translations: prepared_components.state.translations(),
            coordination_numbers: prepared_components.state.coordination_numbers().internal(),
            charges: current_atom_charges,
        },
        &mut gxtb_cache,
    )?;

    if let Some(overlap) = overlap {
        let mut dense_exchange =
            GxtbMfxOfxDenseFock::from_gxtb_tables_with_gxtb_defaults(structure, basis)?;
        let charge_shell_charges = restart_wfn.qsh.first().ok_or_else(|| {
            anyhow::anyhow!(
                "restart wavefunction has no charge-channel shell charges for recovered K-Fock exchange"
            )
        })?;
        let exchange_energy = dense_exchange.component_energy_for_density_with_shell_charges(
            structure,
            basis,
            overlap,
            &restart_wfn.density,
            restart_wfn.nspin,
            Some(charge_shell_charges.view()),
        )?;
        values.exchange_mfx = exchange_energy.mfx;
        values.exchange_ofx = exchange_energy.ofx;
        values.exchange_recovered_kfock_hadamard = exchange_energy.recovered_kfock_hadamard;
        values.exchange_total = exchange_energy.total;
        values.exchange_total_without_recovered_kfock =
            exchange_energy.total_without_recovered_kfock;
        values.exchange_available = true;
    }

    Ok(values)
}

fn print_xtbrestart_dynamic_slot_source_audit(
    restart_wfn: &Wavefunction,
    overlap: Option<&Array2<Real>>,
) -> Result<()> {
    println!("xtbrestart_dynamic_slot_schema=next_scf.A_dynamic_dispersion_exchange_repulsion");
    let slots = scf_next_scf_dynamic_scalar_slots();
    let scalar_contents = scf_next_scf_dynamic_scalar_content_ownership();
    for slot in slots.iter() {
        let source_arrays = slot
            .source_arrays
            .iter()
            .map(|source| source.label())
            .collect::<Vec<_>>()
            .join(",");
        println!(
            "xtbrestart_dynamic_slot{}_object={}",
            slot.ordinal,
            slot.object.label()
        );
        println!(
            "xtbrestart_dynamic_slot{}_scalar_hook={}",
            slot.ordinal,
            slot.scalar_hook.label()
        );
        println!(
            "xtbrestart_dynamic_slot{}_potential_hook={}",
            slot.ordinal,
            slot.potential_hook.label()
        );
        println!(
            "xtbrestart_dynamic_slot{}_object_arg_offset=0x{:x}",
            slot.ordinal, slot.object_argument_offset
        );
        println!(
            "xtbrestart_dynamic_slot{}_cache_arg_offset=0x{:x}",
            slot.ordinal, slot.cache_argument_offset
        );
        println!(
            "xtbrestart_dynamic_slot{}_source_state={}",
            slot.ordinal,
            slot.source_state.label()
        );
        println!(
            "xtbrestart_dynamic_slot{}_source_arrays={}",
            slot.ordinal, source_arrays
        );
        if let Some(contents) = scalar_contents
            .iter()
            .find(|contents| contents.slot_ordinal == slot.ordinal)
        {
            let hook_contents = contents
                .scalar_hook_contents
                .iter()
                .map(|content| content.label())
                .collect::<Vec<_>>()
                .join(",");
            let object_contents = contents
                .object_contents
                .iter()
                .map(|content| content.label())
                .collect::<Vec<_>>()
                .join(",");
            println!(
                "xtbrestart_dynamic_slot{}_scalar_hook_contents={}",
                slot.ordinal, hook_contents
            );
            println!(
                "xtbrestart_dynamic_slot{}_object_contents={}",
                slot.ordinal, object_contents
            );
        }
    }

    println!("xtbrestart_printed_component_layer_schema=aes_d4_exchange_es_one_center");
    for (index, layer) in gxtb_printed_component_layers().iter().enumerate() {
        let state_classes = layer
            .state_classes
            .iter()
            .map(|state| state.paper_symbol())
            .collect::<Vec<_>>()
            .join(",");
        let dynamic_contents = layer
            .dynamic_scalar_contents
            .iter()
            .map(|content| content.label())
            .collect::<Vec<_>>()
            .join(",");
        println!(
            "xtbrestart_printed_component_layer{index}_name={}",
            layer.layer.label()
        );
        println!(
            "xtbrestart_printed_component_layer{index}_label={}",
            layer.label
        );
        println!(
            "xtbrestart_printed_component_layer{index}_state_classes={}",
            state_classes
        );
        println!(
            "xtbrestart_printed_component_layer{index}_dynamic_scalar_contents={}",
            dynamic_contents
        );
        println!(
            "xtbrestart_printed_component_layer{index}_shell_charge_phase={}",
            layer.shell_charge_phase.label()
        );
    }

    let fingerprints = scf_dynamic_slot_source_fingerprints(restart_wfn, overlap)?;
    for (index, fingerprint) in fingerprints.iter().enumerate() {
        println!(
            "xtbrestart_dynamic_slot{}_fingerprint_object={}",
            index,
            fingerprint.object.label()
        );
        print_optional_real(
            &format!("xtbrestart_dynamic_slot{index}_density_sum"),
            fingerprint.density_sum,
        );
        print_optional_real(
            &format!("xtbrestart_dynamic_slot{index}_overlap_trace"),
            fingerprint.overlap_trace,
        );
        print_optional_real(
            &format!("xtbrestart_dynamic_slot{index}_atom_charge_sum"),
            fingerprint.atom_charge_sum,
        );
        print_optional_real(
            &format!("xtbrestart_dynamic_slot{index}_shell_charge_sum"),
            fingerprint.shell_charge_sum,
        );
    }

    Ok(())
}

fn print_optional_real(label: &str, value: Option<Real>) {
    match value {
        Some(value) => println!("{label}={value:.16e}"),
        None => println!("{label}=nan"),
    }
}

fn print_xtbrestart_component_energy(
    structure: &Structure,
    prepared_components: &tblite::xtb::GxtbPreparedPreScfComponents,
    restart_wfn: &Wavefunction,
    overlap: Option<&Array2<Real>>,
) -> Result<FixedDensityComponentValues> {
    let values =
        compute_xtbrestart_component_values(structure, prepared_components, restart_wfn, overlap)?;

    println!(
        "xtbrestart_component_shell_tb1_onsite_hartree={:.16e}",
        values.shell_tb1_onsite
    );
    println!(
        "xtbrestart_component_shell_tb1_offsite_hartree={:.16e}",
        values.shell_tb1_offsite
    );
    println!(
        "xtbrestart_component_shell_tb2_hartree={:.16e}",
        values.shell_tb2
    );
    println!(
        "xtbrestart_component_shell_tb3_hartree={:.16e}",
        values.shell_tb3
    );
    println!(
        "xtbrestart_component_shell_tb4_hartree={:.16e}",
        values.shell_tb4
    );
    println!(
        "xtbrestart_component_shell_tb_total_hartree={:.16e}",
        values.shell_tb_total
    );

    println!("xtbrestart_component_spin_hartree={:.16e}", values.spin);

    println!(
        "xtbrestart_component_aes_charge_dipole_hartree={:.16e}",
        values.aes_charge_dipole
    );
    println!(
        "xtbrestart_component_aes_dipole_dipole_hartree={:.16e}",
        values.aes_dipole_dipole
    );
    println!(
        "xtbrestart_component_aes_charge_quadrupole_hartree={:.16e}",
        values.aes_charge_quadrupole
    );
    println!(
        "xtbrestart_component_aes_dipole_quadrupole_hartree={:.16e}",
        values.aes_dipole_quadrupole
    );
    println!(
        "xtbrestart_component_aes_quadrupole_quadrupole_hartree={:.16e}",
        values.aes_quadrupole_quadrupole
    );
    println!(
        "xtbrestart_component_aes_total_hartree={:.16e}",
        values.aes_total
    );

    if values.exchange_available {
        println!(
            "xtbrestart_component_exchange_mfx_hartree={:.16e}",
            values.exchange_mfx
        );
        println!(
            "xtbrestart_component_exchange_ofx_hartree={:.16e}",
            values.exchange_ofx
        );
        println!(
            "xtbrestart_component_exchange_recovered_kfock_hadamard_hartree={:.16e}",
            values.exchange_recovered_kfock_hadamard
        );
        println!(
            "xtbrestart_component_exchange_total_hartree={:.16e}",
            values.exchange_total
        );
        println!(
            "xtbrestart_component_exchange_total_without_recovered_kfock_hartree={:.16e}",
            values.exchange_total_without_recovered_kfock
        );
    } else {
        println!("xtbrestart_component_exchange_skipped=no_overlap_matrix_available");
    }

    println!(
        "xtbrestart_dynamic_slot0_scalar_binary_d4_two_body_pair_hartree={:.16e}",
        values.dynamic_dispersion_pair
    );
    println!(
        "xtbrestart_dynamic_slot0_object_binary_d4_atm_three_body_nonscf_hartree={:.16e}",
        values.dynamic_dispersion_atm_nonscf
    );
    println!(
        "xtbrestart_dynamic_slot0_object_total_hartree={:.16e}",
        values.dynamic_dispersion_object_total
    );
    if values.exchange_available {
        println!(
            "xtbrestart_dynamic_slot1_scalar_mfx_hartree={:.16e}",
            values.exchange_mfx
        );
        println!(
            "xtbrestart_dynamic_slot1_scalar_ofx_hartree={:.16e}",
            values.exchange_ofx
        );
        println!(
            "xtbrestart_dynamic_slot1_scalar_recovered_kfock_hadamard_hartree={:.16e}",
            values.exchange_recovered_kfock_hadamard
        );
        println!(
            "xtbrestart_dynamic_slot1_scalar_total_hartree={:.16e}",
            values.exchange_total
        );
    }
    println!(
        "xtbrestart_dynamic_slot2_scalar_gxtb_charge_dependent_repulsion_hartree={:.16e}",
        values.dynamic_repulsion_current_charge
    );
    println!(
        "xtbrestart_dynamic_slot2_prescf_eeqbc_repulsion_hartree={:.16e}",
        values.dynamic_repulsion_prescf_eeqbc
    );

    println!(
        "xtbrestart_component_known_electronic_total_hartree={:.16e}",
        values.known_electronic_total()
    );
    println!(
        "xtbrestart_component_known_electronic_without_recovered_kfock_hartree={:.16e}",
        values.known_electronic_without_recovered_kfock()
    );

    Ok(values)
}

fn print_fixed_density_binary_component_comparison(
    binary_log: &Path,
    classical_components: &tblite::xtb::gxtb::GxtbClassicalEnergyComponents,
    values: &FixedDensityComponentValues,
) -> Result<()> {
    let reference = read_binary_component_reference(binary_log)?;
    println!("binary_component_log={}", binary_log.display());
    println!("binary_component_schema=xtb_gxtb_verbose_printed_subset");
    println!("paper_component_schema=Eincr,Erep,ErevD4,EEHT,EACP,E1,E2,Espin,EAES,E3,E4,EMFX,EOFX,EKFOCK(recovered)");
    println!(
        "rust_component_paper_Eincr_hartree={:.16e}",
        classical_components.atomic_increment_energy
    );
    println!(
        "rust_component_paper_Erep_diagnostic_hartree={:.16e}",
        classical_components.repulsion_energy
    );
    println!(
        "rust_component_paper_ErevD4_prescf_hartree={:.16e}",
        classical_components.dispersion_energy
    );
    println!(
        "rust_component_paper_EEHT_hartree={:.16e}",
        values.one_electron_eht
    );
    println!(
        "rust_component_recovered_EH1_anisotropy_hartree={:.16e}",
        values.one_electron_h1_anisotropy
    );
    println!(
        "rust_component_paper_EACP_hartree={:.16e}",
        values.one_electron_acp
    );
    println!(
        "rust_component_paper_E1_onsite_hartree={:.16e}",
        values.shell_tb1_onsite
    );
    println!(
        "rust_component_paper_E1_offsite_hartree={:.16e}",
        values.shell_tb1_offsite
    );
    println!("rust_component_paper_E2_hartree={:.16e}", values.shell_tb2);
    println!("rust_component_paper_Espin_hartree={:.16e}", values.spin);
    println!(
        "rust_component_paper_EAES_hartree={:.16e}",
        values.aes_total
    );
    println!("rust_component_paper_E3_hartree={:.16e}", values.shell_tb3);
    println!("rust_component_paper_E4_hartree={:.16e}", values.shell_tb4);
    println!(
        "rust_component_paper_EMFX_hartree={:.16e}",
        values.exchange_mfx
    );
    println!(
        "rust_component_paper_EOFX_hartree={:.16e}",
        values.exchange_ofx
    );
    println!(
        "rust_component_recovered_EKFOCK_hadamard_hartree={:.16e}",
        values.exchange_recovered_kfock_hadamard
    );
    println!(
        "rust_component_exchange_total_hartree={:.16e}",
        values.exchange_total
    );
    println!(
        "rust_component_diagnostic_KFOCK_fock_trace_hartree={:.16e}",
        values.exchange_recovered_kfock_hadamard
    );
    println!(
        "rust_component_diagnostic_dense_exchange_without_recovered_kfock_hartree={:.16e}",
        values.exchange_total_without_recovered_kfock
    );

    print_optional_reference(
        "binary_component_core_increment_hartree",
        reference.core_increment,
    );
    print_optional_reference("binary_component_dispersion_hartree", reference.dispersion);
    print_optional_reference("binary_component_electronic_hartree", reference.electronic);
    print_optional_reference("binary_component_total_hartree", reference.total);

    if let Some(binary_core) = reference.core_increment {
        println!(
            "compare_component_core_increment_delta_hartree={:.16e}",
            classical_components.atomic_increment_energy - binary_core
        );
    } else {
        println!("compare_component_core_increment_delta_hartree=nan");
    }

    if let Some(binary_dispersion) = reference.dispersion {
        println!(
            "compare_component_dispersion_delta_hartree={:.16e}",
            classical_components.dispersion_energy - binary_dispersion
        );
        println!(
            "compare_dynamic_slot0_pair_vs_binary_printed_dispersion_delta_hartree={:.16e}",
            values.dynamic_dispersion_pair - binary_dispersion
        );
        println!(
            "compare_dynamic_slot0_atm_vs_binary_printed_dispersion_delta_hartree={:.16e}",
            values.dynamic_dispersion_atm_nonscf - binary_dispersion
        );
        println!(
            "compare_dynamic_slot0_object_total_vs_binary_printed_dispersion_delta_hartree={:.16e}",
            values.dynamic_dispersion_object_total - binary_dispersion
        );
    } else {
        println!("compare_component_dispersion_delta_hartree=nan");
        println!("compare_dynamic_slot0_pair_vs_binary_printed_dispersion_delta_hartree=nan");
        println!("compare_dynamic_slot0_atm_vs_binary_printed_dispersion_delta_hartree=nan");
        println!(
            "compare_dynamic_slot0_object_total_vs_binary_printed_dispersion_delta_hartree=nan"
        );
    }
    println!(
        "compare_dynamic_slot0_object_reassembly_delta_hartree={:.16e}",
        values.dynamic_dispersion_object_total
            - (values.dynamic_dispersion_pair + values.dynamic_dispersion_atm_nonscf)
    );
    println!(
        "compare_dynamic_slot1_exchange_reassembly_delta_hartree={:.16e}",
        values.exchange_total
            - (values.exchange_mfx
                + values.exchange_ofx
                + values.exchange_recovered_kfock_hadamard)
    );
    println!(
        "compare_dynamic_slot2_current_minus_prescf_repulsion_delta_hartree={:.16e}",
        values.dynamic_repulsion_current_charge - values.dynamic_repulsion_prescf_eeqbc
    );
    println!(
        "dynamic_scalar_numerical_boundary_note=slot0_dynamic_pair_is_not_the_public_summary_dispersion_scalar;slot1_reassembles_mfx_ofx_kfock;slot2_uses_post_mulliken_atom_charges"
    );

    let rust_known_electronic = values.known_electronic_total();
    let rust_known_electronic_without_kfock = values.known_electronic_without_recovered_kfock();
    println!(
        "rust_component_known_electronic_total_hartree={:.16e}",
        rust_known_electronic
    );
    println!(
        "rust_component_known_electronic_without_recovered_kfock_hartree={:.16e}",
        rust_known_electronic_without_kfock
    );
    if let Some(binary_electronic) = reference.electronic {
        println!(
            "compare_component_known_electronic_delta_hartree={:.16e}",
            rust_known_electronic - binary_electronic
        );
        println!(
            "compare_component_known_electronic_without_recovered_kfock_delta_hartree={:.16e}",
            rust_known_electronic_without_kfock - binary_electronic
        );
        println!(
            "compare_component_unassigned_electronic_residual_hartree={:.16e}",
            binary_electronic - rust_known_electronic
        );
        println!(
            "compare_component_unassigned_electronic_without_recovered_kfock_residual_hartree={:.16e}",
            binary_electronic - rust_known_electronic_without_kfock
        );
    } else {
        println!("compare_component_known_electronic_delta_hartree=nan");
        println!("compare_component_known_electronic_without_recovered_kfock_delta_hartree=nan");
        println!("compare_component_unassigned_electronic_residual_hartree=nan");
        println!(
            "compare_component_unassigned_electronic_without_recovered_kfock_residual_hartree=nan"
        );
    }

    let rust_reconstructed_printed_total = classical_components.atomic_increment_energy
        + classical_components.dispersion_energy
        + values.known_electronic_total();
    let rust_reconstructed_with_repulsion =
        rust_reconstructed_printed_total + classical_components.repulsion_energy;

    println!(
        "rust_reconstructed_printed_total_no_repulsion_hartree={:.16e}",
        rust_reconstructed_printed_total
    );
    println!(
        "rust_reconstructed_total_with_repulsion_diagnostic_hartree={:.16e}",
        rust_reconstructed_with_repulsion
    );

    if let Some(binary_total) = reference.total {
        println!(
            "compare_total_no_repulsion_delta_hartree={:.16e}",
            rust_reconstructed_printed_total - binary_total
        );
        println!(
            "compare_total_with_repulsion_delta_hartree={:.16e}",
            rust_reconstructed_with_repulsion - binary_total
        );
    } else {
        println!("compare_total_no_repulsion_delta_hartree=nan");
        println!("compare_total_with_repulsion_delta_hartree=nan");
    }

    println!(
        "compare_component_note=xtb_gxtb_binary_log_exposes_core_increment_dispersion_electronic_total_only; detailed Rust electronic pieces are compared against the binary electronic subtotal; KFOCK is reported with and without recovered scalar ownership"
    );

    Ok(())
}

fn print_optional_reference(label: &str, value: Option<Real>) {
    match value {
        Some(value) => println!("{label}={value:.16e}"),
        None => println!("{label}=nan"),
    }
}

fn read_binary_component_reference(path: &Path) -> Result<BinaryComponentReference> {
    let text = fs::read_to_string(path)
        .with_context(|| format!("failed to read binary component log {}", path.display()))?;
    let mut reference = BinaryComponentReference::default();
    for line in text.lines() {
        let lower = line.to_ascii_lowercase();
        if lower.contains("core increment energy") {
            reference.core_increment = first_float_in_line(line);
        } else if lower.contains("dispersion energy") {
            reference.dispersion = first_float_in_line(line);
        } else if lower.contains("electronic energy") {
            reference.electronic = first_float_in_line(line);
        } else if lower.contains("total energy") && !lower.contains("::") {
            if let Some(value) = first_float_in_line(line) {
                reference.total = Some(value);
            }
        }
    }
    Ok(reference)
}

fn first_float_in_line(line: &str) -> Option<Real> {
    line.split(|ch: char| ch.is_whitespace() || ch == '=' || ch == ':' || ch == '|')
        .filter_map(|token| {
            let cleaned = token
                .trim_matches(|ch: char| {
                    ch == ',' || ch == ';' || ch == '(' || ch == ')' || ch == '[' || ch == ']'
                })
                .replace('D', "E")
                .replace('d', "e");
            cleaned.parse::<Real>().ok()
        })
        .next()
}

fn print_xtbrestart_fixed_point_residual(
    densities: &[Array2<Real>],
    overlap: &Array2<Real>,
    hamiltonian: &[Array2<Real>],
) -> Result<()> {
    let nspin = densities.len().min(hamiltonian.len());
    if nspin == 0 {
        println!("xtbrestart_fixed_point_residual_skipped=no_common_density_hamiltonian_channel");
        return Ok(());
    }

    println!("xtbrestart_fixed_point_residual_channels={nspin}");
    println!("xtbrestart_fixed_point_residual_form=F_P_S_minus_S_P_F");
    for ispin in 0..nspin {
        let density = &densities[ispin];
        let fock = &hamiltonian[ispin];
        if density.dim() != overlap.dim() || fock.dim() != overlap.dim() {
            println!(
                "xtbrestart_fixed_point_residual_spin{ispin}_skipped=density_shape_{:?}_fock_shape_{:?}_overlap_shape_{:?}",
                density.dim(),
                fock.dim(),
                overlap.dim()
            );
            continue;
        }

        let fps = fock.dot(density).dot(overlap);
        let spf = overlap.dot(density).dot(fock);
        let residual = fps - spf;
        print_matrix_stats(
            &format!("xtbrestart_fixed_point_residual_spin{ispin}"),
            &residual,
        );
    }

    Ok(())
}

fn print_xtbrestart_recovered_kfock_audit(
    structure: &Structure,
    basis: &tblite::basis::BasisSet,
    restart_wfn: &Wavefunction,
    overlap: &Array2<Real>,
) -> Result<()> {
    if overlap.dim() != (basis.nao, basis.nao) {
        return Err(anyhow::anyhow!(
            "g-xTB recovered get_kfock audit overlap shape {:?} does not match basis nao {}",
            overlap.dim(),
            basis.nao
        ));
    }

    let scale_fields = GxtbKfockCluster1ScaleFields::from_gxtb_tables(structure, basis)?;
    let atom_shell_charge_exchange = gxtb_fock_charge_exchange_scaling_by_atom_shell(basis)?;
    let shell_scale =
        shell_pair_geometric_scale_from_atom_shell_descriptor(basis, &atom_shell_charge_exchange)?;
    println!("xtbrestart_recovered_kfock_audit_scale_source=pg_fock_kq_geometric_shell_pair_proxy");
    print_matrix_stats("xtbrestart_recovered_kfock_shell_scale", &shell_scale);
    print_matrix_stats(
        "xtbrestart_recovered_kfock_bocorr_atom_scale",
        &scale_fields.atom_bond_order_damping_matrix,
    );

    for (ispin, density) in restart_wfn.density.iter().enumerate() {
        if density.dim() != (basis.nao, basis.nao) {
            println!(
                "xtbrestart_recovered_kfock_spin{ispin}_skipped=density_shape_{:?}_does_not_match_basis_nao_{}",
                density.dim(),
                basis.nao
            );
            continue;
        }

        let density_overlap_scratch = Array2::<Real>::zeros((basis.nao, basis.nao));
        let zero_dgemm_workspace_scratch = Array2::<Real>::zeros((basis.nao, basis.nao));
        let stage = gxtb_kfock_pre_stage_symmetric_factor(
            overlap.view(),
            density.view(),
            density_overlap_scratch.view(),
            density.view(),
            1,
            zero_dgemm_workspace_scratch.view(),
            basis,
            scale_fields.onsite_fock_exchange_tensor.view(),
        )?;

        print_matrix_stats(
            &format!("xtbrestart_recovered_kfock_spin{ispin}_density_overlap_line1468"),
            &stage.source_stage.density_overlap_after_line1468,
        );
        print_matrix_stats(
            &format!("xtbrestart_recovered_kfock_spin{ispin}_density_overlap_product"),
            &stage.source_stage.density_overlap_product,
        );
        print_matrix_stats(
            &format!("xtbrestart_recovered_kfock_spin{ispin}_zero_dgemm_workspace_line2524"),
            &stage.zero_dgemm_workspace_after_line2524,
        );
        print_vector_stats(
            &format!("xtbrestart_recovered_kfock_spin{ispin}_density_column_source"),
            stage
                .source_stage
                .onsite_fx_inputs
                .density_column_source
                .iter()
                .copied(),
        );
        print_vector_stats(
            &format!("xtbrestart_recovered_kfock_spin{ispin}_density_overlap_diagonal_source"),
            stage
                .source_stage
                .onsite_fx_inputs
                .density_overlap_diagonal_source
                .iter()
                .copied(),
        );
        print_vector_stats(
            &format!("xtbrestart_recovered_kfock_spin{ispin}_product_row_sum_source"),
            stage
                .source_stage
                .onsite_fx_inputs
                .product_row_sum_source
                .iter()
                .copied(),
        );

        let scale_inputs = scale_fields
            .cluster1_scale_inputs_from_recovered_literals(basis, shell_scale.view())?;
        let aliases = gxtb_get_kfock_hadamard_alias_inputs_from_pre_worker_stage(
            &stage,
            stage.source_stage.density_overlap_product.view(),
            density.view(),
        )?;
        let mut delta = Array2::<Real>::zeros((basis.nao, basis.nao));
        gxtb_kfock_hadamard_add_aliases(&mut delta, basis, aliases, &scale_inputs)?;
        let candidate_energy = 0.5 * hadamard_trace_local(delta.view(), density.view());

        print_matrix_stats(
            &format!("xtbrestart_recovered_kfock_spin{ispin}_candidate_fock_delta"),
            &delta,
        );
        println!(
            "xtbrestart_recovered_kfock_spin{ispin}_candidate_energy_hartree={:.16e}",
            candidate_energy
        );
        println!(
            "xtbrestart_recovered_kfock_spin{ispin}_candidate_note=kfock_candidate_gated: cluster2 uses product, cluster3 uses density until source windows are proven"
        );
    }

    Ok(())
}

fn shell_pair_geometric_scale_from_atom_shell_descriptor(
    basis: &tblite::basis::BasisSet,
    atom_shell: &Array2<Real>,
) -> Result<Array2<Real>> {
    let mut shell_scale = Array2::<Real>::zeros((basis.nsh, basis.nsh));
    for ish in 0..basis.nsh {
        let iat = basis.sh2at[ish];
        let local_i = ish - basis.ish_at[iat];
        let scale_i = atom_shell[[local_i, iat]];
        for jsh in 0..basis.nsh {
            let jat = basis.sh2at[jsh];
            let local_j = jsh - basis.ish_at[jat];
            let scale_j = atom_shell[[local_j, jat]];
            if scale_i < 0.0 || scale_j < 0.0 {
                return Err(anyhow::anyhow!(
                    "g-xTB recovered get_kfock shell-scale proxy has negative input: shell {ish}={scale_i}, shell {jsh}={scale_j}"
                ));
            }
            shell_scale[[ish, jsh]] = (scale_i * scale_j).sqrt();
        }
    }
    Ok(shell_scale)
}

fn hadamard_trace_local(
    lhs: ndarray::ArrayView2<'_, Real>,
    rhs: ndarray::ArrayView2<'_, Real>,
) -> Real {
    lhs.iter()
        .zip(rhs.iter())
        .map(|(left, right)| left * right)
        .sum()
}

fn adapt_restart_density_to_wavefunction_spin(
    restart: &XtbRestart,
    wfn: &Wavefunction,
) -> Result<Vec<Array2<Real>>> {
    if restart.density.is_empty() {
        return Ok(Vec::new());
    }
    if wfn.nspin == restart.density.len() {
        return Ok(restart.density.clone());
    }
    if wfn.nspin == 1 {
        let shape = restart.density[0].dim();
        let mut total = Array2::<Real>::zeros(shape);
        for density in restart.density.iter() {
            if density.dim() != shape {
                return Err(anyhow::anyhow!(
                    "xtbrestart density spin-channel shapes differ: {:?} vs {:?}",
                    density.dim(),
                    shape
                ));
            }
            total += density;
        }
        return Ok(vec![total]);
    }
    Err(anyhow::anyhow!(
        "cannot adapt {} xtbrestart density spin channels to Rust wavefunction nspin={}",
        restart.density.len(),
        wfn.nspin
    ))
}

fn print_one_electron_energy(
    label: &str,
    prepared_components: &tblite::xtb::GxtbPreparedPreScfComponents,
    density: &[Array2<Real>],
) -> Result<()> {
    let mut e_eht = 0.0;
    let mut e_h1 = 0.0;
    let mut e_acp = 0.0;
    let mut total = 0.0;
    for channel in density {
        let energy = prepared_components.one_electron.energy(channel.view())?;
        e_eht += energy.e_eht;
        e_h1 += energy.e_h1_anisotropy;
        e_acp += energy.e_acp;
        total += energy.total;
    }
    println!("gxtb_one_electron_{label}_eht_hartree={:.16e}", e_eht);
    println!(
        "gxtb_one_electron_{label}_h1_anisotropy_hartree={:.16e}",
        e_h1
    );
    println!("gxtb_one_electron_{label}_acp_hartree={:.16e}", e_acp);
    println!("gxtb_one_electron_{label}_total_hartree={:.16e}", total);
    Ok(())
}

fn rms_difference(
    lhs: impl IntoIterator<Item = Real>,
    rhs: impl IntoIterator<Item = Real>,
) -> Result<Real> {
    let pairs = lhs.into_iter().zip(rhs).collect::<Vec<_>>();
    if pairs.is_empty() {
        return Ok(0.0);
    }
    Ok((pairs
        .iter()
        .map(|(left, right)| {
            let delta = left - right;
            delta * delta
        })
        .sum::<Real>()
        / pairs.len() as Real)
        .sqrt())
}

fn max_abs_difference(
    lhs: impl IntoIterator<Item = Real>,
    rhs: impl IntoIterator<Item = Real>,
) -> Result<Real> {
    Ok(lhs
        .into_iter()
        .zip(rhs)
        .map(|(left, right)| (left - right).abs())
        .fold(0.0, |acc, value| if value > acc { value } else { acc }))
}

fn join(values: impl IntoIterator<Item = Real>) -> String {
    values
        .into_iter()
        .map(|value| format!("{value:.16e}"))
        .collect::<Vec<_>>()
        .join(",")
}

fn print_aes_source_buffers(
    label: &str,
    charges: &[Real],
    dipoles: &Array2<Real>,
    quadrupoles: &Array2<Real>,
) {
    println!(
        "{label}_aes_source_charge={}",
        join(charges.iter().copied())
    );
    for axis in 0..3.min(dipoles.nrows()) {
        println!(
            "{label}_aes_source_dipole_{}={}",
            ["x", "y", "z"][axis],
            join((0..dipoles.ncols()).map(|iat| dipoles[[axis, iat]]))
        );
    }
    let qlabels = ["xx", "xy", "yy", "xz", "yz", "zz"];
    for comp in 0..6.min(quadrupoles.nrows()) {
        println!(
            "{label}_aes_source_quadrupole_{}={}",
            qlabels[comp],
            join((0..quadrupoles.ncols()).map(|iat| quadrupoles[[comp, iat]]))
        );
    }
}

fn join_limited(values: impl IntoIterator<Item = Real>, limit: usize) -> String {
    values
        .into_iter()
        .take(limit)
        .map(|value| format!("{value:.16e}"))
        .collect::<Vec<_>>()
        .join(",")
}

fn print_vector_stats(label: &str, values: impl IntoIterator<Item = Real>) {
    let values = values.into_iter().collect::<Vec<_>>();
    let count = values.len();
    let l2_norm = values
        .iter()
        .map(|value| value * value)
        .sum::<Real>()
        .sqrt();
    let max_abs = values.iter().fold(
        0.0,
        |acc, value| {
            if value.abs() > acc {
                value.abs()
            } else {
                acc
            }
        },
    );
    println!("vector_{label}_count={count}");
    println!("vector_{label}_l2_norm={:.16e}", l2_norm);
    println!("vector_{label}_max_abs={:.16e}", max_abs);
    println!(
        "vector_{label}_head={}",
        join_limited(values.iter().copied(), 16)
    );
}

fn print_matrix_stats(label: &str, matrix: &Array2<Real>) {
    let (nrow, ncol) = matrix.dim();
    let frobenius = matrix
        .iter()
        .map(|value| value * value)
        .sum::<Real>()
        .sqrt();
    let max_abs = matrix.iter().fold(
        0.0,
        |acc, value| {
            if value.abs() > acc {
                value.abs()
            } else {
                acc
            }
        },
    );
    let trace = if nrow == ncol {
        (0..nrow).map(|idx| matrix[[idx, idx]]).sum::<Real>()
    } else {
        0.0
    };
    let diag_count = nrow.min(ncol);
    println!("matrix_{label}_shape={}x{}", nrow, ncol);
    println!("matrix_{label}_trace={:.16e}", trace);
    println!("matrix_{label}_frobenius={:.16e}", frobenius);
    println!("matrix_{label}_max_abs={:.16e}", max_abs);
    println!("matrix_{label}_diag_count={}", diag_count);
    println!(
        "matrix_{label}_diag_head={}",
        join_limited((0..diag_count).map(|idx| matrix[[idx, idx]]), 16)
    );
    if std::env::var_os("TB_GXTB_PRINT_MATRIX_VALUES").is_some() {
        let values = (0..ncol).flat_map(|col| (0..nrow).map(move |row| matrix[[row, col]]));
        println!("matrix_{label}_values_colmajor={}", join(values));
    }
}

fn print_usage(program: &str) {
    eprintln!(
        "usage: {program} <geometry.xyz> [charge] [unpaired] [--trace-scf] [--trace-components] [--trace-matrices] [--trace-one-electron-matrices] [--trace-one-electron-response] [--trace-pbc-acp-variants] [--trace-shell-tb-potentials] [--trace-exchange] [--trace-kfock-audit] [--trace-xtbrestart-fixed-point] [--trace-spin] [--strict-coulomb-boundary] [--start-from-xtbrestart] [--prescf-only] [--fixed-density-only] [--xtbrestart <path>] [--binary-log <path>]"
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use tblite::wavefunction::mulliken::get_mulliken_shell_charges;

    #[test]
    fn fixed_density_known_electronic_total_includes_eaes() {
        let values = FixedDensityComponentValues {
            one_electron_eht: 1.0,
            one_electron_h1_anisotropy: 0.125,
            one_electron_acp: 0.25,
            one_electron_total: 1.375,
            shell_tb1_onsite: 0.1,
            shell_tb1_offsite: 0.2,
            shell_tb2: 0.3,
            shell_tb3: 0.4,
            shell_tb4: 0.5,
            shell_tb_total: 1.5,
            spin: -0.2,
            aes_charge_dipole: 0.01,
            aes_dipole_dipole: 0.02,
            aes_charge_quadrupole: 0.03,
            aes_dipole_quadrupole: 0.04,
            aes_quadrupole_quadrupole: 0.05,
            aes_total: 0.15,
            exchange_mfx: 0.6,
            exchange_ofx: 0.7,
            exchange_recovered_kfock_hadamard: 0.0,
            exchange_total: 1.3,
            exchange_total_without_recovered_kfock: 1.3,
            exchange_available: true,
            dynamic_dispersion_pair: 0.0,
            dynamic_dispersion_atm_nonscf: 0.0,
            dynamic_dispersion_object_total: 0.0,
            dynamic_repulsion_current_charge: 0.0,
            dynamic_repulsion_prescf_eeqbc: 0.0,
        };

        assert!((values.known_electronic_total() - 4.125).abs() < 1.0e-14);
    }

    fn bytes_i64(values: &[i64]) -> Vec<u8> {
        values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect::<Vec<_>>()
    }

    fn bytes_f64(values: &[Real]) -> Vec<u8> {
        values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect::<Vec<_>>()
    }

    fn fortran_record(payload: &[u8]) -> Vec<u8> {
        let len = payload.len() as i32;
        let mut out = Vec::with_capacity(payload.len() + 8);
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(payload);
        out.extend_from_slice(&len.to_le_bytes());
        out
    }

    #[test]
    fn xtbrestart_reader_preserves_atom_major_camm_source_records() -> Result<()> {
        let mut bytes = Vec::new();
        bytes.extend(fortran_record(&bytes_i64(&[3, 0, 2, 3, 4, 0])));
        bytes.extend(fortran_record(&bytes_f64(&[0.1, 0.2, -0.3])));
        bytes.extend(fortran_record(&bytes_f64(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0])));
        bytes.extend(fortran_record(&bytes_f64(&[
            10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0, 18.0, 19.0, 20.0, 21.0,
        ])));
        bytes.extend(fortran_record(&bytes_f64(&[1.0, 0.0, 0.0, 1.0])));

        let path = std::env::temp_dir().join(format!(
            "tblite_xtbrestart_camm_{}_{}.bin",
            std::process::id(),
            "reader"
        ));
        fs::write(&path, bytes)?;
        let restart = read_xtbrestart(&path)?;
        fs::remove_file(&path).ok();

        assert_eq!(restart.natoms, 2);
        assert_eq!(restart.nshells, 3);
        assert_eq!(restart.shell_charge, vec![0.1, 0.2, -0.3]);
        assert_eq!(restart.atomic_dipoles[[0, 0]], 1.0);
        assert_eq!(restart.atomic_dipoles[[2, 0]], 3.0);
        assert_eq!(restart.atomic_dipoles[[0, 1]], 4.0);
        assert_eq!(restart.atomic_dipoles[[2, 1]], 6.0);
        assert_eq!(restart.atomic_quadrupoles[[0, 0]], 10.0);
        assert_eq!(restart.atomic_quadrupoles[[5, 0]], 15.0);
        assert_eq!(restart.atomic_quadrupoles[[0, 1]], 16.0);
        assert_eq!(restart.atomic_quadrupoles[[5, 1]], 21.0);
        Ok(())
    }

    #[test]
    fn xtbrestart_reader_uses_first_camm_channel_when_spin_channel_is_appended() -> Result<()> {
        let mut bytes = Vec::new();
        bytes.extend(fortran_record(&bytes_i64(&[3, 0, 1, 1, 1, 1])));
        bytes.extend(fortran_record(&bytes_f64(&[0.25, -0.125])));
        bytes.extend(fortran_record(&bytes_f64(&[
            1.0, 2.0, 3.0, 101.0, 102.0, 103.0,
        ])));
        bytes.extend(fortran_record(&bytes_f64(&[
            10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 110.0, 111.0, 112.0, 113.0, 114.0, 115.0,
        ])));
        bytes.extend(fortran_record(&bytes_f64(&[1.0])));

        let path = std::env::temp_dir().join(format!(
            "tblite_xtbrestart_camm_{}_{}.bin",
            std::process::id(),
            "spin"
        ));
        fs::write(&path, bytes)?;
        let restart = read_xtbrestart(&path)?;
        fs::remove_file(&path).ok();

        assert_eq!(restart.atomic_dipoles[[0, 0]], 1.0);
        assert_eq!(restart.atomic_dipoles[[2, 0]], 3.0);
        assert_eq!(restart.atomic_quadrupoles[[0, 0]], 10.0);
        assert_eq!(restart.atomic_quadrupoles[[5, 0]], 15.0);
        Ok(())
    }

    fn fixture_path(name: &str) -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests")
            .join("fixtures")
            .join("gxtb")
            .join("fe3o4_pbc")
            .join(name)
    }

    #[test]
    fn fe3o4_pbc_xtbrestart_decodes_and_builds_fixed_density_fock() -> Result<()> {
        let geom = fixture_path("Fe3O4.poscar");
        let restart_path = fixture_path("xtbrestart");
        let mut structure = read_structure(&geom, None, CoordinateUnit::Angstrom)
            .with_context(|| format!("failed to read fixture {}", geom.display()))?;
        structure.total_charge = 0.0;
        structure.num_unpaired = 4;

        let calc = XtbCalculator::gxtb(&structure)?;
        let restart = read_xtbrestart(&restart_path)?;
        assert_eq!(restart.version, 3);
        assert_eq!(restart.natoms, 7);
        assert_eq!(restart.nshells, 17);
        assert_eq!(restart.nelec, 48);
        assert_eq!(restart.uhf, 4);
        assert_eq!(restart.density.len(), 2);
        assert_eq!(restart.density[0].dim(), (43, 43));
        assert_eq!(restart.density[1].dim(), (43, 43));

        let mut wfn = Wavefunction::new(&calc.basis, &structure)?;
        initialize_reference_occupations_for_probe(&mut wfn, &calc, &structure);
        wfn.nuhf = 4.0;
        wfn.initialize_occupation(structure.nelectrons(), 2);
        initialize_reference_occupations_for_probe(&mut wfn, &calc, &structure);
        let adapted_density = adapt_restart_density_to_wavefunction_spin(&restart, &wfn)?;
        let restart_wfn =
            build_restart_wavefunction_for_component_eval(&restart, &wfn, &adapted_density)?;
        assert!(
            restart_wfn
                .dpat
                .first()
                .map(|channel| channel.iter().any(|value| value.abs() > 1.0e-14))
                .unwrap_or(false),
            "stored xtbrestart CAMM dipoles were not installed into the replay wavefunction"
        );
        assert!(
            restart_wfn
                .qpat
                .first()
                .map(|channel| channel.iter().any(|value| value.abs() > 1.0e-14))
                .unwrap_or(false),
            "stored xtbrestart CAMM quadrupoles were not installed into the replay wavefunction"
        );

        let matrices = xtb_gxtb_fixed_density_electronic_matrices(
            &structure,
            &calc,
            &restart_wfn,
            AccuracySettings::default(),
        )?;
        let gxtb_model = GxtbModel::from_gxtb_tables(&structure)?;
        let prepared_components = gxtb_model
            .prepare_pre_scf_components_with_gxtb_defaults(&structure, structure.total_charge)?;
        let fixed_components = compute_xtbrestart_component_values(
            &structure,
            &prepared_components,
            &restart_wfn,
            None,
        )?;
        assert!(
            fixed_components.aes_total.abs() > 1.0e-12,
            "fixed-density EAES stayed zero after installing stored xtbrestart CAMM source buffers"
        );
        assert_eq!(
            restart_wfn.qsh[0],
            Array1::from_vec(restart.shell_charge.clone())
        );

        let hamiltonian = matrices
            .hamiltonian
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("fixed-density Fock was not returned"))?;
        assert_eq!(hamiltonian.len(), 2);
        assert_eq!(hamiltonian[0].dim(), (43, 43));
        assert_eq!(hamiltonian[1].dim(), (43, 43));

        let pmat = densities_to_array3(&adapted_density)?;
        let derived_qsh = get_mulliken_shell_charges(
            &calc.basis,
            &matrices.overlap,
            &pmat,
            &Array1::from_vec(restart_wfn.n0sh.clone()),
        );
        let charge_rms = rms_difference(
            derived_qsh.column(0).iter().copied(),
            restart.shell_charge.iter().copied(),
        )?;
        let spin_rms = rms_difference(
            derived_qsh.column(1).iter().copied(),
            restart.shell_spin.iter().copied(),
        )?;
        assert!(
            charge_rms < 6.0e-2,
            "decoded density/shell-charge mismatch {charge_rms:e}"
        );
        assert!(
            spin_rms < 2.0e-2,
            "decoded density/shell-spin mismatch {spin_rms:e}"
        );

        for ispin in 0..2 {
            let density = &adapted_density[ispin];
            let fock = &hamiltonian[ispin];
            let residual =
                fock.dot(density).dot(&matrices.overlap) - matrices.overlap.dot(density).dot(fock);
            let frobenius = residual
                .iter()
                .map(|value| value * value)
                .sum::<Real>()
                .sqrt();
            assert!(
                frobenius < 6.0e-1,
                "fixed-density Fock residual spin {ispin} too large after stored-CAMM replay: {frobenius:e}"
            );
        }

        Ok(())
    }
}
