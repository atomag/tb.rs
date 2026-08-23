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
use nalgebra::DMatrix;
use ndarray::{Array1, Array2, Array3};
use tb::audit::binary::exchange::{
    gxtb_get_kfock_hadamard_alias_inputs_from_pre_worker_stage,
    gxtb_get_kfock_third_onsite_ri_propagation_from_shell_charges_for_nspin,
    gxtb_kfock_hadamard_add_aliases, gxtb_kfock_pre_stage_symmetric_factor,
};
use tb::audit::exchange_recovery::{
    gxtb_fock_charge_exchange_scaling_by_atom_shell, GxtbKfockCluster1ScaleFields,
    GxtbMfxOfxDenseFock,
};
use tb::audit::OneElectronResponseSource as GxtbOneElectronResponseReplaySource;
use tb::basis::BasisSet;
use tb::container::ContainerCache;
use tb::disp::{D4Dispersion, DispersionType};
use tb::scf::{
    gxtb_printed_component_layers, scf_dynamic_slot_source_fingerprints,
    scf_next_scf_dynamic_scalar_content_ownership, scf_next_scf_dynamic_scalar_slots, InitialGuess,
    ScfEigensolver, ScfProgressCallback,
};
use tb::wavefunction::mulliken::get_mulliken_shell_charges;
use tb::wavefunction::{get_mayer_bond_order_channels_released_gxtb, Wavefunction};
use tb::xtb::acp::GxtbPbcAcpContraction;
use tb::xtb::calculator::XtbCalculator;
use tb::xtb::gxtb_aes::GxtbAnisotropicElectrostatics;
use tb::xtb::gxtb_exchange::GXTB_EXCHANGE_TRACE_ENV;
use tb::xtb::gxtb_shell_tb::{GxtbShellTbRuntime, GXTB_SHELL_TB_POTENTIAL_TRACE_ENV};
use tb::xtb::gxtb_spin::{GxtbSpinPolarization, GXTB_SPIN_TRACE_ENV};
use tb::xtb::h0::HamiltonianIntegrals;
use tb::xtb::singlepoint::{
    xtb_gxtb_fixed_density_electronic_matrices, xtb_singlepoint,
    xtb_singlepoint_with_electronic_matrices, AccuracySettings,
};
use tb::xtb::stress::sigma_to_lattice_gradient;
use tb::xtb::{
    GxtbFixedDensityAoComponent, GxtbFixedDensityElectronicComponentSet, GxtbModel, GxtbModelCache,
    GxtbRepulsionInput,
};
use tb::Context as TbliteContext;

const AUTO_EV: Real = 27.211386245988;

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
    compute_gradient: bool,
    max_iterations: Option<usize>,
    start_from_xtbrestart: bool,
    prescf_only: bool,
    fixed_density_only: bool,
    xtbrestart: Option<PathBuf>,
    binary_log: Option<PathBuf>,
    binary_molden: Option<PathBuf>,
    binary_fock_capture: Option<PathBuf>,
    binary_kfock_delta: Vec<PathBuf>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum XtbRestartSourceKind {
    /// Legacy/public `xtbrestart`: header, shell charges, stored CAMM source
    /// buffers, and full AO density matrices.
    StoredCammRecords,
    /// Released g-xTB `gxtbrestart`: upper-packed AO density followed by the
    /// full MO coefficient matrix.  Shell charges and CAMM buffers are not
    /// stored and must be reconstructed from the fixed density before replay.
    GxtbDensityRestart,
}

impl XtbRestartSourceKind {
    fn label(self) -> &'static str {
        match self {
            XtbRestartSourceKind::StoredCammRecords => "stored_camm_records",
            XtbRestartSourceKind::GxtbDensityRestart => "gxtb_density_restart",
        }
    }

    fn has_explicit_sources(self) -> bool {
        matches!(self, XtbRestartSourceKind::StoredCammRecords)
    }
}

#[derive(Debug, Clone)]
struct XtbRestart {
    source_kind: XtbRestartSourceKind,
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
    ///
    /// The released molecular `gxtbrestart` has no corresponding explicit CAMM
    /// records.  For that format these arrays are initialized to zero and
    /// replaced by density-derived Mulliken sources in the fixed-density replay.
    atomic_dipoles: Array2<Real>,
    atomic_quadrupoles: Array2<Real>,
    density: Vec<Array2<Real>>,
    mo_coefficients: Vec<Array2<Real>>,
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

    // Keep a normal probe wavefunction uninitialized so `xtb_singlepoint`
    // installs the method-owned initial guess.  Pre-initializing occupations
    // makes `wavefunction_matches_system` classify this buffer as a restart
    // and silently bypasses the g-xTB EEQBC seed path.  Explicit restart and
    // fixed-density replay initialize their supplied state below.
    let mut wfn = Wavefunction::new(calc.basis(), &structure)?;
    let mut settings = AccuracySettings {
        initial_guess: Some(InitialGuess::Sad),
        eigensolver: ScfEigensolver::Sygvd,
        compute_gradient: options.compute_gradient,
        ..AccuracySettings::default()
    };
    if let Some(max_iterations) = options.max_iterations {
        settings.max_iterations = max_iterations;
    }
    if options.start_from_xtbrestart || options.fixed_density_only {
        let path = options
            .xtbrestart
            .as_ref()
            .expect("validated xtbrestart path");
        let restart = read_restart_for_probe(path, &structure, &calc)?;
        wfn.nuhf = options.unpaired as Real;
        // The released CLI treats explicit `--uhf 0` as a two-channel solve.
        // Fixed-density replay must therefore preserve the serialized channel
        // count instead of inferring it from a nonzero unpaired-electron count.
        let nspin = restart_replay_nspin(restart.density.len())?;
        wfn.initialize_occupation(structure.nelectrons(), nspin);
        initialize_reference_occupations_for_probe(&mut wfn, &calc, &structure);
        let adapted_density = adapt_restart_density_to_wavefunction_spin(&restart, &wfn)?;
        wfn = build_restart_wavefunction_for_component_eval(
            &restart,
            &wfn,
            &adapted_density,
            calc.basis(),
            Some(&prepared_components.scf_integrals),
        )?;
    }
    if options.fixed_density_only {
        let path = options
            .xtbrestart
            .as_ref()
            .expect("validated xtbrestart path");
        let restart = read_restart_for_probe(path, &structure, &calc)?;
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
        println!("start_from_xtbrestart={}", options.start_from_xtbrestart);
        println!("prescf_only={}", options.prescf_only);
        println!("fixed_density_only={}", options.fixed_density_only);
        println!("xtbrestart_present={}", options.xtbrestart.is_some());
        println!("binary_log_present={}", options.binary_log.is_some());
        println!("binary_molden_present={}", options.binary_molden.is_some());
        println!(
            "binary_fock_capture_present={}",
            options.binary_fock_capture.is_some()
        );
        println!(
            "binary_kfock_delta_present={}",
            !options.binary_kfock_delta.is_empty()
        );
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
            options.binary_molden.as_deref(),
            options.binary_fock_capture.as_deref(),
            &options.binary_kfock_delta,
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
    println!("start_from_xtbrestart={}", options.start_from_xtbrestart);
    println!("prescf_only={}", options.prescf_only);
    println!("fixed_density_only={}", options.fixed_density_only);
    println!("xtbrestart_present={}", options.xtbrestart.is_some());
    println!("binary_molden_present={}", options.binary_molden.is_some());
    println!(
        "binary_fock_capture_present={}",
        options.binary_fock_capture.is_some()
    );
    println!(
        "binary_kfock_delta_present={}",
        !options.binary_kfock_delta.is_empty()
    );
    println!("natoms={}", structure.natoms);
    println!("nao={}", calc.nao());
    println!("nsh={}", calc.nsh());
    println!("nspin={}", wfn.nspin);
    println!("converged={}", result.converged);
    println!("iterations={}", result.iterations);
    println!("total_energy_hartree={:.16e}", result.energy);
    println!("scf_energy_hartree={:.16e}", result.scf_energy);
    println!("classical_energy_hartree={:.16e}", result.classical_energy);
    if let Some(gradient) = result.gradient.as_ref() {
        println!("atomic_gradient={}", join(gradient.iter().copied()));
    }
    if let Some(sigma) = result.stress.as_ref() {
        println!("raw_sigma={}", join(sigma.iter().copied()));
        if let Some(lattice_gradient) = public_lattice_gradient_for_probe(&structure, sigma)? {
            println!(
                "public_lattice_gradient={}",
                join(lattice_gradient.iter().copied())
            );
        }
    }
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
    println!(
        "orbital_energies={}",
        join(
            wfn.emo
                .iter()
                .take(wfn.nspin)
                .flat_map(|channel| channel.iter().copied())
        )
    );
    println!(
        "occupations_alpha_beta={}",
        join(
            wfn.focc
                .iter()
                .take(2)
                .flat_map(|channel| channel.iter().copied())
        )
    );
    if let Some(matrices) = electronic_matrices.as_ref() {
        let densities = wfn.density.iter().take(wfn.nspin).collect::<Vec<_>>();
        let mayer = get_mayer_bond_order_channels_released_gxtb(
            &densities,
            &matrices.overlap,
            &wfn.ao_to_atom,
            structure.natoms,
        )?;
        println!(
            "mayer_bond_orders={}",
            join(mayer.iter().flat_map(|channel| channel.iter().copied()))
        );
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
        let restart = read_restart_for_probe(path, &structure, &calc)?;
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
            options.binary_molden.as_deref(),
            options.binary_fock_capture.as_deref(),
            &options.binary_kfock_delta,
        )?;
    }

    Ok(())
}

fn public_lattice_gradient_for_probe(
    structure: &Structure,
    sigma: &Array2<Real>,
) -> Result<Option<Array2<Real>>> {
    if structure.lattice.is_none() {
        return Ok(None);
    }
    Ok(Some(sigma_to_lattice_gradient(structure, sigma)?))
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
    let mut compute_gradient = false;
    let mut max_iterations = None;
    let mut start_from_xtbrestart = false;
    let mut prescf_only = false;
    let mut fixed_density_only = false;
    let mut xtbrestart = None;
    let mut binary_log = None;
    let mut binary_molden = None;
    let mut binary_fock_capture = None;
    let mut binary_kfock_delta = Vec::new();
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
            "--gradient" => compute_gradient = true,
            "--max-iterations" => {
                i += 1;
                let value = args
                    .get(i)
                    .ok_or_else(|| anyhow::anyhow!("--max-iterations requires a value"))?;
                let parsed = value.parse::<usize>().map_err(|error| {
                    anyhow::anyhow!("invalid --max-iterations value `{value}`: {error}")
                })?;
                if parsed == 0 {
                    return Err(anyhow::anyhow!("--max-iterations must be positive"));
                }
                max_iterations = Some(parsed);
            }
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
            "--binary-molden" => {
                i += 1;
                let path = args
                    .get(i)
                    .ok_or_else(|| anyhow::anyhow!("--binary-molden requires a path"))?;
                binary_molden = Some(PathBuf::from(path));
            }
            "--binary-fock-capture" => {
                i += 1;
                let path = args
                    .get(i)
                    .ok_or_else(|| anyhow::anyhow!("--binary-fock-capture requires a path"))?;
                binary_fock_capture = Some(PathBuf::from(path));
            }
            "--binary-kfock-delta" => {
                i += 1;
                let path = args
                    .get(i)
                    .ok_or_else(|| anyhow::anyhow!("--binary-kfock-delta requires a path"))?;
                binary_kfock_delta.push(PathBuf::from(path));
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
        compute_gradient,
        max_iterations,
        start_from_xtbrestart,
        prescf_only,
        fixed_density_only,
        xtbrestart,
        binary_log,
        binary_molden,
        binary_fock_capture,
        binary_kfock_delta,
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

fn read_restart_for_probe(
    path: &Path,
    structure: &Structure,
    calc: &XtbCalculator,
) -> Result<XtbRestart> {
    let records = read_fortran_records(path)
        .with_context(|| format!("failed to read restart {}", path.display()))?;
    if records.len() == 2 {
        return decode_gxtbrestart_records(path, &records, structure, calc);
    }
    decode_legacy_xtbrestart_records(path, &records)
}

#[cfg(test)]
fn read_xtbrestart(path: &Path) -> Result<XtbRestart> {
    let records = read_fortran_records(path)
        .with_context(|| format!("failed to read xtbrestart {}", path.display()))?;
    decode_legacy_xtbrestart_records(path, &records)
}

fn decode_legacy_xtbrestart_records(path: &Path, records: &[Vec<u8>]) -> Result<XtbRestart> {
    if records.len() < 5 {
        return Err(anyhow::anyhow!(
            "legacy xtbrestart {} has {} Fortran records, expected at least 5; released molecular g-xTB restart files should be read with read_restart_for_probe so the two-record gxtbrestart density format can be decoded",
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
        source_kind: XtbRestartSourceKind::StoredCammRecords,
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
        mo_coefficients: Vec::new(),
    })
}

fn decode_gxtbrestart_records(
    path: &Path,
    records: &[Vec<u8>],
    structure: &Structure,
    calc: &XtbCalculator,
) -> Result<XtbRestart> {
    if records.len() != 2 {
        return Err(anyhow::anyhow!(
            "gxtbrestart {} has {} Fortran records, expected exactly 2",
            path.display(),
            records.len()
        ));
    }

    let nao = calc.nao();
    let nshells = calc.nsh();
    let binary_to_rust_ao = gxtb_binary_to_rust_ao_order(calc.basis());
    let density_record = read_f64_record(&records[0])?;
    let density = decode_upper_packed_density_record(&density_record, nao)
        .with_context(|| {
            format!(
                "failed to decode released g-xTB {} record 0 as upper-packed AO density for nao={nao}",
                path.display()
            )
        })?
        .into_iter()
        .map(|density| {
            reorder_square_binary_ao_to_rust(
                &density,
                &binary_to_rust_ao,
                "released gxtbrestart density",
            )
        })
        .collect::<Result<Vec<_>>>()?;

    let coeff_record = read_f64_record(&records[1])?;
    let per_spin_coeff = nao
        .checked_mul(nao)
        .ok_or_else(|| anyhow::anyhow!("AO count {nao} overflows coefficient matrix size"))?;
    if per_spin_coeff == 0 || coeff_record.len() % per_spin_coeff != 0 {
        return Err(anyhow::anyhow!(
            "gxtbrestart {} coefficient record has {} doubles, expected a positive multiple of nao^2={}",
            path.display(),
            coeff_record.len(),
            per_spin_coeff
        ));
    }
    let coeff_channels = coeff_record.len() / per_spin_coeff;
    if coeff_channels != density.len() && coeff_channels != 1 {
        return Err(anyhow::anyhow!(
            "gxtbrestart {} has {} density channel(s) but {} coefficient channel(s)",
            path.display(),
            density.len(),
            coeff_channels
        ));
    }

    let mut mo_coefficients = Vec::with_capacity(coeff_channels);
    for ispin in 0..coeff_channels {
        let mut coeff = Array2::<Real>::zeros((nao, nao));
        let offset = ispin * per_spin_coeff;
        // The released binary writes Fortran column-major MO coefficients in
        // released-binary AO order: C(row, col) is record[col * nao + row].
        for col in 0..nao {
            for row in 0..nao {
                coeff[[row, col]] = coeff_record[offset + col * nao + row];
            }
        }
        mo_coefficients.push(reorder_coeff_rows_binary_ao_to_rust(
            &coeff,
            &binary_to_rust_ao,
            "released gxtbrestart MO coefficients",
        )?);
    }

    Ok(XtbRestart {
        source_kind: XtbRestartSourceKind::GxtbDensityRestart,
        version: 0,
        method: 0,
        natoms: structure.natoms,
        nshells,
        nelec: structure.nelectrons() as i64,
        uhf: structure.num_unpaired as i64,
        shell_charge: vec![0.0; nshells],
        shell_spin: vec![0.0; nshells],
        atomic_dipoles: Array2::zeros((3, structure.natoms)),
        atomic_quadrupoles: Array2::zeros((6, structure.natoms)),
        density,
        mo_coefficients,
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

fn decode_upper_packed_density_record(values: &[Real], nao: usize) -> Result<Vec<Array2<Real>>> {
    let packed = nao
        .checked_mul(nao + 1)
        .and_then(|value| value.checked_div(2))
        .ok_or_else(|| anyhow::anyhow!("AO count {nao} overflows packed density size"))?;
    if packed == 0 || values.len() % packed != 0 {
        return Err(anyhow::anyhow!(
            "upper-packed gxtbrestart density has {} doubles, expected a positive multiple of nao*(nao+1)/2={packed}",
            values.len()
        ));
    }

    let nspin = values.len() / packed;
    if nspin == 0 || nspin > 2 {
        return Err(anyhow::anyhow!(
            "upper-packed gxtbrestart density decodes to {nspin} channel(s); expected 1 or 2"
        ));
    }

    let mut matrices = Vec::with_capacity(nspin);
    for ispin in 0..nspin {
        let mut density = Array2::<Real>::zeros((nao, nao));
        let mut cursor = ispin * packed;
        for col in 0..nao {
            for row in 0..=col {
                let value = values[cursor];
                density[[row, col]] = value;
                density[[col, row]] = value;
                cursor += 1;
            }
        }
        matrices.push(density);
    }

    Ok(matrices)
}

fn gxtb_binary_to_rust_ao_order(basis: &BasisSet) -> Vec<usize> {
    let mut binary_to_rust = (0..basis.nao).collect::<Vec<_>>();
    for ish in 0..basis.nsh {
        let offset = basis.iao_sh.get(ish).copied().unwrap_or(0);
        let nfunc = basis.nao_sh.get(ish).copied().unwrap_or(0);
        if nfunc == 3 && offset + 2 < binary_to_rust.len() {
            // Released g-xTB serializes Cartesian p shells as (px, py, pz).
            // The Rust q-vSZP AO layout keeps the same shell but uses
            // (py, pz, px).  This row/column permutation is visible directly
            // from the released-binary water `gxtbrestart` MO coefficients:
            // C^{-T}C^{-1} matches the Rust overlap only after this local
            // p-shell rotation.
            binary_to_rust[offset] = offset + 2;
            binary_to_rust[offset + 1] = offset;
            binary_to_rust[offset + 2] = offset + 1;
        }
    }
    binary_to_rust
}

fn validate_binary_to_rust_ao_order(map: &[usize], nao: usize, label: &str) -> Result<()> {
    if map.len() != nao {
        return Err(anyhow::anyhow!(
            "{label} AO permutation length {} does not match AO count {nao}",
            map.len()
        ));
    }
    let mut seen = vec![false; nao];
    for (binary, &rust) in map.iter().enumerate() {
        if rust >= nao {
            return Err(anyhow::anyhow!(
                "{label} AO permutation maps binary AO {binary} to out-of-range Rust AO {rust}"
            ));
        }
        if seen[rust] {
            return Err(anyhow::anyhow!(
                "{label} AO permutation maps multiple binary AOs to Rust AO {rust}"
            ));
        }
        seen[rust] = true;
    }
    Ok(())
}

fn reorder_square_binary_ao_to_rust(
    matrix: &Array2<Real>,
    binary_to_rust: &[usize],
    label: &str,
) -> Result<Array2<Real>> {
    let (nrow, ncol) = matrix.dim();
    if nrow != ncol {
        return Err(anyhow::anyhow!(
            "{label} matrix is not square: shape {nrow}x{ncol}"
        ));
    }
    validate_binary_to_rust_ao_order(binary_to_rust, nrow, label)?;
    let mut out = Array2::<Real>::zeros((nrow, ncol));
    for binary_row in 0..nrow {
        let rust_row = binary_to_rust[binary_row];
        for binary_col in 0..ncol {
            let rust_col = binary_to_rust[binary_col];
            out[[rust_row, rust_col]] = matrix[[binary_row, binary_col]];
        }
    }
    Ok(out)
}

fn reorder_coeff_rows_binary_ao_to_rust(
    coeff: &Array2<Real>,
    binary_to_rust: &[usize],
    label: &str,
) -> Result<Array2<Real>> {
    let (nrow, ncol) = coeff.dim();
    validate_binary_to_rust_ao_order(binary_to_rust, nrow, label)?;
    let mut out = Array2::<Real>::zeros((nrow, ncol));
    for binary_row in 0..nrow {
        let rust_row = binary_to_rust[binary_row];
        for col in 0..ncol {
            out[[rust_row, col]] = coeff[[binary_row, col]];
        }
    }
    Ok(out)
}

fn integer_square_root(value: usize) -> usize {
    (value as f64).sqrt().round() as usize
}

fn print_gxtb_one_electron_matrix_audit(
    prepared_components: &tb::xtb::GxtbPreparedPreScfComponents,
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
    prepared_components: &tb::xtb::GxtbPreparedPreScfComponents,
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
    print_gxtb_h0_shell_polynomial_contract(model, structure, prepared_components, density)?;

    Ok(())
}

fn print_gxtb_one_electron_charge_source_split_audit(
    model: &GxtbModel,
    structure: &Structure,
    prepared_components: &tb::xtb::GxtbPreparedPreScfComponents,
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
    prepared_components: &tb::xtb::GxtbPreparedPreScfComponents,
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

fn print_gxtb_h0_shell_polynomial_contract(
    model: &GxtbModel,
    structure: &Structure,
    prepared_components: &tb::xtb::GxtbPreparedPreScfComponents,
    density: &[Array2<Real>],
) -> Result<()> {
    println!("gxtb_h0_shell_polynomial_contract=true");
    println!("gxtb_h0_shell_polynomial_call_path=prescf_only_no_scf_rebase");
    println!("gxtb_h0_shell_polynomial_runtime=binary_recovered_sqrt_linear_quadratic");
    let reference = &prepared_components.one_electron.h_eht;
    let replay = model
        .one_electron_hamiltonian_from_pre_scf_state_with_acp_basis_and_translations(
            structure,
            &prepared_components.h0_basis,
            prepared_components.integrals.clone(),
            &prepared_components.acp_basis,
            &prepared_components.state,
            prepared_components.state.translations(),
        )?;
    print_matrix_stats("gxtb_h0_shpoly_runtime_eht", &replay.h_eht);
    let delta = &replay.h_eht - reference;
    print_matrix_stats("gxtb_h0_shpoly_runtime_eht_minus_prepared", &delta);

    let (eht, _, _, _) = one_electron_matrix_energy(&replay, density)?;
    let (ref_eht, _, _, _) =
        one_electron_matrix_energy(&prepared_components.one_electron, density)?;
    println!(
        "gxtb_h0_shpoly_runtime_delta_eht_hartree={:.16e}",
        eht - ref_eht
    );

    Ok(())
}

fn one_electron_matrix_energy(
    one_electron: &tb::xtb::GxtbOneElectronHamiltonian,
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

fn print_gxtb_pbc_acp_variant_audit(
    model: &GxtbModel,
    structure: &Structure,
    prepared_components: &tb::xtb::GxtbPreparedPreScfComponents,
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
            .h0()
            .element_map
            .iter()
            .position(|&candidate| candidate == element)
        else {
            continue;
        };
        let is = calc.basis().ish_at.get(iat).copied().unwrap_or(0);
        let nsh_local = calc
            .basis()
            .nsh_at
            .get(iat)
            .copied()
            .unwrap_or(0)
            .min(calc.h0().refocc.nrows());

        let mut atom_ref = 0.0;
        for local_ish in 0..nsh_local {
            let ref_occ = calc.h0().refocc[[local_ish, type_i]];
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
    prepared_components: &tb::xtb::GxtbPreparedPreScfComponents,
    classical_components: Option<&tb::audit::GxtbClassicalEnergyComponents>,
    overlap: Option<&Array2<Real>>,
    hamiltonian: Option<&[Array2<Real>]>,
    trace_kfock_audit: bool,
    trace_xtbrestart_fixed_point: bool,
    binary_log: Option<&Path>,
    binary_molden: Option<&Path>,
    binary_fock_capture: Option<&Path>,
    binary_kfock_delta: &[PathBuf],
) -> Result<()> {
    println!("xtbrestart_path={}", path.display());
    println!("xtbrestart_source_kind={}", restart.source_kind.label());
    println!("xtbrestart_version={}", restart.version);
    println!("xtbrestart_method={}", restart.method);
    println!("xtbrestart_natoms={}", restart.natoms);
    println!("xtbrestart_nshells={}", restart.nshells);
    println!("xtbrestart_nelec={}", restart.nelec);
    println!("xtbrestart_uhf={}", restart.uhf);
    println!("xtbrestart_density_spins={}", restart.density.len());
    println!(
        "xtbrestart_mo_coefficient_spins={}",
        restart.mo_coefficients.len()
    );
    if let Some(first_density) = restart.density.first() {
        println!("xtbrestart_density_nao={}", first_density.nrows());
    }
    if restart.source_kind.has_explicit_sources() {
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
    } else {
        println!("xtbrestart_qsh_source=not_serialized_reconstructed_from_density");
        println!("xtbrestart_camm_source=not_serialized_reconstructed_from_density");
    }

    for (ispin, density) in restart.density.iter().enumerate() {
        print_matrix_stats(&format!("xtbrestart_density_spin{ispin}"), density);
    }
    let adapted_density = adapt_restart_density_to_wavefunction_spin(restart, wfn)?;
    if let Some(overlap) = overlap {
        let pmat = densities_to_array3(&adapted_density)?;
        let derived_qsh = get_mulliken_shell_charges(
            calc.basis(),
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
            if restart.source_kind.has_explicit_sources() {
                println!(
                    "xtbrestart_density_derived_qsh_charge_rms_vs_restart={:.16e}",
                    rms_difference(charge.iter().copied(), restart.shell_charge.iter().copied())?
                );
                println!(
                    "xtbrestart_density_derived_qsh_charge_maxabs_vs_restart={:.16e}",
                    max_abs_difference(
                        charge.iter().copied(),
                        restart.shell_charge.iter().copied()
                    )?
                );
            } else {
                println!("xtbrestart_density_derived_qsh_charge_source=reconstructed_from_gxtbrestart_density");
            }
        }
        if derived_qsh.ncols() > 1 {
            let spin = derived_qsh.column(1).to_owned();
            println!(
                "xtbrestart_density_derived_qsh_spin={}",
                join(spin.iter().copied())
            );
            if restart.source_kind.has_explicit_sources() {
                println!(
                    "xtbrestart_density_derived_qsh_spin_rms_vs_restart={:.16e}",
                    rms_difference(spin.iter().copied(), restart.shell_spin.iter().copied())?
                );
                println!(
                    "xtbrestart_density_derived_qsh_spin_maxabs_vs_restart={:.16e}",
                    max_abs_difference(spin.iter().copied(), restart.shell_spin.iter().copied())?
                );
            } else {
                println!("xtbrestart_density_derived_qsh_spin_source=reconstructed_from_gxtbrestart_density");
            }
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
            let restart_wfn = build_restart_wavefunction_for_component_eval(
                restart,
                wfn,
                &adapted_density,
                calc.basis(),
                Some(&prepared_components.scf_integrals),
            )?;
            print_xtbrestart_dynamic_slot_source_audit(&restart_wfn, overlap)?;
            let gxtb_model_for_components = GxtbModel::from_gxtb_tables(structure)?;
            // G1 audit: rebuild H0/S/one-electron from accepted Mulliken atom
            // charges while keeping pre-SCF CN channels fixed. Production SCF
            // still owns EEQBC pre-SCF qeff; this is the fixed-density parity
            // surface for |S| and EEHT/EACP at frozen restart density.
            let mulliken_replay = gxtb_model_for_components
                .one_electron_response_replay_from_wavefunction(
                    structure,
                    &prepared_components.state,
                    &restart_wfn,
                )?;
            println!(
                "fixed_density_h0_replay_source={}",
                GxtbOneElectronResponseReplaySource::AcceptedDensityMullikenAtomCharges.label()
            );
            if let Some(prescf_s) = overlap {
                let s_mull = &mulliken_replay.integrals.overlap;
                if s_mull.dim() == prescf_s.dim() {
                    let mut d2 = 0.0;
                    let mut r2 = 0.0;
                    for (a, b) in s_mull.iter().zip(prescf_s.iter()) {
                        let d = a - b;
                        d2 += d * d;
                        r2 += b * b;
                    }
                    if r2 > 0.0 {
                        println!(
                            "g1_S_mulliken_vs_prescf_relative_frobenius={:.16e}",
                            (d2.sqrt()) / r2.sqrt()
                        );
                    }
                }
                println!("g1_S_prescf_frobenius={:.16e}", matrix_frobenius(prescf_s));
                println!(
                    "g1_S_mulliken_replay_frobenius={:.16e}",
                    matrix_frobenius(&mulliken_replay.integrals.overlap)
                );
            }
            // Post-G1 (2026-07): SCF S owner is normal q-vSZP descriptor
            // (`calc.basis` / acp_basis), not H0-scaled CGTO. Mulliken-refreshed
            // H0 remains an audit surface only — using it as the fixed-density
            // Fock basis re-opens residual-scale |ΔS| and contaminates R_c/F_c.
            // Prefer production descriptor SCF basis + prepared one-electron
            // (H0/ACP matrices) with descriptor integrals rebuilt from calc.basis.
            let scf_integrals =
                tb::scf::build_integral_bundle_for_structure(calc.basis(), structure)?;
            println!("fixed_density_use_mulliken_h0_replay=false");
            println!("fixed_density_scf_basis_owner=descriptor_qvszp_acp_basis");
            println!(
                "g1_S_descriptor_scf_vs_mulliken_h0_relative_frobenius={:.16e}",
                {
                    let s_d = &scf_integrals.overlap;
                    let s_m = &mulliken_replay.integrals.overlap;
                    if s_d.dim() == s_m.dim() {
                        let mut d2 = 0.0;
                        let mut r2 = 0.0;
                        for (a, b) in s_d.iter().zip(s_m.iter()) {
                            let d = a - b;
                            d2 += d * d;
                            r2 += b * b;
                        }
                        if r2 > 0.0 {
                            d2.sqrt() / r2.sqrt()
                        } else {
                            f64::NAN
                        }
                    } else {
                        f64::NAN
                    }
                }
            );
            let fd_basis = calc.basis();
            let fd_integrals = &scf_integrals;
            let fd_state = &prepared_components.state;
            let fd_one_electron = &prepared_components.one_electron;
            let binary_fock = match binary_fock_capture {
                Some(path) => Some(read_binary_scf_fock_capture(path, fd_basis.nao)?),
                None => None,
            };
            let binary_kfock = if binary_kfock_delta.is_empty() {
                None
            } else {
                Some(read_binary_kfock_deltas(
                    binary_kfock_delta,
                    fd_basis.nao,
                    adapted_density.len(),
                )?)
            };
            let component_set = gxtb_model_for_components
                .fixed_density_electronic_component_set_from_wavefunction_pre_scf_state(
                    structure,
                    fd_basis,
                    fd_integrals,
                    fd_state,
                    fd_one_electron,
                    &restart_wfn,
                )?;
            print_xtbrestart_dynamic_matrix_source_split(
                &component_set,
                fd_one_electron,
                hamiltonian,
            )?;
            if let (Some(assembled), Some(reference)) = (hamiltonian, binary_fock.as_deref()) {
                for (ispin, (candidate, expected)) in
                    assembled.iter().zip(reference.iter()).enumerate()
                {
                    let (absolute, relative) = fock_delta_metrics(candidate, expected)?;
                    println!(
                        "assembled_fixed_density_delta_vs_binary_fock_spin{ispin}_frobenius={absolute:.16e}"
                    );
                    println!(
                        "assembled_fixed_density_delta_vs_binary_fock_spin{ispin}_relative={relative:.16e}"
                    );
                }
            }
            print_component_fock_and_residual_ledger(
                &component_set,
                fd_one_electron,
                &adapted_density,
                Some(&fd_integrals.overlap),
                binary_fock.as_deref(),
                binary_kfock.as_deref(),
            )?;
            let component_values = print_xtbrestart_component_energy(
                structure,
                prepared_components,
                &restart_wfn,
                Some(&fd_integrals.overlap),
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
                if let Some(hamiltonian) = hamiltonian {
                    print_xtbrestart_binary_mo_fock_comparison(
                        binary_log,
                        binary_molden,
                        restart,
                        structure,
                        calc.basis(),
                        overlap,
                        &adapted_density,
                        restart_wfn.qsh.first(),
                        hamiltonian,
                        &prepared_components.one_electron,
                        Some(&component_set),
                    )?;
                } else {
                    println!(
                        "xtbrestart_binary_mo_fock_comparison_skipped=no_assembled_rust_hamiltonian"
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
    basis: &BasisSet,
    integrals: Option<&HamiltonianIntegrals>,
) -> Result<Wavefunction> {
    let mut out = template.clone();
    out.density = adapted_density.to_vec();

    if out.qsh.is_empty() || out.qat.is_empty() {
        return Err(anyhow::anyhow!(
            "wavefunction template has no shell/atom charge channel"
        ));
    }
    if out.dpat.is_empty() || out.qpat.is_empty() {
        return Err(anyhow::anyhow!(
            "wavefunction template has no CAMM dipole/quadrupole source channel"
        ));
    }

    if !restart.mo_coefficients.is_empty() {
        if out.coeff.len() < restart.mo_coefficients.len() {
            out.coeff
                .resize_with(restart.mo_coefficients.len(), || Array2::zeros((0, 0)));
        }
        for (target, source) in out.coeff.iter_mut().zip(restart.mo_coefficients.iter()) {
            if target.dim() == source.dim() {
                target.assign(source);
            }
        }
    }

    match restart.source_kind {
        XtbRestartSourceKind::StoredCammRecords => {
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
                out.qat[1] = shell_to_atom_channel(
                    &out.shell_to_atom,
                    &restart.shell_spin,
                    out.qat[1].len(),
                )?;
            }
        }
        XtbRestartSourceKind::GxtbDensityRestart => {
            let integrals = integrals.ok_or_else(|| {
                anyhow::anyhow!(
                    "released gxtbrestart fixed-density replay requires Hamiltonian integrals to reconstruct Mulliken shell charges and CAMM sources"
                )
            })?;
            let pmat = densities_to_array3(adapted_density)?;
            let derived_qsh = get_mulliken_shell_charges(
                basis,
                &integrals.overlap,
                &pmat,
                &Array1::from_vec(out.n0sh.clone()),
            );
            if derived_qsh.ncols() == 0 {
                return Err(anyhow::anyhow!(
                    "failed to derive Mulliken shell charges from released gxtbrestart density"
                ));
            }
            if derived_qsh.nrows() != out.qsh[0].len() {
                return Err(anyhow::anyhow!(
                    "derived gxtbrestart shell charge length {} does not match wavefunction shell count {}",
                    derived_qsh.nrows(),
                    out.qsh[0].len()
                ));
            }
            out.qsh[0] = derived_qsh.column(0).to_owned();
            out.qat[0] = shell_to_atom_channel(
                &out.shell_to_atom,
                out.qsh[0].as_slice().ok_or_else(|| {
                    anyhow::anyhow!("derived charge-channel qsh is not contiguous")
                })?,
                out.qat[0].len(),
            )?;

            if out.qsh.len() > 1 {
                if derived_qsh.ncols() > 1 {
                    out.qsh[1] = derived_qsh.column(1).to_owned();
                } else {
                    out.qsh[1].fill(0.0);
                }
                out.qat[1] = shell_to_atom_channel(
                    &out.shell_to_atom,
                    out.qsh[1].as_slice().ok_or_else(|| {
                        anyhow::anyhow!("derived spin-channel qsh is not contiguous")
                    })?,
                    out.qat[1].len(),
                )?;
            }

            out.refresh_mulliken_atomic_multipoles_from_integrals(integrals);
        }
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
    exchange_mfx_same_center: Real,
    exchange_mfx_offsite: Real,
    exchange_ofx: Real,
    exchange_ofx_offdiagonal_pair: Real,
    exchange_ofx_rotational_shell: Real,
    exchange_same_center_onsite_handoff: Real,
    exchange_recovered_kfock_hadamard: Real,
    exchange_total: Real,
    exchange_total_without_recovered_kfock: Real,
    exchange_kfock_source_ownership: String,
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
    es1: Option<Real>,
    es23: Option<Real>,
    es_multipole: Option<Real>,
    es_total: Option<Real>,
    exchange_mulliken: Option<Real>,
    spin_polarization: Option<Real>,
}

fn compute_xtbrestart_component_values(
    structure: &Structure,
    prepared_components: &tb::xtb::GxtbPreparedPreScfComponents,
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
        .refresh_mulliken_atomic_multipoles_from_integrals(&prepared_components.scf_integrals);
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
        exchange_mfx_same_center: 0.0,
        exchange_mfx_offsite: 0.0,
        exchange_ofx: 0.0,
        exchange_ofx_offdiagonal_pair: 0.0,
        exchange_ofx_rotational_shell: 0.0,
        exchange_same_center_onsite_handoff: 0.0,
        exchange_recovered_kfock_hadamard: 0.0,
        exchange_total: 0.0,
        exchange_total_without_recovered_kfock: 0.0,
        exchange_kfock_source_ownership: "unavailable_no_overlap_matrix".to_string(),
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
        values.exchange_mfx_same_center = exchange_energy.mfx_same_center;
        values.exchange_mfx_offsite = exchange_energy.mfx_offsite;
        values.exchange_ofx = exchange_energy.ofx;
        values.exchange_ofx_offdiagonal_pair = exchange_energy.ofx_offdiagonal_pair;
        values.exchange_ofx_rotational_shell = exchange_energy.ofx_rotational_shell;
        values.exchange_same_center_onsite_handoff = exchange_energy.same_center_onsite_handoff;
        values.exchange_recovered_kfock_hadamard = exchange_energy.recovered_kfock_hadamard;
        values.exchange_total = exchange_energy.total;
        values.exchange_total_without_recovered_kfock =
            exchange_energy.total_without_recovered_kfock;
        values.exchange_kfock_source_ownership = dense_exchange
            .recovered_kfock_source_ownership()
            .label()
            .to_string();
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

fn component_fock_or_zero(
    component: &GxtbFixedDensityAoComponent,
    ispin: usize,
    nao: usize,
) -> Array2<Real> {
    component
        .fock
        .get(ispin)
        .cloned()
        .unwrap_or_else(|| Array2::zeros((nao, nao)))
}

/// Generalized residual R = F P S - S P F (spin-summed density for restricted).
fn generalized_fock_residual(
    fock: &Array2<Real>,
    density: &Array2<Real>,
    overlap: &Array2<Real>,
) -> Array2<Real> {
    let ps = density.dot(overlap);
    let sp = overlap.dot(density);
    fock.dot(&ps) - sp.dot(fock)
}

fn matrix_frobenius(matrix: &Array2<Real>) -> Real {
    matrix
        .iter()
        .map(|value| value * value)
        .sum::<Real>()
        .sqrt()
}

fn fock_delta_metrics(candidate: &Array2<Real>, reference: &Array2<Real>) -> Result<(Real, Real)> {
    if candidate.dim() != reference.dim() {
        return Err(anyhow::anyhow!(
            "candidate Fock shape {:?} does not match binary reference {:?}",
            candidate.dim(),
            reference.dim()
        ));
    }
    let delta = candidate - reference;
    let absolute = matrix_frobenius(&delta);
    let relative = safe_relative_norm(absolute, matrix_frobenius(reference));
    Ok((absolute, relative))
}

fn fock_overlap_gauge_metrics(
    candidate: &Array2<Real>,
    reference: &Array2<Real>,
    overlap: &Array2<Real>,
) -> Result<(Real, Real, Real)> {
    if candidate.dim() != reference.dim() || candidate.dim() != overlap.dim() {
        return Err(anyhow::anyhow!(
            "Fock/overlap gauge shapes differ: candidate={:?}, reference={:?}, overlap={:?}",
            candidate.dim(),
            reference.dim(),
            overlap.dim()
        ));
    }
    let delta = candidate - reference;
    let overlap_norm2 = overlap.iter().map(|value| value * value).sum::<Real>();
    if overlap_norm2 <= 1.0e-30 {
        return Err(anyhow::anyhow!(
            "overlap norm is zero in Fock gauge diagnostic"
        ));
    }
    let scale = delta
        .iter()
        .zip(overlap.iter())
        .map(|(left, right)| left * right)
        .sum::<Real>()
        / overlap_norm2;
    let residual_matrix = &delta - &(overlap * scale);
    let residual = matrix_frobenius(&residual_matrix);
    let relative = safe_relative_norm(residual, matrix_frobenius(reference));
    Ok((scale, residual, relative))
}

fn read_binary_scf_fock_capture(path: &Path, nao: usize) -> Result<Vec<Array2<Real>>> {
    let text = fs::read_to_string(path)
        .with_context(|| format!("failed to read binary Fock capture {}", path.display()))?;
    let payload: serde_json::Value = serde_json::from_str(&text)
        .with_context(|| format!("failed to parse binary Fock capture {}", path.display()))?;
    if payload
        .get("schema_version")
        .and_then(|value| value.as_u64())
        != Some(1)
    {
        return Err(anyhow::anyhow!(
            "binary Fock capture {} is not schema_version 1",
            path.display()
        ));
    }
    if payload.get("nao").and_then(|value| value.as_u64()) != Some(nao as u64) {
        return Err(anyhow::anyhow!(
            "binary Fock capture {} does not declare nao={nao}",
            path.display()
        ));
    }
    let records = payload
        .get("descriptors")
        .and_then(|value| value.as_array())
        .ok_or_else(|| {
            anyhow::anyhow!(
                "binary Fock capture {} has no descriptors array",
                path.display()
            )
        })?;
    if records.len() != 1 {
        return Err(anyhow::anyhow!(
            "binary Fock capture {} must contain exactly one curated descriptor, got {}",
            path.display(),
            records.len()
        ));
    }
    let record = &records[0];
    if record.get("call_index").and_then(|value| value.as_u64()) != Some(1) {
        return Err(anyhow::anyhow!(
            "binary Fock capture {} must select accepted-density call_index 1",
            path.display()
        ));
    }
    let nspin = payload
        .get("nspin")
        .and_then(|value| value.as_u64())
        .and_then(|value| usize::try_from(value).ok())
        .filter(|value| matches!(value, 1 | 2))
        .ok_or_else(|| {
            anyhow::anyhow!(
                "binary Fock capture {} must declare nspin=1 or 2",
                path.display()
            )
        })?;
    let expected_shape = [nao as u64, nao as u64, nspin as u64];
    let shape = record
        .get("solve_fock_shape")
        .and_then(|value| value.as_array())
        .ok_or_else(|| {
            anyhow::anyhow!(
                "binary Fock capture {} has no solve_fock_shape",
                path.display()
            )
        })?;
    if shape.len() != expected_shape.len()
        || shape
            .iter()
            .zip(expected_shape)
            .any(|(actual, expected)| actual.as_u64() != Some(expected))
    {
        return Err(anyhow::anyhow!(
            "binary Fock capture {} solve_fock_shape does not match [{nao}, {nao}, {nspin}]",
            path.display()
        ));
    }
    let values = record
        .get("solve_fock")
        .and_then(|value| value.as_array())
        .ok_or_else(|| {
            anyhow::anyhow!(
                "binary Fock capture {} has no curated solve_fock array",
                path.display()
            )
        })?;
    let block = nao
        .checked_mul(nao)
        .ok_or_else(|| anyhow::anyhow!("AO dimension overflow for nao={nao}"))?;
    if block == 0 || values.len() != block * nspin {
        return Err(anyhow::anyhow!(
            "binary Fock capture {} has {} values, expected nao^2*nspin={}",
            path.display(),
            values.len(),
            block * nspin
        ));
    }

    let mut matrices = Vec::with_capacity(nspin);
    for spin_values in values.chunks(block) {
        let mut binary = Array2::<Real>::zeros((nao, nao));
        for col in 0..nao {
            for row in 0..nao {
                binary[[row, col]] = spin_values[col * nao + row]
                    .as_f64()
                    .ok_or_else(|| anyhow::anyhow!("binary solve-Fock contains a non-f64 value"))?;
            }
        }
        // Live SCF descriptors already use the internal AO order shared by the
        // translated Rust basis. Only textual Molden exports need permutation.
        matrices.push(binary);
    }
    Ok(matrices)
}

fn read_binary_kfock_delta(path: &Path, nao: usize, expected_spin: usize) -> Result<Array2<Real>> {
    let text = fs::read_to_string(path)
        .with_context(|| format!("failed to read binary KFOCK delta {}", path.display()))?;
    let payload: serde_json::Value = serde_json::from_str(&text)
        .with_context(|| format!("failed to parse binary KFOCK delta {}", path.display()))?;
    if payload.get("nao").and_then(|value| value.as_u64()) != Some(nao as u64) {
        return Err(anyhow::anyhow!(
            "binary KFOCK delta {} does not declare nao={nao}",
            path.display()
        ));
    }
    if payload
        .get("schema_version")
        .and_then(|value| value.as_u64())
        != Some(2)
    {
        return Err(anyhow::anyhow!(
            "binary KFOCK delta {} is not matched schema_version 2",
            path.display()
        ));
    }
    if payload.get("spin_index").and_then(|value| value.as_u64()) != Some(expected_spin as u64) {
        return Err(anyhow::anyhow!(
            "binary KFOCK delta {} does not declare spin_index={expected_spin}",
            path.display()
        ));
    }
    if payload
        .get("density_match_max_abs")
        .and_then(|value| value.as_f64())
        .is_none_or(|value| value > 1.0e-12)
    {
        return Err(anyhow::anyhow!(
            "binary KFOCK delta {} is not accepted-density matched",
            path.display()
        ));
    }
    let rows = payload
        .get("kfock_delta")
        .and_then(|value| value.as_array())
        .ok_or_else(|| anyhow::anyhow!("binary KFOCK delta has no kfock_delta rows"))?;
    if rows.len() != nao {
        return Err(anyhow::anyhow!(
            "binary KFOCK delta has {} rows, expected {nao}",
            rows.len()
        ));
    }
    let mut matrix = Array2::<Real>::zeros((nao, nao));
    for (row, values) in rows.iter().enumerate() {
        let values = values
            .as_array()
            .ok_or_else(|| anyhow::anyhow!("binary KFOCK row {row} is not an array"))?;
        if values.len() != nao {
            return Err(anyhow::anyhow!(
                "binary KFOCK row {row} has {} columns, expected {nao}",
                values.len()
            ));
        }
        for (col, value) in values.iter().enumerate() {
            matrix[[row, col]] = value
                .as_f64()
                .ok_or_else(|| anyhow::anyhow!("binary KFOCK contains a non-f64 value"))?;
        }
    }
    Ok(matrix)
}

fn read_binary_kfock_deltas(
    paths: &[PathBuf],
    nao: usize,
    nspin: usize,
) -> Result<Vec<Array2<Real>>> {
    if paths.len() != nspin {
        return Err(anyhow::anyhow!(
            "binary KFOCK capture count {} does not match replay nspin={nspin}",
            paths.len()
        ));
    }
    paths
        .iter()
        .enumerate()
        .map(|(spin, path)| read_binary_kfock_delta(path, nao, spin))
        .collect()
}

fn print_component_fock_and_residual_ledger(
    components: &GxtbFixedDensityElectronicComponentSet,
    one_electron: &tb::xtb::GxtbOneElectronHamiltonian,
    densities: &[Array2<Real>],
    overlap: Option<&Array2<Real>>,
    binary_fock: Option<&[Array2<Real>]>,
    binary_kfock: Option<&[Array2<Real>]>,
) -> Result<()> {
    let nao = one_electron.hamiltonian.nrows();
    let nspin = components.total_fock.len().max(1);
    println!("component_fock_residual_schema=F_c_and_R_c=Fc_P_S-S_P_Fc_per_spin");
    println!(
        "component_fock_residual_cumulative_schema=H0+ACP,+E1,+E2,+E3,+E4,+local,+AES,+ExMFX,+ExOFX,+ExKFOCK,+spin"
    );
    if let Some(binary_fock) = binary_fock {
        println!("binary_solve_fock_reference_spins={}", binary_fock.len());
        for (ispin, reference) in binary_fock.iter().enumerate() {
            println!(
                "binary_solve_fock_spin{ispin}_frobenius={:.16e}",
                matrix_frobenius(reference)
            );
        }
    }
    if let Some(binary_kfock) = binary_kfock {
        println!("binary_kfock_delta_spins={}", binary_kfock.len());
        for (ispin, reference) in binary_kfock.iter().enumerate() {
            println!(
                "binary_kfock_delta_spin{ispin}_frobenius={:.16e}",
                matrix_frobenius(reference)
            );
            if let Some(rust_kfock) = components.ekfock.fock.get(ispin) {
                let (absolute, relative) = fock_delta_metrics(rust_kfock, reference)?;
                println!("ekfock_delta_vs_binary_kfock_spin{ispin}_frobenius={absolute:.16e}");
                println!("ekfock_delta_vs_binary_kfock_spin{ispin}_relative={relative:.16e}");
            }
        }
    }

    let named: [(&str, &GxtbFixedDensityAoComponent); 11] = [
        ("eeht", &components.eeht),
        ("eacp", &components.eacp),
        ("e1", &components.e1),
        ("e2", &components.e2),
        ("e3", &components.e3),
        ("e4", &components.e4),
        ("eaes", &components.eaes),
        ("emfx", &components.emfx),
        ("eofx", &components.eofx),
        ("ekfock", &components.ekfock),
        ("espin", &components.espin),
    ];

    for (name, component) in named {
        println!("component_{name}_energy_hartree={:.16e}", component.energy);
        for ispin in 0..nspin {
            let fock = component_fock_or_zero(component, ispin, nao);
            let frobenius = matrix_frobenius(&fock);
            println!(
                "component_{name}_fock_spin{ispin}_frobenius={:.16e}",
                frobenius
            );
            print_matrix_stats(&format!("component_{name}_fock_spin{ispin}"), &fock);
            if let (Some(overlap), Some(density)) = (overlap, densities.get(ispin)) {
                if density.dim() == fock.dim() && overlap.dim() == fock.dim() {
                    let residual = generalized_fock_residual(&fock, density, overlap);
                    println!(
                        "component_{name}_residual_spin{ispin}_frobenius={:.16e}",
                        matrix_frobenius(&residual)
                    );
                    print_matrix_stats(
                        &format!("component_{name}_residual_spin{ispin}"),
                        &residual,
                    );
                }
            }
        }
    }

    // Cumulative assembly order for earliest-owner ranking.
    let cumulative_order: [(&str, &GxtbFixedDensityAoComponent); 11] = [
        ("eeht", &components.eeht),
        ("eacp", &components.eacp),
        ("e1", &components.e1),
        ("e2", &components.e2),
        ("e3", &components.e3),
        ("e4", &components.e4),
        ("eaes", &components.eaes),
        ("emfx", &components.emfx),
        ("eofx", &components.eofx),
        ("ekfock", &components.ekfock),
        ("espin", &components.espin),
    ];
    for ispin in 0..nspin {
        let mut cumulative = Array2::<Real>::zeros((nao, nao));
        let mut energy_sum = 0.0;
        for (name, component) in cumulative_order {
            cumulative = &cumulative + &component_fock_or_zero(component, ispin, nao);
            energy_sum += component.energy;
            println!(
                "cumulative_through_{name}_energy_hartree={:.16e}",
                energy_sum
            );
            println!(
                "cumulative_through_{name}_fock_spin{ispin}_frobenius={:.16e}",
                matrix_frobenius(&cumulative)
            );
            if let Some(reference) = binary_fock.and_then(|values| values.get(ispin)) {
                let (absolute, relative) = fock_delta_metrics(&cumulative, reference)?;
                println!(
                    "cumulative_through_{name}_delta_vs_binary_fock_spin{ispin}_frobenius={absolute:.16e}"
                );
                println!(
                    "cumulative_through_{name}_delta_vs_binary_fock_spin{ispin}_relative={relative:.16e}"
                );
                if let Some(overlap) = overlap {
                    let (scale, gauge_residual, gauge_relative) =
                        fock_overlap_gauge_metrics(&cumulative, reference, overlap)?;
                    println!(
                        "cumulative_through_{name}_binary_fock_overlap_gauge_spin{ispin}_scale={scale:.16e}"
                    );
                    println!(
                        "cumulative_through_{name}_delta_vs_binary_fock_after_overlap_gauge_spin{ispin}_frobenius={gauge_residual:.16e}"
                    );
                    println!(
                        "cumulative_through_{name}_delta_vs_binary_fock_after_overlap_gauge_spin{ispin}_relative={gauge_relative:.16e}"
                    );
                }
                if name == "ekfock" {
                    if let Some(binary_kfock) = binary_kfock.and_then(|values| values.get(ispin)) {
                        let rust_kfock = component_fock_or_zero(component, ispin, nao);
                        let substituted = &(&cumulative - &rust_kfock) + binary_kfock;
                        let (sub_absolute, sub_relative) =
                            fock_delta_metrics(&substituted, reference)?;
                        println!(
                            "cumulative_through_ekfock_with_binary_kfock_delta_vs_binary_fock_spin{ispin}_frobenius={sub_absolute:.16e}"
                        );
                        println!(
                            "cumulative_through_ekfock_with_binary_kfock_delta_vs_binary_fock_spin{ispin}_relative={sub_relative:.16e}"
                        );
                    }
                }
                if !matches!(name, "ekfock" | "espin") {
                    if let Some(binary_kfock) = binary_kfock.and_then(|values| values.get(ispin)) {
                        let binary_pre_exchange = reference - binary_kfock;
                        let (pre_absolute, pre_relative) =
                            fock_delta_metrics(&cumulative, &binary_pre_exchange)?;
                        println!(
                            "cumulative_through_{name}_delta_vs_binary_pre_exchange_fock_spin{ispin}_frobenius={pre_absolute:.16e}"
                        );
                        println!(
                            "cumulative_through_{name}_delta_vs_binary_pre_exchange_fock_spin{ispin}_relative={pre_relative:.16e}"
                        );
                    }
                }
            }
            if let (Some(overlap), Some(density)) = (overlap, densities.get(ispin)) {
                if density.dim() == cumulative.dim() && overlap.dim() == cumulative.dim() {
                    let residual = generalized_fock_residual(&cumulative, density, overlap);
                    println!(
                        "cumulative_through_{name}_residual_spin{ispin}_frobenius={:.16e}",
                        matrix_frobenius(&residual)
                    );
                }
            }
        }
        if let Some(total) = components.total_fock.get(ispin) {
            let delta = &cumulative - total;
            println!(
                "cumulative_vs_total_fock_spin{ispin}_frobenius={:.16e}",
                matrix_frobenius(&delta)
            );
        }
    }

    if let Some(overlap) = overlap {
        println!("overlap_frobenius={:.16e}", matrix_frobenius(overlap));
        println!("overlap_trace={:.16e}", overlap.diag().sum());
    }

    Ok(())
}

fn sum_component_focks_for_spin(
    components: &[&GxtbFixedDensityAoComponent],
    ispin: usize,
    nao: usize,
) -> Array2<Real> {
    let mut out = Array2::<Real>::zeros((nao, nao));
    for component in components {
        if let Some(matrix) = component.fock.get(ispin) {
            out += matrix;
        }
    }
    out
}

fn dynamic_matrix_terms_for_spin(
    components: &GxtbFixedDensityElectronicComponentSet,
    ispin: usize,
    nao: usize,
) -> (
    Array2<Real>,
    Array2<Real>,
    Array2<Real>,
    Array2<Real>,
    Array2<Real>,
) {
    let shell = sum_component_focks_for_spin(
        &[
            &components.e1,
            &components.e2,
            &components.e3,
            &components.e4,
        ],
        ispin,
        nao,
    );
    let aes = component_fock_or_zero(&components.eaes, ispin, nao);
    let exchange = sum_component_focks_for_spin(
        &[&components.emfx, &components.eofx, &components.ekfock],
        ispin,
        nao,
    );
    let spin = component_fock_or_zero(&components.espin, ispin, nao);
    let dynamic = &(&shell + &aes) + &(&exchange + &spin);
    (shell, aes, exchange, spin, dynamic)
}

fn print_xtbrestart_dynamic_matrix_source_split(
    components: &GxtbFixedDensityElectronicComponentSet,
    one_electron: &tb::xtb::GxtbOneElectronHamiltonian,
    assembled_hamiltonian: Option<&[Array2<Real>]>,
) -> Result<()> {
    let nspin = components.total_fock.len().max(
        assembled_hamiltonian
            .map(|focks| focks.len())
            .unwrap_or(0)
            .max(1),
    );
    let nao = one_electron.hamiltonian.nrows();
    println!("xtbrestart_dynamic_matrix_split_schema=F_dynamic=F_shell+F_AES+F_exchange+F_spin");
    println!("xtbrestart_dynamic_matrix_assembled_boundary=explicit_electronic_only_ledger;classical_dynamic_hooks_require_explicit_full_ledger_api");
    println!("xtbrestart_dynamic_matrix_split_shell_schema=E1_eq89+E2_eq105+E3_eq136_138+E4_eq143_binary_shell");
    println!("xtbrestart_dynamic_matrix_split_exchange_schema=MFX_eq153+OFX_eq155_159+gated_KFOCK");
    for ispin in 0..nspin {
        let e1 = component_fock_or_zero(&components.e1, ispin, nao);
        let e2 = component_fock_or_zero(&components.e2, ispin, nao);
        let e3 = component_fock_or_zero(&components.e3, ispin, nao);
        let e4 = component_fock_or_zero(&components.e4, ispin, nao);
        let mfx = component_fock_or_zero(&components.emfx, ispin, nao);
        let ofx = component_fock_or_zero(&components.eofx, ispin, nao);
        let kfock = component_fock_or_zero(&components.ekfock, ispin, nao);
        let (shell, aes, exchange, spin, dynamic) =
            dynamic_matrix_terms_for_spin(components, ispin, nao);

        print_matrix_stats(
            &format!("xtbrestart_dynamic_matrix_shell_e1_eq89_spin{ispin}"),
            &e1,
        );
        print_matrix_stats(
            &format!("xtbrestart_dynamic_matrix_shell_e2_eq105_spin{ispin}"),
            &e2,
        );
        print_matrix_stats(
            &format!("xtbrestart_dynamic_matrix_shell_e3_eq136_138_spin{ispin}"),
            &e3,
        );
        print_matrix_stats(
            &format!("xtbrestart_dynamic_matrix_shell_e4_eq143_spin{ispin}"),
            &e4,
        );
        print_matrix_stats(
            &format!("xtbrestart_dynamic_matrix_shell_total_spin{ispin}"),
            &shell,
        );
        print_matrix_stats(
            &format!("xtbrestart_dynamic_matrix_aes_total_spin{ispin}"),
            &aes,
        );
        print_matrix_stats(
            &format!("xtbrestart_dynamic_matrix_exchange_mfx_spin{ispin}"),
            &mfx,
        );
        print_matrix_stats(
            &format!("xtbrestart_dynamic_matrix_exchange_ofx_spin{ispin}"),
            &ofx,
        );
        print_matrix_stats(
            &format!("xtbrestart_dynamic_matrix_exchange_kfock_spin{ispin}"),
            &kfock,
        );
        print_matrix_stats(
            &format!("xtbrestart_dynamic_matrix_exchange_total_spin{ispin}"),
            &exchange,
        );
        print_matrix_stats(
            &format!("xtbrestart_dynamic_matrix_spin_total_spin{ispin}"),
            &spin,
        );
        print_matrix_stats(
            &format!("xtbrestart_dynamic_matrix_total_split_spin{ispin}"),
            &dynamic,
        );

        if let Some(assembled) = assembled_hamiltonian.and_then(|focks| focks.get(ispin)) {
            if assembled.dim() == (nao, nao) && one_electron.hamiltonian.dim() == (nao, nao) {
                let assembled_dynamic = assembled - &one_electron.hamiltonian;
                let delta = &dynamic - &assembled_dynamic;
                let label = format!(
                    "xtbrestart_dynamic_matrix_split_delta_vs_assembled_dynamic_spin{ispin}"
                );
                print_matrix_stats(&label, &delta);
                print_matrix_delta_relative_stats(&label, &delta, &assembled_dynamic);
            }
        }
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
    prepared_components: &tb::xtb::GxtbPreparedPreScfComponents,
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
            "xtbrestart_component_exchange_mfx_same_center_hartree={:.16e}",
            values.exchange_mfx_same_center
        );
        println!(
            "xtbrestart_component_exchange_mfx_offsite_hartree={:.16e}",
            values.exchange_mfx_offsite
        );
        println!(
            "xtbrestart_component_exchange_ofx_hartree={:.16e}",
            values.exchange_ofx
        );
        println!(
            "xtbrestart_component_exchange_ofx_offdiagonal_pair_hartree={:.16e}",
            values.exchange_ofx_offdiagonal_pair
        );
        println!(
            "xtbrestart_component_exchange_ofx_rotational_shell_hartree={:.16e}",
            values.exchange_ofx_rotational_shell
        );
        println!(
            "xtbrestart_component_exchange_same_center_onsite_handoff_hartree={:.16e}",
            values.exchange_same_center_onsite_handoff
        );
        println!(
            "xtbrestart_component_exchange_recovered_kfock_hadamard_hartree={:.16e}",
            values.exchange_recovered_kfock_hadamard
        );
        println!(
            "xtbrestart_component_exchange_kfock_source_ownership={}",
            values.exchange_kfock_source_ownership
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
            "xtbrestart_dynamic_slot1_scalar_same_center_onsite_handoff_hartree={:.16e}",
            values.exchange_same_center_onsite_handoff
        );
        println!(
            "xtbrestart_dynamic_slot1_scalar_recovered_kfock_hadamard_hartree={:.16e}",
            values.exchange_recovered_kfock_hadamard
        );
        println!(
            "xtbrestart_dynamic_slot1_kfock_source_ownership={}",
            values.exchange_kfock_source_ownership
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
    classical_components: &tb::audit::GxtbClassicalEnergyComponents,
    values: &FixedDensityComponentValues,
) -> Result<()> {
    let reference = read_binary_component_reference(binary_log)?;
    println!("binary_component_log={}", binary_log.display());
    println!("binary_component_schema=xtb_gxtb_verbose_printed_subset");
    println!("paper_component_schema=Eincr,Erep,ErevD4,EEHT,EACP,E1,E2,Espin,EAES,E3,E4,EMFX(same_center+offsite),EOFX(offdiagonal_pair+rotational_shell),EKFOCK(recovered_gated)");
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
        "rust_component_paper_EMFX_same_center_hartree={:.16e}",
        values.exchange_mfx_same_center
    );
    println!(
        "rust_component_paper_EMFX_offsite_hartree={:.16e}",
        values.exchange_mfx_offsite
    );
    println!(
        "rust_component_paper_EOFX_hartree={:.16e}",
        values.exchange_ofx
    );
    println!(
        "rust_component_paper_EOFX_offdiagonal_pair_hartree={:.16e}",
        values.exchange_ofx_offdiagonal_pair
    );
    println!(
        "rust_component_paper_EOFX_rotational_shell_hartree={:.16e}",
        values.exchange_ofx_rotational_shell
    );
    println!(
        "rust_component_same_center_onsite_handoff_hartree={:.16e}",
        values.exchange_same_center_onsite_handoff
    );
    println!(
        "rust_component_recovered_EKFOCK_hadamard_hartree={:.16e}",
        values.exchange_recovered_kfock_hadamard
    );
    println!(
        "rust_component_recovered_EKFOCK_source_ownership={}",
        values.exchange_kfock_source_ownership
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
    print_optional_reference("binary_component_es1_hartree", reference.es1);
    print_optional_reference("binary_component_es23_hartree", reference.es23);
    print_optional_reference(
        "binary_component_es_multipole_hartree",
        reference.es_multipole,
    );
    print_optional_reference("binary_component_es_total_hartree", reference.es_total);
    print_optional_reference(
        "binary_component_exchange_mulliken_hartree",
        reference.exchange_mulliken,
    );
    print_optional_reference(
        "binary_component_spin_polarization_hartree",
        reference.spin_polarization,
    );

    let rust_eht_acp = values.one_electron_eht + values.one_electron_acp;
    println!(
        "rust_component_paper_EEHT_EACP_hartree={:.16e}",
        rust_eht_acp
    );
    if let (
        Some(binary_electronic),
        Some(es1),
        Some(es23),
        Some(es_multipole),
        Some(exchange_mulliken),
        Some(spin_polarization),
    ) = (
        reference.electronic,
        reference.es1,
        reference.es23,
        reference.es_multipole,
        reference.exchange_mulliken,
        reference.spin_polarization,
    ) {
        let inferred_binary_eht_acp =
            binary_electronic - (es1 + es23 + es_multipole + exchange_mulliken + spin_polarization);
        println!(
            "binary_component_inferred_EEHT_EACP_hartree={:.16e}",
            inferred_binary_eht_acp
        );
        let delta = rust_eht_acp - inferred_binary_eht_acp;
        println!(
            "compare_component_eht_acp_vs_binary_inferred_delta_hartree={:.16e}",
            delta
        );
        print_scalar_delta_relative_stats(
            "compare_component_eht_acp_vs_binary_inferred_delta_hartree",
            delta,
            inferred_binary_eht_acp,
        );
    } else {
        println!("binary_component_inferred_EEHT_EACP_hartree=nan");
        println!("compare_component_eht_acp_vs_binary_inferred_delta_hartree=nan");
    }

    if let (Some(es1), Some(es23)) = (reference.es1, reference.es23) {
        println!(
            "compare_component_shell_tb_total_vs_binary_es1_es23_delta_hartree={:.16e}",
            values.shell_tb_total - (es1 + es23)
        );
    } else {
        println!("compare_component_shell_tb_total_vs_binary_es1_es23_delta_hartree=nan");
    }
    if let Some(es_multipole) = reference.es_multipole {
        println!(
            "compare_component_aes_total_vs_binary_es_multipole_delta_hartree={:.16e}",
            values.aes_total - es_multipole
        );
    } else {
        println!("compare_component_aes_total_vs_binary_es_multipole_delta_hartree=nan");
    }
    if let Some(exchange_mulliken) = reference.exchange_mulliken {
        println!(
            "compare_component_exchange_total_vs_binary_ex_mulliken_delta_hartree={:.16e}",
            values.exchange_total - exchange_mulliken
        );
        println!(
            "compare_component_mfx_ofx_without_kfock_vs_binary_ex_mulliken_delta_hartree={:.16e}",
            values.exchange_total_without_recovered_kfock - exchange_mulliken
        );
    } else {
        println!("compare_component_exchange_total_vs_binary_ex_mulliken_delta_hartree=nan");
        println!("compare_component_mfx_ofx_without_kfock_vs_binary_ex_mulliken_delta_hartree=nan");
    }
    if let Some(spin_polarization) = reference.spin_polarization {
        println!(
            "compare_component_spin_vs_binary_espinpol_delta_hartree={:.16e}",
            values.spin - spin_polarization
        );
    } else {
        println!("compare_component_spin_vs_binary_espinpol_delta_hartree=nan");
    }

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
        "dynamic_scalar_numerical_boundary_note=slot0_dynamic_pair_is_not_the_public_summary_dispersion_scalar;slot1_reassembles_mfx_ofx_and_gated_kfock_with_explicit_source_ownership;slot2_uses_post_mulliken_atom_charges"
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
        let known_delta = rust_known_electronic - binary_electronic;
        let known_without_kfock_delta = rust_known_electronic_without_kfock - binary_electronic;
        println!(
            "compare_component_known_electronic_delta_hartree={:.16e}",
            known_delta
        );
        print_scalar_delta_relative_stats(
            "compare_component_known_electronic_delta_hartree",
            known_delta,
            binary_electronic,
        );
        println!(
            "compare_component_known_electronic_without_recovered_kfock_delta_hartree={:.16e}",
            known_without_kfock_delta
        );
        print_scalar_delta_relative_stats(
            "compare_component_known_electronic_without_recovered_kfock_delta_hartree",
            known_without_kfock_delta,
            binary_electronic,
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
        let total_no_repulsion_delta = rust_reconstructed_printed_total - binary_total;
        let total_with_repulsion_delta = rust_reconstructed_with_repulsion - binary_total;
        println!(
            "compare_total_no_repulsion_delta_hartree={:.16e}",
            total_no_repulsion_delta
        );
        print_scalar_delta_relative_stats(
            "compare_total_no_repulsion_delta_hartree",
            total_no_repulsion_delta,
            binary_total,
        );
        println!(
            "compare_total_with_repulsion_delta_hartree={:.16e}",
            total_with_repulsion_delta
        );
        print_scalar_delta_relative_stats(
            "compare_total_with_repulsion_delta_hartree",
            total_with_repulsion_delta,
            binary_total,
        );
    } else {
        println!("compare_total_no_repulsion_delta_hartree=nan");
        println!("compare_total_with_repulsion_delta_hartree=nan");
    }

    println!(
        "compare_component_note=xtb_gxtb_binary_log_exposes_core_increment_dispersion_electronic_total_only; detailed Rust electronic pieces are compared against the binary electronic subtotal; KFOCK is reported with explicit source ownership and with/without recovered scalar ownership"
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
        let trimmed = lower.trim_start();
        if lower.contains("core increment energy") || trimmed.starts_with("atomic core increments")
        {
            reference.core_increment = first_float_in_line(line);
        } else if trimmed.starts_with("es1") {
            reference.es1 = first_float_in_line(line);
        } else if trimmed.starts_with("es2+3") {
            reference.es23 = first_float_in_line(line);
        } else if trimmed.starts_with("es multipole") {
            reference.es_multipole = first_float_in_line(line);
        } else if trimmed.starts_with("es total") {
            reference.es_total = first_float_in_line(line);
        } else if trimmed.starts_with("ex (mulliken)") {
            reference.exchange_mulliken = first_float_in_line(line);
        } else if trimmed.starts_with("espinpol") {
            reference.spin_polarization = first_float_in_line(line);
        } else if lower.contains("dispersion energy") || trimmed.starts_with("dispersion") {
            reference.dispersion = first_float_in_line(line);
        } else if lower.contains("electronic energy") || trimmed.starts_with("electronic") {
            reference.electronic = first_float_in_line(line);
        } else if (lower.contains("total energy") || trimmed.starts_with("total"))
            && !lower.contains("::")
            && !trimmed.starts_with("total wbo")
        {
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

#[derive(Debug, Clone)]
struct BinaryMoFockReference {
    source: &'static str,
    coefficients: Vec<Array2<Real>>,
    eigenvalues: Vec<Vec<Real>>,
}

fn read_binary_molden_mo_reference(path: &Path, basis: &BasisSet) -> Result<BinaryMoFockReference> {
    let text = fs::read_to_string(path)
        .with_context(|| format!("failed to read binary Molden file {}", path.display()))?;
    let nao = basis.nao;
    let binary_to_rust = gxtb_binary_to_rust_ao_order(basis);
    validate_binary_to_rust_ao_order(&binary_to_rust, nao, "binary Molden AO")?;

    let mut alpha_blocks: Vec<(Real, Vec<Real>)> = Vec::new();
    let mut beta_blocks: Vec<(Real, Vec<Real>)> = Vec::new();
    let mut current_energy: Option<Real> = None;
    let mut current_spin = 0usize;
    let mut current_coeff = vec![0.0; nao];
    let mut in_mo = false;
    let mut have_coeff = false;

    let flush_block = |energy: &mut Option<Real>,
                       spin: usize,
                       coeff: &mut Vec<Real>,
                       have_coeff: &mut bool,
                       alpha: &mut Vec<(Real, Vec<Real>)>,
                       beta: &mut Vec<(Real, Vec<Real>)>|
     -> Result<()> {
        if !*have_coeff && energy.is_none() {
            return Ok(());
        }
        let Some(energy_value) = energy.take() else {
            return Err(anyhow::anyhow!(
                "Molden MO block in {} has coefficients but no Ene= line",
                path.display()
            ));
        };
        if coeff.len() != nao {
            return Err(anyhow::anyhow!(
                "Molden MO block in {} has {} coefficients, expected {nao}",
                path.display(),
                coeff.len()
            ));
        }
        let rust_coeff = coeff.clone();
        match spin {
            0 => alpha.push((energy_value, rust_coeff)),
            1 => beta.push((energy_value, rust_coeff)),
            _ => {
                return Err(anyhow::anyhow!(
                    "Molden MO block in {} has unsupported spin index {spin}",
                    path.display()
                ))
            }
        }
        coeff.fill(0.0);
        *have_coeff = false;
        Ok(())
    };

    for raw_line in text.lines() {
        let line = raw_line.trim();
        if line.eq_ignore_ascii_case("[MO]") {
            in_mo = true;
            continue;
        }
        if !in_mo || line.is_empty() {
            continue;
        }
        if line.starts_with('[') {
            break;
        }
        if line.starts_with("Sym=") || line.starts_with("Sym =") {
            flush_block(
                &mut current_energy,
                current_spin,
                &mut current_coeff,
                &mut have_coeff,
                &mut alpha_blocks,
                &mut beta_blocks,
            )?;
            current_spin = 0;
            continue;
        }
        if line.starts_with("Ene=") || line.starts_with("Ene =") {
            let energy = floats_in_line(line)
                .first()
                .copied()
                .ok_or_else(|| anyhow::anyhow!("failed to parse Molden Ene= line `{line}`"))?;
            current_energy = Some(energy);
            continue;
        }
        if line.starts_with("Spin=") || line.starts_with("Spin =") {
            let lower = line.to_ascii_lowercase();
            current_spin = if lower.contains("beta") { 1 } else { 0 };
            continue;
        }
        let mut parts = line.split_whitespace();
        let Some(index_token) = parts.next() else {
            continue;
        };
        let Some(value_token) = parts.next() else {
            continue;
        };
        if let Ok(binary_index_1) = index_token.parse::<usize>() {
            if binary_index_1 == 0 || binary_index_1 > nao {
                return Err(anyhow::anyhow!(
                    "Molden coefficient AO index {binary_index_1} outside 1..={nao}"
                ));
            }
            let value = value_token
                .replace('D', "E")
                .replace('d', "e")
                .parse::<Real>()
                .with_context(|| {
                    format!("failed to parse Molden coefficient value `{value_token}`")
                })?;
            let rust_index = binary_to_rust[binary_index_1 - 1];
            current_coeff[rust_index] = value;
            have_coeff = true;
        }
    }
    flush_block(
        &mut current_energy,
        current_spin,
        &mut current_coeff,
        &mut have_coeff,
        &mut alpha_blocks,
        &mut beta_blocks,
    )?;

    let mut coefficients = Vec::new();
    let mut eigenvalues = Vec::new();
    let mut push_channel = |blocks: Vec<(Real, Vec<Real>)>| -> Result<()> {
        if blocks.is_empty() {
            return Ok(());
        }
        if blocks.len() != nao {
            return Err(anyhow::anyhow!(
                "Molden file {} printed {} orbitals for a {}-AO basis; rerun xtb with a larger --molden threshold",
                path.display(),
                blocks.len(),
                nao
            ));
        }
        let mut coeff = Array2::<Real>::zeros((nao, nao));
        let mut energies = Vec::with_capacity(nao);
        for (imo, (energy, column)) in blocks.into_iter().enumerate() {
            energies.push(energy);
            for row in 0..nao {
                coeff[[row, imo]] = column[row];
            }
        }
        coefficients.push(coeff);
        eigenvalues.push(energies);
        Ok(())
    };
    push_channel(alpha_blocks)?;
    push_channel(beta_blocks)?;

    if coefficients.is_empty() {
        return Err(anyhow::anyhow!(
            "Molden file {} did not contain any [MO] coefficient blocks",
            path.display()
        ));
    }

    Ok(BinaryMoFockReference {
        source: "released_binary_molden_coefficients_and_energies",
        coefficients,
        eigenvalues,
    })
}

fn print_xtbrestart_binary_mo_fock_comparison(
    binary_log: &Path,
    binary_molden: Option<&Path>,
    restart: &XtbRestart,
    structure: &Structure,
    basis: &BasisSet,
    overlap: Option<&Array2<Real>>,
    densities: &[Array2<Real>],
    shell_charges: Option<&Array1<Real>>,
    hamiltonian: &[Array2<Real>],
    one_electron: &tb::xtb::GxtbOneElectronHamiltonian,
    component_set: Option<&GxtbFixedDensityElectronicComponentSet>,
) -> Result<()> {
    let reference = if let Some(path) = binary_molden {
        Some(read_binary_molden_mo_reference(path, basis)?)
    } else if !restart.mo_coefficients.is_empty() {
        Some(BinaryMoFockReference {
            source: "released_gxtbrestart_coefficients_and_printed_binary_eigenvalues",
            coefficients: restart.mo_coefficients.clone(),
            eigenvalues: read_binary_mo_eigenvalues_hartree(binary_log)?,
        })
    } else {
        None
    };
    let Some(reference) = reference else {
        println!(
            "xtbrestart_binary_mo_fock_comparison_skipped=no_common_mo_or_hamiltonian_channel"
        );
        return Ok(());
    };

    let nspin = reference.coefficients.len().min(hamiltonian.len());
    if nspin == 0 {
        println!(
            "xtbrestart_binary_mo_fock_comparison_skipped=no_common_mo_or_hamiltonian_channel"
        );
        return Ok(());
    }

    let nao = reference.coefficients[0].nrows();
    println!(
        "xtbrestart_binary_mo_fock_reference=F_CepsCinv_from_{}",
        reference.source
    );
    println!("xtbrestart_binary_h0_acp_matrix_reference=F_binary_from_CepsCinv_minus_rust_dynamic_minus_rust_H1_anisotropy");
    println!("xtbrestart_binary_h0_acp_matrix_promotion_status=diagnostic_only_until_dynamic_matrix_parity_clean");
    println!(
        "xtbrestart_binary_mo_fock_channels_available={}",
        reference.eigenvalues.len()
    );
    for ispin in 0..nspin {
        let coeff = &reference.coefficients[ispin];
        let fock = &hamiltonian[ispin];
        if coeff.dim() != (nao, nao) || fock.dim() != (nao, nao) {
            println!(
                "xtbrestart_binary_mo_fock_spin{ispin}_skipped=coeff_shape_{:?}_fock_shape_{:?}_nao_{}",
                coeff.dim(),
                fock.dim(),
                nao
            );
            continue;
        }
        let Some(energies) = reference.eigenvalues.get(ispin) else {
            println!(
                "xtbrestart_binary_mo_fock_spin{ispin}_skipped=missing_printed_eigenvalue_channel"
            );
            continue;
        };
        println!(
            "xtbrestart_binary_mo_fock_spin{ispin}_eigenvalue_count={}",
            energies.len()
        );
        if energies.len() != nao {
            println!(
                "xtbrestart_binary_mo_fock_spin{ispin}_skipped=eigenvalue_count_{}_does_not_match_nao_{}",
                energies.len(),
                nao
            );
            continue;
        }

        let binary_fock = binary_fock_from_mo_coefficients(coeff, energies)
            .with_context(|| format!("failed to reconstruct binary MO Fock channel {ispin}"))?;
        let delta = fock - &binary_fock;
        print_matrix_stats(
            &format!("xtbrestart_binary_mo_fock_spin{ispin}"),
            &binary_fock,
        );
        let fock_delta_label =
            format!("xtbrestart_assembled_ao_fock_delta_vs_binary_mo_spin{ispin}");
        print_matrix_stats(&fock_delta_label, &delta);
        print_matrix_delta_relative_stats(&fock_delta_label, &delta, &binary_fock);

        // Exact binary-parity replay surface for the third onsite-RI helper.
        //
        // The source is the fixed-density wavefunction shell-charge channel
        // accepted by the surrounding component evaluation.  This deliberately
        // bypasses the rejected rank-4 table approximation and keeps shell and
        // atom/BO Hadamard branches outside the replay.
        if let (Some(overlap), Some(density), Some(shell_charges)) =
            (overlap, densities.get(ispin), shell_charges)
        {
            if overlap.dim() == (nao, nao)
                && density.dim() == (nao, nao)
                && shell_charges.len() == basis.nsh
            {
                match gxtb_get_kfock_third_onsite_ri_propagation_from_shell_charges_for_nspin(
                    structure,
                    basis,
                    overlap.view(),
                    density.view(),
                    shell_charges.view(),
                    densities.len(),
                ) {
                    Ok(ri) => {
                        println!(
                            "xtbrestart_third_onsite_ri_source_spin{ispin}=exact_fixed_density_shell_charges"
                        );
                        let ri_label =
                            format!("xtbrestart_third_onsite_ri_exact_ao_fock_delta_spin{ispin}");
                        print_matrix_stats(&ri_label, &ri.ao_fock_delta);

                        let plus_fock = fock + &ri.ao_fock_delta;
                        let plus_delta = &plus_fock - &binary_fock;
                        let plus_label = format!(
                            "xtbrestart_assembled_ao_fock_plus_exact_third_onsite_ri_delta_vs_binary_mo_spin{ispin}"
                        );
                        print_matrix_stats(&plus_label, &plus_delta);
                        print_matrix_delta_relative_stats(&plus_label, &plus_delta, &binary_fock);

                        let minus_fock = fock - &ri.ao_fock_delta;
                        let minus_delta = &minus_fock - &binary_fock;
                        let minus_label = format!(
                            "xtbrestart_assembled_ao_fock_minus_exact_third_onsite_ri_delta_vs_binary_mo_spin{ispin}"
                        );
                        print_matrix_stats(&minus_label, &minus_delta);
                        print_matrix_delta_relative_stats(&minus_label, &minus_delta, &binary_fock);
                    }
                    Err(err) => println!(
                        "xtbrestart_third_onsite_ri_exact_parity_spin{ispin}_skipped={err}"
                    ),
                }
            } else {
                println!(
                    "xtbrestart_third_onsite_ri_exact_parity_spin{ispin}_skipped=overlap_shape_{:?}_density_shape_{:?}_shell_charges_{}_nao_{}_nsh_{}",
                    overlap.dim(),
                    density.dim(),
                    shell_charges.len(),
                    nao,
                    basis.nsh
                );
            }
        } else {
            println!(
                "xtbrestart_third_onsite_ri_exact_parity_spin{ispin}_skipped=no_overlap_density_or_shell_charge_channel"
            );
        }

        if let Some(components) = component_set {
            if one_electron.hamiltonian.dim() == (nao, nao) {
                let (shell, aes, exchange, spin, dynamic) =
                    dynamic_matrix_terms_for_spin(components, ispin, nao);
                let binary_inferred_dynamic = &binary_fock - &one_electron.hamiltonian;
                let dynamic_delta = &dynamic - &binary_inferred_dynamic;
                let dynamic_label =
                    format!("xtbrestart_dynamic_matrix_split_delta_vs_binary_dynamic_spin{ispin}");
                print_matrix_stats(&dynamic_label, &dynamic_delta);
                print_matrix_delta_relative_stats(
                    &dynamic_label,
                    &dynamic_delta,
                    &binary_inferred_dynamic,
                );

                let residual_after_shell = &binary_inferred_dynamic - &shell;
                print_matrix_stats(
                    &format!("xtbrestart_binary_dynamic_residual_after_shell_spin{ispin}"),
                    &residual_after_shell,
                );
                print_matrix_delta_relative_stats(
                    &format!("xtbrestart_binary_dynamic_residual_after_shell_spin{ispin}"),
                    &residual_after_shell,
                    &binary_inferred_dynamic,
                );
                let residual_after_shell_aes = &residual_after_shell - &aes;
                print_matrix_stats(
                    &format!("xtbrestart_binary_dynamic_residual_after_shell_aes_spin{ispin}"),
                    &residual_after_shell_aes,
                );
                print_matrix_delta_relative_stats(
                    &format!("xtbrestart_binary_dynamic_residual_after_shell_aes_spin{ispin}"),
                    &residual_after_shell_aes,
                    &binary_inferred_dynamic,
                );
                let residual_after_shell_aes_exchange = &residual_after_shell_aes - &exchange;
                print_matrix_stats(
                    &format!(
                        "xtbrestart_binary_dynamic_residual_after_shell_aes_exchange_spin{ispin}"
                    ),
                    &residual_after_shell_aes_exchange,
                );
                print_matrix_delta_relative_stats(
                    &format!(
                        "xtbrestart_binary_dynamic_residual_after_shell_aes_exchange_spin{ispin}"
                    ),
                    &residual_after_shell_aes_exchange,
                    &binary_inferred_dynamic,
                );
                let residual_after_all_dynamic = &residual_after_shell_aes_exchange - &spin;
                print_matrix_stats(
                    &format!("xtbrestart_binary_dynamic_residual_after_all_split_spin{ispin}"),
                    &residual_after_all_dynamic,
                );
                print_matrix_delta_relative_stats(
                    &format!("xtbrestart_binary_dynamic_residual_after_all_split_spin{ispin}"),
                    &residual_after_all_dynamic,
                    &binary_inferred_dynamic,
                );
            }
        }

        if one_electron.hamiltonian.dim() == (nao, nao)
            && one_electron.h_eht.dim() == (nao, nao)
            && one_electron.h_acp.dim() == (nao, nao)
            && one_electron.h_h1_anisotropy.dim() == (nao, nao)
        {
            let rust_one_electron_total = &one_electron.hamiltonian;
            let rust_h0_acp = &one_electron.h_eht + &one_electron.h_acp;
            let rust_dynamic_given_current_components = fock - rust_one_electron_total;
            let binary_inferred_one_electron =
                &binary_fock - &rust_dynamic_given_current_components;
            let binary_inferred_h0_acp =
                &binary_inferred_one_electron - &one_electron.h_h1_anisotropy;
            let one_electron_delta = rust_one_electron_total - &binary_inferred_one_electron;
            let h0_acp_delta = &rust_h0_acp - &binary_inferred_h0_acp;
            print_matrix_stats(
                &format!("xtbrestart_binary_inferred_one_electron_spin{ispin}_given_rust_dynamic"),
                &binary_inferred_one_electron,
            );
            print_matrix_stats(
                &format!("xtbrestart_rust_one_electron_delta_vs_binary_inferred_spin{ispin}"),
                &one_electron_delta,
            );
            print_matrix_delta_relative_stats(
                &format!("xtbrestart_rust_one_electron_delta_vs_binary_inferred_spin{ispin}"),
                &one_electron_delta,
                &binary_inferred_one_electron,
            );
            print_matrix_stats(
                &format!("xtbrestart_binary_inferred_h0_acp_spin{ispin}_given_rust_dynamic_h1"),
                &binary_inferred_h0_acp,
            );
            print_matrix_stats(
                &format!("xtbrestart_rust_h0_acp_delta_vs_binary_inferred_spin{ispin}"),
                &h0_acp_delta,
            );
            print_matrix_delta_relative_stats(
                &format!("xtbrestart_rust_h0_acp_delta_vs_binary_inferred_spin{ispin}"),
                &h0_acp_delta,
                &binary_inferred_h0_acp,
            );
        } else {
            println!(
                "xtbrestart_binary_h0_acp_spin{ispin}_skipped=one_electron_shape_{:?}_eht_{:?}_acp_{:?}_h1_{:?}_nao_{}",
                one_electron.hamiltonian.dim(),
                one_electron.h_eht.dim(),
                one_electron.h_acp.dim(),
                one_electron.h_h1_anisotropy.dim(),
                nao
            );
        }
    }

    Ok(())
}

fn read_binary_mo_eigenvalues_hartree(path: &Path) -> Result<Vec<Vec<Real>>> {
    let text = fs::read_to_string(path)
        .with_context(|| format!("failed to read binary eigenvalue log {}", path.display()))?;
    let mut channels = Vec::new();
    for line in text.lines() {
        if line.trim_start().starts_with("eps") {
            let energies = floats_in_line(line)
                .into_iter()
                .map(|energy_ev| energy_ev / AUTO_EV)
                .collect::<Vec<_>>();
            channels.push(energies);
        }
    }
    Ok(channels)
}

fn binary_fock_from_mo_coefficients(
    coefficients: &Array2<Real>,
    orbital_energies: &[Real],
) -> Result<Array2<Real>> {
    let (nrow, ncol) = coefficients.dim();
    if nrow != ncol {
        return Err(anyhow::anyhow!(
            "MO coefficient matrix is not square: shape {nrow}x{ncol}"
        ));
    }
    if orbital_energies.len() != nrow {
        return Err(anyhow::anyhow!(
            "MO eigenvalue count {} does not match coefficient dimension {nrow}",
            orbital_energies.len()
        ));
    }

    let c = DMatrix::<Real>::from_fn(nrow, ncol, |row, col| coefficients[[row, col]]);
    let c_inv = c
        .try_inverse()
        .ok_or_else(|| anyhow::anyhow!("released gxtbrestart MO coefficient matrix is singular"))?;
    let eps = DMatrix::<Real>::from_diagonal(&nalgebra::DVector::from_iterator(
        nrow,
        orbital_energies.iter().copied(),
    ));
    let fock = c_inv.transpose() * eps * c_inv;
    let mut out = Array2::<Real>::zeros((nrow, ncol));
    for row in 0..nrow {
        for col in 0..ncol {
            out[[row, col]] = fock[(row, col)];
        }
    }
    Ok(out)
}

fn floats_in_line(line: &str) -> Vec<Real> {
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
        .collect()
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
    basis: &tb::basis::BasisSet,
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
    basis: &tb::basis::BasisSet,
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

fn restart_replay_nspin(density_channels: usize) -> Result<usize> {
    match density_channels {
        1 | 2 => Ok(density_channels),
        _ => Err(anyhow::anyhow!(
            "fixed-density restart must contain exactly one or two density channels, got {density_channels}"
        )),
    }
}

fn print_one_electron_energy(
    label: &str,
    prepared_components: &tb::xtb::GxtbPreparedPreScfComponents,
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

fn matrix_frobenius_norm(matrix: &Array2<Real>) -> Real {
    matrix
        .iter()
        .map(|value| value * value)
        .sum::<Real>()
        .sqrt()
}

fn matrix_max_abs_norm(matrix: &Array2<Real>) -> Real {
    matrix.iter().fold(
        0.0,
        |acc, value| {
            if value.abs() > acc {
                value.abs()
            } else {
                acc
            }
        },
    )
}

fn safe_relative_norm(numerator: Real, denominator: Real) -> Real {
    const FLOOR: Real = 1.0e-30;
    numerator / denominator.abs().max(FLOOR)
}

fn print_matrix_stats(label: &str, matrix: &Array2<Real>) {
    let (nrow, ncol) = matrix.dim();
    let frobenius = matrix_frobenius_norm(matrix);
    let max_abs = matrix_max_abs_norm(matrix);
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

fn print_matrix_delta_relative_stats(label: &str, delta: &Array2<Real>, reference: &Array2<Real>) {
    if delta.dim() != reference.dim() {
        println!(
            "matrix_{label}_relative_frobenius_skipped=delta_shape_{:?}_reference_shape_{:?}",
            delta.dim(),
            reference.dim()
        );
        return;
    }
    let delta_frobenius = matrix_frobenius_norm(delta);
    let reference_frobenius = matrix_frobenius_norm(reference);
    let delta_max_abs = matrix_max_abs_norm(delta);
    let reference_max_abs = matrix_max_abs_norm(reference);
    println!(
        "matrix_{label}_reference_frobenius={:.16e}",
        reference_frobenius
    );
    println!(
        "matrix_{label}_relative_frobenius={:.16e}",
        safe_relative_norm(delta_frobenius, reference_frobenius)
    );
    println!(
        "matrix_{label}_reference_max_abs={:.16e}",
        reference_max_abs
    );
    println!(
        "matrix_{label}_relative_max_abs={:.16e}",
        safe_relative_norm(delta_max_abs, reference_max_abs)
    );
}

fn print_scalar_delta_relative_stats(label: &str, delta: Real, reference: Real) {
    println!(
        "{label}_relative={:.16e}",
        safe_relative_norm(delta.abs(), reference)
    );
}

fn print_usage(program: &str) {
    eprintln!(
        "usage: {program} <geometry.xyz> [charge] [unpaired] [--trace-scf] [--trace-components] [--trace-matrices] [--trace-one-electron-matrices] [--trace-one-electron-response] [--trace-pbc-acp-variants] [--trace-shell-tb-potentials] [--trace-exchange] [--trace-kfock-audit] [--trace-xtbrestart-fixed-point] [--trace-spin] [--gradient] [--max-iterations <n>] [--start-from-xtbrestart] [--prescf-only] [--fixed-density-only] [--xtbrestart <path>] [--binary-log <path>] [--binary-molden <path>] [--binary-fock-capture <path>] [--binary-kfock-delta <path>]"
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use mctc::io::Element;
    use tb::wavefunction::mulliken::get_mulliken_shell_charges;

    #[test]
    fn molecular_sigma_is_not_converted_to_a_lattice_gradient() -> Result<()> {
        let structure = Structure::new(
            vec![Element::Hydrogen, Element::Fluorine],
            vec![
                nalgebra::Point3::new(0.0, 0.0, 0.0),
                nalgebra::Point3::new(0.0, 0.0, 1.7),
            ],
        )?;
        let sigma = Array2::<Real>::zeros((3, 3));

        assert!(public_lattice_gradient_for_probe(&structure, &sigma)?.is_none());
        Ok(())
    }

    #[test]
    fn binary_mo_fock_reconstruction_uses_c_inverse_eigenvalue_form() {
        let coeff = Array2::from_shape_vec((2, 2), vec![1.0, 0.0, 0.0, 1.0]).unwrap();
        let fock = binary_fock_from_mo_coefficients(&coeff, &[-0.5, 0.25]).unwrap();
        assert!((fock[[0, 0]] + 0.5).abs() < 1.0e-12);
        assert!((fock[[1, 1]] - 0.25).abs() < 1.0e-12);
        assert!(fock[[0, 1]].abs() < 1.0e-12);
        assert!(fock[[1, 0]].abs() < 1.0e-12);
    }

    #[test]
    fn relative_matrix_norm_uses_frobenius_reference_floor() {
        let reference = Array2::from_shape_vec((2, 2), vec![3.0, 4.0, 0.0, 0.0]).unwrap();
        let delta = Array2::from_shape_vec((2, 2), vec![0.0, 0.3, 0.4, 0.0]).unwrap();

        let relative = safe_relative_norm(
            matrix_frobenius_norm(&delta),
            matrix_frobenius_norm(&reference),
        );
        assert!((relative - 0.1).abs() < 1.0e-14);

        let zero_reference = Array2::<Real>::zeros((2, 2));
        let floor_relative = safe_relative_norm(
            matrix_frobenius_norm(&delta),
            matrix_frobenius_norm(&zero_reference),
        );
        assert!(floor_relative.is_finite());
        assert!(floor_relative > 1.0e20);
    }

    #[test]
    fn binary_scf_fock_capture_loader_decodes_column_major_and_ao_order() -> Result<()> {
        let payload = serde_json::json!({
            "schema_version": 1,
            "nao": 2,
            "nspin": 1,
            "descriptors": [
                {
                    "call_index": 1,
                    "solve_fock_shape": [2, 2, 1],
                    "solve_fock": [5.0, 6.0, 7.0, 8.0]
                }
            ]
        });
        let path = std::env::temp_dir().join(format!(
            "gxtb_scf_fock_capture_{}_loader.json",
            std::process::id()
        ));
        fs::write(&path, serde_json::to_vec(&payload)?)?;

        let matrices = read_binary_scf_fock_capture(&path, 2)?;
        fs::remove_file(&path).ok();

        assert_eq!(matrices.len(), 1);
        assert_eq!(matrices[0][[0, 0]], 5.0);
        assert_eq!(matrices[0][[0, 1]], 7.0);
        assert_eq!(matrices[0][[1, 0]], 6.0);
        assert_eq!(matrices[0][[1, 1]], 8.0);
        Ok(())
    }

    #[test]
    fn binary_scf_fock_capture_loader_rejects_uncurated_multiple_calls() -> Result<()> {
        let payload = serde_json::json!({
            "schema_version": 1,
            "nao": 2,
            "nspin": 1,
            "descriptors": [
                {"call_index": 1, "solve_fock_shape": [2, 2, 1], "solve_fock": vec![1.0; 4]},
                {"call_index": 2, "solve_fock_shape": [2, 2, 1], "solve_fock": vec![2.0; 4]}
            ]
        });
        let path = std::env::temp_dir().join(format!(
            "gxtb_uncurated_scf_fock_capture_{}_loader.json",
            std::process::id()
        ));
        fs::write(&path, serde_json::to_vec(&payload)?)?;

        let err = read_binary_scf_fock_capture(&path, 2).unwrap_err();
        fs::remove_file(&path).ok();

        assert!(
            err.to_string().contains("exactly one curated descriptor"),
            "unexpected error: {err}"
        );
        Ok(())
    }

    #[test]
    fn fixed_density_replay_preserves_two_restart_channels_even_for_zero_uhf() -> Result<()> {
        assert_eq!(restart_replay_nspin(2)?, 2);
        assert_eq!(restart_replay_nspin(1)?, 1);
        assert!(restart_replay_nspin(0).is_err());
        assert!(restart_replay_nspin(3).is_err());
        Ok(())
    }

    #[test]
    fn relative_frobenius_to_binary_fock_uses_reference_norm() {
        let candidate = Array2::from_shape_vec((2, 2), vec![1.0, 2.0, 3.0, 5.0]).unwrap();
        let reference = Array2::from_shape_vec((2, 2), vec![1.0, 2.0, 3.0, 4.0]).unwrap();

        let (absolute, relative) = fock_delta_metrics(&candidate, &reference).unwrap();

        assert!((absolute - 1.0).abs() < 1.0e-14);
        assert!((relative - 1.0 / 30.0_f64.sqrt()).abs() < 1.0e-14);
    }

    #[test]
    fn overlap_gauge_diagnostic_recovers_shift_and_zero_residual() {
        let overlap = Array2::from_shape_vec((2, 2), vec![1.0, 0.2, 0.2, 1.0]).unwrap();
        let reference = Array2::from_shape_vec((2, 2), vec![-1.0, 0.1, 0.1, -0.5]).unwrap();
        let candidate = &reference + &(overlap.clone() * 0.75);

        let (scale, residual, relative) =
            fock_overlap_gauge_metrics(&candidate, &reference, &overlap).unwrap();

        assert!((scale - 0.75).abs() < 1.0e-14);
        assert!(residual < 1.0e-14);
        assert!(relative < 1.0e-14);
    }

    #[test]
    fn binary_kfock_delta_loader_reads_runtime_matrix_rows() -> Result<()> {
        let payload = serde_json::json!({
            "schema_version": 2,
            "nao": 2,
            "spin_index": 0,
            "density_match_max_abs": 0.0,
            "kfock_delta": [[1.0, 2.0], [3.0, 4.0]]
        });
        let path = std::env::temp_dir().join(format!(
            "gxtb_binary_kfock_delta_{}_loader.json",
            std::process::id()
        ));
        fs::write(&path, serde_json::to_vec(&payload)?)?;

        let matrix = read_binary_kfock_delta(&path, 2, 0)?;
        fs::remove_file(&path).ok();

        assert_eq!(matrix[[0, 0]], 1.0);
        assert_eq!(matrix[[0, 1]], 2.0);
        assert_eq!(matrix[[1, 0]], 3.0);
        assert_eq!(matrix[[1, 1]], 4.0);
        Ok(())
    }

    #[test]
    fn binary_eps_line_parser_keeps_fortran_exponents() {
        let values = floats_in_line(" eps  :      -34.8169   -13.8464    1.25D+00");
        assert_eq!(values.len(), 3);
        assert!((values[0] + 34.8169).abs() < 1.0e-12);
        assert!((values[1] + 13.8464).abs() < 1.0e-12);
        assert!((values[2] - 1.25).abs() < 1.0e-12);
    }

    #[test]
    fn binary_molden_parser_provides_full_matrix_reference_in_rust_ao_order() -> Result<()> {
        use mctc::io::Element;
        use nalgebra::Point3;

        let structure = Structure::new(
            vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen],
            vec![
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(0.0, 0.0, 1.8),
                Point3::new(1.7, 0.0, -0.5),
            ],
        )?;
        let basis = BasisSet::new_gfn2(&structure)?;
        let binary_to_rust = gxtb_binary_to_rust_ao_order(&basis);
        let nao = basis.nao;
        let mut content = String::from("[Molden Format]\n[MO]\n");
        let mut energies = Vec::with_capacity(nao);
        for imo in 0..nao {
            let energy = -0.5 + 0.125 * imo as Real;
            energies.push(energy);
            content.push_str(&format!("Sym= A{}\n", imo + 1));
            content.push_str(&format!("Ene= {:.16e}\n", energy));
            content.push_str("Spin= Alpha\n");
            for iao in 0..nao {
                let value = if iao == imo { 1.0 } else { 0.0 };
                content.push_str(&format!("{:5} {:.16e}\n", iao + 1, value));
            }
        }
        let path = std::env::temp_dir().join(format!(
            "tblite_gxtb_molden_parser_{}_{}.molden",
            std::process::id(),
            nao
        ));
        fs::write(&path, content)?;
        let reference = read_binary_molden_mo_reference(&path, &basis)?;
        fs::remove_file(&path).ok();

        assert_eq!(
            reference.source,
            "released_binary_molden_coefficients_and_energies"
        );
        assert_eq!(reference.coefficients.len(), 1);
        assert_eq!(reference.eigenvalues[0], energies);
        assert_eq!(reference.coefficients[0].dim(), (nao, nao));
        for binary_row in 0..nao {
            let rust_row = binary_to_rust[binary_row];
            assert!(
                (reference.coefficients[0][[rust_row, binary_row]] - 1.0).abs() < 1.0e-14,
                "binary AO row {binary_row} was not moved to Rust row {rust_row}"
            );
        }

        let fock = binary_fock_from_mo_coefficients(
            &reference.coefficients[0],
            &reference.eigenvalues[0],
        )?;
        for (imo, energy) in energies.iter().copied().enumerate() {
            let rust_row = binary_to_rust[imo];
            assert!(
                (fock[[rust_row, rust_row]] - energy).abs() < 1.0e-12,
                "MO-derived Fock diagonal at Rust row {rust_row} did not retain energy {energy}"
            );
        }
        Ok(())
    }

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
            exchange_mfx_same_center: 0.2,
            exchange_mfx_offsite: 0.4,
            exchange_ofx: 0.7,
            exchange_ofx_offdiagonal_pair: 0.3,
            exchange_ofx_rotational_shell: 0.4,
            exchange_same_center_onsite_handoff: 0.9,
            exchange_recovered_kfock_hadamard: 0.0,
            exchange_total: 1.3,
            exchange_total_without_recovered_kfock: 1.3,
            exchange_kfock_source_ownership: "gated_eq156_dual_density_diagnostic".to_string(),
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
    fn gxtbrestart_binary_p_shell_reorder_maps_px_py_pz_into_rust_layout() -> Result<()> {
        let binary_to_rust = vec![0usize, 3, 1, 2, 4];
        let mut binary = Array2::<Real>::zeros((5, 5));
        for i in 0..5 {
            for j in 0..5 {
                binary[[i, j]] = 10.0 * i as Real + j as Real;
            }
        }
        let rust = reorder_square_binary_ao_to_rust(
            &binary,
            &binary_to_rust,
            "test binary-to-rust AO order",
        )?;
        assert_eq!(rust[[3, 0]], binary[[1, 0]]);
        assert_eq!(rust[[1, 4]], binary[[2, 4]]);
        assert_eq!(rust[[2, 3]], binary[[3, 1]]);

        let coeff = reorder_coeff_rows_binary_ao_to_rust(
            &binary,
            &binary_to_rust,
            "test binary-to-rust coefficient order",
        )?;
        assert_eq!(coeff[[3, 2]], binary[[1, 2]]);
        assert_eq!(coeff[[1, 2]], binary[[2, 2]]);
        assert_eq!(coeff[[2, 2]], binary[[3, 2]]);
        Ok(())
    }

    #[test]
    fn gxtbrestart_reader_decodes_upper_packed_density_channels() -> Result<()> {
        let density = decode_upper_packed_density_record(&[1.0, 0.2, 2.0, 0.3, 0.4, 3.0], 3)?;
        assert_eq!(density.len(), 1);
        assert_eq!(density[0].dim(), (3, 3));
        assert_eq!(density[0][[0, 0]], 1.0);
        assert_eq!(density[0][[0, 1]], 0.2);
        assert_eq!(density[0][[1, 0]], 0.2);
        assert_eq!(density[0][[1, 1]], 2.0);
        assert_eq!(density[0][[0, 2]], 0.3);
        assert_eq!(density[0][[1, 2]], 0.4);
        assert_eq!(density[0][[2, 2]], 3.0);

        let density = decode_upper_packed_density_record(&[1.0, 0.2, 2.0, 9.0, 8.0, 7.0], 2)?;
        assert_eq!(density.len(), 2);
        assert_eq!(density[0][[0, 1]], 0.2);
        assert_eq!(density[1][[0, 0]], 9.0);
        assert_eq!(density[1][[0, 1]], 8.0);
        assert_eq!(density[1][[1, 1]], 7.0);
        Ok(())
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

        let mut wfn = Wavefunction::new(calc.basis(), &structure)?;
        initialize_reference_occupations_for_probe(&mut wfn, &calc, &structure);
        wfn.nuhf = 4.0;
        wfn.initialize_occupation(structure.nelectrons(), 2);
        initialize_reference_occupations_for_probe(&mut wfn, &calc, &structure);
        let adapted_density = adapt_restart_density_to_wavefunction_spin(&restart, &wfn)?;
        let restart_wfn = build_restart_wavefunction_for_component_eval(
            &restart,
            &wfn,
            &adapted_density,
            calc.basis(),
            None,
        )?;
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
            calc.basis(),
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
