//! Single-point energy calculation
//!
//! Reference: tblite/src/tblite/xtb/singlepoint.f90

use crate::basis::r#type::Cgto;
use crate::basis::BasisSet;
use crate::calculator::Calculator;
use crate::container::ContainerCache;
use crate::context::Context;
use crate::coulomb::multipole::MultipoleInputScratch;
use crate::coulomb::shell::shell_coulomb_gradient_sigma_into_with_cache_and_scratch;
use crate::error::{Error, Result};
use crate::integral::multipole_grad::multipole_grad_cgto;
use crate::multicharge::eeqbc2025::{Eeqbc2025ChargeDerivatives, Eeqbc2025SolveInput};
use crate::ncoord::{Gfn1NCoord, Gfn2NCoord, NCoordType};
use crate::repulsion::gxtb::gxtb_repulsion_variational_route;
use crate::repulsion::r#type::RepulsionType;
use crate::scf::build_integral_bundle_for_structure;
use crate::scf::dense_fock::DenseFockInput;
use crate::scf::driver::run_prepared_coulomb_scf;
use crate::scf::fock::{
    apply_gxtb_aes_addanisotropich1_call_sites,
    build_final_fock_matrices_from_scratch_integrals_cached,
    build_restricted_fock_upper_from_scratch_integrals_cached,
};
use crate::scf::guess::reference_electron_count;
use crate::scf::potential::{
    finalize_scf_potential_from_scratch, FinalizedScfPotential, Potential, ScfPotentialScratch,
};
use crate::scf::runtime::{PreparedSinglepointScfState, ScfScratch};
use crate::scf::scc_potential::update_scc_potential_for_fock;
use crate::scf::types::{
    InitialGuess, MixerSettings, ScfAutoTrahSettings, ScfKdiisSettings, ScfProgressCallback,
    ScfTrahSettings,
};
use crate::scf::ScfEigensolver;
use crate::wavefunction::Wavefunction;
use crate::xtb::acp::{AcpModel, AcpParameters};
use crate::xtb::calculator::XtbCalculator;
#[cfg(test)]
use crate::xtb::gxtb::GxtbPrescfInput;
use crate::xtb::gxtb::{
    gxtb_h0_shell_selfenergy_from_internal_cn, gxtb_internal_coordination_numbers_with_derivatives,
    GxtbCoordinationNumberInput, GxtbFixedDensityAoComponent, GxtbModel,
    GxtbPreparedPreScfComponents,
};
use crate::xtb::gxtb_exchange::GxtbMfxOfxDenseFock;
use crate::xtb::h0::{
    build_hamiltonian_derivative_context, gxtb_h0_qvszp_basis_derivative_hamiltonian,
    CoreHamiltonian, HamiltonianDerivativeContext, HamiltonianGradientWorkspace,
    HamiltonianIntegrals, HamiltonianMatrixInput, HamiltonianSpinInputs, SparseIntegralKernelCache,
};
use crate::xtb::qvszp::{
    gxtb_h0_qvszp_effective_charge_parameters, gxtb_qvszp_basis_table,
    gxtb_qvszp_effective_charge_parameters, qvszp_coordination_numbers_with_derivatives,
    qvszp_effective_charge_derivatives,
};
#[cfg(test)]
use crate::xtb::GxtbModelCache;
use mctc::env::Real;
use mctc::io::{PeriodicBoundary, Structure};
#[cfg(test)]
use ndarray::ArrayView2;
use ndarray::{Array1, Array2, Array3};
use std::time::{Duration, Instant};

const DEFAULT_ELECTRONIC_TEMPERATURE_AU: f64 = 300.0 * 3.166_808_578_545_117e-6;
const GXTB_ELECTRONIC_TEMPERATURE_AU: f64 = 0.0;
/// Opt-in gate for the WIP hard-PBC AutoTRAH policy.
///
/// Set this to a truthy value such as `1`, `true`, or `on` to allow the
/// spin-polarized GFN2 periodic hard-metal policy to promote standard SCF into
/// AutoTRAH. The gate is intentionally separate from manual API settings:
/// callers that set `ScfAutoTrahSettings::enabled` or `ScfTrahSettings::enabled`
/// have already opted into the experimental TRAH path.
const TB_ENABLE_WIP_TRAH: &str = "TB_ENABLE_WIP_TRAH";
/// Override that disables the hard-PBC AutoTRAH policy even when the WIP gate is set.
const TB_DISABLE_HARD_PBC_TRAH_POLICY: &str = "TB_DISABLE_HARD_PBC_TRAH_POLICY";
const GXTB_GRADIENT_COMPONENTS_ENV: &str = "TB_GXTB_GRADIENT_COMPONENTS";

/// Perform a single-point energy calculation
///
/// # Arguments
/// * `mol` - Molecular structure
/// * `calc` - Calculator with method parameters
/// * `wfn` - Wavefunction (input/output, may be initialized)
/// * `accuracy` - Calculation accuracy settings
///
/// # Returns
/// * Total energy
/// * Optional gradient
/// * Optional sigma (stress tensor)
/// * Optional results container
///
/// Reference: tblite/src/tblite/xtb/singlepoint.f90
pub fn xtb_singlepoint(
    mol: &Structure,
    calc: &dyn Calculator,
    wfn: &mut Wavefunction,
    accuracy: AccuracySettings,
) -> Result<SinglepointResult> {
    let mut runtime = SinglepointRuntime::default();
    xtb_singlepoint_with_runtime(mol, calc, wfn, accuracy, &mut runtime)
}

/// Perform a single-point calculation and return the exact SCF overlap matrix
/// already built for that calculation.
///
/// The ordinary `xtb_singlepoint` path drops its local runtime as before. This
/// variant is for callers that need to cache electronic-spectrum inputs: it
/// moves the overlap out of the completed runtime instead of rebuilding or
/// cloning the dense matrix.
pub fn xtb_singlepoint_with_overlap(
    mol: &Structure,
    calc: &dyn Calculator,
    wfn: &mut Wavefunction,
    accuracy: AccuracySettings,
) -> Result<(SinglepointResult, Array2<Real>)> {
    let (result, matrices) =
        xtb_singlepoint_with_electronic_matrices(mol, calc, wfn, accuracy, false)?;
    Ok((result, matrices.overlap))
}

pub fn xtb_singlepoint_with_electronic_matrices(
    mol: &Structure,
    calc: &dyn Calculator,
    wfn: &mut Wavefunction,
    accuracy: AccuracySettings,
    include_hamiltonian: bool,
) -> Result<(SinglepointResult, ElectronicMatrices)> {
    let mut runtime = SinglepointRuntime::default();
    let (result, matrices) = xtb_singlepoint_with_runtime_impl(
        mol,
        calc,
        wfn,
        accuracy,
        &mut runtime,
        Some(include_hamiltonian),
    )?;
    let matrices = matrices
        .ok_or_else(|| Error::InvalidInput("missing requested electronic matrices".to_string()))?;
    Ok((result, matrices))
}

fn gxtb_fixed_density_include_classical_dynamic_hooks() -> bool {
    std::env::var("TB_GXTB_FIXED_DENSITY_INCLUDE_CLASSICAL_DYNAMIC")
        .map(|value| {
            let value = value.trim().to_ascii_lowercase();
            !(value.is_empty()
                || value == "0"
                || value == "false"
                || value == "off"
                || value == "no")
        })
        .unwrap_or(false)
}

/// Build the g-xTB Fock matrices at an already supplied density without
/// performing an SCF macro-iteration.
///
/// This is a parity/recovery boundary for binary restart fixtures. It follows
/// the same prepared periodic/unrestricted g-xTB component path as the SCF
/// driver: pre-SCF component preparation, SCC potential construction,
/// spin-resolved charge/magnetization Fock build, and dense MFX/OFX injection.
/// The input wavefunction is treated as immutable fixed-density state.
pub fn xtb_gxtb_fixed_density_electronic_matrices(
    mol: &Structure,
    calc: &dyn Calculator,
    wfn: &Wavefunction,
    accuracy: AccuracySettings,
) -> Result<ElectronicMatrices> {
    let xtb_calc = calc
        .as_any()
        .downcast_ref::<XtbCalculator>()
        .ok_or_else(|| Error::InvalidInput("Calculator is not an XtbCalculator".to_string()))?;
    if !xtb_calc.h0.is_gxtb() {
        return Err(Error::InvalidInput(
            "fixed-density electronic matrices are currently recovered only for g-xTB".to_string(),
        ));
    }
    if !wavefunction_matches_system(wfn, &xtb_calc.basis, mol) {
        return Err(Error::InvalidInput(
            "fixed-density wavefunction does not match calculator basis/system".to_string(),
        ));
    }

    let mut runtime = SinglepointRuntime::default();
    prepare_singlepoint_runtime(&mut runtime, mol, xtb_calc, false, accuracy.integral_cutoff)?;

    let mut coulomb_model = xtb_calc.coulomb.clone();
    if mol.periodic != mctc::io::PeriodicBoundary::None {
        coulomb_model.enable_periodic(mol, 1.0e-6)?;
    }

    // The fixed-density parity matrix is an *electronic* dynamic-Fock boundary.
    // It must reconstruct
    //
    //   F_dynamic = F_shell + F_AES + F_exchange + F_spin
    //
    // and therefore excludes calculator-owned classical atom-potential hooks
    // (charge-dependent repulsion, D4S-rev potential, stabilizers/interactions,
    // and external-field archaeology) unless the recovery switch below is set.
    // Keeping the old full-live source mix available is useful for binary
    // archaeology, but it is not the SI Eq. 15 electronic comparison surface.
    let include_classical_dynamic_hooks = gxtb_fixed_density_include_classical_dynamic_hooks();

    let mut interaction_cache = std::mem::take(&mut runtime.interaction_cache);
    {
        let (
            cn,
            _shell_selfenergy,
            multipole,
            third_order,
            geometry_cache,
            mut shell_cache,
            gxtb_aes,
            mut shell_tb_runtime,
            gxtb_spin_polarization,
            gxtb_pre_scf_components,
            gxtb_model,
            mut gxtb_model_cache,
            mut dense_fock,
            gxtb_dispersion,
            mut gxtb_dispersion_cache,
        ) = runtime.scf.borrow_parts();

        let geometry = geometry_cache.ok_or_else(|| {
            Error::InvalidInput("fixed-density g-xTB Fock build missing geometry cache".to_string())
        })?;
        let nspin = wfn.nspin.max(1);
        let nao = xtb_calc.basis.nao();
        let mut scratch = ScfScratch::new(mol, &xtb_calc.basis, nao, nspin);

        update_scc_potential_for_fock(
            &xtb_calc.h0,
            wfn,
            mol,
            &xtb_calc.basis,
            Some(&coulomb_model),
            shell_cache.as_deref_mut(),
            None,
            gxtb_spin_polarization,
            gxtb_aes,
            if include_classical_dynamic_hooks {
                gxtb_pre_scf_components
            } else {
                None
            },
            if include_classical_dynamic_hooks {
                gxtb_model
            } else {
                None
            },
            if include_classical_dynamic_hooks {
                gxtb_model_cache.as_deref_mut()
            } else {
                None
            },
            shell_tb_runtime.as_deref_mut(),
            cn,
            third_order,
            multipole,
            if include_classical_dynamic_hooks {
                Some(&xtb_calc.interactions)
            } else {
                None
            },
            include_classical_dynamic_hooks && accuracy.include_stabilizers,
            if include_classical_dynamic_hooks {
                gxtb_dispersion
            } else {
                None
            },
            if include_classical_dynamic_hooks {
                accuracy.external_electric_field
            } else {
                None
            },
            if include_classical_dynamic_hooks {
                gxtb_dispersion_cache.as_deref_mut()
            } else {
                None
            },
            if include_classical_dynamic_hooks {
                Some(&mut interaction_cache)
            } else {
                None
            },
            &mut scratch,
        )?;

        let mut fock = if nspin == 2 {
            build_final_fock_matrices_from_scratch_integrals_cached(
                nspin,
                &geometry.h0_matrix,
                &geometry.integrals.overlap,
                &scratch.scc_potential,
                &xtb_calc.basis,
                &geometry.integrals,
                &geometry.sparse_kernel_cache,
            )?
        } else {
            let mut fock = Array2::<Real>::zeros((nao, nao));
            build_restricted_fock_upper_from_scratch_integrals_cached(
                &mut fock,
                &geometry.h0_matrix,
                &geometry.integrals.overlap,
                &scratch.scc_potential,
                &xtb_calc.basis,
                0,
                1.0,
                &geometry.integrals,
                &geometry.sparse_kernel_cache,
            );
            vec![fock]
        };

        if xtb_calc.h0.is_gxtb() && gxtb_aes.is_some() {
            apply_gxtb_aes_addanisotropich1_call_sites(
                &mut fock[..nspin],
                &scratch.gxtb_aes_potential,
                mol,
                &xtb_calc.basis,
                &geometry.integrals,
            )?;
        }

        if let Some(contribution) = dense_fock.as_mut() {
            (*contribution).add_fock(
                DenseFockInput {
                    structure: mol,
                    basis: &xtb_calc.basis,
                    overlap: &geometry.integrals.overlap,
                    density: &wfn.density,
                    nspin,
                    charge_shell_charges: wfn.qsh.first().map(|charges| charges.view()),
                },
                &mut fock[..nspin],
            )?;
        }

        for matrix in &mut fock {
            mirror_upper_to_lower_local(matrix);
        }

        let overlap = geometry.integrals.overlap.clone();
        runtime.interaction_cache = interaction_cache;
        return Ok(ElectronicMatrices {
            overlap,
            hamiltonian: Some(fock),
        });
    }
}

fn mirror_upper_to_lower_local(matrix: &mut Array2<Real>) {
    let n = matrix.nrows().min(matrix.ncols());
    for row in 0..n {
        for col in row + 1..n {
            matrix[[col, row]] = matrix[[row, col]];
        }
    }
}

pub(crate) fn xtb_singlepoint_with_runtime(
    mol: &Structure,
    calc: &dyn Calculator,
    wfn: &mut Wavefunction,
    accuracy: AccuracySettings,
    runtime: &mut SinglepointRuntime,
) -> Result<SinglepointResult> {
    let (result, _) = xtb_singlepoint_with_runtime_impl(mol, calc, wfn, accuracy, runtime, None)?;
    Ok(result)
}

fn xtb_singlepoint_with_runtime_impl(
    mol: &Structure,
    calc: &dyn Calculator,
    wfn: &mut Wavefunction,
    accuracy: AccuracySettings,
    runtime: &mut SinglepointRuntime,
    collect_electronic_matrices: Option<bool>,
) -> Result<(SinglepointResult, Option<ElectronicMatrices>)> {
    let xtb_calc = calc
        .as_any()
        .downcast_ref::<XtbCalculator>()
        .ok_or_else(|| Error::InvalidInput("Calculator is not an XtbCalculator".to_string()))?;
    let target_electrons = reference_electron_count(&xtb_calc.h0, &xtb_calc.basis, mol);
    let spin =
        validate_spin_occupation_runtime(mol, target_electrons, calculator_spin_polarized(calc))?;

    // 1. Initialize wavefunction if needed.
    let can_reuse_restart = wavefunction_matches_system(wfn, &xtb_calc.basis, mol);
    if !can_reuse_restart {
        *wfn = Wavefunction::new(&xtb_calc.basis, mol)?;
    }
    if can_reuse_restart {
        configure_wavefunction_spin_occupation(wfn, target_electrons, spin);
    }

    // 2. Evaluate pre-SCF classical terms (Fortran get_engrad stage).
    prepare_singlepoint_runtime(
        runtime,
        mol,
        xtb_calc,
        accuracy.compute_gradient,
        accuracy.integral_cutoff,
    )?;
    if debug_exit_after_stage("runtime") {
        return Ok((debug_stage_result(), None));
    }
    let classical_energy =
        prepare_classical_prescf(mol, xtb_calc, accuracy.compute_gradient, runtime)?;
    if debug_exit_after_stage("classical") {
        return Ok((debug_stage_result(), None));
    }

    // 3. Setup and run SCF (including SC-coupled D4 potential + energy).
    let scf_result = run_scf_with_temperature_annealing(mol, calc, wfn, &accuracy, runtime)?;

    // 4. Compute total energy
    // Follow Fortran tblite directly: no additional post-SCF atomic shift is applied.
    let scf_energy = scf_result.energy;
    let total_energy = classical_energy + scf_energy;
    let energies = if accuracy.atom_energy_mode == AtomEnergyMode::Atomwise {
        compute_singlepoint_energies_fortran(
            mol,
            xtb_calc,
            wfn,
            accuracy.electronic_temperature,
            scf_result.include_stabilizers,
            runtime,
        )?
    } else {
        Array1::zeros(0)
    };

    // 5. Aggregate interaction-owned solvation reporting data.
    let solvation_summary = summarize_solvation_interactions(mol, xtb_calc, wfn, runtime)?;

    // 6. Optionally compute gradient and stress.
    // Fortran path computes these together in post-SCF when both outputs are requested.
    let (gradient, stress) = if accuracy.compute_gradient {
        wfn.ensure_derivative_buffers();
        let derivs = compute_final_derivatives(
            mol,
            calc,
            wfn,
            H0FinalPotentialRef::Scratch(&scf_result.final_potential),
            &accuracy,
            runtime,
        )?;
        (Some(derivs.gradient), Some(derivs.sigma))
    } else {
        (None, None)
    };

    let result = SinglepointResult {
        energy: total_energy,
        energies,
        classical_energy,
        scf_energy,
        gradient,
        stress,
        converged: scf_result.converged,
        iterations: scf_result.iterations,
        scf_trah_steps: scf_result.trah_steps,
        scf_trah_accepted_steps: scf_result.trah_accepted_steps,
        solvation_energy: solvation_summary.energy,
        solvation_model: solvation_summary.model,
        solvation_energy_elec: solvation_summary.energy_elec,
        solvation_energy_cds: solvation_summary.energy_cds,
        solvation_energy_cm5: solvation_summary.energy_cm5,
        solvation_energy_shift: solvation_summary.energy_shift,
    };
    let electronic_matrices = collect_electronic_matrices
        .map(|include_hamiltonian| {
            take_electronic_matrices(
                runtime,
                &xtb_calc.basis,
                wfn,
                &scf_result.final_potential,
                include_hamiltonian,
            )
        })
        .transpose()?;

    Ok((result, electronic_matrices))
}

fn debug_exit_after_stage(stage: &str) -> bool {
    std::env::var_os("TB_DEBUG_EXIT_AFTER_STAGE")
        .map(|value| value == stage)
        .unwrap_or(false)
}

fn debug_stage_result() -> SinglepointResult {
    SinglepointResult {
        energy: 0.0,
        energies: Array1::zeros(0),
        classical_energy: 0.0,
        scf_energy: 0.0,
        gradient: None,
        stress: None,
        converged: false,
        iterations: 0,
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

fn take_electronic_matrices(
    runtime: &mut SinglepointRuntime,
    basis: &BasisSet,
    wfn: &Wavefunction,
    final_potential: &ScfPotentialScratch,
    include_hamiltonian: bool,
) -> Result<ElectronicMatrices> {
    let geometry = runtime
        .scf
        .take_geometry_cache()
        .ok_or_else(|| Error::InvalidInput("missing prepared SCF geometry cache".to_string()))?;
    let hamiltonian = if include_hamiltonian {
        Some(build_final_fock_matrices_from_scratch_integrals_cached(
            wfn.nspin,
            &geometry.h0_matrix,
            &geometry.integrals.overlap,
            final_potential,
            basis,
            &geometry.integrals,
            &geometry.sparse_kernel_cache,
        )?)
    } else {
        None
    };
    Ok(ElectronicMatrices {
        overlap: geometry.integrals.overlap,
        hamiltonian,
    })
}

/// SCF result structure
pub struct ScfResult {
    pub converged: bool,
    pub iterations: usize,
    pub energy: Real,
    pub final_potential: ScfPotentialScratch,
    pub include_stabilizers: bool,
    pub trah_steps: usize,
    pub trah_accepted_steps: usize,
}

#[derive(Debug, Clone)]
pub struct ElectronicMatrices {
    pub overlap: Array2<Real>,
    pub hamiltonian: Option<Vec<Array2<Real>>>,
}

/// Single-point result structure
#[derive(Debug, Clone)]
pub struct SinglepointResult {
    pub energy: Real,
    pub energies: Array1<Real>,
    pub classical_energy: Real,
    pub scf_energy: Real,
    pub gradient: Option<ndarray::Array2<Real>>,
    pub stress: Option<ndarray::Array2<Real>>,
    pub converged: bool,
    pub iterations: usize,
    /// Number of TRAH trust-region trial records observed during SCF.
    pub scf_trah_steps: usize,
    /// Number of accepted TRAH trust-region trials observed during SCF.
    pub scf_trah_accepted_steps: usize,
    /// Solvation energy contribution (Hartree)
    pub solvation_energy: Option<Real>,
    /// Solvation model name
    pub solvation_model: Option<String>,
    /// Solvation state (electrostatic contribution)
    pub solvation_energy_elec: Option<Real>,
    /// Solvation state (CDS contribution)
    pub solvation_energy_cds: Option<Real>,
    /// Solvation state (CM5 contribution)
    pub solvation_energy_cm5: Option<Real>,
    /// Solvation state (shift contribution)
    pub solvation_energy_shift: Option<Real>,
}

fn summarize_solvation_interactions(
    mol: &Structure,
    calc: &XtbCalculator,
    wfn: &Wavefunction,
    runtime: &mut SinglepointRuntime,
) -> Result<SolvationSummary> {
    if calc.interactions.is_empty() {
        return Ok(SolvationSummary::default());
    }

    let ctx = Context::default();
    let results = calc
        .interactions
        .get_results(&ctx, mol, &mut runtime.interaction_cache, wfn)?;

    let mut summary = SolvationSummary {
        model: calc.solvation_model_label.clone(),
        ..SolvationSummary::default()
    };
    let mut has_solvation = false;

    for result in results {
        if let Some(value) = result.solvation_energy {
            summary.energy = Some(summary.energy.unwrap_or(0.0) + value);
            has_solvation = true;
        }
        if let Some(value) = result.solvation_energy_elec {
            summary.energy_elec = Some(summary.energy_elec.unwrap_or(0.0) + value);
            has_solvation = true;
        }
        if let Some(value) = result.solvation_energy_cds {
            summary.energy_cds = Some(summary.energy_cds.unwrap_or(0.0) + value);
            has_solvation = true;
        }
        if let Some(value) = result.solvation_energy_cm5 {
            summary.energy_cm5 = Some(summary.energy_cm5.unwrap_or(0.0) + value);
            has_solvation = true;
        }
        if let Some(value) = result.solvation_energy_shift {
            summary.energy_shift = Some(summary.energy_shift.unwrap_or(0.0) + value);
            has_solvation = true;
        }
    }

    if summary.energy.is_none() {
        let total = summary.energy_elec.unwrap_or(0.0)
            + summary.energy_cds.unwrap_or(0.0)
            + summary.energy_cm5.unwrap_or(0.0)
            + summary.energy_shift.unwrap_or(0.0);
        if has_solvation || total.abs() > 0.0 {
            summary.energy = Some(total);
        }
    }

    if !has_solvation && summary.energy.is_none() {
        summary.model = None;
    } else {
        summary.energy_elec.get_or_insert(0.0);
        summary.energy_cds.get_or_insert(0.0);
        summary.energy_cm5.get_or_insert(0.0);
        summary.energy_shift.get_or_insert(0.0);
    }

    Ok(summary)
}

/// Controls whether atom-resolved energy decomposition is evaluated after SCF.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AtomEnergyMode {
    /// Skip the atomwise reporting pass. Scalar energy and derivatives are unchanged.
    Off,
    /// Evaluate atomwise energy decomposition for reporting/parity fixtures.
    Atomwise,
}

/// Default high electronic temperature for staged SCF annealing.
///
/// The value is in Hartree and corresponds to about 1579 K. It is deliberately
/// above the ordinary 300 K Fermi smearing, but still small on the scale of
/// valence-level splittings.
pub const SCF_ANNEAL_DEFAULT_START_TEMPERATURE_AU: Real = 0.005;

/// Default maximum number of SCF cycles for each non-final annealing stage.
pub const SCF_ANNEAL_DEFAULT_STAGE_ITERATIONS: usize = 250;

/// Non-final annealing stages are only electronic warm-starts for the final
/// target-temperature SCF. Stop them once they are stable enough to seed the
/// final physical stage instead of spending iterations on production-level
/// convergence at the wrong electronic temperature.
pub const SCF_ANNEAL_BOOTSTRAP_ENERGY_THRESHOLD: Real = 1.0e-5;

/// Loose density threshold paired with `SCF_ANNEAL_BOOTSTRAP_ENERGY_THRESHOLD`.
///
/// The final stage still uses `AccuracySettings::density_threshold`; this value
/// is only for non-final bootstrap stages that are discarded except for their
/// wavefunction.
pub const SCF_ANNEAL_BOOTSTRAP_DENSITY_THRESHOLD: Real = 1.0e-3;

/// Compact grammar advertised by the CLI for electronic-temperature annealing.
pub const SCF_TEMPERATURE_ANNEAL_SPEC: &str =
    "auto, fallback, off, START_HA[:STAGES[:STAGE_ITERATIONS]], or fallback:START_HA[:STAGES[:STAGE_ITERATIONS]]";

/// Execution policy for staged electronic-temperature annealing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScfTemperatureAnnealMode {
    /// Always perform non-final annealing stages before the final target-temperature stage.
    Always,
    /// First try the target-temperature SCF. Anneal only if that stage fails
    /// to converge within the requested iteration budget.
    Fallback,
}

/// Staged electronic-temperature annealing settings for SCF warm-starts.
///
/// `stages` is the number of high-temperature non-final stages before the final
/// target-temperature stage. For example, `stages = 1` yields
/// `[start_temperature, target_temperature]`, while `stages = 3` yields two
/// additional geometrically spaced intermediate temperatures before the target.
/// The final stage always uses `AccuracySettings::max_iterations`; only
/// non-final stages are limited by `stage_iterations`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ScfTemperatureAnneal {
    /// First elevated electronic temperature in Hartree.
    pub start_temperature: Real,
    /// Number of non-final annealing stages.
    pub stages: usize,
    /// Maximum iterations for every non-final annealing stage.
    pub stage_iterations: usize,
    /// Whether to always anneal or only anneal after target-SCF failure.
    pub mode: ScfTemperatureAnnealMode,
}

impl ScfTemperatureAnneal {
    /// Conservative default staged anneal.
    pub fn auto() -> Self {
        Self {
            start_temperature: SCF_ANNEAL_DEFAULT_START_TEMPERATURE_AU,
            stages: 1,
            stage_iterations: SCF_ANNEAL_DEFAULT_STAGE_ITERATIONS,
            mode: ScfTemperatureAnnealMode::Always,
        }
    }

    /// Default fallback policy that tries the target SCF before annealing.
    pub fn fallback() -> Self {
        Self {
            mode: ScfTemperatureAnnealMode::Fallback,
            ..Self::auto()
        }
    }

    /// Construct and validate custom annealing settings.
    pub fn new(start_temperature: Real, stages: usize, stage_iterations: usize) -> Result<Self> {
        Self::new_with_mode(
            start_temperature,
            stages,
            stage_iterations,
            ScfTemperatureAnnealMode::Always,
        )
    }

    /// Construct and validate custom annealing settings with an explicit policy.
    pub fn new_with_mode(
        start_temperature: Real,
        stages: usize,
        stage_iterations: usize,
        mode: ScfTemperatureAnnealMode,
    ) -> Result<Self> {
        if !start_temperature.is_finite() || start_temperature <= 0.0 {
            return Err(Error::InvalidInput(format!(
                "temperature anneal start must be a finite positive Hartree value, got {start_temperature}"
            )));
        }
        if stages == 0 {
            return Err(Error::InvalidInput(
                "temperature anneal stages must be at least 1".to_string(),
            ));
        }
        if stage_iterations == 0 {
            return Err(Error::InvalidInput(
                "temperature anneal stage iterations must be at least 1".to_string(),
            ));
        }
        Ok(Self {
            start_temperature,
            stages,
            stage_iterations,
            mode,
        })
    }

    /// Parse an optional CLI-style annealing specification.
    pub fn from_optional_spec(
        spec: Option<&str>,
        target_temperature: Real,
    ) -> Result<Option<Self>> {
        match spec {
            Some(spec) => Self::from_spec(spec, target_temperature),
            None => Ok(None),
        }
    }

    /// Parse a CLI-style annealing specification.
    ///
    /// `off`/`none` return `Ok(None)`, `auto` returns the conservative default,
    /// and explicit specs use Hartree units.
    pub fn from_spec(spec: &str, target_temperature: Real) -> Result<Option<Self>> {
        let spec = spec.trim();
        if spec.is_empty() || spec.eq_ignore_ascii_case("off") || spec.eq_ignore_ascii_case("none")
        {
            return Ok(None);
        }
        let settings = if spec.eq_ignore_ascii_case("auto") {
            Self::auto()
        } else if spec.eq_ignore_ascii_case("fallback") || spec.eq_ignore_ascii_case("adaptive") {
            Self::fallback()
        } else {
            let lower = spec.to_ascii_lowercase();
            let (mode, body) = if lower.starts_with("fallback:") {
                (
                    ScfTemperatureAnnealMode::Fallback,
                    &spec["fallback:".len()..],
                )
            } else if lower.starts_with("adaptive:") {
                (
                    ScfTemperatureAnnealMode::Fallback,
                    &spec["adaptive:".len()..],
                )
            } else {
                (ScfTemperatureAnnealMode::Always, spec)
            };
            let fields: Vec<&str> = body.split(':').collect();
            if fields.is_empty() || fields.len() > 3 || fields[0].trim().is_empty() {
                return Err(Error::InvalidInput(format!(
                    "invalid temperature anneal specification; use {SCF_TEMPERATURE_ANNEAL_SPEC}"
                )));
            }
            let start_temperature = fields[0].trim().parse::<Real>().map_err(|err| {
                Error::InvalidInput(format!(
                    "invalid temperature anneal start '{}': {err}",
                    fields[0]
                ))
            })?;
            let stages = if fields.len() >= 2 && !fields[1].trim().is_empty() {
                fields[1].trim().parse::<usize>().map_err(|err| {
                    Error::InvalidInput(format!(
                        "invalid temperature anneal stages '{}': {err}",
                        fields[1]
                    ))
                })?
            } else {
                1
            };
            let stage_iterations = if fields.len() >= 3 && !fields[2].trim().is_empty() {
                fields[2].trim().parse::<usize>().map_err(|err| {
                    Error::InvalidInput(format!(
                        "invalid temperature anneal stage iterations '{}': {err}",
                        fields[2]
                    ))
                })?
            } else {
                SCF_ANNEAL_DEFAULT_STAGE_ITERATIONS
            };
            Self::new_with_mode(start_temperature, stages, stage_iterations, mode)?
        };

        settings.validate_for_target(target_temperature)?;
        Ok(Some(settings))
    }

    fn validate_for_target(self, target_temperature: Real) -> Result<()> {
        if !target_temperature.is_finite() || target_temperature < 0.0 {
            return Err(Error::InvalidInput(format!(
                "final electronic temperature must be finite and non-negative, got {target_temperature}"
            )));
        }
        if self.start_temperature <= target_temperature {
            return Err(Error::InvalidInput(format!(
                "temperature anneal start ({}) must exceed the final electronic temperature ({target_temperature})",
                self.start_temperature
            )));
        }
        Ok(())
    }

    /// Geometric temperature schedule ending exactly at `target_temperature`.
    pub fn schedule(self, target_temperature: Real) -> Result<Vec<Real>> {
        self.validate_for_target(target_temperature)?;
        let target_floor = if target_temperature > 0.0 {
            target_temperature
        } else {
            1.0e-12
        };
        let ratio = (target_floor / self.start_temperature).powf(1.0 / self.stages as Real);

        let mut temperatures = Vec::with_capacity(self.stages + 1);
        let mut temperature = self.start_temperature;
        for _ in 0..self.stages {
            temperatures.push(temperature);
            temperature *= ratio;
        }
        temperatures.push(target_temperature);
        Ok(temperatures)
    }
}

/// Accuracy settings for single-point calculation
#[derive(Debug, Clone)]
pub struct AccuracySettings {
    /// SCF energy convergence threshold
    pub energy_threshold: Real,
    /// SCF density convergence threshold
    pub density_threshold: Real,
    /// Maximum SCF iterations
    pub max_iterations: usize,
    /// Compute gradient
    pub compute_gradient: bool,
    /// Integral cutoff
    pub integral_cutoff: Real,
    /// Optional explicit SCF initial guess override
    pub initial_guess: Option<InitialGuess>,
    /// Generalized eigensolver used during SCF.
    pub eigensolver: ScfEigensolver,
    /// Electronic temperature in Hartree.
    pub electronic_temperature: Real,
    /// Optional staged electronic-temperature annealing before the final target-temperature SCF.
    pub temperature_anneal: Option<ScfTemperatureAnneal>,
    /// Include SCF-only stabilizer interactions in this SCF run.
    pub include_stabilizers: bool,
    /// Optional override for the xTB SCF mixer damping.
    pub mixer_damping: Option<Real>,
    /// Optional explicit SCF mixer settings. `None` preserves native tblite Broyden defaults.
    pub mixer: Option<MixerSettings>,
    /// Atomwise energy reporting mode.
    pub atom_energy_mode: AtomEnergyMode,
    /// Optional Cartesian electric field in atomic units.
    pub external_electric_field: Option<[Real; 3]>,
    /// Project equivalent disconnected AO-block state variables during SCF.
    ///
    /// Default is `false`; the legacy `TB_SCF_SYMMETRIZE_BLOCKS=1` env opt-in is still honored
    /// by the SCF driver.
    pub symmetrize_blocks: bool,
    /// DIIS acceleration in occupied-virtual orbital-rotation space.
    pub kdiis: ScfKdiisSettings,
    /// WIP automatic switch monitor for trust-region augmented-Hessian SCF.
    ///
    /// This remains disabled by default. The hard-PBC GFN2 policy will not
    /// auto-enable it unless `TB_ENABLE_WIP_TRAH` is set to a truthy value.
    pub auto_trah: ScfAutoTrahSettings,
    /// WIP trust-region augmented-Hessian orbital-rotation SCF controls.
    ///
    /// Direct enablement is treated as an explicit experimental opt-in by the
    /// caller.
    pub trah: ScfTrahSettings,
    /// Optional per-iteration SCF progress callback.
    pub scf_progress: Option<ScfProgressCallback>,
}

impl Default for AccuracySettings {
    fn default() -> Self {
        Self {
            energy_threshold: 1e-6,
            density_threshold: 2e-5,
            max_iterations: 250,
            compute_gradient: false,
            integral_cutoff: 1e-10,
            initial_guess: None,
            eigensolver: ScfEigensolver::default(),
            electronic_temperature: DEFAULT_ELECTRONIC_TEMPERATURE_AU,
            temperature_anneal: None,
            include_stabilizers: false,
            mixer_damping: None,
            mixer: None,
            atom_energy_mode: AtomEnergyMode::Off,
            external_electric_field: None,
            symmetrize_blocks: false,
            kdiis: ScfKdiisSettings::default(),
            auto_trah: ScfAutoTrahSettings::default(),
            trah: ScfTrahSettings::default(),
            scf_progress: None,
        }
    }
}

/// Run SCF iterations, optionally with staged electronic-temperature annealing.
///
/// The annealing path reuses the wavefunction from each non-final stage as the
/// restart wavefunction for the next stage, while constructing a fresh SCF mixer
/// for each stage. The returned energy and final potential always come from the
/// final target-temperature stage.
fn run_scf_with_temperature_annealing(
    mol: &Structure,
    calc: &dyn Calculator,
    wfn: &mut Wavefunction,
    accuracy: &AccuracySettings,
    runtime: &mut SinglepointRuntime,
) -> Result<ScfResult> {
    let Some(anneal) = accuracy.temperature_anneal else {
        return run_scf(mol, calc, wfn, accuracy, runtime);
    };

    let mut total_iterations = 0usize;
    if anneal.mode == ScfTemperatureAnnealMode::Fallback {
        let probe_accuracy = scf_accuracy_for_temperature(
            accuracy,
            accuracy.electronic_temperature,
            accuracy.max_iterations,
            accuracy.compute_gradient,
            false,
            false,
        );
        let probe_result = run_scf(mol, calc, wfn, &probe_accuracy, runtime)?;
        if probe_result.converged {
            return Ok(probe_result);
        }
        total_iterations = total_iterations.saturating_add(probe_result.iterations);
    }

    let temperatures = anneal.schedule(accuracy.electronic_temperature)?;
    let Some((&target_temperature, stage_temperatures)) = temperatures.split_last() else {
        return Err(Error::InvalidInput(
            "empty temperature anneal schedule".to_string(),
        ));
    };

    for temperature in stage_temperatures.iter().copied() {
        let stage_accuracy = scf_accuracy_for_temperature(
            accuracy,
            temperature,
            anneal.stage_iterations,
            false,
            true,
            true,
        );
        let stage_result = run_scf(mol, calc, wfn, &stage_accuracy, runtime)?;
        total_iterations = total_iterations.saturating_add(stage_result.iterations);
    }

    let final_accuracy = scf_accuracy_for_temperature(
        accuracy,
        target_temperature,
        accuracy.max_iterations,
        accuracy.compute_gradient,
        false,
        false,
    );
    let mut final_result = run_scf(mol, calc, wfn, &final_accuracy, runtime)?;
    final_result.iterations = total_iterations.saturating_add(final_result.iterations);
    Ok(final_result)
}

fn scf_accuracy_for_temperature(
    accuracy: &AccuracySettings,
    electronic_temperature: Real,
    max_iterations: usize,
    compute_gradient: bool,
    bootstrap_stage: bool,
    include_stabilizers: bool,
) -> AccuracySettings {
    let mut stage_accuracy = accuracy.clone();
    stage_accuracy.temperature_anneal = None;
    stage_accuracy.electronic_temperature = electronic_temperature;
    stage_accuracy.max_iterations = max_iterations;
    stage_accuracy.compute_gradient = compute_gradient;
    stage_accuracy.include_stabilizers = include_stabilizers;
    if bootstrap_stage {
        stage_accuracy.energy_threshold = stage_accuracy
            .energy_threshold
            .max(SCF_ANNEAL_BOOTSTRAP_ENERGY_THRESHOLD);
        stage_accuracy.density_threshold = stage_accuracy
            .density_threshold
            .max(SCF_ANNEAL_BOOTSTRAP_DENSITY_THRESHOLD);
    }
    stage_accuracy
}

/// Run SCF iterations
fn run_scf(
    mol: &Structure,
    calc: &dyn Calculator,
    wfn: &mut Wavefunction,
    accuracy: &AccuracySettings,
    runtime: &mut SinglepointRuntime,
) -> Result<ScfResult> {
    use crate::scf::types::ScfSettings;

    // Create SCF settings from accuracy
    // For XtbCalculator, we need to downcast to access xTB-specific setup.
    let xtb_calc = calc
        .as_any()
        .downcast_ref::<crate::xtb::calculator::XtbCalculator>()
        .ok_or_else(|| Error::InvalidInput("Calculator is not an XtbCalculator".to_string()))?;

    let mut scf_settings = ScfSettings::default();
    scf_settings.convergence = crate::scf::convergence::ConvergenceCriteria {
        max_iter: accuracy.max_iterations,
        energy: accuracy.energy_threshold,
        density: accuracy.density_threshold,
        diis_error: 1e-3,
    };
    scf_settings.mixer = accuracy
        .mixer
        .clone()
        .unwrap_or_else(|| MixerSettings::Auto {
            memory: accuracy.max_iterations,
            damping: accuracy.mixer_damping.unwrap_or(xtb_calc.mixer_damping),
        });
    let mut fallback_wfn = Some(std::mem::take(wfn));
    if fallback_wfn
        .as_ref()
        .map(|owned| owned.is_initialized())
        .unwrap_or(false)
    {
        scf_settings.restart_wfn = fallback_wfn.take();
    }
    if let Some(initial_guess) = accuracy.initial_guess.as_ref() {
        scf_settings.initial_guess = initial_guess.clone();
    }
    let electronic_temperature = effective_electronic_temperature(xtb_calc, accuracy);
    scf_settings.temperature = electronic_temperature;
    scf_settings.eigensolver = accuracy.eigensolver;
    scf_settings.build_xmat = accuracy.compute_gradient;
    scf_settings.collect_info = false;
    scf_settings.external_electric_field = accuracy.external_electric_field;
    scf_settings.symmetrize_blocks = accuracy.symmetrize_blocks;
    scf_settings.include_stabilizers = accuracy.include_stabilizers;
    scf_settings.kdiis = accuracy.kdiis.clone();
    scf_settings.auto_trah = accuracy.auto_trah;
    scf_settings.trah = accuracy.trah;
    apply_hard_pbc_trah_policy(mol, xtb_calc, &mut scf_settings);
    scf_settings.progress_callback = accuracy.scf_progress.clone();
    let mut dispersion_cache = std::mem::take(&mut runtime.dispersion_cache);
    let mut interaction_cache = std::mem::take(&mut runtime.interaction_cache);

    let mut coulomb_model = xtb_calc.coulomb.clone();
    if mol.periodic != mctc::io::PeriodicBoundary::None {
        coulomb_model.enable_periodic(mol, 1.0e-6)?;
    }

    // g-xTB runtime preparation installs the binary-wired D4 object and
    // initializes its cache. Passing the calculator's legacy dispersion slot
    // would bypass that prepared cache.
    let (scf_dispersion, scf_dispersion_cache) = if xtb_calc.h0.is_gxtb() {
        (None, None)
    } else {
        (
            Some(xtb_calc.dispersion.as_ref()),
            Some(&mut dispersion_cache),
        )
    };
    let scf_result = run_prepared_coulomb_scf(
        mol,
        &xtb_calc.basis,
        &xtb_calc.h0,
        Some(&coulomb_model),
        xtb_calc.spin_polarization.as_ref(),
        &mut scf_settings,
        &mut runtime.scf,
        Some(&xtb_calc.interactions),
        scf_dispersion,
        scf_dispersion_cache,
        Some(&mut interaction_cache),
    );

    runtime.dispersion_cache = dispersion_cache;
    runtime.interaction_cache = interaction_cache;

    match scf_result {
        Ok(scf_result) => {
            let trah_steps = scf_result.info.trah_step_history.len();
            let trah_accepted_steps = scf_result
                .info
                .trah_step_history
                .iter()
                .filter(|record| record.accepted)
                .count();
            *wfn = scf_result.wavefunction;
            wfn.kt = electronic_temperature;
            Ok(ScfResult {
                converged: scf_result.status.is_fully_converged(),
                iterations: scf_result.iterations,
                energy: scf_result.energy,
                final_potential: scf_result.final_potential,
                include_stabilizers: accuracy.include_stabilizers,
                trah_steps,
                trah_accepted_steps,
            })
        }
        Err(err) => {
            if let Some(restored) = scf_settings
                .restart_wfn
                .take()
                .or_else(|| fallback_wfn.take())
            {
                *wfn = restored;
            }
            Err(err)
        }
    }
}

fn effective_electronic_temperature(xtb_calc: &XtbCalculator, accuracy: &AccuracySettings) -> Real {
    if xtb_calc.h0.is_gxtb() {
        GXTB_ELECTRONIC_TEMPERATURE_AU
    } else {
        accuracy.electronic_temperature
    }
}

fn apply_hard_pbc_trah_policy(
    mol: &Structure,
    xtb_calc: &XtbCalculator,
    settings: &mut crate::scf::types::ScfSettings,
) {
    if std::env::var_os(TB_DISABLE_HARD_PBC_TRAH_POLICY).is_some() {
        return;
    }
    if !hard_pbc_gfn2_trah_policy_applies(mol, xtb_calc) {
        return;
    }

    let explicitly_requested = settings.auto_trah.enabled || settings.trah.enabled;
    if !explicitly_requested && !wip_trah_policy_enabled() {
        return;
    }

    if !explicitly_requested {
        settings.auto_trah.enabled = true;
        settings.auto_trah.min_iterations = 5;
        settings.auto_trah.interpolation_points = 3;
        settings.auto_trah.trigger_decades = 100.0;
        settings.trah.pseudo_random = true;
    }

    let defaults = ScfTrahSettings::default();
    if (settings.trah.trust_radius - defaults.trust_radius).abs() <= f64::EPSILON {
        settings.trah.trust_radius = 0.10;
    }
    settings.trah.max_reduced_dimension = settings.trah.max_reduced_dimension.max(32);
    settings.trah.nstart = settings.trah.nstart.max(4);
    settings.trah.tol_fac_micro = settings.trah.tol_fac_micro.min(0.05);
    settings.trah.min_tol_micro = settings.trah.min_tol_micro.min(1.0e-6);
}

/// Return whether the WIP TRAH auto-promotion policy may run.
///
/// The current hard-PBC AutoTRAH implementation is kept behind this gate
/// because convergence analysis on Fe3O4, Ce2O3, and MnO2 PBC systems showed
/// false-convergence risk: accepted orbital rotations can be followed by exact
/// zero density and energy deltas without an independent standard-SCF restart
/// remaining at the same state.
fn wip_trah_policy_enabled() -> bool {
    std::env::var(TB_ENABLE_WIP_TRAH)
        .map(|value| {
            let value = value.trim().to_ascii_lowercase();
            !(value.is_empty()
                || value == "0"
                || value == "false"
                || value == "off"
                || value == "no")
        })
        .unwrap_or(false)
}

fn hard_pbc_gfn2_trah_policy_applies(mol: &Structure, xtb_calc: &XtbCalculator) -> bool {
    xtb_calc.h0.is_gfn2()
        && mol.periodic != PeriodicBoundary::None
        && xtb_calc.is_spin_polarized()
        && structure_contains_hard_scf_metal(mol)
}

fn structure_contains_hard_scf_metal(mol: &Structure) -> bool {
    mol.elements
        .iter()
        .any(|element| hard_scf_metal_atomic_number(element.atomic_number() as usize))
}

fn hard_scf_metal_atomic_number(z: usize) -> bool {
    (21..=30).contains(&z)
        || (39..=48).contains(&z)
        || (57..=80).contains(&z)
        || (89..=103).contains(&z)
}

#[derive(Debug, Clone, Copy)]
struct SpinOccupation {
    nspin: usize,
    nuhf: usize,
    nalpha: usize,
    nbeta: usize,
}

fn calculator_spin_polarized(calc: &dyn Calculator) -> bool {
    calc.as_any()
        .downcast_ref::<XtbCalculator>()
        .map(|xtb_calc| xtb_calc.is_spin_polarized())
        .unwrap_or(false)
}

fn validate_spin_occupation_runtime(
    mol: &Structure,
    total_electrons: usize,
    spin_polarized: bool,
) -> Result<SpinOccupation> {
    let requested_unpaired = mol.num_unpaired;

    let nuhf = if requested_unpaired % 2 == total_electrons % 2 {
        requested_unpaired
    } else if requested_unpaired != 0 {
        return Err(Error::InvalidInput(format!(
            "electron/spin parity mismatch: nelectrons={} num_unpaired={} (requires matching nelectrons/num_unpaired parity for alpha/beta split)",
            total_electrons, requested_unpaired
        )));
    } else {
        total_electrons % 2
    };

    let diff = nuhf.min(total_electrons);
    let ntmp = total_electrons - diff;
    let nalpha = ntmp / 2 + diff;
    let nbeta = ntmp / 2;
    let nspin = if spin_polarized { 2 } else { 1 };

    Ok(SpinOccupation {
        nspin,
        nuhf,
        nalpha,
        nbeta,
    })
}

fn configure_wavefunction_spin_occupation(
    wfn: &mut Wavefunction,
    total_electrons: usize,
    spin: SpinOccupation,
) {
    wfn.nuhf = spin.nuhf as f64;
    let alpha = spin.nalpha as f64;
    let beta = spin.nbeta as f64;
    let raw_spin_channels = spin.nspin.max(2);
    let compatible = wfn.nspin == spin.nspin
        && wfn.density.len() == spin.nspin
        && wfn.coeff.len() == spin.nspin
        && wfn.emo.len() == spin.nspin
        && wfn.focc.len() == raw_spin_channels
        && wfn.qat.len() == spin.nspin
        && wfn.qsh.len() == spin.nspin
        && wfn.dpat.len() == spin.nspin
        && wfn.qpat.len() == spin.nspin
        && wfn.xmat.len() == spin.nspin;
    if compatible {
        wfn.nspin = spin.nspin;
        wfn.nocc = total_electrons as f64;
        wfn.nel = vec![alpha, beta];
    } else {
        wfn.initialize_occupation(total_electrons, spin.nspin);
        wfn.nel = vec![alpha, beta];
    }

    for occ in &mut wfn.focc {
        occ.fill(0.0);
    }

    for i in 0..spin.nalpha.min(wfn.focc[0].len()) {
        wfn.focc[0][i] = 1.0;
    }

    if wfn.focc.len() > 1 {
        wfn.focc[1].fill(0.0);
        for i in 0..spin.nbeta.min(wfn.focc[1].len()) {
            wfn.focc[1][i] = 1.0;
        }
    }
}

fn wavefunction_matches_system(wfn: &Wavefunction, basis: &BasisSet, mol: &Structure) -> bool {
    let nao = basis.nao();
    let nsh = basis.nsh();
    let nat = mol.natoms;
    wfn.is_initialized()
        && wfn.density.first().map(|density| density.nrows()) == Some(nao)
        && wfn.density.first().map(|density| density.ncols()) == Some(nao)
        && wfn.coeff.first().map(|coeff| coeff.nrows()) == Some(nao)
        && wfn.coeff.first().map(|coeff| coeff.ncols()) == Some(nao)
        && wfn.emo.first().map(|emo| emo.len()) == Some(nao)
        && wfn.focc.first().map(|focc| focc.len()) == Some(nao)
        && wfn.qat.first().map(|qat| qat.len()) == Some(nat)
        && wfn.qsh.first().map(|qsh| qsh.len()) == Some(nsh)
        && wfn.dpat.first().map(|dpat| dpat.nrows()) == Some(3)
        && wfn.dpat.first().map(|dpat| dpat.ncols()) == Some(nat)
        && wfn.qpat.first().map(|qpat| qpat.nrows()) == Some(6)
        && wfn.qpat.first().map(|qpat| qpat.ncols()) == Some(nat)
}

#[derive(Debug)]
struct FinalDerivativeResult {
    gradient: Array2<Real>,
    sigma: Array2<Real>,
}

#[derive(Debug)]
struct CoordinationDerivatives {
    dcndr: Array3<Real>,
    dcnd_l: Array3<Real>,
}

struct ClassicalPrescfResult {
    energy: Real,
    energies: Array1<Real>,
    gradient: Option<Array2<Real>>,
    sigma: Option<Array2<Real>>,
}

#[derive(Debug, Default)]
pub(crate) struct FinalDerivativeScratch {
    multipole_input: MultipoleInputScratch,
    gradient: Array2<Real>,
    sigma: Array2<Real>,
    d_edcn: Array1<Real>,
    shell_dadr: Array3<Real>,
    shell_dad_l: Array3<Real>,
    charge_density: Array2<Real>,
    magnet_density: Array2<Real>,
    charge_xmat: Array2<Real>,
    final_potential_vao: Array2<Real>,
}

impl FinalDerivativeScratch {
    fn take_gradient_sigma(&mut self, nat: usize) -> (Array2<Real>, Array2<Real>) {
        let mut gradient = std::mem::take(&mut self.gradient);
        if gradient.dim() != (nat, 3) {
            gradient = Array2::zeros((nat, 3));
        } else {
            gradient.fill(0.0);
        }

        let mut sigma = std::mem::take(&mut self.sigma);
        if sigma.dim() != (3, 3) {
            sigma = Array2::zeros((3, 3));
        } else {
            sigma.fill(0.0);
        }

        (gradient, sigma)
    }

    fn take_d_edcn(&mut self, nat: usize) -> Array1<Real> {
        let mut d_edcn = std::mem::take(&mut self.d_edcn);
        if d_edcn.len() != nat {
            d_edcn = Array1::zeros(nat);
        } else {
            d_edcn.fill(0.0);
        }
        d_edcn
    }

    fn cache_d_edcn(&mut self, d_edcn: &Array1<Real>) {
        if self.d_edcn.len() != d_edcn.len() {
            self.d_edcn = Array1::zeros(d_edcn.len());
        }
        self.d_edcn.assign(d_edcn);
    }

    fn cache_gradient_sigma(&mut self, gradient: &Array2<Real>, sigma: &Array2<Real>) {
        if self.gradient.dim() != gradient.dim() {
            self.gradient = Array2::zeros(gradient.dim());
        }
        self.gradient.assign(gradient);

        if self.sigma.dim() != sigma.dim() {
            self.sigma = Array2::zeros(sigma.dim());
        }
        self.sigma.assign(sigma);
    }

    fn prepare_shell_coulomb_derivs(&mut self, nat: usize, nsh: usize) {
        if self.shell_dadr.dim() != (3, nat, nsh) {
            self.shell_dadr = Array3::zeros((3, nat, nsh));
        } else {
            self.shell_dadr.fill(0.0);
        }
        if self.shell_dad_l.dim() != (3, 3, nsh) {
            self.shell_dad_l = Array3::zeros((3, 3, nsh));
        } else {
            self.shell_dad_l.fill(0.0);
        }
    }
}

#[derive(Debug, Default, Clone)]
struct FinalDerivativeTimingSummary {
    total_time: Duration,
    shell_coulomb_time: Duration,
    multipole_coulomb_time: Duration,
    gxtb_aes_time: Duration,
    dispersion_time: Duration,
    interactions_time: Duration,
    hamiltonian_time: Duration,
    cn_chain_time: Duration,
}

impl FinalDerivativeTimingSummary {
    fn from_env() -> Option<Self> {
        std::env::var_os("TB_DEBUG_FINAL_DERIV_TIMING").map(|_| Self::default())
    }

    fn emit(&self) {
        eprintln!(
            "DBG_FINAL_DERIV_TIMING total_ms={:.3}",
            1_000.0 * self.total_time.as_secs_f64()
        );
        eprintln!(
            "DBG_FINAL_DERIV_BUCKET name=shell_coulomb total_ms={:.3}",
            1_000.0 * self.shell_coulomb_time.as_secs_f64()
        );
        eprintln!(
            "DBG_FINAL_DERIV_BUCKET name=multipole_coulomb total_ms={:.3}",
            1_000.0 * self.multipole_coulomb_time.as_secs_f64()
        );
        eprintln!(
            "DBG_FINAL_DERIV_BUCKET name=gxtb_aes_explicit total_ms={:.3}",
            1_000.0 * self.gxtb_aes_time.as_secs_f64()
        );
        eprintln!(
            "DBG_FINAL_DERIV_BUCKET name=dispersion total_ms={:.3}",
            1_000.0 * self.dispersion_time.as_secs_f64()
        );
        eprintln!(
            "DBG_FINAL_DERIV_BUCKET name=interactions total_ms={:.3}",
            1_000.0 * self.interactions_time.as_secs_f64()
        );
        eprintln!(
            "DBG_FINAL_DERIV_BUCKET name=hamiltonian total_ms={:.3}",
            1_000.0 * self.hamiltonian_time.as_secs_f64()
        );
        eprintln!(
            "DBG_FINAL_DERIV_BUCKET name=cn_chain total_ms={:.3}",
            1_000.0 * self.cn_chain_time.as_secs_f64()
        );
    }
}

pub(crate) struct SinglepointRuntime {
    scf: PreparedSinglepointScfState,
    coord: Option<CoordinationDerivatives>,
    derivative_context: Option<HamiltonianDerivativeContext>,
    hamiltonian_workspace: HamiltonianGradientWorkspace,
    classical_prescf: Option<ClassicalPrescfResult>,
    dispersion_cache: ContainerCache,
    interaction_cache: ContainerCache,
    final_derivative_scratch: FinalDerivativeScratch,
}

impl Default for SinglepointRuntime {
    fn default() -> Self {
        Self {
            scf: PreparedSinglepointScfState::default(),
            coord: None,
            derivative_context: None,
            hamiltonian_workspace: HamiltonianGradientWorkspace::default(),
            classical_prescf: None,
            dispersion_cache: ContainerCache::new(),
            interaction_cache: ContainerCache::new(),
            final_derivative_scratch: FinalDerivativeScratch::default(),
        }
    }
}

#[derive(Debug, Default, Clone)]
struct SolvationSummary {
    model: Option<String>,
    energy: Option<Real>,
    energy_elec: Option<Real>,
    energy_cds: Option<Real>,
    energy_cm5: Option<Real>,
    energy_shift: Option<Real>,
}

#[cfg(test)]
fn zero_final_potential(
    mol: &Structure,
    calc: &dyn Calculator,
    wfn: &Wavefunction,
) -> Result<Potential> {
    let xtb_calc = calc
        .as_any()
        .downcast_ref::<XtbCalculator>()
        .ok_or_else(|| Error::InvalidInput("Calculator is not an XtbCalculator".to_string()))?;
    Ok(Potential::new(
        mol,
        &xtb_calc.basis,
        wfn.nspin.max(1),
        false,
    ))
}

#[cfg(test)]
fn build_singlepoint_runtime(
    mol: &Structure,
    calc: &XtbCalculator,
    compute_derivatives: bool,
    integral_cutoff: Real,
) -> Result<SinglepointRuntime> {
    let mut runtime = SinglepointRuntime::default();
    prepare_singlepoint_runtime(
        &mut runtime,
        mol,
        calc,
        compute_derivatives,
        integral_cutoff,
    )?;
    Ok(runtime)
}

fn prepare_singlepoint_runtime(
    runtime: &mut SinglepointRuntime,
    mol: &Structure,
    calc: &XtbCalculator,
    compute_derivatives: bool,
    _integral_cutoff: Real,
) -> Result<()> {
    runtime.scf.set_gxtb_pre_scf_components(None);
    if matches!(calc.method.as_str(), "g-xTB" | "gxtb") {
        let components = gxtb_runtime_pre_scf_components(mol)?;
        runtime.scf.set_cn(Some(
            components.state.coordination_numbers().internal().to_vec(),
        ));
        if compute_derivatives {
            let (cn, dcndr, dcnd_l) = gxtb_internal_coordination_numbers_with_derivatives(
                mol,
                components.state.translations(),
            )?;
            runtime.scf.set_cn(Some(cn));
            runtime.coord = Some(CoordinationDerivatives { dcndr, dcnd_l });
        } else {
            runtime.coord = None;
        }
        runtime.scf.set_gxtb_pre_scf_components(Some(components));
    } else if compute_derivatives {
        let (cn, coord) = compute_coordination_derivatives(mol, calc).ok_or_else(|| {
            Error::InvalidInput("missing coordination derivative builder".to_string())
        })?;
        runtime.scf.set_cn(Some(cn));
        runtime.coord = Some(coord);
    } else {
        match calc.method.as_str() {
            "GFN2-xTB" => runtime.scf.set_cn(Some(Gfn2NCoord::new(mol).get_cn(mol))),
            "GFN1-xTB" | "IPEA1-xTB" => runtime.scf.set_cn(Some(Gfn1NCoord::new(mol).get_cn(mol))),
            _ => runtime.scf.set_cn(None),
        }
        runtime.coord = None;
    }
    runtime
        .scf
        .prepare(mol, &calc.basis, &calc.h0, &calc.coulomb)?;
    debug_exit_in_runtime_stage("shell_terms");
    debug_exit_in_runtime_stage("shell_cache");
    debug_exit_in_runtime_stage("third_order");
    debug_exit_in_runtime_stage("multipole");
    debug_exit_in_runtime_stage("geometry");
    runtime.derivative_context = None;
    runtime.classical_prescf = None;
    Ok(())
}

fn gxtb_runtime_pre_scf_components(mol: &Structure) -> Result<GxtbPreparedPreScfComponents> {
    let model = GxtbModel::from_gxtb_tables(mol)?;
    model.prepare_pre_scf_components_with_gxtb_defaults(mol, mol.total_charge)
}

fn debug_exit_in_runtime_stage(stage: &str) {
    if std::env::var_os("TB_DEBUG_RUNTIME_STAGE").is_none() {
        return;
    }
    eprintln!("DBG_RUNTIME_STAGE stage={stage}");
    if std::env::var_os("TB_DEBUG_EXIT_AFTER_RUNTIME_STAGE")
        .map(|value| value == stage)
        .unwrap_or(false)
    {
        std::process::exit(0);
    }
}

#[cfg(test)]
pub(crate) fn set_gxtb_prescf_repulsion_scalar_for_tests(value: Option<bool>) {
    crate::repulsion::gxtb::set_gxtb_repulsion_variational_route_for_tests(value.map(|enabled| {
        if enabled {
            crate::repulsion::gxtb::GxtbRepulsionVariationalRoute::EeqbcPreScf
        } else {
            crate::repulsion::gxtb::GxtbRepulsionVariationalRoute::PotentialOnly
        }
    }));
}

fn prepare_classical_prescf(
    mol: &Structure,
    calc: &XtbCalculator,
    compute_derivatives: bool,
    runtime: &mut SinglepointRuntime,
) -> Result<Real> {
    let needs_refresh = runtime
        .classical_prescf
        .as_ref()
        .map(|cached| compute_derivatives && cached.gradient.is_none())
        .unwrap_or(true);
    if needs_refresh {
        let ctx = Context::default();
        if matches!(calc.method.as_str(), "g-xTB" | "gxtb") {
            let components = runtime
                .scf
                .gxtb_pre_scf_components()
                .ok_or_else(|| {
                    Error::InvalidInput(
                        "g-xTB classical pre-SCF energy requires prepared g-xTB components"
                            .to_string(),
                    )
                })?
                .clone();
            let atomic_increment_energy = components.atomic_increment_energy;
            // Charge-dependent SI Sec. 1.6 repulsion is a zeroth-order
            // semi-classical object. The recovered production route evaluates
            // it from the EEQBC pre-SCF charges and keeps the current-SCF-charge
            // potential route available only as an explicit diagnostic.
            let repulsion_route = gxtb_repulsion_variational_route();
            let include_repulsion_scalar = repulsion_route.includes_prescf_eeqbc_scalar();
            let mut total_energies = components.atomic_increment_energies.clone();
            let mut total_grad = compute_derivatives.then(|| Array2::zeros((mol.natoms, 3)));
            let mut total_sigma = compute_derivatives.then(|| Array2::zeros((3, 3)));
            if include_repulsion_scalar {
                total_energies += &components.repulsion_energies;
                if compute_derivatives {
                    let (_, _, _, _, _, _, _, _, _, _, gxtb_model, gxtb_cache, _, _, _) =
                        runtime.scf.borrow_parts();
                    let model = gxtb_model.ok_or_else(|| {
                        Error::InvalidInput(
                            "g-xTB repulsion gradient requires prepared g-xTB model".to_string(),
                        )
                    })?;
                    let cache = gxtb_cache.ok_or_else(|| {
                        Error::InvalidInput(
                            "g-xTB repulsion gradient requires prepared g-xTB cache".to_string(),
                        )
                    })?;
                    if mol.periodic != mctc::io::PeriodicBoundary::None {
                        return Err(Error::InvalidInput(
                            "g-xTB EEQBC charge-response repulsion gradients are recovered for finite molecules only; periodic stress is covered at fixed EEQBC charges"
                                .to_string(),
                        ));
                    }
                    let (_, internal_dcndr, internal_dcnd_l) =
                        gxtb_internal_coordination_numbers_with_derivatives(
                            mol,
                            components.state.translations(),
                        )?;
                    let charge_response = model.eeqbc2025().solve_charges_with_derivatives(
                        Eeqbc2025SolveInput {
                            positions: components.state.positions(),
                            translations: components.state.translations(),
                            external_potential: None,
                            total_charge: mol.total_charge,
                        },
                        model.eeqbc2025_parameters(),
                        &mut cache.eeqbc2025,
                    )?;
                    let repulsion_energy = model
                        .repulsion_gradient_sigma_from_pre_scf_state_with_derivatives(
                            &components.state,
                            internal_dcndr.view(),
                            internal_dcnd_l.view(),
                            charge_response.dqdr.view(),
                            charge_response.dqd_l.view(),
                            cache,
                            total_grad
                                .as_mut()
                                .expect("repulsion gradient buffer must exist"),
                            total_sigma
                                .as_mut()
                                .expect("repulsion sigma buffer must exist"),
                        )?;
                    debug_assert!(
                        (repulsion_energy - components.repulsion_energy).abs() < 1.0e-8,
                        "g-xTB analytical repulsion derivative rebuilt a different scalar"
                    );
                }
            }

            calc.dispersion.update(mol, &mut runtime.dispersion_cache)?;
            let (dispersion_energy, dispersion_energies) = if compute_derivatives {
                let (energy, energies, gradient, sigma) = calc
                    .dispersion
                    .get_engrad_nonsc_full_atomwise(&ctx, mol, &mut runtime.dispersion_cache)?;
                debug_assert!((energies.sum() - energy).abs() <= 1.0e-8);
                if let Some(total_grad) = total_grad.as_mut() {
                    *total_grad += &gradient;
                }
                if let Some(total_sigma) = total_sigma.as_mut() {
                    *total_sigma += &sigma;
                }
                (energy, energies)
            } else {
                let energy =
                    calc.dispersion
                        .get_engrad_nonsc(&ctx, mol, &mut runtime.dispersion_cache)?;
                let energies = calc.dispersion.get_engrad_nonsc_energies(
                    &ctx,
                    mol,
                    &mut runtime.dispersion_cache,
                )?;
                debug_assert!((energies.sum() - energy).abs() <= 1.0e-8);
                (energy, energies)
            };
            total_energies += &dispersion_energies;

            calc.interactions
                .update(mol, &mut runtime.interaction_cache)?;
            let interaction_energy = calc.interactions.get_engrad_nonsc(
                &ctx,
                mol,
                &mut runtime.interaction_cache,
                total_grad.as_mut(),
                total_sigma.as_mut(),
            )?;
            let interaction_energies = calc.interactions.get_engrad_nonsc_energies(
                &ctx,
                mol,
                &mut runtime.interaction_cache,
            )?;
            debug_assert!((interaction_energies.sum() - interaction_energy).abs() <= 1.0e-8);
            total_energies += &interaction_energies;
            let total_energy = total_energies.sum();

            if std::env::var("TB_DEBUG_CLASSICAL").is_ok() {
                eprintln!(
                    "DBG_CLASSICAL_GXTB increment={:.12} d4srev_nonsc={:.12} prescf_repulsion_diagnostic={:.12} prescf_repulsion_included={} repulsion_route={} interactions={:.12} total={:.12}",
                    atomic_increment_energy,
                    dispersion_energy,
                    components.repulsion_energy,
                    include_repulsion_scalar,
                    repulsion_route.label(),
                    interaction_energy,
                    total_energy
                );
            }

            runtime.classical_prescf = Some(ClassicalPrescfResult {
                energy: total_energy,
                energies: total_energies,
                gradient: total_grad,
                sigma: total_sigma,
            });
            return Ok(total_energy);
        }

        let (repulsion_energies, repulsion_grad, repulsion_sigma) = if compute_derivatives {
            calc.repulsion.get_engrad_sigma_atomwise(mol)
        } else {
            (
                calc.repulsion.get_potential(mol),
                Array2::zeros((mol.natoms, 3)),
                Array2::zeros((3, 3)),
            )
        };
        let (dispersion_energies, dispersion_grad, dispersion_sigma) = if compute_derivatives {
            let (energy, energies, gradient, sigma) = calc
                .dispersion
                .get_engrad_nonsc_full_atomwise(&ctx, mol, &mut runtime.dispersion_cache)?;
            debug_assert!((energies.sum() - energy).abs() <= 1.0e-8);
            (energies, gradient, sigma)
        } else {
            (
                calc.dispersion.get_engrad_nonsc_energies(
                    &ctx,
                    mol,
                    &mut runtime.dispersion_cache,
                )?,
                Array2::zeros((mol.natoms, 3)),
                Array2::zeros((3, 3)),
            )
        };

        let mut total_energies = &repulsion_energies + &dispersion_energies;
        let mut total_grad = compute_derivatives.then(|| repulsion_grad + &dispersion_grad);
        let mut total_sigma = compute_derivatives.then(|| repulsion_sigma + &dispersion_sigma);

        if let Some(halogen) = &calc.halogen {
            let mut halogen_energies = vec![0.0; mol.natoms];
            if compute_derivatives {
                let mut halogen_grad = Array2::zeros((mol.natoms, 3));
                let mut halogen_sigma = Array2::zeros((3, 3));
                halogen.get_engrad(
                    mol,
                    &mut ContainerCache::new(),
                    &mut halogen_energies,
                    Some(&mut halogen_grad),
                    Some(&mut halogen_sigma),
                );
                if let Some(total_grad) = total_grad.as_mut() {
                    *total_grad += &halogen_grad;
                }
                if let Some(total_sigma) = total_sigma.as_mut() {
                    *total_sigma += &halogen_sigma;
                }
            } else {
                halogen.get_engrad(
                    mol,
                    &mut ContainerCache::new(),
                    &mut halogen_energies,
                    None,
                    None,
                );
            }
            for (atom, value) in halogen_energies.iter().copied().enumerate() {
                total_energies[atom] += value;
            }
        }

        calc.interactions
            .update(mol, &mut runtime.interaction_cache)?;
        let interaction_energy = calc.interactions.get_engrad_nonsc(
            &ctx,
            mol,
            &mut runtime.interaction_cache,
            total_grad.as_mut(),
            total_sigma.as_mut(),
        )?;
        let interaction_energies = calc.interactions.get_engrad_nonsc_energies(
            &ctx,
            mol,
            &mut runtime.interaction_cache,
        )?;
        debug_assert!((interaction_energies.sum() - interaction_energy).abs() <= 1.0e-8);
        total_energies += &interaction_energies;
        let total_energy = total_energies.sum();

        if std::env::var("TB_DEBUG_CLASSICAL").is_ok() {
            eprintln!(
                "DBG_CLASSICAL {:.12} {:.12} {:.12} {:.12} {:.12}",
                repulsion_energies.sum(),
                dispersion_energies.sum(),
                total_energy - repulsion_energies.sum() - dispersion_energies.sum(),
                total_energy,
                0.0
            );
        }

        runtime.classical_prescf = Some(ClassicalPrescfResult {
            energy: total_energy,
            energies: total_energies,
            gradient: total_grad,
            sigma: total_sigma,
        });
    }

    Ok(runtime
        .classical_prescf
        .as_ref()
        .map(|cached| cached.energy)
        .unwrap_or(0.0))
}

fn ensure_classical_prescf<'a>(
    mol: &Structure,
    calc: &XtbCalculator,
    compute_derivatives: bool,
    runtime: &'a mut SinglepointRuntime,
) -> Result<&'a ClassicalPrescfResult> {
    prepare_classical_prescf(mol, calc, compute_derivatives, runtime)?;
    runtime
        .classical_prescf
        .as_ref()
        .ok_or_else(|| Error::InvalidInput("missing cached pre-SCF classical result".to_string()))
}

fn compute_singlepoint_energies_fortran(
    mol: &Structure,
    calc: &XtbCalculator,
    wfn: &Wavefunction,
    kt: Real,
    include_stabilizers: bool,
    runtime: &mut SinglepointRuntime,
) -> Result<Array1<Real>> {
    let mut energies = runtime
        .classical_prescf
        .as_ref()
        .map(|classical| classical.energies.clone())
        .unwrap_or_else(|| Array1::zeros(mol.natoms));
    let mut eelec = Array1::zeros(mol.natoms);
    if mol.natoms > 0 {
        eelec.fill(crate::scf::energy::electronic_entropy_correction(wfn, kt) / mol.natoms as Real);
    }

    {
        let (
            _cn,
            _shell_selfenergy,
            multipole,
            third_order,
            geometry,
            shell_cache,
            _gxtb_aes,
            _shell_tb_runtime,
            _gxtb_spin_polarization,
            _gxtb_pre_scf_components,
            _gxtb_model,
            _gxtb_model_cache,
            _dense_fock,
            _gxtb_dispersion,
            _gxtb_dispersion_cache,
        ) = runtime.scf.borrow_parts();
        let geometry = geometry.ok_or_else(|| {
            Error::InvalidInput("missing prepared SCF geometry for per-atom energies".to_string())
        })?;

        accumulate_electronic_h0_energies(&geometry.h0_matrix, &calc.basis, wfn, &mut eelec);

        if calc.h0.is_gfn2() {
            let shell_cache = shell_cache.ok_or_else(|| {
                Error::InvalidInput(
                    "missing GFN2 shell Coulomb cache for per-atom energies".to_string(),
                )
            })?;
            accumulate_shell_coulomb_energies(shell_cache.amat(), &calc.basis, wfn, &mut eelec);

            let third_order = third_order.ok_or_else(|| {
                Error::InvalidInput(
                    "missing GFN2 third-order interaction for per-atom energies".to_string(),
                )
            })?;
            if let Some(energies) = eelec.as_slice_mut() {
                third_order.energy_slice(wfn, mol, energies);
            } else {
                let mut third_order_energies = eelec.to_vec();
                third_order.energy(wfn, mol, &mut third_order_energies);
                eelec = Array1::from(third_order_energies);
            }

            let multipole = multipole.ok_or_else(|| {
                Error::InvalidInput(
                    "missing GFN2 multipole model for per-atom energies".to_string(),
                )
            })?;
            let mut multipole_input = MultipoleInputScratch::default();
            accumulate_gfn2_multipole_energies(
                multipole,
                wfn,
                mol,
                &mut multipole_input,
                &mut eelec,
            );
        }

        if let Some(spin) = calc.spin_polarization.as_ref() {
            for (iat, value) in spin.get_energy_atomwise(mol, wfn).into_iter().enumerate() {
                if iat < eelec.len() {
                    eelec[iat] += value;
                }
            }
        }
    }

    let ctx = Context::default();
    eelec += &calc
        .dispersion
        .get_energy_energies(&ctx, mol, &mut runtime.dispersion_cache, wfn)?;
    eelec += &calc.interactions.get_energy_energies_for_scf(
        &ctx,
        mol,
        &mut runtime.interaction_cache,
        wfn,
        include_stabilizers,
    )?;

    energies += &eelec;
    Ok(energies)
}

fn accumulate_electronic_h0_energies(
    h0: &Array2<Real>,
    basis: &BasisSet,
    wfn: &Wavefunction,
    energies: &mut Array1<Real>,
) {
    for density in &wfn.density {
        let nao = basis
            .nao
            .min(h0.nrows())
            .min(h0.ncols())
            .min(density.nrows())
            .min(density.ncols())
            .min(basis.ao2at.len());
        for iao in 0..nao {
            let iat = basis.ao2at[iao];
            if iat >= energies.len() {
                continue;
            }
            for jao in 0..nao {
                energies[iat] += h0[[jao, iao]] * density[[jao, iao]];
            }
        }
    }
}

fn accumulate_shell_coulomb_energies(
    amat: &Array2<Real>,
    basis: &BasisSet,
    wfn: &Wavefunction,
    energies: &mut Array1<Real>,
) {
    let Some(qsh) = wfn.qsh.first() else {
        return;
    };
    let nsh = basis
        .nsh
        .min(qsh.len())
        .min(amat.nrows())
        .min(amat.ncols())
        .min(basis.sh2at.len());
    for ish in 0..nsh {
        let iat = basis.sh2at[ish];
        if iat >= energies.len() {
            continue;
        }
        let mut vsh = 0.0;
        for jsh in 0..nsh {
            vsh += amat[[ish, jsh]] * qsh[jsh];
        }
        energies[iat] += 0.5 * qsh[ish] * vsh;
    }
}

fn accumulate_gfn2_multipole_energies(
    multipole: &crate::coulomb::multipole::Multipole,
    wfn: &Wavefunction,
    mol: &Structure,
    scratch: &mut MultipoleInputScratch,
    energies: &mut Array1<Real>,
) {
    let Some(inputs) = scratch.prepare(wfn, mol.natoms, 0) else {
        return;
    };

    let values = energies
        .as_slice_mut()
        .expect("atomwise energy storage must be contiguous");
    multipole.accumulate_energy_by_atom(
        inputs.charges.as_ref(),
        inputs.dipoles,
        inputs.quadrupoles_fortran,
        values,
    );
}

#[derive(Debug, Clone, Copy)]
struct FinalDerivativeComponentMask {
    classical: bool,
    route_b_repulsion: bool,
    shell_coulomb: bool,
    gxtb_aes: bool,
    dispersion: bool,
    interactions: bool,
    dense_exchange: bool,
    hamiltonian: bool,
    qvszp_response: bool,
    cn_chain: bool,
}

impl FinalDerivativeComponentMask {
    fn all() -> Self {
        Self {
            classical: true,
            route_b_repulsion: true,
            shell_coulomb: true,
            gxtb_aes: true,
            dispersion: true,
            interactions: true,
            dense_exchange: true,
            hamiltonian: true,
            qvszp_response: true,
            cn_chain: true,
        }
    }

    fn none() -> Self {
        Self {
            classical: false,
            route_b_repulsion: false,
            shell_coulomb: false,
            gxtb_aes: false,
            dispersion: false,
            interactions: false,
            dense_exchange: false,
            hamiltonian: false,
            qvszp_response: false,
            cn_chain: false,
        }
    }

    fn from_env_for_gxtb(is_gxtb: bool) -> Result<Self> {
        if !is_gxtb {
            return Ok(Self::all());
        }
        let raw = match std::env::var(GXTB_GRADIENT_COMPONENTS_ENV) {
            Ok(value) => value,
            Err(std::env::VarError::NotPresent) => return Ok(Self::all()),
            Err(err) => {
                return Err(Error::InvalidInput(format!(
                    "failed to read {GXTB_GRADIENT_COMPONENTS_ENV}: {err}"
                )));
            }
        };
        if raw.trim().is_empty() {
            return Ok(Self::all());
        }

        let mut mask = Self::none();
        for token in raw.split(',') {
            let token = token.trim();
            if token.is_empty() {
                continue;
            }
            let normalized = token.to_ascii_lowercase().replace('_', "-");
            match normalized.as_str() {
                "all" => return Ok(Self::all()),
                "none" => mask = Self::none(),
                "classical" | "pre-scf" | "prescf" => mask.classical = true,
                "route-b"
                | "route-b-repulsion"
                | "repulsion-route-b"
                | "current-charge-repulsion" => mask.route_b_repulsion = true,
                "coulomb" | "shell-coulomb" | "multipole-coulomb" => mask.shell_coulomb = true,
                "aes" | "gxtb-aes" | "anisotropic-electrostatics" => mask.gxtb_aes = true,
                "dispersion" | "d4" | "rev-d4" | "revd4" => mask.dispersion = true,
                "interactions" | "container-interactions" => mask.interactions = true,
                "dense-exchange" | "dense-fock" | "exchange" | "mfx-ofx" => {
                    mask.dense_exchange = true
                }
                "h0" | "hamiltonian" | "h0-acp-tb" => mask.hamiltonian = true,
                "qvszp" | "basis-response" | "qvszp-response" => mask.qvszp_response = true,
                "cn" | "cn-chain" | "coordination" | "coordination-chain" => mask.cn_chain = true,
                other => {
                    return Err(Error::InvalidInput(format!(
                        "unknown {GXTB_GRADIENT_COMPONENTS_ENV} component `{other}`; supported: all, none, classical, route-b-repulsion, shell-coulomb, aes, dispersion, interactions, dense-exchange, h0, qvszp, cn-chain"
                    )));
                }
            }
        }

        Ok(mask)
    }
}

/// Compute the full post-SCF gradient and stress ladder in tblite order.
fn compute_final_derivatives(
    mol: &Structure,
    calc: &dyn Calculator,
    wfn: &Wavefunction,
    final_potential: H0FinalPotentialRef<'_>,
    accuracy: &AccuracySettings,
    runtime: &mut SinglepointRuntime,
) -> Result<FinalDerivativeResult> {
    let xtb_calc = calc
        .as_any()
        .downcast_ref::<XtbCalculator>()
        .ok_or_else(|| Error::InvalidInput("Calculator is not an XtbCalculator".to_string()))?;

    if xtb_calc.h0.is_gxtb() && std::env::var_os("TB_GXTB_EXPERIMENTAL_GRADIENT").is_none() {
        return Err(Error::InvalidInput(
            "g-xTB analytical gradient parity remains under recovery: H0/ACP/TB, AES, relaxed MFX/OFX, analytic q-vSZP/EEQBC basis response, Route A and Route B charge-dependent repulsion derivatives, and recovered get_kfock Hadamard reverse channels are staged, but relaxed total-gradient parity is not promoted; set TB_GXTB_EXPERIMENTAL_GRADIENT=1 to inspect the partial recovery path"
                .to_string(),
        ));
    }

    let gradient_components =
        FinalDerivativeComponentMask::from_env_for_gxtb(xtb_calc.h0.is_gxtb())?;

    let (mut gradient, mut sigma) = runtime
        .final_derivative_scratch
        .take_gradient_sigma(mol.natoms);
    let mut d_edcn = runtime.final_derivative_scratch.take_d_edcn(mol.natoms);
    let ctx = Context::default();
    let mut timing = FinalDerivativeTimingSummary::from_env();
    let total_started = timing.as_ref().map(|_| Instant::now());
    if gradient_components.classical {
        let classical = ensure_classical_prescf(mol, xtb_calc, true, runtime)?;
        if let Some(classical_grad) = classical.gradient.as_ref() {
            gradient += classical_grad;
        }
        if let Some(classical_sigma) = classical.sigma.as_ref() {
            sigma += classical_sigma;
        }
    }
    if xtb_calc.h0.is_gxtb()
        && gradient_components.route_b_repulsion
        && gxtb_repulsion_variational_route().includes_final_fixed_charge_gradient()
    {
        let route_b_started = timing.as_ref().map(|_| Instant::now());
        let (_, _, _, _, _, _, _, _, _, gxtb_pre_scf_components, gxtb_model, gxtb_cache, _, _, _) =
            runtime.scf.borrow_parts();
        if let (Some(components), Some(model), Some(cache), Some(charges)) = (
            gxtb_pre_scf_components,
            gxtb_model,
            gxtb_cache,
            wfn.qat.first().and_then(|qat| qat.as_slice()),
        ) {
            let (_, internal_dcndr, internal_dcnd_l) =
                gxtb_internal_coordination_numbers_with_derivatives(
                    mol,
                    components.state.translations(),
                )?;
            let route_b_energy = model.repulsion_gradient_sigma_from_pre_scf_state_fixed_charges(
                &components.state,
                internal_dcndr.view(),
                internal_dcnd_l.view(),
                charges,
                cache,
                &mut gradient,
                &mut sigma,
            )?;
            if std::env::var_os("TB_DEBUG_GRADIENT").is_some() {
                eprintln!(
                    "DBG_GXTB_REPULSION_ROUTE_B_FIXED_CHARGE_GRAD energy={route_b_energy:.16e}"
                );
            }
        }
        if let (Some(stats), Some(started)) = (timing.as_mut(), route_b_started) {
            stats.interactions_time += started.elapsed();
        }
        debug_print_gradient_snapshot("after_gxtb_repulsion_route_b", &gradient);
        debug_print_sigma_snapshot("after_gxtb_repulsion_route_b", &sigma);
    }
    let coord = runtime.coord.as_ref();
    debug_print_gradient_snapshot("repulsion", &gradient);
    debug_print_sigma_snapshot("repulsion", &sigma);
    debug_print_gradient_snapshot("dispersion", &gradient);
    debug_print_sigma_snapshot("dispersion", &sigma);

    debug_print_gradient_snapshot("classical_total", &gradient);
    debug_print_sigma_snapshot("classical_total", &sigma);

    if gradient_components.shell_coulomb && xtb_calc.h0.is_gfn2() && !wfn.qsh.is_empty() {
        let shell_started = timing.as_ref().map(|_| Instant::now());
        runtime
            .final_derivative_scratch
            .prepare_shell_coulomb_derivs(mol.natoms, xtb_calc.basis.nsh);
        let qsh = wfn.qsh.first().ok_or_else(|| {
            Error::InvalidInput(
                "missing shell charge channel for shell Coulomb derivatives".to_string(),
            )
        })?;
        shell_coulomb_gradient_sigma_into_with_cache_and_scratch(
            &xtb_calc.coulomb,
            mol,
            &xtb_calc.basis,
            qsh,
            runtime.scf.shell_cache_mut(),
            &mut runtime.final_derivative_scratch.shell_dadr,
            &mut runtime.final_derivative_scratch.shell_dad_l,
            &mut gradient,
            &mut sigma,
        )?;
        if let (Some(stats), Some(started)) = (timing.as_mut(), shell_started) {
            stats.shell_coulomb_time += started.elapsed();
        }
        debug_print_gradient_snapshot("after_shell_coulomb", &gradient);
        debug_print_sigma_snapshot("after_shell_coulomb", &sigma);
        if let (Some(charges), Some(coord)) = (wfn.qat.first(), coord.as_ref()) {
            let nat = mol.natoms.min(charges.len());
            if nat > 0 {
                let multipole_started = timing.as_ref().map(|_| Instant::now());
                let model = runtime.scf.multipole().ok_or_else(|| {
                    Error::InvalidInput("missing cached GFN2 multipole runtime".to_string())
                })?;
                if let Some(inputs) = runtime
                    .final_derivative_scratch
                    .multipole_input
                    .prepare(wfn, nat, 0)
                {
                    model.gradient_sigma_into(
                        mol,
                        inputs.charges.as_ref(),
                        inputs.dipoles,
                        inputs.quadrupoles_fortran,
                        Some(&coord.dcndr),
                        Some(&coord.dcnd_l),
                        &mut gradient,
                        &mut sigma,
                    )?;
                    if let (Some(stats), Some(started)) = (timing.as_mut(), multipole_started) {
                        stats.multipole_coulomb_time += started.elapsed();
                    }
                    debug_print_gradient_snapshot("after_multipole_coulomb", &gradient);
                    debug_print_sigma_snapshot("after_multipole_coulomb", &sigma);
                }
            }
        }
    } else if gradient_components.shell_coulomb && !xtb_calc.h0.is_gxtb() {
        if let Some(charges) = wfn.qat.first() {
            let shell_started = timing.as_ref().map(|_| Instant::now());
            if charges.len() == mol.natoms {
                let coulomb_grad = xtb_calc
                    .coulomb
                    .gradient(charges.as_slice().unwrap_or(&[]), &mol.positions);
                for (iat, g) in coulomb_grad.iter().enumerate().take(mol.natoms) {
                    gradient[[iat, 0]] += g[0];
                    gradient[[iat, 1]] += g[1];
                    gradient[[iat, 2]] += g[2];
                }
                sigma += &xtb_calc
                    .coulomb
                    .calculate_sigma(charges.as_slice().unwrap_or(&[]), &mol.positions);
            }
            if let (Some(stats), Some(started)) = (timing.as_mut(), shell_started) {
                stats.shell_coulomb_time += started.elapsed();
            }
        }
    }
    debug_print_gradient_snapshot("after_coulomb", &gradient);
    debug_print_sigma_snapshot("after_coulomb", &sigma);

    if xtb_calc.h0.is_gxtb() && gradient_components.gxtb_aes {
        if let (Some(aes), Some(charges), Some(dipoles), Some(quadrupoles)) = (
            runtime.scf.gxtb_aes(),
            wfn.qat.first(),
            wfn.dpat.first(),
            wfn.qpat.first(),
        ) {
            let aes_started = timing.as_ref().map(|_| Instant::now());
            aes.gradient_sigma_into(
                mol,
                charges.as_slice().unwrap_or(&[]),
                dipoles,
                quadrupoles,
                &mut gradient,
                &mut sigma,
            )?;
            if let (Some(stats), Some(started)) = (timing.as_mut(), aes_started) {
                stats.gxtb_aes_time += started.elapsed();
            }
            debug_print_gradient_snapshot("after_gxtb_aes_explicit", &gradient);
            debug_print_sigma_snapshot("after_gxtb_aes_explicit", &sigma);
        }
    }

    if gradient_components.dispersion {
        let dispersion_started = timing.as_ref().map(|_| Instant::now());
        xtb_calc.dispersion.get_gradient_sigma_into(
            &ctx,
            mol,
            &mut runtime.dispersion_cache,
            wfn,
            &mut gradient,
            &mut sigma,
        )?;
        if let (Some(stats), Some(started)) = (timing.as_mut(), dispersion_started) {
            stats.dispersion_time += started.elapsed();
        }
        debug_print_gradient_snapshot("after_dispersion", &gradient);
        debug_print_sigma_snapshot("after_dispersion", &sigma);
    }

    if gradient_components.interactions {
        let interactions_started = timing.as_ref().map(|_| Instant::now());
        xtb_calc.interactions.get_gradient_for_scf(
            &ctx,
            mol,
            &mut runtime.interaction_cache,
            wfn,
            &mut gradient,
            &mut sigma,
            accuracy.include_stabilizers,
        )?;
        if let (Some(stats), Some(started)) = (timing.as_mut(), interactions_started) {
            stats.interactions_time += started.elapsed();
        }
        debug_print_gradient_snapshot("after_interactions", &gradient);
        debug_print_sigma_snapshot("after_interactions", &sigma);
    }

    if xtb_calc.h0.is_gxtb() && gradient_components.dense_exchange {
        let dense_exchange_started = timing.as_ref().map(|_| Instant::now());
        let (_, _, _, _, geometry, _, _, _, _, _, _, _, dense_fock, _, _) =
            runtime.scf.borrow_parts();
        if let (Some(geometry), Some(dense_fock)) = (geometry, dense_fock) {
            dense_fock.add_gradient_sigma(
                DenseFockInput {
                    structure: mol,
                    basis: &xtb_calc.basis,
                    overlap: &geometry.integrals.overlap,
                    density: &wfn.density,
                    nspin: wfn.nspin,
                    charge_shell_charges: wfn.qsh.first().map(|charges| charges.view()),
                },
                &mut gradient,
                &mut sigma,
            )?;
        }
        if let (Some(stats), Some(started)) = (timing.as_mut(), dense_exchange_started) {
            stats.interactions_time += started.elapsed();
        }
        debug_print_gradient_snapshot("after_dense_exchange", &gradient);
        debug_print_sigma_snapshot("after_dense_exchange", &sigma);
    }

    let has_proper_wfn = wfn
        .density
        .iter()
        .any(|d| d.iter().any(|&x| x.abs() > 1e-10))
        || wfn.xmat.iter().any(|x| x.iter().any(|&v| v.abs() > 1e-10));

    let needs_h0_derivative_ladder = has_proper_wfn
        && (gradient_components.hamiltonian
            || gradient_components.qvszp_response
            || gradient_components.cn_chain);

    if needs_h0_derivative_ladder {
        let hamiltonian_started = timing.as_ref().map(|_| Instant::now());
        let h0_inputs = build_h0_derivative_inputs(
            &xtb_calc.basis,
            wfn,
            final_potential,
            &mut runtime.final_derivative_scratch,
        );
        let shell_selfenergy = runtime.scf.shell_selfenergy().ok_or_else(|| {
            Error::InvalidInput("missing cached shell selfenergy runtime".to_string())
        })?;
        let dsedcn = runtime.scf.dsedcn().ok_or_else(|| {
            Error::InvalidInput("missing cached shell selfenergy derivative runtime".to_string())
        })?;
        debug_print_h0_density_inputs_if_requested(&h0_inputs.spin_inputs, &h0_inputs.potential);
        if runtime.derivative_context.is_none() {
            runtime.derivative_context = Some(build_hamiltonian_derivative_context(
                mol,
                &xtb_calc.basis,
                accuracy.integral_cutoff,
            )?);
        }
        let deriv_context = runtime
            .derivative_context
            .as_ref()
            .expect("Hamiltonian derivative context must be initialized");

        if gradient_components.hamiltonian {
            xtb_calc.h0.get_hamiltonian_gradient_into(
                mol,
                deriv_context,
                &xtb_calc.basis,
                &h0_inputs.spin_inputs,
                &h0_inputs.potential,
                shell_selfenergy,
                dsedcn,
                &mut d_edcn,
                &mut gradient,
                &mut sigma,
                &mut runtime.hamiltonian_workspace,
            )?;
            debug_print_gradient_snapshot("after_hamiltonian", &gradient);
            debug_print_sigma_snapshot("after_hamiltonian", &sigma);
        }
        if let (Some(stats), Some(started)) = (timing.as_mut(), hamiltonian_started) {
            stats.hamiltonian_time += started.elapsed();
        }

        if xtb_calc.h0.is_gxtb() && gradient_components.qvszp_response {
            let qvszp_response_started = timing.as_ref().map(|_| Instant::now());
            let (_, _, _, _, _, _, _, _, _, gxtb_pre_scf_components, gxtb_model, _, _, _, _) =
                runtime.scf.borrow_parts();
            if let (Some(components), Some(model)) = (gxtb_pre_scf_components, gxtb_model) {
                add_gxtb_qvszp_basis_response_gradient_sigma(
                    mol,
                    model,
                    components,
                    &h0_inputs.spin_inputs,
                    &mut gradient,
                    &mut sigma,
                )?;
            }
            if let (Some(stats), Some(started)) = (timing.as_mut(), qvszp_response_started) {
                stats.hamiltonian_time += started.elapsed();
            }
            debug_print_gradient_snapshot("after_qvszp_basis_response", &gradient);
            debug_print_sigma_snapshot("after_qvszp_basis_response", &sigma);
        }

        if gradient_components.cn_chain {
            if let Some(coord_data) = coord.as_ref() {
                let cn_chain_started = timing.as_ref().map(|_| Instant::now());
                apply_cn_chain_rule(&mut gradient, &mut sigma, coord_data, &d_edcn);
                if let (Some(stats), Some(started)) = (timing.as_mut(), cn_chain_started) {
                    stats.cn_chain_time += started.elapsed();
                }
                debug_print_gradient_snapshot("after_cn_chain", &gradient);
                debug_print_sigma_snapshot("after_cn_chain", &sigma);
            }
        }
    }

    debug_print_gradient_snapshot("final_total", &gradient);
    debug_print_sigma_snapshot("final_total", &sigma);

    if let (Some(stats), Some(started)) = (timing.as_mut(), total_started) {
        stats.total_time = started.elapsed();
        stats.emit();
    }

    runtime
        .final_derivative_scratch
        .cache_gradient_sigma(&gradient, &sigma);
    runtime.final_derivative_scratch.cache_d_edcn(&d_edcn);

    Ok(FinalDerivativeResult { gradient, sigma })
}

#[cfg(test)]
fn compute_stress(
    mol: &Structure,
    calc: &dyn Calculator,
    wfn: &Wavefunction,
) -> Result<ndarray::Array2<Real>> {
    let potential = zero_final_potential(mol, calc, wfn)?;
    let xtb_calc = calc
        .as_any()
        .downcast_ref::<XtbCalculator>()
        .ok_or_else(|| Error::InvalidInput("Calculator is not an XtbCalculator".to_string()))?;
    let mut runtime = build_singlepoint_runtime(
        mol,
        xtb_calc,
        true,
        AccuracySettings::default().integral_cutoff,
    )?;
    Ok(compute_final_derivatives(
        mol,
        calc,
        wfn,
        H0FinalPotentialRef::Owned(&potential),
        &AccuracySettings::default(),
        &mut runtime,
    )?
    .sigma)
}

fn compute_coordination_derivatives(
    mol: &Structure,
    calc: &XtbCalculator,
) -> Option<(Vec<Real>, CoordinationDerivatives)> {
    match calc.method.as_str() {
        "GFN2-xTB" => {
            let ncoord = Gfn2NCoord::new(mol);
            let (cn, dcndr, dcnd_l) = ncoord.get_cn_with_derivatives(mol);
            Some((cn, CoordinationDerivatives { dcndr, dcnd_l }))
        }
        "GFN1-xTB" | "IPEA1-xTB" => {
            let ncoord = Gfn1NCoord::new(mol);
            let (cn, dcndr, dcnd_l) = ncoord.get_cn_with_derivatives(mol);
            Some((cn, CoordinationDerivatives { dcndr, dcnd_l }))
        }
        _ => None,
    }
}

pub(crate) struct H0DerivativeInputs<'a> {
    pub(crate) spin_inputs: HamiltonianSpinInputs<'a>,
    pub(crate) potential: FinalizedScfPotential<'a>,
}

fn prepare_square_scratch(scratch: &mut Array2<Real>, dim: usize) {
    if scratch.dim() != (dim, dim) {
        *scratch = Array2::zeros((dim, dim));
    } else {
        scratch.fill(0.0);
    }
}

pub(crate) enum H0FinalPotentialRef<'a> {
    Owned(&'a Potential),
    Scratch(&'a ScfPotentialScratch),
}

pub(crate) fn build_h0_derivative_inputs<'a>(
    basis: &'a BasisSet,
    wfn: &'a Wavefunction,
    final_potential: H0FinalPotentialRef<'a>,
    scratch: &'a mut FinalDerivativeScratch,
) -> H0DerivativeInputs<'a> {
    let spin_inputs = if wfn.nspin == 2 && wfn.density.len() >= 2 && wfn.xmat.len() >= 2 {
        let dim = wfn
            .density
            .first()
            .map(|density| density.nrows())
            .unwrap_or_default();
        let density_alpha = &wfn.density[0];
        let density_beta = &wfn.density[1];
        let xmat_alpha = wfn.xmat.get(0).filter(|xmat| xmat.dim() == (dim, dim));
        let xmat_beta = wfn.xmat.get(1).filter(|xmat| xmat.dim() == (dim, dim));

        if density_alpha.dim() == (dim, dim) && density_beta.dim() == (dim, dim) {
            if let (Some(xmat_alpha), Some(xmat_beta)) = (xmat_alpha, xmat_beta) {
                HamiltonianSpinInputs::unrestricted_factorized(
                    density_alpha,
                    density_beta,
                    xmat_alpha,
                    xmat_beta,
                )
            } else {
                prepare_square_scratch(&mut scratch.charge_density, dim);
                prepare_square_scratch(&mut scratch.magnet_density, dim);
                prepare_square_scratch(&mut scratch.charge_xmat, dim);

                for row in 0..dim {
                    for col in 0..dim {
                        scratch.charge_density[[row, col]] =
                            density_alpha[[row, col]] + density_beta[[row, col]];
                        scratch.magnet_density[[row, col]] =
                            density_alpha[[row, col]] - density_beta[[row, col]];
                        let xmat_alpha = xmat_alpha.map(|xmat| xmat[[row, col]]).unwrap_or(0.0);
                        let xmat_beta = xmat_beta.map(|xmat| xmat[[row, col]]).unwrap_or(0.0);
                        scratch.charge_xmat[[row, col]] = xmat_alpha + xmat_beta;
                    }
                }

                HamiltonianSpinInputs::unrestricted(
                    &scratch.charge_density,
                    &scratch.magnet_density,
                    &scratch.charge_xmat,
                )
            }
        } else {
            prepare_square_scratch(&mut scratch.charge_density, dim);
            prepare_square_scratch(&mut scratch.magnet_density, dim);
            prepare_square_scratch(&mut scratch.charge_xmat, dim);
            HamiltonianSpinInputs::unrestricted(
                &scratch.charge_density,
                &scratch.magnet_density,
                &scratch.charge_xmat,
            )
        }
    } else {
        let density = wfn
            .density
            .first()
            .expect("wavefunction density missing logical charge channel");
        let dim = density.nrows();
        let xmat = if let Some(xmat) = wfn.xmat.first().filter(|xmat| xmat.dim() == (dim, dim)) {
            xmat
        } else {
            prepare_square_scratch(&mut scratch.charge_xmat, dim);
            scratch.charge_xmat.fill(0.0);
            &scratch.charge_xmat
        };
        HamiltonianSpinInputs::restricted(density, xmat)
    };

    let potential = match final_potential {
        H0FinalPotentialRef::Owned(potential) => FinalizedScfPotential::from_owned(potential),
        H0FinalPotentialRef::Scratch(scratch_potential) => finalize_scf_potential_from_scratch(
            scratch_potential,
            basis,
            &mut scratch.final_potential_vao,
        ),
    };
    H0DerivativeInputs {
        spin_inputs,
        potential,
    }
}

fn materialize_hamiltonian_matrix_input(input: HamiltonianMatrixInput<'_>) -> Array2<Real> {
    let dim = input.dim();
    let mut matrix = Array2::zeros(dim);
    for row in 0..dim.0 {
        for col in 0..dim.1 {
            matrix[[row, col]] = input.value(row, col);
        }
    }
    matrix
}

fn gxtb_spin_density_channels_from_hamiltonian_inputs(
    spin_inputs: &HamiltonianSpinInputs<'_>,
) -> Vec<Array2<Real>> {
    let charge_density = materialize_hamiltonian_matrix_input(spin_inputs.charge_density);
    if let Some(magnet_density) = spin_inputs.magnet_density {
        let magnet_density = materialize_hamiltonian_matrix_input(magnet_density);
        let alpha = (&charge_density + &magnet_density) * 0.5;
        let beta = (&charge_density - &magnet_density) * 0.5;
        vec![alpha, beta]
    } else {
        vec![charge_density]
    }
}

fn trace_matrix_input_product(
    left: HamiltonianMatrixInput<'_>,
    right: &Array2<Real>,
    label: &str,
) -> Result<Real> {
    let dim = right.dim();
    if left.dim() != dim {
        return Err(Error::InvalidInput(format!(
            "{label} dimensions mismatch: left={:?}, right={:?}",
            left.dim(),
            dim
        )));
    }
    let mut value = 0.0;
    for row in 0..dim.0 {
        for col in 0..dim.1 {
            value += left.value(row, col) * right[[row, col]];
        }
    }
    Ok(value)
}

fn trace_matrix_product(left: &Array2<Real>, right: &Array2<Real>, label: &str) -> Result<Real> {
    if left.dim() != right.dim() {
        return Err(Error::InvalidInput(format!(
            "{label} dimensions mismatch: left={:?}, right={:?}",
            left.dim(),
            right.dim()
        )));
    }
    Ok(left.iter().zip(right.iter()).map(|(a, b)| a * b).sum())
}

fn qvszp_descriptor_derivative_cgtos_for_atom(
    table: &crate::xtb::qvszp::QvszpBasisTable,
    atomic_number: usize,
    effective_charge: Real,
    h0_descriptor: bool,
) -> Result<Vec<Cgto>> {
    let descriptors = if h0_descriptor {
        table.gxtb_h0_element_shell_descriptors(atomic_number)?
    } else {
        table.gxtb_element_shell_descriptors(atomic_number)?
    };
    descriptors
        .iter()
        .map(|descriptor| {
            let state = descriptor.normalization_state(effective_charge)?;
            let coefficients = descriptor.materialized_coefficient_derivatives(state)?;
            Ok(Cgto {
                angular: descriptor.angular,
                nprim: descriptor.primitives.len(),
                exponents: descriptor
                    .primitives
                    .iter()
                    .map(|primitive| primitive.exponent)
                    .collect(),
                coefficients: coefficients.to_vec(),
                gamma: 0.0,
            })
        })
        .collect()
}

fn qvszp_descriptor_derivative_cgtos(
    mol: &Structure,
    effective_charges: &[Real],
    h0_descriptor: bool,
) -> Result<Vec<Vec<Cgto>>> {
    if effective_charges.len() != mol.natoms {
        return Err(Error::InvalidInput(format!(
            "q-vSZP derivative CGTO construction needs {} effective charges, got {}",
            mol.natoms,
            effective_charges.len()
        )));
    }
    let table = gxtb_qvszp_basis_table();
    let mut derivatives = Vec::with_capacity(mol.natoms);
    for atom in 0..mol.natoms {
        derivatives.push(qvszp_descriptor_derivative_cgtos_for_atom(
            &table,
            mol.elements[atom].atomic_number() as usize,
            effective_charges[atom],
            h0_descriptor,
        )?);
    }
    Ok(derivatives)
}

fn qvszp_basis_derivative_integrals_for_atom(
    mol: &Structure,
    basis: &BasisSet,
    derivative_cgtos: &[Vec<Cgto>],
    target_atom: usize,
) -> Result<HamiltonianIntegrals> {
    if mol.periodic != mctc::io::PeriodicBoundary::None {
        return Err(Error::InvalidInput(
            "q-vSZP AO-integral basis derivative is recovered for finite molecules only"
                .to_string(),
        ));
    }
    if target_atom >= mol.natoms || derivative_cgtos.len() != mol.natoms {
        return Err(Error::InvalidInput(format!(
            "q-vSZP AO-integral derivative target {target_atom} or derivative atom count {} is inconsistent with {} atoms",
            derivative_cgtos.len(),
            mol.natoms
        )));
    }
    let nao = basis.nao();
    let mut overlap = Array2::<Real>::zeros((nao, nao));
    let mut dipole = [
        Array2::<Real>::zeros((nao, nao)),
        Array2::<Real>::zeros((nao, nao)),
        Array2::<Real>::zeros((nao, nao)),
    ];
    let mut quadrupole = [
        Array2::<Real>::zeros((nao, nao)),
        Array2::<Real>::zeros((nao, nao)),
        Array2::<Real>::zeros((nao, nao)),
        Array2::<Real>::zeros((nao, nao)),
        Array2::<Real>::zeros((nao, nao)),
        Array2::<Real>::zeros((nao, nao)),
    ];
    let ntyp_basis = basis.nsh_id.len().max(1);

    for iat in 0..mol.natoms {
        let is = basis.ish_at[iat];
        let nsh_i = basis.nsh_at[iat];
        let pos_i = mol.positions[iat];

        for jat in 0..mol.natoms {
            if iat != target_atom && jat != target_atom {
                continue;
            }
            let js = basis.ish_at[jat];
            let nsh_j = basis.nsh_at[jat];
            let pos_j = mol.positions[jat];
            let vec = [pos_i.x - pos_j.x, pos_i.y - pos_j.y, pos_i.z - pos_j.z];
            let r2 = vec[0] * vec[0] + vec[1] * vec[1] + vec[2] * vec[2];

            for local_ish in 0..nsh_i {
                let ish = is + local_ish;
                let ish_type = basis.sh2type[ish];
                let idx_i = local_ish * ntyp_basis + ish_type;
                let cgto_i = basis
                    .cgtos
                    .get(idx_i)
                    .and_then(|shells| shells.first())
                    .ok_or_else(|| {
                        Error::InvalidInput(format!(
                            "missing q-vSZP AO derivative column CGTO atom={iat} shell={local_ish}"
                        ))
                    })?;
                let dcgto_i = if iat == target_atom {
                    Some(derivative_cgtos[iat].get(local_ish).ok_or_else(|| {
                        Error::InvalidInput(format!(
                            "missing q-vSZP AO derivative column derivative CGTO atom={iat} shell={local_ish}"
                        ))
                    })?)
                } else {
                    None
                };
                let iao_i = basis.iao_sh[ish];
                let nao_i = basis.nao_sh[ish];

                for local_jsh in 0..nsh_j {
                    let jsh = js + local_jsh;
                    let jsh_type = basis.sh2type[jsh];
                    let idx_j = local_jsh * ntyp_basis + jsh_type;
                    let cgto_j = basis
                        .cgtos
                        .get(idx_j)
                        .and_then(|shells| shells.first())
                        .ok_or_else(|| {
                            Error::InvalidInput(format!(
                                "missing q-vSZP AO derivative row CGTO atom={jat} shell={local_jsh}"
                            ))
                        })?;
                    let dcgto_j = if jat == target_atom {
                        Some(derivative_cgtos[jat].get(local_jsh).ok_or_else(|| {
                            Error::InvalidInput(format!(
                                "missing q-vSZP AO derivative row derivative CGTO atom={jat} shell={local_jsh}"
                            ))
                        })?)
                    } else {
                        None
                    };
                    let iao_j = basis.iao_sh[jsh];
                    let nao_j = basis.nao_sh[jsh];

                    if let Some(dcgto_i) = dcgto_i {
                        let (s, d, q, _ds, _ddi, _ddj, _dqi, _dqj) =
                            multipole_grad_cgto(cgto_j, dcgto_i, r2, &vec, basis.intcut);
                        for mu in 0..nao_i {
                            for nu in 0..nao_j {
                                let row = iao_j + nu;
                                let col = iao_i + mu;
                                overlap[[row, col]] += s[[nu, mu]];
                                for cart in 0..3 {
                                    dipole[cart][[row, col]] += d[cart][[nu, mu]];
                                }
                                for cart in 0..6 {
                                    quadrupole[cart][[row, col]] += q[cart][[nu, mu]];
                                }
                            }
                        }
                    }

                    if let Some(dcgto_j) = dcgto_j {
                        let (s, d, q, _ds, _ddi, _ddj, _dqi, _dqj) =
                            multipole_grad_cgto(dcgto_j, cgto_i, r2, &vec, basis.intcut);
                        for mu in 0..nao_i {
                            for nu in 0..nao_j {
                                let row = iao_j + nu;
                                let col = iao_i + mu;
                                overlap[[row, col]] += s[[nu, mu]];
                                for cart in 0..3 {
                                    dipole[cart][[row, col]] += d[cart][[nu, mu]];
                                }
                                for cart in 0..6 {
                                    quadrupole[cart][[row, col]] += q[cart][[nu, mu]];
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    Ok(HamiltonianIntegrals::from_dense(
        basis, overlap, dipole, quadrupole,
    ))
}

fn component_directional_fock_from_integral_derivative(
    mol: &Structure,
    basis: &BasisSet,
    derivative_integrals: &HamiltonianIntegrals,
    component: &GxtbFixedDensityAoComponent,
) -> Array2<Real> {
    let mut scratch = ScfPotentialScratch::new(mol, basis, 1);
    for ish in 0..basis.nsh.min(component.prepared_shell_potential.len()) {
        scratch.vsh[[ish, 0]] = component.prepared_shell_potential[ish];
    }
    for atom in 0..mol.natoms.min(component.dipole_potential.ncols()) {
        for cart in 0..3 {
            scratch.vdp[[cart, atom, 0]] = component.dipole_potential[[cart, atom]];
        }
        for cart in 0..6 {
            scratch.vqp[[cart, atom, 0]] = component.quadrupole_potential_internal[[cart, atom]];
        }
    }

    let sparse_cache = SparseIntegralKernelCache::from_integrals(derivative_integrals);
    let mut fock = Array2::<Real>::zeros((basis.nao(), basis.nao()));
    let zero_h0 = Array2::<Real>::zeros((basis.nao(), basis.nao()));
    build_restricted_fock_upper_from_scratch_integrals_cached(
        &mut fock,
        &zero_h0,
        &derivative_integrals.overlap,
        &scratch,
        basis,
        0,
        1.0,
        derivative_integrals,
        &sparse_cache,
    );
    gxtb_mirror_symmetric_matrix(&mut fock);
    fock
}

fn gxtb_mirror_symmetric_matrix(matrix: &mut Array2<Real>) {
    let n = matrix.nrows().min(matrix.ncols());
    for row in 0..n {
        for col in (row + 1)..n {
            let value = matrix[[row, col]];
            matrix[[col, row]] = value;
        }
    }
}

fn acp_directional_energy_from_overlap_derivative(
    source_overlap: &Array2<Real>,
    derivative_overlap: &Array2<Real>,
    weights: &Array1<Real>,
    density: &Array2<Real>,
) -> Result<Real> {
    if source_overlap.dim() != derivative_overlap.dim()
        || source_overlap.ncols() != weights.len()
        || density.dim() != (source_overlap.nrows(), source_overlap.nrows())
    {
        return Err(Error::InvalidInput(format!(
            "ACP q-vSZP basis directional derivative shape mismatch: S={:?}, dS={:?}, weights={}, density={:?}",
            source_overlap.dim(),
            derivative_overlap.dim(),
            weights.len(),
            density.dim()
        )));
    }
    let projected = density.dot(source_overlap);
    let mut value = 0.0;
    for aux in 0..source_overlap.ncols() {
        let weight = weights[aux];
        if weight == 0.0 {
            continue;
        }
        for ao in 0..source_overlap.nrows() {
            value += 2.0 * weight * projected[[ao, aux]] * derivative_overlap[[ao, aux]];
        }
    }
    Ok(value)
}

#[cfg(test)]
#[cfg(test)]
fn gxtb_qvszp_total_electronic_lagrangian_scalar(
    mol: &Structure,
    model: &GxtbModel,
    components: &GxtbPreparedPreScfComponents,
    spin_inputs: &HamiltonianSpinInputs<'_>,
    qvszp_cn: &[Real],
    qvszp_charges: &[Real],
    eeqbc_charges: &[Real],
) -> Result<Real> {
    let state = model.pre_scf_state(
        components.state.positions(),
        components.state.translations(),
        GxtbCoordinationNumberInput {
            eeqbc: components.state.coordination_numbers().eeqbc(),
            qvszp: qvszp_cn,
            internal: components.state.coordination_numbers().internal(),
            d4s_rev: components.state.coordination_numbers().d4s_rev(),
        },
        qvszp_charges,
        eeqbc_charges,
    )?;
    gxtb_qvszp_total_electronic_lagrangian_scalar_from_effective_charges(
        mol,
        model,
        components,
        spin_inputs,
        qvszp_cn,
        qvszp_charges,
        eeqbc_charges,
        state.qvszp_effective_charges(),
        state.h0_qvszp_effective_charges(),
    )
}

#[cfg(test)]
fn gxtb_qvszp_total_electronic_lagrangian_scalar_from_effective_charges(
    mol: &Structure,
    model: &GxtbModel,
    components: &GxtbPreparedPreScfComponents,
    spin_inputs: &HamiltonianSpinInputs<'_>,
    qvszp_cn: &[Real],
    qvszp_charges: &[Real],
    eeqbc_charges: &[Real],
    qvszp_effective_charges: &[Real],
    h0_qvszp_effective_charges: &[Real],
) -> Result<Real> {
    let natoms = mol.natoms;
    if qvszp_cn.len() != natoms {
        return Err(Error::InvalidInput(format!(
            "q-vSZP response CN length mismatch: got {}, expected {natoms}",
            qvszp_cn.len()
        )));
    }
    if qvszp_charges.len() != natoms
        || eeqbc_charges.len() != natoms
        || qvszp_effective_charges.len() != natoms
        || h0_qvszp_effective_charges.len() != natoms
    {
        return Err(Error::InvalidInput(format!(
            "q-vSZP response length mismatch: qvszp={}, eeqbc={}, qeff={}, h0_qeff={}, expected {natoms}",
            qvszp_charges.len(),
            eeqbc_charges.len(),
            qvszp_effective_charges.len(),
            h0_qvszp_effective_charges.len()
        )));
    }

    let state = model.pre_scf_state(
        components.state.positions(),
        components.state.translations(),
        GxtbCoordinationNumberInput {
            eeqbc: components.state.coordination_numbers().eeqbc(),
            qvszp: qvszp_cn,
            internal: components.state.coordination_numbers().internal(),
            d4s_rev: components.state.coordination_numbers().d4s_rev(),
        },
        qvszp_charges,
        eeqbc_charges,
    )?;

    let table = gxtb_qvszp_basis_table();
    let acp_basis = table.gxtb_descriptor_basis_set(mol, qvszp_effective_charges)?;
    let h0_basis = table.gxtb_h0_basis_set(mol, h0_qvszp_effective_charges)?;
    let integrals = build_integral_bundle_for_structure(&h0_basis, mol)?;
    let overlap = integrals.overlap.clone();
    let one_electron = model
        .one_electron_hamiltonian_from_pre_scf_state_with_acp_basis_and_translations(
            mol,
            &h0_basis,
            integrals.clone(),
            &acp_basis,
            &state,
            state.translations(),
        )?;

    let density_channels = gxtb_spin_density_channels_from_hamiltonian_inputs(spin_inputs);
    let dim = one_electron.hamiltonian.dim();
    if overlap.dim() != dim || spin_inputs.charge_xmat.dim() != dim {
        return Err(Error::InvalidInput(format!(
            "q-vSZP total response density/xmat dimensions mismatch: H={:?}, S={:?}, W={:?}",
            dim,
            overlap.dim(),
            spin_inputs.charge_xmat.dim()
        )));
    }
    for (spin, density) in density_channels.iter().enumerate() {
        if density.dim() != dim {
            return Err(Error::InvalidInput(format!(
                "q-vSZP total response density channel {spin} has shape {:?}, expected {:?}",
                density.dim(),
                dim
            )));
        }
    }

    let wfn = model.fixed_density_wavefunction_from_density_channels(
        mol,
        &h0_basis,
        &integrals,
        &density_channels,
    )?;
    let component_set = model
        .fixed_density_electronic_component_set_from_wavefunction_pre_scf_state_with_aes_component_path(
            mol,
            &h0_basis,
            &integrals,
            &state,
            &one_electron,
            &wfn,
            false,
        )?;

    let electronic_energy = component_set.total_energy;

    let pulay_metric = trace_matrix_input_product(spin_inputs.charge_xmat, &overlap, "q-vSZP W*S")?;
    Ok(electronic_energy - pulay_metric)
}

fn gxtb_qvszp_effective_charge_lagrangian_adjoint(
    mol: &Structure,
    model: &GxtbModel,
    components: &GxtbPreparedPreScfComponents,
    spin_inputs: &HamiltonianSpinInputs<'_>,
    qvszp_cn: &[Real],
    qvszp_charges: &[Real],
    eeqbc_charges: &[Real],
) -> Result<(Array1<Real>, Array1<Real>)> {
    let state = model.pre_scf_state(
        components.state.positions(),
        components.state.translations(),
        GxtbCoordinationNumberInput {
            eeqbc: components.state.coordination_numbers().eeqbc(),
            qvszp: qvszp_cn,
            internal: components.state.coordination_numbers().internal(),
            d4s_rev: components.state.coordination_numbers().d4s_rev(),
        },
        qvszp_charges,
        eeqbc_charges,
    )?;

    let table = gxtb_qvszp_basis_table();
    let qeff = state.qvszp_effective_charges();
    let h0_qeff = state.h0_qvszp_effective_charges();
    let acp_basis = table.gxtb_descriptor_basis_set(mol, qeff)?;
    let h0_basis = table.gxtb_h0_basis_set(mol, h0_qeff)?;
    let integrals = build_integral_bundle_for_structure(&h0_basis, mol)?;
    let overlap = integrals.overlap.clone();
    let one_electron = model
        .one_electron_hamiltonian_from_pre_scf_state_with_acp_basis_and_translations(
            mol,
            &h0_basis,
            integrals.clone(),
            &acp_basis,
            &state,
            state.translations(),
        )?;

    let density_channels = gxtb_spin_density_channels_from_hamiltonian_inputs(spin_inputs);
    let charge_density = materialize_hamiltonian_matrix_input(spin_inputs.charge_density);
    let magnet_density = spin_inputs
        .magnet_density
        .map(materialize_hamiltonian_matrix_input);
    let dim = one_electron.hamiltonian.dim();
    if overlap.dim() != dim || charge_density.dim() != dim || spin_inputs.charge_xmat.dim() != dim {
        return Err(Error::InvalidInput(format!(
            "q-vSZP analytical adjoint dimensions mismatch: H={:?}, S={:?}, P={:?}, W={:?}",
            dim,
            overlap.dim(),
            charge_density.dim(),
            spin_inputs.charge_xmat.dim()
        )));
    }

    let wfn = model.fixed_density_wavefunction_from_density_channels(
        mol,
        &h0_basis,
        &integrals,
        &density_channels,
    )?;
    let component_set = model
        .fixed_density_electronic_component_set_from_wavefunction_pre_scf_state_with_aes_component_path(
            mol,
            &h0_basis,
            &integrals,
            &state,
            &one_electron,
            &wfn,
            false,
        )?;

    let normal_derivative_cgtos = qvszp_descriptor_derivative_cgtos(mol, qeff, false)?;
    let h0_derivative_cgtos = qvszp_descriptor_derivative_cgtos(mol, h0_qeff, true)?;
    let mut qeff_adjoint = Array1::<Real>::zeros(mol.natoms);
    let mut h0_qeff_adjoint = Array1::<Real>::zeros(mol.natoms);

    let acp_model = AcpModel::new(AcpParameters::from_gxtb_tables())?;
    let acp_source =
        acp_model.projector_source(mol, &acp_basis, state.coordination_numbers().internal())?;
    for atom in 0..mol.natoms {
        let d_overlap = acp_model.overlap_matrix_basis_derivative_for_atom(
            mol,
            &acp_basis,
            state.coordination_numbers().internal(),
            atom,
            &normal_derivative_cgtos[atom],
        )?;
        qeff_adjoint[atom] = acp_directional_energy_from_overlap_derivative(
            &acp_source.overlap,
            &d_overlap,
            &acp_source.weights,
            &charge_density,
        )?;
    }

    let h0 = CoreHamiltonian::new_gxtb(mol, &h0_basis)?;
    let shell_selfenergy = gxtb_h0_shell_selfenergy_from_internal_cn(&h0, &h0_basis, mol, &state)?;
    let scalar_components: [(&str, &GxtbFixedDensityAoComponent); 5] = [
        ("E1", &component_set.e1),
        ("E2", &component_set.e2),
        ("E3", &component_set.e3),
        ("E4", &component_set.e4),
        ("EAES", &component_set.eaes),
    ];

    for atom in 0..mol.natoms {
        let derivative_integrals =
            qvszp_basis_derivative_integrals_for_atom(mol, &h0_basis, &h0_derivative_cgtos, atom)?;
        let d_h0 = gxtb_h0_qvszp_basis_derivative_hamiltonian(
            &h0,
            mol,
            &h0_basis,
            &shell_selfenergy,
            atom,
            &h0_derivative_cgtos,
        )?;

        let h0_term = trace_matrix_product(&charge_density, &d_h0, "q-vSZP dH0/dqeff")?;
        let pulay_term = trace_matrix_input_product(
            spin_inputs.charge_xmat,
            &derivative_integrals.overlap,
            "q-vSZP Pulay dS/dqeff",
        )?;
        let mut value = h0_term - pulay_term;
        if std::env::var_os("TB_DEBUG_QVSZP_ADJOINT").is_some() {
            eprintln!(
                "DBG_QVSZP_ADJOINT_TERMS atom={atom} h0={:.16e} pulay={:.16e} start={:.16e}",
                h0_term, pulay_term, value
            );
        }

        for (label, component) in scalar_components {
            let d_fock = component_directional_fock_from_integral_derivative(
                mol,
                &h0_basis,
                &derivative_integrals,
                component,
            );
            let term = trace_matrix_product(
                &charge_density,
                &d_fock,
                &format!("q-vSZP {label} source derivative"),
            )?;
            value += term;
            if std::env::var_os("TB_DEBUG_QVSZP_ADJOINT").is_some() {
                eprintln!(
                    "DBG_QVSZP_ADJOINT_TERMS atom={atom} label={label} term={:.16e} accum={:.16e}",
                    term, value
                );
            }
        }

        if let Some(magnet_density) = magnet_density.as_ref() {
            let d_spin_fock = component_directional_fock_from_integral_derivative(
                mol,
                &h0_basis,
                &derivative_integrals,
                &component_set.espin,
            );
            let term = trace_matrix_product(
                magnet_density,
                &d_spin_fock,
                "q-vSZP spin source derivative",
            )?;
            value += term;
            if std::env::var_os("TB_DEBUG_QVSZP_ADJOINT").is_some() {
                eprintln!(
                    "DBG_QVSZP_ADJOINT_TERMS atom={atom} label=spin term={:.16e} accum={:.16e}",
                    term, value
                );
            }
        }

        if let Some(shell_charges) = wfn.qsh.first() {
            let mut exchange =
                GxtbMfxOfxDenseFock::from_gxtb_tables_with_gxtb_defaults(mol, &h0_basis)?;
            let term = exchange.overlap_directional_derivative_for_density_with_shell_charges(
                mol,
                &h0_basis,
                &overlap,
                &density_channels,
                wfn.nspin,
                Some(shell_charges.view()),
                &derivative_integrals.overlap,
            )?;
            value += term;
            if std::env::var_os("TB_DEBUG_QVSZP_ADJOINT").is_some() {
                eprintln!(
                    "DBG_QVSZP_ADJOINT_TERMS atom={atom} label=exchange term={:.16e} accum={:.16e}",
                    term, value
                );
            }
        }

        h0_qeff_adjoint[atom] = value;
    }

    Ok((qeff_adjoint, h0_qeff_adjoint))
}

#[cfg(test)]
#[allow(dead_code)]
fn gxtb_qvszp_effective_charge_lagrangian_adjoint_finite_difference_reference(
    mol: &Structure,
    model: &GxtbModel,
    components: &GxtbPreparedPreScfComponents,
    spin_inputs: &HamiltonianSpinInputs<'_>,
    qvszp_cn: &[Real],
    qvszp_charges: &[Real],
    eeqbc_charges: &[Real],
) -> Result<(Array1<Real>, Array1<Real>)> {
    const STEP: Real = 1.0e-5;

    let state = model.pre_scf_state(
        components.state.positions(),
        components.state.translations(),
        GxtbCoordinationNumberInput {
            eeqbc: components.state.coordination_numbers().eeqbc(),
            qvszp: qvszp_cn,
            internal: components.state.coordination_numbers().internal(),
            d4s_rev: components.state.coordination_numbers().d4s_rev(),
        },
        qvszp_charges,
        eeqbc_charges,
    )?;
    let mut qeff = state.qvszp_effective_charges().to_vec();
    let mut h0_qeff = state.h0_qvszp_effective_charges().to_vec();
    let mut qeff_adjoint = Array1::<Real>::zeros(mol.natoms);
    let mut h0_qeff_adjoint = Array1::<Real>::zeros(mol.natoms);

    for atom in 0..mol.natoms {
        let saved = qeff[atom];
        qeff[atom] = saved + STEP;
        let plus = gxtb_qvszp_total_electronic_lagrangian_scalar_from_effective_charges(
            mol,
            model,
            components,
            spin_inputs,
            qvszp_cn,
            qvszp_charges,
            eeqbc_charges,
            &qeff,
            &h0_qeff,
        )?;
        qeff[atom] = saved - STEP;
        let minus = gxtb_qvszp_total_electronic_lagrangian_scalar_from_effective_charges(
            mol,
            model,
            components,
            spin_inputs,
            qvszp_cn,
            qvszp_charges,
            eeqbc_charges,
            &qeff,
            &h0_qeff,
        )?;
        qeff[atom] = saved;
        qeff_adjoint[atom] = (plus - minus) / (2.0 * STEP);

        let saved_h0 = h0_qeff[atom];
        h0_qeff[atom] = saved_h0 + STEP;
        let plus_h0 = gxtb_qvszp_total_electronic_lagrangian_scalar_from_effective_charges(
            mol,
            model,
            components,
            spin_inputs,
            qvszp_cn,
            qvszp_charges,
            eeqbc_charges,
            &qeff,
            &h0_qeff,
        )?;
        h0_qeff[atom] = saved_h0 - STEP;
        let minus_h0 = gxtb_qvszp_total_electronic_lagrangian_scalar_from_effective_charges(
            mol,
            model,
            components,
            spin_inputs,
            qvszp_cn,
            qvszp_charges,
            eeqbc_charges,
            &qeff,
            &h0_qeff,
        )?;
        h0_qeff[atom] = saved_h0;
        h0_qeff_adjoint[atom] = (plus_h0 - minus_h0) / (2.0 * STEP);
    }

    Ok((qeff_adjoint, h0_qeff_adjoint))
}

#[cfg(test)]
fn gxtb_qvszp_basis_response_descriptors_for_structure(
    structure: &Structure,
    model: &GxtbModel,
    translations: ArrayView2<'_, Real>,
) -> Result<(Array1<Real>, Array1<Real>)> {
    let (qvszp_cn, _, _) = qvszp_coordination_numbers_with_derivatives(structure, translations)?;
    let positions = model.positions_from_structure(structure)?;
    let mut cache = GxtbModelCache::new(structure.natoms);
    model.solve_eeqbc2025_for_structure(
        structure,
        GxtbPrescfInput {
            positions: positions.view(),
            translations,
            external_potential: None,
            total_charge: structure.total_charge,
        },
        &mut cache,
    )?;
    Ok((qvszp_cn, cache.eeqbc2025.charges.clone()))
}

#[cfg(test)]
fn gxtb_qvszp_descriptor_lagrangian_scalar_for_structure(
    source_structure: &Structure,
    reference_mol: &Structure,
    model: &GxtbModel,
    components: &GxtbPreparedPreScfComponents,
    spin_inputs: &HamiltonianSpinInputs<'_>,
) -> Result<Real> {
    let (qvszp_cn, eeqbc_charges) = gxtb_qvszp_basis_response_descriptors_for_structure(
        source_structure,
        model,
        components.state.translations(),
    )?;
    let qvszp_cn_slice = qvszp_cn.as_slice().ok_or_else(|| {
        Error::InvalidInput("q-vSZP response CN descriptor array is not contiguous".to_string())
    })?;
    let eeqbc_charges_slice = eeqbc_charges.as_slice().ok_or_else(|| {
        Error::InvalidInput("q-vSZP response charge descriptor array is not contiguous".to_string())
    })?;

    gxtb_qvszp_total_electronic_lagrangian_scalar(
        reference_mol,
        model,
        components,
        spin_inputs,
        qvszp_cn_slice,
        eeqbc_charges_slice,
        eeqbc_charges_slice,
    )
}

fn add_gxtb_qvszp_basis_response_gradient_sigma(
    mol: &Structure,
    model: &GxtbModel,
    components: &GxtbPreparedPreScfComponents,
    spin_inputs: &HamiltonianSpinInputs<'_>,
    gradient: &mut Array2<Real>,
    sigma: &mut Array2<Real>,
) -> Result<()> {
    if mol.natoms == 0 {
        return Ok(());
    }
    if mol.periodic != mctc::io::PeriodicBoundary::None {
        return Err(Error::InvalidInput(
            "g-xTB q-vSZP/EEQBC basis-response gradients are recovered for finite molecules only"
                .to_string(),
        ));
    }

    let positions = model.positions_from_structure(mol)?;
    let mut eeqbc_cache = model.eeqbc2025().new_cache();
    let eeqbc_response = model.eeqbc2025().solve_charges_with_derivatives(
        Eeqbc2025SolveInput {
            positions: positions.view(),
            translations: components.state.translations(),
            external_potential: None,
            total_charge: mol.total_charge,
        },
        model.eeqbc2025_parameters(),
        &mut eeqbc_cache,
    )?;
    let (qvszp_cn, qvszp_dcndr, qvszp_dcnd_l) =
        qvszp_coordination_numbers_with_derivatives(mol, components.state.translations())?;
    let qvszp_cn_slice = qvszp_cn.as_slice().ok_or_else(|| {
        Error::InvalidInput("q-vSZP response CN descriptor array is not contiguous".to_string())
    })?;
    let eeqbc_charges = eeqbc_response.charges.as_slice().ok_or_else(|| {
        Error::InvalidInput("EEQBC response charge array is not contiguous".to_string())
    })?;

    let (qeff_adjoint, h0_qeff_adjoint) = gxtb_qvszp_effective_charge_lagrangian_adjoint(
        mol,
        model,
        components,
        spin_inputs,
        qvszp_cn_slice,
        eeqbc_charges,
        eeqbc_charges,
    )?;

    add_gxtb_qvszp_eeqbc_basis_response_from_adjoint(
        mol,
        qvszp_cn_slice,
        eeqbc_charges,
        &qvszp_dcndr,
        &qvszp_dcnd_l,
        &eeqbc_response,
        &qeff_adjoint,
        &h0_qeff_adjoint,
        gradient,
        sigma,
    )
}

fn add_gxtb_qvszp_eeqbc_basis_response_from_adjoint(
    mol: &Structure,
    qvszp_cn: &[Real],
    eeqbc_charges: &[Real],
    qvszp_dcndr: &Array3<Real>,
    qvszp_dcnd_l: &Array3<Real>,
    eeqbc_response: &Eeqbc2025ChargeDerivatives,
    qeff_adjoint: &Array1<Real>,
    h0_qeff_adjoint: &Array1<Real>,
    gradient: &mut Array2<Real>,
    sigma: &mut Array2<Real>,
) -> Result<()> {
    let normal_parameters = gxtb_qvszp_effective_charge_parameters();
    if normal_parameters.len() < 103 {
        return Err(Error::InvalidInput(
            "g-xTB q-vSZP parameter tables are unexpectedly short".to_string(),
        ));
    }

    for atom in 0..mol.natoms {
        let atomic_number = mol.elements[atom].atomic_number() as usize;
        if atomic_number == 0 || atomic_number > normal_parameters.len() {
            return Err(Error::InvalidInput(format!(
                "q-vSZP basis response does not cover atom {atom} with atomic number {atomic_number}"
            )));
        }
        let normal_deriv = qvszp_effective_charge_derivatives(
            eeqbc_charges[atom],
            qvszp_cn[atom],
            eeqbc_charges[atom],
            normal_parameters[atomic_number - 1],
        )?;
        let h0_parameters = gxtb_h0_qvszp_effective_charge_parameters(
            atomic_number,
            normal_parameters[atomic_number - 1],
        )?;
        let h0_deriv = qvszp_effective_charge_derivatives(
            eeqbc_charges[atom],
            qvszp_cn[atom],
            eeqbc_charges[atom],
            h0_parameters,
        )?;
        let normal_charge_weight = normal_deriv.charge + normal_deriv.eeqbc_charge;
        let h0_charge_weight = h0_deriv.charge + h0_deriv.eeqbc_charge;

        for moved_atom in 0..mol.natoms {
            for cart in 0..3 {
                let dq = eeqbc_response.dqdr[[cart, moved_atom, atom]];
                let dcn = qvszp_dcndr[[cart, moved_atom, atom]];
                gradient[[moved_atom, cart]] += qeff_adjoint[atom]
                    * (normal_charge_weight * dq + normal_deriv.coordination_number * dcn)
                    + h0_qeff_adjoint[atom]
                        * (h0_charge_weight * dq + h0_deriv.coordination_number * dcn);
            }
        }

        for row in 0..3 {
            for col in 0..3 {
                let dq = eeqbc_response.dqd_l[[row, col, atom]];
                let dcn = qvszp_dcnd_l[[row, col, atom]];
                sigma[[row, col]] += qeff_adjoint[atom]
                    * (normal_charge_weight * dq + normal_deriv.coordination_number * dcn)
                    + h0_qeff_adjoint[atom]
                        * (h0_charge_weight * dq + h0_deriv.coordination_number * dcn);
            }
        }
    }

    Ok(())
}

#[cfg(test)]
fn add_gxtb_qvszp_basis_response_gradient_sigma_finite_difference_reference(
    mol: &Structure,
    model: &GxtbModel,
    components: &GxtbPreparedPreScfComponents,
    spin_inputs: &HamiltonianSpinInputs<'_>,
    gradient: &mut Array2<Real>,
    sigma: &mut Array2<Real>,
) -> Result<()> {
    const STEP: Real = 1.0e-5;

    for atom in 0..mol.natoms {
        for cart in 0..3 {
            let mut plus = mol.clone();
            let mut minus = mol.clone();
            plus.positions[atom][cart] += STEP;
            minus.positions[atom][cart] -= STEP;

            let e_plus = gxtb_qvszp_descriptor_lagrangian_scalar_for_structure(
                &plus,
                mol,
                model,
                components,
                spin_inputs,
            )?;
            let e_minus = gxtb_qvszp_descriptor_lagrangian_scalar_for_structure(
                &minus,
                mol,
                model,
                components,
                spin_inputs,
            )?;
            gradient[[atom, cart]] += (e_plus - e_minus) / (2.0 * STEP);
        }
    }

    for row in 0..3 {
        for col in 0..3 {
            let mut plus = mol.clone();
            let mut minus = mol.clone();
            for atom in 0..mol.natoms {
                let displacement = STEP * mol.positions[atom][col];
                plus.positions[atom][row] += displacement;
                minus.positions[atom][row] -= displacement;
            }

            let e_plus = gxtb_qvszp_descriptor_lagrangian_scalar_for_structure(
                &plus,
                mol,
                model,
                components,
                spin_inputs,
            )?;
            let e_minus = gxtb_qvszp_descriptor_lagrangian_scalar_for_structure(
                &minus,
                mol,
                model,
                components,
                spin_inputs,
            )?;
            sigma[[row, col]] += (e_plus - e_minus) / (2.0 * STEP);
        }
    }

    Ok(())
}

fn apply_cn_chain_rule(
    gradient: &mut Array2<Real>,
    sigma: &mut Array2<Real>,
    coord: &CoordinationDerivatives,
    d_edcn: &Array1<Real>,
) {
    let nat = d_edcn.len();
    for iat in 0..gradient.nrows().min(coord.dcndr.dim().1) {
        for jat in 0..nat.min(coord.dcndr.dim().2) {
            for cart in 0..3 {
                gradient[[iat, cart]] += coord.dcndr[[cart, iat, jat]] * d_edcn[jat];
            }
        }
    }

    for iat in 0..nat.min(coord.dcnd_l.dim().2) {
        for row in 0..3 {
            for col in 0..3 {
                sigma[[row, col]] += coord.dcnd_l[[row, col, iat]] * d_edcn[iat];
            }
        }
    }
}

fn final_derivative_debug_enabled() -> bool {
    std::env::var("TB_DEBUG_FINAL_DERIVS").is_ok()
}

fn final_derivative_full_debug_enabled() -> bool {
    std::env::var("TB_DEBUG_FINAL_DERIVS_FULL").is_ok()
}

fn h0_density_debug_enabled() -> bool {
    std::env::var("TB_DEBUG_H0_DENSITY").is_ok()
}

fn fro_norm(matrix: &Array2<Real>) -> Real {
    matrix.iter().map(|v| v * v).sum::<Real>().sqrt()
}

fn debug_print_gradient_snapshot(label: &str, gradient: &Array2<Real>) {
    if !final_derivative_debug_enabled() {
        return;
    }
    let g11 = gradient.get((0, 0)).copied().unwrap_or(0.0);
    let g12 = gradient.get((0, 1)).copied().unwrap_or(0.0);
    let g13 = gradient.get((0, 2)).copied().unwrap_or(0.0);
    eprintln!(
        "DBG_FINAL_GRAD label={} fro={:.16e} g11={:.16e} g12={:.16e} g13={:.16e}",
        label,
        fro_norm(gradient),
        g11,
        g12,
        g13
    );
    if final_derivative_full_debug_enabled() {
        for i in 0..gradient.nrows() {
            let mut line = format!(
                "DBG_FINAL_GRAD_ROW label={} i={} ncol={}",
                label,
                i,
                gradient.ncols()
            );
            for j in 0..gradient.ncols() {
                line.push_str(&format!(" g{}={:.16e}", j, gradient[[i, j]]));
            }
            eprintln!("{line}");
        }
    }
}

fn debug_print_sigma_snapshot(label: &str, sigma: &Array2<Real>) {
    if !final_derivative_debug_enabled() {
        return;
    }
    let s11 = sigma.get((0, 0)).copied().unwrap_or(0.0);
    let s12 = sigma.get((0, 1)).copied().unwrap_or(0.0);
    let s13 = sigma.get((0, 2)).copied().unwrap_or(0.0);
    eprintln!(
        "DBG_FINAL_SIGMA label={} fro={:.16e} s11={:.16e} s12={:.16e} s13={:.16e}",
        label,
        fro_norm(sigma),
        s11,
        s12,
        s13
    );
    if final_derivative_full_debug_enabled() {
        for i in 0..sigma.nrows() {
            let mut line = format!(
                "DBG_FINAL_SIGMA_ROW label={} i={} ncol={}",
                label,
                i,
                sigma.ncols()
            );
            for j in 0..sigma.ncols() {
                line.push_str(&format!(" s{}={:.16e}", j, sigma[[i, j]]));
            }
            eprintln!("{line}");
        }
    }
}

fn debug_print_h0_density_inputs_if_requested(
    spin_inputs: &HamiltonianSpinInputs<'_>,
    potential: &FinalizedScfPotential<'_>,
) {
    if !h0_density_debug_enabled() {
        return;
    }

    let (rows, cols) = spin_inputs.charge_density.dim();
    let mut density_norm_sq = 0.0;
    let mut xmat_norm_sq = 0.0;
    for row in 0..rows {
        for col in 0..cols {
            let p = spin_inputs.charge_density.value(row, col);
            let x = spin_inputs.charge_xmat.value(row, col);
            density_norm_sq += p * p;
            xmat_norm_sq += x * x;
        }
    }
    let density_norm = density_norm_sq.sqrt();
    let xmat_norm = xmat_norm_sq.sqrt();
    let p11 = if rows > 0 && cols > 0 {
        spin_inputs.charge_density.value(0, 0)
    } else {
        0.0
    };
    let p21 = if rows > 1 && cols > 0 {
        spin_inputs.charge_density.value(1, 0)
    } else {
        0.0
    };
    let x11 = if rows > 0 && cols > 0 {
        spin_inputs.charge_xmat.value(0, 0)
    } else {
        0.0
    };
    let x21 = if rows > 1 && cols > 0 {
        spin_inputs.charge_xmat.value(1, 0)
    } else {
        0.0
    };
    let vao_norm = potential.vao.iter().map(|v| v * v).sum::<Real>().sqrt();
    let vdp_norm = potential.vdp.iter().map(|v| v * v).sum::<Real>().sqrt();
    let vqp_norm = potential.vqp.iter().map(|v| v * v).sum::<Real>().sqrt();
    let vao1 = potential.vao.get((0, 0)).copied().unwrap_or(0.0);
    let vao2 = potential.vao.get((1, 0)).copied().unwrap_or(0.0);
    let vdp1 = potential.vdp.get((0, 0, 0)).copied().unwrap_or(0.0);
    let vqp1 = potential.vqp.get((0, 0, 0)).copied().unwrap_or(0.0);

    eprintln!(
        "DBG_H0_DENSITY pmat_norm={:.16e} p11={:.16e} p21={:.16e} xmat_norm={:.16e} x11={:.16e} x21={:.16e} vao_norm={:.16e} vao1={:.16e} vao2={:.16e} vdp_norm={:.16e} vdp1={:.16e} vqp_norm={:.16e} vqp1={:.16e}",
        density_norm, p11, p21, xmat_norm, x11, x21, vao_norm, vao1, vao2, vdp_norm, vdp1, vqp_norm, vqp1
    );
}

#[cfg(test)]
mod runtime_guard_tests {
    use super::*;
    use crate::localization::{ShellLocalizationU, ShellLocalizationUTerm};
    use mctc::io::Element;
    use nalgebra::Point3;

    #[test]
    fn test_final_derivatives_use_runtime_coulomb_hook() {
        let bohr = 1.8897259886;
        let structure = Structure::new(
            vec![
                Element::from_symbol("H").unwrap(),
                Element::from_symbol("H").unwrap(),
            ],
            vec![
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(0.74 * bohr, 0.0, 0.0),
            ],
        )
        .unwrap();
        let calc = XtbCalculator::new_gfn2(&structure).unwrap();
        let mut wfn = Wavefunction::new(&calc.basis, &structure).unwrap();
        wfn.qat[0] = ndarray::arr1(&[1.0, -1.0]);
        wfn.density[0][[0, 0]] = 1.0;

        let potential = zero_final_potential(&structure, &calc, &wfn).unwrap();
        let mut runtime = build_singlepoint_runtime(
            &structure,
            &calc,
            true,
            AccuracySettings::default().integral_cutoff,
        )
        .unwrap();
        assert!(
            runtime.derivative_context.is_none(),
            "H0 derivative context should be built lazily after SCF scratch is released"
        );
        let derivs = compute_final_derivatives(
            &structure,
            &calc,
            &wfn,
            H0FinalPotentialRef::Owned(&potential),
            &AccuracySettings::default(),
            &mut runtime,
        )
        .unwrap();
        assert_eq!(derivs.gradient.shape(), &[2, 3]);
        assert!(derivs.gradient.iter().any(|v| v.abs() > 1.0e-12));
        assert!(runtime.derivative_context.is_some());
    }

    #[test]
    fn test_stress_returns_tensor_from_runtime_hooks() {
        let bohr = 1.8897259886;
        let structure = Structure::new(
            vec![
                Element::from_symbol("H").unwrap(),
                Element::from_symbol("H").unwrap(),
            ],
            vec![
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(0.74 * bohr, 0.0, 0.0),
            ],
        )
        .unwrap();
        let calc = XtbCalculator::new_gfn2(&structure).unwrap();
        let mut wfn = Wavefunction::new(&calc.basis, &structure).unwrap();
        wfn.qat[0] = ndarray::arr1(&[1.0, -1.0]);

        let stress = compute_stress(&structure, &calc, &wfn).unwrap();
        assert_eq!(stress.shape(), &[3, 3]);
        assert!(stress.iter().all(|v| v.is_finite()));
        assert!(stress.iter().any(|v| v.abs() > 1.0e-12));
    }

    #[test]
    fn test_build_h0_derivative_inputs_factorizes_uhf_spin_views() {
        let structure = Structure::new(
            vec![
                Element::from_symbol("H").unwrap(),
                Element::from_symbol("H").unwrap(),
            ],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.0, 0.0, 0.0)],
        )
        .unwrap();
        let calc = XtbCalculator::new_gfn2(&structure).unwrap();
        let mut wfn = Wavefunction::new(&calc.basis, &structure).unwrap();
        wfn.nuhf = 0.0;
        wfn.initialize_occupation(structure.nelectrons(), 2);
        wfn.density[0][[0, 0]] = 1.5;
        wfn.density[1][[0, 0]] = 0.5;
        wfn.coeff[0][[0, 0]] = 1.0;
        wfn.coeff[1][[0, 0]] = 1.0;
        wfn.focc[0][0] = 3.0;
        wfn.focc[1][0] = 1.0;
        wfn.emo[0][0] = 1.0;
        wfn.emo[1][0] = 1.0;
        wfn.update_energy_weighted_density();

        let potential = zero_final_potential(&structure, &calc, &wfn).unwrap();
        let mut scratch = FinalDerivativeScratch::default();
        let inputs = build_h0_derivative_inputs(
            &calc.basis,
            &wfn,
            H0FinalPotentialRef::Owned(&potential),
            &mut scratch,
        );

        let charge_density_00 = inputs.spin_inputs.charge_density.value(0, 0);
        let magnet_density_00 = inputs
            .spin_inputs
            .magnet_density
            .expect("uhf magnet density")
            .value(0, 0);
        let charge_xmat_00 = inputs.spin_inputs.charge_xmat.value(0, 0);
        assert_eq!(inputs.potential.nspin, 2);
        drop(inputs);

        assert!((charge_density_00 - 2.0).abs() < 1.0e-12);
        assert!((magnet_density_00 - 1.0).abs() < 1.0e-12);
        assert!((charge_xmat_00 - 4.0).abs() < 1.0e-12);
        assert_eq!(scratch.charge_density.dim(), (0, 0));
        assert_eq!(scratch.magnet_density.dim(), (0, 0));
        assert_eq!(scratch.charge_xmat.dim(), (0, 0));
    }

    #[test]
    fn test_energy_only_singlepoint_leaves_xmat_zeroed() {
        let bohr = 1.8897259886;
        let structure = Structure::new(
            vec![
                Element::from_symbol("H").unwrap(),
                Element::from_symbol("H").unwrap(),
            ],
            vec![
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(0.74 * bohr, 0.0, 0.0),
            ],
        )
        .unwrap();
        let calc = XtbCalculator::new_gfn2(&structure).unwrap();
        let mut wfn = Wavefunction::new(&calc.basis, &structure).unwrap();

        let result = xtb_singlepoint(
            &structure,
            &calc,
            &mut wfn,
            AccuracySettings {
                compute_gradient: false,
                ..AccuracySettings::default()
            },
        )
        .unwrap();

        assert!(result.energy.is_finite());
        assert_eq!(result.energies.len(), 0);
        assert!(wfn
            .xmat
            .iter()
            .all(|x| x.iter().all(|&v| v.abs() < 1.0e-12)));

        let mut atomwise_wfn = Wavefunction::new(&calc.basis, &structure).unwrap();
        let atomwise = xtb_singlepoint(
            &structure,
            &calc,
            &mut atomwise_wfn,
            AccuracySettings {
                compute_gradient: false,
                atom_energy_mode: AtomEnergyMode::Atomwise,
                ..AccuracySettings::default()
            },
        )
        .unwrap();

        assert_eq!(atomwise.energies.len(), structure.natoms);
        assert!(atomwise.energies.iter().all(|value| value.is_finite()));
    }

    #[test]
    fn test_gxtb_qvszp_eeqbc_basis_response_chain_matches_descriptor_central_difference() {
        let bohr = 1.8897259886;
        let structure = Structure::new(
            vec![
                Element::from_symbol("O").unwrap(),
                Element::from_symbol("H").unwrap(),
                Element::from_symbol("H").unwrap(),
            ],
            vec![
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(0.9572 * bohr, 0.0, 0.0),
                Point3::new(-0.2399872 * bohr, 0.927297 * bohr, 0.0),
            ],
        )
        .unwrap();
        let model = GxtbModel::from_gxtb_tables(&structure).unwrap();
        let components = model
            .prepare_finite_pre_scf_components_with_gxtb_defaults(&structure, 0.0)
            .unwrap();

        let dim = components.h0_basis.nao();
        let mut density = Array2::<Real>::zeros((dim, dim));
        let mut xmat = Array2::<Real>::zeros((dim, dim));
        for idx in 0..dim {
            density[[idx, idx]] = if idx % 2 == 0 { 0.45 } else { 0.18 };
            xmat[[idx, idx]] = 0.01 * (idx as Real + 1.0);
        }
        if dim > 1 {
            density[[0, 1]] = 0.02;
            density[[1, 0]] = 0.02;
            xmat[[0, 1]] = -0.005;
            xmat[[1, 0]] = -0.005;
        }
        let spin_inputs = HamiltonianSpinInputs::restricted(&density, &xmat);
        let mut chain_gradient = Array2::<Real>::zeros((structure.natoms, 3));
        let mut chain_sigma = Array2::<Real>::zeros((3, 3));
        add_gxtb_qvszp_basis_response_gradient_sigma(
            &structure,
            &model,
            &components,
            &spin_inputs,
            &mut chain_gradient,
            &mut chain_sigma,
        )
        .unwrap();

        let mut fd_gradient = Array2::<Real>::zeros((structure.natoms, 3));
        let mut fd_sigma = Array2::<Real>::zeros((3, 3));
        add_gxtb_qvszp_basis_response_gradient_sigma_finite_difference_reference(
            &structure,
            &model,
            &components,
            &spin_inputs,
            &mut fd_gradient,
            &mut fd_sigma,
        )
        .unwrap();

        for atom in 0..structure.natoms {
            for cart in 0..3 {
                let analytic = chain_gradient[[atom, cart]];
                let numerical = fd_gradient[[atom, cart]];
                assert!(
                    (analytic - numerical).abs() < 3.0e-4,
                    "q-vSZP/EEQBC basis-response gradient mismatch atom={atom} cart={cart}: analytic={analytic:.16e} numerical={numerical:.16e}"
                );
            }
        }
        for row in 0..3 {
            for col in 0..3 {
                let analytic = chain_sigma[[row, col]];
                let numerical = fd_sigma[[row, col]];
                assert!(
                    (analytic - numerical).abs() < 3.0e-4,
                    "q-vSZP/EEQBC basis-response sigma mismatch row={row} col={col}: analytic={analytic:.16e} numerical={numerical:.16e}"
                );
            }
        }
    }

    #[test]
    fn test_gxtb_qvszp_analytic_adjoint_matches_descriptor_fd_and_reports_timing() {
        let bohr = 1.8897259886;
        let mut elements = Vec::new();
        let mut positions = Vec::new();
        for (shift_x, shift_y) in [
            (0.0, 0.0),
            (3.1 * bohr, 0.35 * bohr),
            (-2.7 * bohr, 2.5 * bohr),
        ] {
            elements.push(Element::from_symbol("O").unwrap());
            elements.push(Element::from_symbol("H").unwrap());
            elements.push(Element::from_symbol("H").unwrap());
            positions.push(Point3::new(shift_x, shift_y, 0.0));
            positions.push(Point3::new(shift_x + 0.9572 * bohr, shift_y, 0.0));
            positions.push(Point3::new(
                shift_x - 0.2399872 * bohr,
                shift_y + 0.927297 * bohr,
                0.0,
            ));
        }
        let structure = Structure::new(elements, positions).unwrap();
        let model = GxtbModel::from_gxtb_tables(&structure).unwrap();
        let components = model
            .prepare_finite_pre_scf_components_with_gxtb_defaults(&structure, 0.0)
            .unwrap();

        let dim = components.h0_basis.nao();
        let mut density = Array2::<Real>::zeros((dim, dim));
        let mut xmat = Array2::<Real>::zeros((dim, dim));
        for idx in 0..dim {
            density[[idx, idx]] = if idx % 2 == 0 { 0.45 } else { 0.18 };
            xmat[[idx, idx]] = 0.01 * (idx as Real + 1.0);
        }
        if dim > 1 {
            density[[0, 1]] = 0.02;
            density[[1, 0]] = 0.02;
            xmat[[0, 1]] = -0.005;
            xmat[[1, 0]] = -0.005;
        }
        let spin_inputs = HamiltonianSpinInputs::restricted(&density, &xmat);

        let analytic_started = Instant::now();
        let (qeff_adj, h0_qeff_adj) = gxtb_qvszp_effective_charge_lagrangian_adjoint(
            &structure,
            &model,
            &components,
            &spin_inputs,
            components.state.coordination_numbers().qvszp(),
            components.state.eeqbc_charges(),
            components.state.eeqbc_charges(),
        )
        .unwrap();
        let analytic_time = analytic_started.elapsed();

        let fd_started = Instant::now();
        let (qeff_fd, h0_qeff_fd) =
            gxtb_qvszp_effective_charge_lagrangian_adjoint_finite_difference_reference(
                &structure,
                &model,
                &components,
                &spin_inputs,
                components.state.coordination_numbers().qvszp(),
                components.state.eeqbc_charges(),
                components.state.eeqbc_charges(),
            )
            .unwrap();
        let fd_time = fd_started.elapsed();

        let mut max_error: Real = 0.0;
        let mut max_qeff_error: Real = 0.0;
        let mut max_h0_qeff_error: Real = 0.0;
        for atom in 0..structure.natoms {
            let qeff_error = (qeff_adj[atom] - qeff_fd[atom]).abs();
            let h0_qeff_error = (h0_qeff_adj[atom] - h0_qeff_fd[atom]).abs();
            if std::env::var_os("TB_DEBUG_QVSZP_ADJOINT").is_some() {
                eprintln!(
                    "DBG_QVSZP_ADJOINT atom={atom} qeff_adj={:.16e} qeff_fd={:.16e} h0_adj={:.16e} h0_fd={:.16e} h0_err={:.16e}",
                    qeff_adj[atom],
                    qeff_fd[atom],
                    h0_qeff_adj[atom],
                    h0_qeff_fd[atom],
                    h0_qeff_error
                );
            }
            max_qeff_error = max_qeff_error.max(qeff_error);
            max_h0_qeff_error = max_h0_qeff_error.max(h0_qeff_error);
            max_error = max_error.max(qeff_error);
            max_error = max_error.max(h0_qeff_error);
        }
        let analytic_ms = analytic_time.as_secs_f64() * 1.0e3;
        let fd_ms = fd_time.as_secs_f64() * 1.0e3;
        let speedup = if analytic_ms > 0.0 {
            fd_ms / analytic_ms
        } else {
            Real::INFINITY
        };
        eprintln!(
            "MEASURE_GXTB_QVSZP_ADJOINT analytic_ms={analytic_ms:.6} descriptor_fd_ms={fd_ms:.6} speedup={speedup:.3} max_error={max_error:.3e} max_qeff_error={max_qeff_error:.3e} max_h0_qeff_error={max_h0_qeff_error:.3e}"
        );
        assert!(
            max_error < 1.0e-4,
            "q-vSZP analytical qeff adjoint mismatch against descriptor finite difference: max_error={max_error:.16e}"
        );
    }

    fn co_structure(distance_bohr: Real) -> Structure {
        Structure::new(
            vec![
                Element::from_symbol("C").unwrap(),
                Element::from_symbol("O").unwrap(),
            ],
            vec![
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(distance_bohr, 0.0, 0.0),
            ],
        )
        .unwrap()
    }

    fn co_energy_gradient_with_optional_shell_u(
        distance_bohr: Real,
        with_shell_u: bool,
    ) -> (Real, Array2<Real>) {
        let structure = co_structure(distance_bohr);
        let mut calc = XtbCalculator::new_gfn2(&structure).unwrap();
        if with_shell_u {
            let term = ShellLocalizationUTerm::new(8, 1, 0.10, 0.0)
                .unwrap()
                .with_width(0.10)
                .unwrap();
            let interaction = ShellLocalizationU::new(&structure, &calc.basis, vec![term]).unwrap();
            calc = calc.with_interaction(Box::new(interaction));
        }

        let mut wfn = Wavefunction::new(&calc.basis, &structure).unwrap();
        let result = xtb_singlepoint(
            &structure,
            &calc,
            &mut wfn,
            AccuracySettings {
                compute_gradient: true,
                max_iterations: 400,
                energy_threshold: 1.0e-8,
                density_threshold: 1.0e-6,
                ..AccuracySettings::default()
            },
        )
        .unwrap();
        (result.energy, result.gradient.expect("gradient requested"))
    }

    #[test]
    fn shell_localization_u_hamiltonian_gradient_matches_energy_finite_difference() {
        let bohr_per_angstrom = 1.889_725_988_6;
        let distance = 1.15 * bohr_per_angstrom;
        let step = 1.0e-3 * bohr_per_angstrom;

        let (_, gradient_with_u) = co_energy_gradient_with_optional_shell_u(distance, true);
        let (_, gradient_without_u) = co_energy_gradient_with_optional_shell_u(distance, false);

        let (plus_with_u, _) = co_energy_gradient_with_optional_shell_u(distance + step, true);
        let (minus_with_u, _) = co_energy_gradient_with_optional_shell_u(distance - step, true);
        let (plus_without_u, _) = co_energy_gradient_with_optional_shell_u(distance + step, false);
        let (minus_without_u, _) = co_energy_gradient_with_optional_shell_u(distance - step, false);

        let finite_difference =
            ((plus_with_u - plus_without_u) - (minus_with_u - minus_without_u)) / (2.0 * step);
        let analytic = gradient_with_u[[1, 0]] - gradient_without_u[[1, 0]];

        assert!(
            (finite_difference - analytic).abs() < 1.0e-6,
            "Hamiltonian shell-localization U gradient mismatch: finite-difference={finite_difference:.16e}, analytic={analytic:.16e}"
        );
    }

    #[test]
    fn test_singlepoint_records_electronic_temperature_in_wavefunction() {
        let bohr = 1.8897259886;
        let structure = Structure::new(
            vec![
                Element::from_symbol("H").unwrap(),
                Element::from_symbol("H").unwrap(),
            ],
            vec![
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(0.74 * bohr, 0.0, 0.0),
            ],
        )
        .unwrap();
        let calc = XtbCalculator::new_gfn2(&structure).unwrap();
        let mut wfn = Wavefunction::new(&calc.basis, &structure).unwrap();
        let electronic_temperature = 0.0009500425735635351;

        xtb_singlepoint(
            &structure,
            &calc,
            &mut wfn,
            AccuracySettings {
                electronic_temperature,
                ..AccuracySettings::default()
            },
        )
        .unwrap();

        assert!((wfn.kt - electronic_temperature).abs() < 1.0e-15);
    }

    #[test]
    fn test_build_h0_derivative_inputs_zero_expands_lazy_rhf_xmat() {
        let structure = Structure::new(
            vec![
                Element::from_symbol("H").unwrap(),
                Element::from_symbol("H").unwrap(),
            ],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.0, 0.0, 0.0)],
        )
        .unwrap();
        let calc = XtbCalculator::new_gfn2(&structure).unwrap();
        let mut wfn = Wavefunction::new(&calc.basis, &structure).unwrap();
        wfn.initialize_occupation(structure.nelectrons(), 1);
        wfn.density[0][[0, 0]] = 2.0;
        assert_eq!(wfn.xmat[0].dim(), (0, 0));

        let potential = zero_final_potential(&structure, &calc, &wfn).unwrap();
        let mut scratch = FinalDerivativeScratch::default();
        let inputs = build_h0_derivative_inputs(
            &calc.basis,
            &wfn,
            H0FinalPotentialRef::Owned(&potential),
            &mut scratch,
        );

        assert_eq!(
            inputs.spin_inputs.charge_xmat.dim(),
            (calc.basis.nao(), calc.basis.nao())
        );
        let (rows, cols) = inputs.spin_inputs.charge_xmat.dim();
        for row in 0..rows {
            for col in 0..cols {
                assert!(inputs.spin_inputs.charge_xmat.value(row, col).abs() < 1.0e-12);
            }
        }
    }

    #[test]
    fn test_run_scf_exposes_final_potential_channels_for_derivative_inputs() {
        let structure = Structure::new(
            vec![Element::Hydrogen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(0.8, 0.0, 0.0)],
        )
        .unwrap();
        let calc = XtbCalculator::new_gfn2(&structure).unwrap();
        let mut wfn = Wavefunction::new(&calc.basis, &structure).unwrap();
        wfn.initialize_occupation(structure.nelectrons(), 1);
        let mut runtime = build_singlepoint_runtime(
            &structure,
            &calc,
            true,
            AccuracySettings::default().integral_cutoff,
        )
        .unwrap();
        calc.dispersion
            .update(&structure, &mut runtime.dispersion_cache)
            .unwrap();
        calc.interactions
            .update(&structure, &mut runtime.interaction_cache)
            .unwrap();
        let scf_result = run_scf(
            &structure,
            &calc,
            &mut wfn,
            &AccuracySettings::default(),
            &mut runtime,
        )
        .unwrap();

        let mut scratch = FinalDerivativeScratch::default();
        let inputs = build_h0_derivative_inputs(
            &calc.basis,
            &wfn,
            H0FinalPotentialRef::Scratch(&scf_result.final_potential),
            &mut scratch,
        );
        for spin in 0..scf_result.final_potential.nspin {
            for ish in 0..calc.basis.nsh {
                let expected = scf_result.final_potential.vsh[[ish, spin]];
                let iao = calc.basis.iao_sh[ish];
                let nbf = calc.basis.nao_sh[ish];
                for iao_local in 0..nbf {
                    assert!(
                        (inputs.potential.vao[[iao + iao_local, spin]] - expected).abs() < 1.0e-12
                    );
                }
            }
        }
    }

    #[test]
    fn test_build_singlepoint_runtime_keeps_shell_cache_for_energy_only_gfn2() {
        let bohr = 1.8897259886;
        let structure = Structure::new(
            vec![
                Element::from_symbol("H").unwrap(),
                Element::from_symbol("H").unwrap(),
            ],
            vec![
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(0.74 * bohr, 0.0, 0.0),
            ],
        )
        .unwrap();
        let calc = XtbCalculator::new_gfn2(&structure).unwrap();

        let runtime = build_singlepoint_runtime(
            &structure,
            &calc,
            false,
            AccuracySettings::default().integral_cutoff,
        )
        .unwrap();

        assert!(runtime.scf.has_shell_cache());
    }

    #[cfg(test)]
    fn magnetite_fe3o4_pbc_structure() -> mctc::io::Structure {
        let a = 15.8;
        let lattice = mctc::io::Lattice::new(nalgebra::Matrix3::new(
            a, 0.0, 0.0, 0.0, a, 0.0, 0.0, 0.0, a,
        ));
        let mut structure = mctc::io::Structure::new(
            vec![
                mctc::io::Element::Iron,
                mctc::io::Element::Iron,
                mctc::io::Element::Iron,
                mctc::io::Element::Oxygen,
                mctc::io::Element::Oxygen,
                mctc::io::Element::Oxygen,
                mctc::io::Element::Oxygen,
            ],
            vec![
                nalgebra::Point3::new(0.000 * a, 0.000 * a, 0.000 * a),
                nalgebra::Point3::new(0.500 * a, 0.500 * a, 0.500 * a),
                nalgebra::Point3::new(0.250 * a, 0.250 * a, 0.250 * a),
                nalgebra::Point3::new(0.125 * a, 0.125 * a, 0.375 * a),
                nalgebra::Point3::new(0.375 * a, 0.875 * a, 0.125 * a),
                nalgebra::Point3::new(0.875 * a, 0.375 * a, 0.875 * a),
                nalgebra::Point3::new(0.625 * a, 0.625 * a, 0.625 * a),
            ],
        )
        .unwrap();
        structure.lattice = Some(lattice);
        structure.periodic = mctc::io::PeriodicBoundary::Bulk;
        structure.num_unpaired = 4;
        structure
    }

    #[test]
    fn test_build_singlepoint_runtime_prepares_periodic_unrestricted_gxtb() {
        let structure = magnetite_fe3o4_pbc_structure();
        let calc =
            XtbCalculator::gxtb(&structure).expect("build periodic open-shell g-xTB calculator");
        assert!(calc.is_spin_polarized());

        let runtime = build_singlepoint_runtime(&structure, &calc, false, 1.0e-8)
            .expect("prepare periodic unrestricted g-xTB singlepoint runtime");
        let components = runtime
            .scf
            .gxtb_pre_scf_components()
            .expect("runtime should retain periodic g-xTB pre-SCF components");

        assert_eq!(components.state.translations().ncols(), 3);
        assert!(components.state.translations().nrows() > 1);
        assert_eq!(
            components.state.coordination_numbers().internal().len(),
            structure.natoms
        );
        assert!(components
            .state
            .coordination_numbers()
            .internal()
            .iter()
            .all(|value| value.is_finite()));
    }

    #[test]
    fn test_build_singlepoint_runtime_auto_prepares_gxtb_internal_cn() {
        let _env_lock = crate::scf::test_env::gxtb_env_guard();

        use crate::container::InteractionList;
        use crate::coulomb::effective::EffectiveCoulomb;
        use crate::disp::d4::D4Dispersion;
        use crate::repulsion::effective::EffectiveRepulsion;
        use crate::xtb::gxtb::GxtbModel;
        use crate::xtb::h0::CoreHamiltonian;
        use crate::xtb::Gfn1Parameters;

        let structure = Structure::new(
            vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen],
            vec![
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(1.4335500175893154, 0.0, 0.9529586490280941),
                Point3::new(-1.4335500175893154, 0.0, 0.9529586490280941),
            ],
        )
        .unwrap();
        let model = GxtbModel::from_gxtb_tables(&structure).unwrap();
        let components = model
            .prepare_finite_pre_scf_components_with_gxtb_defaults(&structure, 0.0)
            .expect("prepare finite g-xTB components");
        let basis = components.h0_basis.clone();
        let gfn1_params = Gfn1Parameters::default();
        let calc = XtbCalculator {
            method: "g-xTB".to_string(),
            h0: CoreHamiltonian::new_gxtb(&structure, &basis).unwrap(),
            basis,
            coulomb: EffectiveCoulomb::from_gfn1(),
            repulsion: EffectiveRepulsion::from_gfn1_structure(&gfn1_params, &structure),
            dispersion: Box::new(D4Dispersion::from_gfn1(&structure)),
            halogen: None,
            max_iter: 250,
            mixer_damping: 0.4,
            save_integrals: false,
            interactions: InteractionList::new(),
            solvation_model_type: None,
            solvation_model_label: None,
            spin_polarization: None,
        };

        let mut runtime = build_singlepoint_runtime(
            &structure,
            &calc,
            false,
            AccuracySettings::default().integral_cutoff,
        )
        .unwrap();

        let expected_cn = components.state.coordination_numbers().internal();
        let (
            cn,
            _,
            _,
            _,
            geometry,
            shell_cache,
            gxtb_aes,
            shell_tb_runtime,
            gxtb_spin,
            gxtb_pre_scf_components,
            gxtb_model,
            gxtb_model_cache,
            dense_exchange,
            gxtb_dispersion,
            gxtb_dispersion_cache,
        ) = runtime.scf.borrow_parts();
        assert_eq!(
            cn.unwrap(),
            expected_cn,
            "finite g-xTB runtime should own internal coordination numbers"
        );
        let geometry = geometry.expect("finite g-xTB runtime should prepare SCF geometry");
        let acp_max = components
            .one_electron
            .h_acp
            .iter()
            .fold(0.0_f64, |acc, value| acc.max(value.abs()));
        assert!(
            acp_max > 1.0e-12,
            "water fixture must exercise a non-zero ACP contribution"
        );
        for ((row, col), actual) in geometry.h0_matrix.indexed_iter() {
            let expected = components.one_electron.hamiltonian[[row, col]];
            assert!(
                (*actual - expected).abs() <= 1.0e-14,
                "singlepoint g-xTB geometry H0 differs from prepared H_EHT + H_H1_aniso + H_ACP at ({row}, {col}): actual={:.16e}, expected={:.16e}",
                actual,
                expected
            );
        }
        assert!(shell_cache.is_none());
        assert!(gxtb_aes.is_some());
        assert!(shell_tb_runtime.is_some());
        assert!(gxtb_spin.is_some());
        assert!(gxtb_pre_scf_components.is_some());
        assert!(gxtb_model.is_some());
        assert!(gxtb_model_cache.is_some());
        assert!(dense_exchange.is_some());
        assert!(
            gxtb_dispersion.is_some(),
            "recovered binary D4 dispersion should be installed in the default g-xTB SCF hook"
        );
        assert!(gxtb_dispersion_cache.is_some());
    }

    #[test]
    fn test_gxtb_h0_derivative_inputs_use_actual_scf_energy_weighted_density() {
        let structure = Structure::new(
            vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen],
            vec![
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(1.4335500175893154, 0.0, 0.9529586490280941),
                Point3::new(-1.4335500175893154, 0.0, 0.9529586490280941),
            ],
        )
        .unwrap();
        let calc = XtbCalculator::gxtb(&structure).expect("build g-xTB calculator");
        let mut wfn = Wavefunction::new(&calc.basis, &structure).unwrap();
        let mut runtime = build_singlepoint_runtime(
            &structure,
            &calc,
            false,
            AccuracySettings::default().integral_cutoff,
        )
        .unwrap();
        let scf_result = run_scf(
            &structure,
            &calc,
            &mut wfn,
            &AccuracySettings {
                max_iterations: 80,
                energy_threshold: 1.0e-7,
                density_threshold: 1.0e-5,
                ..AccuracySettings::default()
            },
            &mut runtime,
        )
        .expect("run finite g-xTB SCF for actual W-matrix test");

        wfn.update_energy_weighted_density();
        let max_xmat = wfn.xmat[0]
            .iter()
            .fold(0.0_f64, |acc, value| acc.max(value.abs()));
        assert!(
            max_xmat > 1.0e-8,
            "SCF must produce a non-zero energy-weighted density matrix"
        );

        let mut scratch = FinalDerivativeScratch::default();
        let inputs = build_h0_derivative_inputs(
            &calc.basis,
            &wfn,
            H0FinalPotentialRef::Scratch(&scf_result.final_potential),
            &mut scratch,
        );
        let mut max_error: Real = 0.0;
        for row in 0..calc.basis.nao() {
            for col in 0..calc.basis.nao() {
                max_error = max_error.max(
                    (inputs.spin_inputs.charge_xmat.value(row, col) - wfn.xmat[0][[row, col]])
                        .abs(),
                );
            }
        }
        assert!(
            max_error < 1.0e-14,
            "g-xTB H0/Pulay derivative input lost the actual SCF energy-weighted density: max_error={max_error:.3e}"
        );
    }

    #[test]
    fn test_gxtb_classical_prescf_repulsion_derivative_path_is_available_when_enabled() {
        use crate::container::InteractionList;
        use crate::coulomb::effective::EffectiveCoulomb;
        use crate::disp::d4::D4Dispersion;
        use crate::repulsion::effective::EffectiveRepulsion;
        use crate::xtb::gxtb::GxtbModel;
        use crate::xtb::h0::CoreHamiltonian;
        use crate::xtb::Gfn1Parameters;

        let structure = Structure::new(
            vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen],
            vec![
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(1.4335500175893154, 0.0, 0.9529586490280941),
                Point3::new(-1.4335500175893154, 0.0, 0.9529586490280941),
            ],
        )
        .unwrap();
        let model = GxtbModel::from_gxtb_tables(&structure).unwrap();
        let components = model
            .prepare_finite_pre_scf_components_with_gxtb_defaults(&structure, 0.0)
            .expect("prepare finite g-xTB components");
        let basis = components.h0_basis.clone();
        let gfn1_params = Gfn1Parameters::default();
        let calc = XtbCalculator {
            method: "g-xTB".to_string(),
            h0: CoreHamiltonian::new_gxtb(&structure, &basis).unwrap(),
            basis,
            coulomb: EffectiveCoulomb::from_gfn1(),
            repulsion: EffectiveRepulsion::from_gfn1_structure(&gfn1_params, &structure),
            dispersion: Box::new(D4Dispersion::from_gxtb_binary_wired(&structure)),
            halogen: None,
            max_iter: 250,
            mixer_damping: 0.4,
            save_integrals: false,
            interactions: InteractionList::new(),
            solvation_model_type: None,
            solvation_model_label: None,
            spin_polarization: None,
        };
        set_gxtb_prescf_repulsion_scalar_for_tests(Some(true));
        let result = (|| {
            let mut runtime = build_singlepoint_runtime(
                &structure,
                &calc,
                true,
                AccuracySettings::default().integral_cutoff,
            )?;
            prepare_classical_prescf(&structure, &calc, true, &mut runtime)?;
            let cached = runtime
                .classical_prescf
                .as_ref()
                .expect("classical pre-SCF result should be cached");
            assert!(cached
                .gradient
                .as_ref()
                .unwrap()
                .iter()
                .all(|value| value.is_finite()));
            assert!(cached
                .sigma
                .as_ref()
                .unwrap()
                .iter()
                .all(|value| value.is_finite()));
            assert!(
                cached
                    .gradient
                    .as_ref()
                    .unwrap()
                    .iter()
                    .any(|value| value.abs() > 1.0e-10),
                "enabled g-xTB pre-SCF repulsion path must contribute to the gradient"
            );
            Ok::<(), Error>(())
        })();
        set_gxtb_prescf_repulsion_scalar_for_tests(None);
        result.expect("enabled g-xTB pre-SCF repulsion derivative path");
    }

    #[test]
    fn test_gxtb_classical_prescf_includes_recovered_prescf_repulsion_by_default() {
        use crate::container::InteractionList;
        use crate::coulomb::effective::EffectiveCoulomb;
        use crate::disp::d4::D4Dispersion;
        use crate::repulsion::effective::EffectiveRepulsion;
        use crate::xtb::gxtb::GxtbModel;
        use crate::xtb::h0::CoreHamiltonian;
        use crate::xtb::Gfn1Parameters;

        let structure = Structure::new(
            vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen],
            vec![
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(1.4335500175893154, 0.0, 0.9529586490280941),
                Point3::new(-1.4335500175893154, 0.0, 0.9529586490280941),
            ],
        )
        .unwrap();
        let model = GxtbModel::from_gxtb_tables(&structure).unwrap();
        let components = model
            .prepare_finite_pre_scf_components_with_gxtb_defaults(&structure, 0.0)
            .expect("prepare finite g-xTB components");
        assert!(
            components.repulsion_energy.abs() > 1.0e-8,
            "test must exercise a non-zero prepared repulsion component"
        );
        let basis = components.h0_basis.clone();
        let gfn1_params = Gfn1Parameters::default();
        let calc = XtbCalculator {
            method: "g-xTB".to_string(),
            h0: CoreHamiltonian::new_gxtb(&structure, &basis).unwrap(),
            basis,
            coulomb: EffectiveCoulomb::from_gfn1(),
            repulsion: EffectiveRepulsion::from_gfn1_structure(&gfn1_params, &structure),
            dispersion: Box::new(D4Dispersion::from_gxtb_binary_wired(&structure)),
            halogen: None,
            max_iter: 250,
            mixer_damping: 0.4,
            save_integrals: false,
            interactions: InteractionList::new(),
            solvation_model_type: None,
            solvation_model_label: None,
            spin_polarization: None,
        };
        let ctx = crate::context::Context::default();
        let mut dcache = crate::container::ContainerCache::new();
        calc.dispersion
            .update(&structure, &mut dcache)
            .expect("update binary-wired D4 dispersion");
        let dispersion_energies = calc
            .dispersion
            .get_engrad_nonsc_energies(&ctx, &structure, &mut dcache)
            .expect("evaluate binary-wired D4 atomwise energies");
        assert!(
            dispersion_energies.sum().abs() > 1.0e-12,
            "test must exercise active binary-wired D4 dispersion"
        );
        let expected_classical = components.atomic_increment_energy
            + components.repulsion_energy
            + dispersion_energies.sum();
        let expected_atomwise = components.atomic_increment_energies.clone()
            + &components.repulsion_energies
            + &dispersion_energies;
        let mut runtime = build_singlepoint_runtime(
            &structure,
            &calc,
            false,
            AccuracySettings::default().integral_cutoff,
        )
        .unwrap();

        let actual_classical = prepare_classical_prescf(&structure, &calc, false, &mut runtime)
            .expect("prepare g-xTB classical pre-SCF energy");

        assert!(
            (actual_classical - expected_classical).abs() <= 1.0e-12,
            "g-xTB classical pre-SCF energy must include the recovered EEQBC-charge-dependent repulsion scalar by default: actual={actual_classical:.16e}, expected={expected_classical:.16e}"
        );
        let cached_classical = runtime
            .classical_prescf
            .as_ref()
            .expect("g-xTB classical pre-SCF result should be cached");
        assert_eq!(cached_classical.energies.dim(), expected_atomwise.dim());
        for (iat, (&actual, &expected)) in cached_classical
            .energies
            .iter()
            .zip(expected_atomwise.iter())
            .enumerate()
        {
            assert!(
                (actual - expected).abs() <= 1.0e-12,
                "g-xTB atomwise classical pre-SCF energy mismatch at atom {iat}: actual={actual:.16e}, expected={expected:.16e}"
            );
        }
    }

    #[test]
    fn test_gxtb_repulsion_route_a_adds_eeqbc_scalar_without_current_charge_potential() {
        let structure = Structure::new(
            vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen],
            vec![
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(1.4335500175893154, 0.0, 0.9529586490280941),
                Point3::new(-1.4335500175893154, 0.0, 0.9529586490280941),
            ],
        )
        .unwrap();
        let model = crate::xtb::gxtb::GxtbModel::from_gxtb_tables(&structure).unwrap();
        let components = model
            .prepare_finite_pre_scf_components_with_gxtb_defaults(&structure, 0.0)
            .expect("prepare finite g-xTB components");
        assert!(components.repulsion_energy.abs() > 1.0e-8);

        let calc = XtbCalculator::gxtb(&structure).unwrap();
        let accuracy = AccuracySettings::default();

        crate::repulsion::gxtb::set_gxtb_repulsion_variational_route_for_tests(Some(
            crate::repulsion::gxtb::GxtbRepulsionVariationalRoute::Disabled,
        ));
        let mut disabled_wfn = Wavefunction::default();
        let disabled = xtb_singlepoint(&structure, &calc, &mut disabled_wfn, accuracy.clone())
            .expect("disabled-route g-xTB singlepoint");

        crate::repulsion::gxtb::set_gxtb_repulsion_variational_route_for_tests(Some(
            crate::repulsion::gxtb::GxtbRepulsionVariationalRoute::EeqbcPreScf,
        ));
        let mut route_a_wfn = Wavefunction::default();
        let route_a = xtb_singlepoint(&structure, &calc, &mut route_a_wfn, accuracy)
            .expect("Route A g-xTB singlepoint");
        crate::repulsion::gxtb::set_gxtb_repulsion_variational_route_for_tests(None);

        for (iat, (a, b)) in disabled_wfn.qat[0]
            .iter()
            .zip(route_a_wfn.qat[0].iter())
            .enumerate()
        {
            assert!(
                (a - b).abs() < 1.0e-10,
                "Route A must not add a current-charge SCF potential at atom {iat}: disabled={a:.16e}, route_a={b:.16e}"
            );
        }

        let actual_delta = route_a.energy - disabled.energy;
        assert!(
            (actual_delta - components.repulsion_energy).abs() < 5.0e-7,
            "Route A must add the pre-SCF EEQBC repulsion scalar; the relaxed-SCF energy comparison is allowed to drift only at the SCF threshold scale: delta={actual_delta:.16e}, expected={:.16e}",
            components.repulsion_energy
        );
    }

    #[test]
    fn test_gxtb_repulsion_route_b_adds_current_charge_scalar_matching_potential_route() {
        let structure = Structure::new(
            vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen],
            vec![
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(1.4335500175893154, 0.0, 0.9529586490280941),
                Point3::new(-1.4335500175893154, 0.0, 0.9529586490280941),
            ],
        )
        .unwrap();
        let calc = XtbCalculator::gxtb(&structure).unwrap();
        let accuracy = AccuracySettings::default();
        let charge_tolerance = accuracy.density_threshold;

        crate::repulsion::gxtb::set_gxtb_repulsion_variational_route_for_tests(Some(
            crate::repulsion::gxtb::GxtbRepulsionVariationalRoute::PotentialOnly,
        ));
        let mut potential_only_wfn = Wavefunction::default();
        let mut potential_only_runtime = SinglepointRuntime::default();
        let potential_only = xtb_singlepoint_with_runtime(
            &structure,
            &calc,
            &mut potential_only_wfn,
            accuracy.clone(),
            &mut potential_only_runtime,
        )
        .expect("potential-only g-xTB singlepoint");

        let components = potential_only_runtime
            .scf
            .gxtb_pre_scf_components()
            .expect("potential-only route should prepare g-xTB components")
            .clone();
        let model = crate::xtb::gxtb::GxtbModel::from_gxtb_tables(&structure).unwrap();
        let charges = potential_only_wfn
            .qat
            .first()
            .and_then(|qat| qat.as_slice())
            .expect("converged g-xTB atom charges");
        let mut cache = model.new_cache();
        let expected_route_b_scalar = model
            .repulsion_energy_from_pre_scf_state_with_charges(
                &components.state,
                charges,
                &mut cache,
            )
            .expect("current-charge repulsion scalar");
        assert!(expected_route_b_scalar.abs() > 1.0e-8);

        crate::repulsion::gxtb::set_gxtb_repulsion_variational_route_for_tests(Some(
            crate::repulsion::gxtb::GxtbRepulsionVariationalRoute::ScfCurrentCharge,
        ));
        let mut route_b_wfn = Wavefunction::default();
        let mut route_b_runtime = SinglepointRuntime::default();
        let route_b = xtb_singlepoint_with_runtime(
            &structure,
            &calc,
            &mut route_b_wfn,
            accuracy,
            &mut route_b_runtime,
        )
        .expect("Route B g-xTB singlepoint");
        crate::repulsion::gxtb::set_gxtb_repulsion_variational_route_for_tests(None);

        let actual_delta = route_b.energy - potential_only.energy;
        assert!(
            (actual_delta - expected_route_b_scalar).abs() < 5.0e-7,
            "Route B must add the current-charge scalar matching the recovered SCF atom potential; the relaxed-SCF energy comparison is allowed to drift only at the SCF threshold scale: delta={actual_delta:.16e}, expected={expected_route_b_scalar:.16e}"
        );

        for (iat, (a, b)) in potential_only_wfn.qat[0]
            .iter()
            .zip(route_b_wfn.qat[0].iter())
            .enumerate()
        {
            assert!(
                (a - b).abs() < charge_tolerance,
                "Route B and potential-only must converge to the same charges within the SCF density threshold because the SCF potential is identical at atom {iat}: potential-only={a:.16e}, route-b={b:.16e}, tolerance={charge_tolerance:.16e}"
            );
        }
    }

    #[test]
    fn test_gxtb_component_toggle_relaxed_gradient_audit_uses_actual_state_with_route_a_default() {
        let _env_lock = crate::scf::test_env::gxtb_env_guard();
        let _experimental_gradient =
            crate::scf::test_env::EnvVarGuard::set("TB_GXTB_EXPERIMENTAL_GRADIENT", "1");
        let _components = crate::scf::test_env::EnvVarGuard::set(
            GXTB_GRADIENT_COMPONENTS_ENV,
            "route-b-repulsion,aes,dense-exchange,h0,qvszp,cn-chain",
        );
        crate::repulsion::gxtb::set_gxtb_repulsion_variational_route_for_tests(None);
        assert_eq!(
            gxtb_repulsion_variational_route(),
            crate::repulsion::gxtb::GxtbRepulsionVariationalRoute::EeqbcPreScf,
            "the recovered g-xTB default route must use the EEQBC pre-SCF repulsion scalar"
        );

        let structure = Structure::new(
            vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen],
            vec![
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(1.4335500175893154, 0.0, 0.9529586490280941),
                Point3::new(-1.4335500175893154, 0.0, 0.9529586490280941),
            ],
        )
        .unwrap();
        let calc = XtbCalculator::gxtb(&structure).expect("build g-xTB calculator");

        crate::repulsion::gxtb::set_gxtb_repulsion_variational_route_for_tests(Some(
            crate::repulsion::gxtb::GxtbRepulsionVariationalRoute::ScfCurrentCharge,
        ));

        let result = (|| -> Result<()> {
            let mut wfn = Wavefunction::default();
            let mut runtime = SinglepointRuntime::default();
            let result = xtb_singlepoint_with_runtime(
                &structure,
                &calc,
                &mut wfn,
                AccuracySettings {
                    compute_gradient: true,
                    max_iterations: 120,
                    energy_threshold: 1.0e-7,
                    density_threshold: 1.0e-5,
                    ..AccuracySettings::default()
                },
                &mut runtime,
            )?;
            assert!(
                result.converged,
                "audit fixture must reach a relaxed SCF state"
            );
            let gradient = result
                .gradient
                .as_ref()
                .expect("component-toggle audit should request a gradient");
            assert_eq!(gradient.dim(), (structure.natoms, 3));
            assert!(gradient.iter().all(|value| value.is_finite()));
            assert!(
                gradient.iter().any(|value| value.abs() > 1.0e-12),
                "selected recovered components must produce a non-zero gradient"
            );

            let max_p = wfn
                .density
                .iter()
                .flat_map(|density| density.iter())
                .fold(0.0_f64, |acc, value| acc.max(value.abs()));
            let max_w = wfn
                .xmat
                .iter()
                .flat_map(|xmat| xmat.iter())
                .fold(0.0_f64, |acc, value| acc.max(value.abs()));
            assert!(
                max_p > 1.0e-8,
                "audit must use the actual converged density P"
            );
            assert!(
                max_w > 1.0e-8,
                "audit must use the actual converged energy-weighted density W"
            );
            assert!(
                wfn.qat.first().is_some_and(|charges| {
                    charges.len() == structure.natoms && charges.iter().all(|v| v.is_finite())
                }),
                "audit must expose actual converged atom charges"
            );
            assert!(
                wfn.qsh.first().is_some_and(|charges| {
                    charges.len() == calc.nsh() && charges.iter().all(|v| v.is_finite())
                }),
                "audit must expose actual converged shell charges"
            );
            assert!(
                wfn.dpat.first().is_some_and(|dipoles| {
                    dipoles.dim().0 == structure.natoms && dipoles.iter().all(|v| v.is_finite())
                }),
                "audit must expose actual converged AES dipole moments"
            );
            assert!(
                wfn.qpat.first().is_some_and(|quadrupoles| {
                    !quadrupoles.is_empty() && quadrupoles.iter().all(|v| v.is_finite())
                }),
                "audit must expose actual converged AES quadrupole moments"
            );

            let (
                _cn,
                _dcndr,
                _dcnd_l,
                _spread,
                geometry,
                _shell_cache,
                gxtb_aes,
                _shell_tb_runtime,
                _gxtb_spin,
                gxtb_pre_scf_components,
                _gxtb_model,
                _gxtb_model_cache,
                dense_fock,
                _gxtb_dispersion,
                _gxtb_dispersion_cache,
            ) = runtime.scf.borrow_parts();
            assert!(
                geometry.is_some(),
                "audit must keep the SCF geometry/integral state"
            );
            assert!(
                gxtb_aes.is_some(),
                "audit must keep the selected AES runtime"
            );
            assert!(
                gxtb_pre_scf_components.is_some(),
                "audit must keep the prepared g-xTB pre-SCF state for the selected repulsion route"
            );
            assert!(
                dense_fock.is_some(),
                "audit must keep the dense MFX/OFX Fock state for relaxed-gradient recovery"
            );
            Ok(())
        })();

        crate::repulsion::gxtb::set_gxtb_repulsion_variational_route_for_tests(None);

        result.expect("g-xTB component-toggle relaxed-gradient audit");
    }

    #[test]
    fn test_xtb_singlepoint_with_runtime_matches_plain_calls_across_geometry_steps() {
        let structure_a = Structure::new(
            vec![Element::Hydrogen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(0.8, 0.0, 0.0)],
        )
        .unwrap();
        let structure_b = Structure::new(
            vec![Element::Hydrogen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(0.82, 0.0, 0.0)],
        )
        .unwrap();
        let calc = XtbCalculator::new_gfn2(&structure_a).unwrap();
        let accuracy = AccuracySettings {
            compute_gradient: true,
            ..AccuracySettings::default()
        };

        let mut plain_wfn = Wavefunction::default();
        let plain_a =
            xtb_singlepoint(&structure_a, &calc, &mut plain_wfn, accuracy.clone()).unwrap();
        let plain_b =
            xtb_singlepoint(&structure_b, &calc, &mut plain_wfn, accuracy.clone()).unwrap();

        let mut runtime = SinglepointRuntime::default();
        let mut runtime_wfn = Wavefunction::default();
        let runtime_a = xtb_singlepoint_with_runtime(
            &structure_a,
            &calc,
            &mut runtime_wfn,
            accuracy.clone(),
            &mut runtime,
        )
        .unwrap();
        let runtime_b = xtb_singlepoint_with_runtime(
            &structure_b,
            &calc,
            &mut runtime_wfn,
            accuracy,
            &mut runtime,
        )
        .unwrap();

        assert!((runtime_a.energy - plain_a.energy).abs() < 1.0e-12);
        assert!((runtime_b.energy - plain_b.energy).abs() < 1.0e-12);
        assert_eq!(runtime_a.converged, plain_a.converged);
        assert_eq!(runtime_b.converged, plain_b.converged);
        assert_eq!(runtime_a.gradient, plain_a.gradient);
        assert_eq!(runtime_b.gradient, plain_b.gradient);
        assert_eq!(runtime_a.stress, plain_a.stress);
        assert_eq!(runtime_b.stress, plain_b.stress);
    }

    #[test]
    fn test_final_derivative_scratch_reuses_and_resets_buffers() {
        let mut scratch = FinalDerivativeScratch::default();

        let (mut gradient, mut sigma) = scratch.take_gradient_sigma(2);
        assert_eq!(gradient.dim(), (2, 3));
        assert_eq!(sigma.dim(), (3, 3));
        gradient[[0, 0]] = 1.5;
        sigma[[0, 0]] = -0.5;
        scratch.cache_gradient_sigma(&gradient, &sigma);

        let (gradient_reused, sigma_reused) = scratch.take_gradient_sigma(2);
        assert_eq!(gradient_reused.dim(), (2, 3));
        assert_eq!(sigma_reused.dim(), (3, 3));
        assert!(gradient_reused.iter().all(|v| v.abs() < 1.0e-12));
        assert!(sigma_reused.iter().all(|v| v.abs() < 1.0e-12));

        scratch.cache_gradient_sigma(&gradient_reused, &sigma_reused);
        let (gradient_resized, sigma_resized) = scratch.take_gradient_sigma(4);
        assert_eq!(gradient_resized.dim(), (4, 3));
        assert_eq!(sigma_resized.dim(), (3, 3));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::xtb::calculator::XtbCalculator;
    use mctc::io::{read_structure, CoordinateUnit, Element, Structure};
    use nalgebra::Point3;
    use ndarray::{Array1, Array2};
    use std::path::PathBuf;
    use std::sync::{Mutex, OnceLock};

    static TRAH_ENV_LOCK: OnceLock<Mutex<()>> = OnceLock::new();

    fn with_trah_env<F>(enable_wip_trah: Option<&str>, disable_hard_pbc: bool, f: F)
    where
        F: FnOnce(),
    {
        let _guard = TRAH_ENV_LOCK
            .get_or_init(|| Mutex::new(()))
            .lock()
            .expect("TRAH env test lock");
        let old_enable = std::env::var_os("TB_ENABLE_WIP_TRAH");
        let old_disable = std::env::var_os("TB_DISABLE_HARD_PBC_TRAH_POLICY");
        match enable_wip_trah {
            Some(value) => std::env::set_var("TB_ENABLE_WIP_TRAH", value),
            None => std::env::remove_var("TB_ENABLE_WIP_TRAH"),
        }
        if disable_hard_pbc {
            std::env::set_var("TB_DISABLE_HARD_PBC_TRAH_POLICY", "1");
        } else {
            std::env::remove_var("TB_DISABLE_HARD_PBC_TRAH_POLICY");
        }
        f();
        match old_enable {
            Some(value) => std::env::set_var("TB_ENABLE_WIP_TRAH", value),
            None => std::env::remove_var("TB_ENABLE_WIP_TRAH"),
        }
        match old_disable {
            Some(value) => std::env::set_var("TB_DISABLE_HARD_PBC_TRAH_POLICY", value),
            None => std::env::remove_var("TB_DISABLE_HARD_PBC_TRAH_POLICY"),
        }
    }

    fn dense_fortran_style_qsh(
        wfn: &Wavefunction,
        overlap: &ndarray::Array2<Real>,
    ) -> Vec<Array1<Real>> {
        let mut qsh = wfn.qsh.clone();
        for channel in &mut qsh {
            channel.fill(0.0);
        }
        let nspin = wfn.nspin.min(wfn.density.len()).min(qsh.len());
        for ispin in 0..nspin {
            let density = &wfn.density[ispin];
            let nao = density
                .nrows()
                .min(density.ncols())
                .min(wfn.ao_to_shell.len());
            for iao in 0..nao {
                let mut pao = 0.0;
                for jao in 0..nao {
                    pao += density[[jao, iao]] * overlap[[jao, iao]];
                }
                let ish = wfn.ao_to_shell[iao];
                if ish < qsh[ispin].len() {
                    qsh[ispin][ish] -= pao;
                }
            }
        }
        if nspin == 2 && qsh.len() >= 2 {
            let len = qsh[0].len().min(qsh[1].len());
            for ish in 0..len {
                let a = qsh[0][ish];
                let b = qsh[1][ish];
                qsh[0][ish] = a + b;
                qsh[1][ish] = a - b;
            }
        }
        if let Some(total) = qsh.first_mut() {
            let len = total.len().min(wfn.n0sh.len());
            for ish in 0..len {
                total[ish] += wfn.n0sh[ish];
            }
        }
        qsh
    }

    #[test]
    fn temperature_anneal_parser_accepts_fallback_mode() {
        let parsed = ScfTemperatureAnneal::from_spec(
            "fallback:0.006:2:17",
            DEFAULT_ELECTRONIC_TEMPERATURE_AU,
        )
        .unwrap()
        .expect("fallback anneal spec");
        assert_eq!(parsed.mode, ScfTemperatureAnnealMode::Fallback);
        assert_eq!(parsed.start_temperature, 0.006);
        assert_eq!(parsed.stages, 2);
        assert_eq!(parsed.stage_iterations, 17);

        let mixed_case = ScfTemperatureAnneal::from_spec(
            "Fallback:0.006:2:17",
            DEFAULT_ELECTRONIC_TEMPERATURE_AU,
        )
        .unwrap()
        .expect("mixed-case fallback anneal spec");
        assert_eq!(mixed_case.mode, ScfTemperatureAnnealMode::Fallback);
    }

    #[test]
    fn temperature_anneal_auto_schedule_stages_then_returns_target() {
        let schedule = ScfTemperatureAnneal::auto()
            .schedule(DEFAULT_ELECTRONIC_TEMPERATURE_AU)
            .unwrap();
        assert_eq!(schedule.len(), 2);
        assert!((schedule[0] - SCF_ANNEAL_DEFAULT_START_TEMPERATURE_AU).abs() < 1.0e-15);
        assert!((schedule[1] - DEFAULT_ELECTRONIC_TEMPERATURE_AU).abs() < 1.0e-15);
    }

    #[test]
    fn temperature_anneal_rejects_invalid_settings() {
        assert!(ScfTemperatureAnneal::new(-0.1, 1, 10).is_err());
        assert!(ScfTemperatureAnneal::new(0.0, 1, 10).is_err());
        assert!(ScfTemperatureAnneal::new(0.005, 0, 10).is_err());
        assert!(ScfTemperatureAnneal::new(0.005, 1, 0).is_err());
        assert!(
            ScfTemperatureAnneal::from_spec("0.0005", DEFAULT_ELECTRONIC_TEMPERATURE_AU).is_err()
        );
    }

    #[test]
    fn temperature_anneal_runs_nonfinal_and_final_scf_stages() {
        use std::sync::{Arc, Mutex};

        let structure = Structure::new(
            vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen],
            vec![
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(1.4335500175893154, 0.0, 0.9529586490280941),
                Point3::new(-1.4335500175893154, 0.0, 0.9529586490280941),
            ],
        )
        .unwrap();
        let calc = XtbCalculator::new_gfn2(&structure).unwrap();
        let mut wfn = Wavefunction::new(&calc.basis, &structure).unwrap();
        let seen_max_iterations = Arc::new(Mutex::new(Vec::new()));
        let callback_seen = Arc::clone(&seen_max_iterations);

        let result = xtb_singlepoint(
            &structure,
            &calc,
            &mut wfn,
            AccuracySettings {
                max_iterations: 40,
                temperature_anneal: Some(ScfTemperatureAnneal::new(0.002, 1, 1).unwrap()),
                scf_progress: Some(ScfProgressCallback::new(move |progress| {
                    callback_seen.lock().unwrap().push(progress.max_iterations);
                })),
                ..AccuracySettings::default()
            },
        )
        .expect("temperature annealing should run a water single point");

        assert!(result.converged);
        let seen = seen_max_iterations.lock().unwrap();
        assert!(seen.contains(&1));
        assert!(seen.contains(&40));
    }

    #[test]
    fn scf_accuracy_for_temperature_loosens_only_bootstrap_stages() {
        let mut accuracy = AccuracySettings::default();
        accuracy.temperature_anneal = Some(ScfTemperatureAnneal::auto());
        accuracy.energy_threshold = 1.0e-8;
        accuracy.density_threshold = 1.0e-7;
        accuracy.compute_gradient = true;

        let bootstrap = scf_accuracy_for_temperature(&accuracy, 0.004, 17, false, true, true);
        assert!(bootstrap.temperature_anneal.is_none());
        assert_eq!(bootstrap.electronic_temperature, 0.004);
        assert_eq!(bootstrap.max_iterations, 17);
        assert!(!bootstrap.compute_gradient);
        assert!(bootstrap.include_stabilizers);
        assert_eq!(
            bootstrap.energy_threshold,
            SCF_ANNEAL_BOOTSTRAP_ENERGY_THRESHOLD
        );
        assert_eq!(
            bootstrap.density_threshold,
            SCF_ANNEAL_BOOTSTRAP_DENSITY_THRESHOLD
        );

        let final_stage = scf_accuracy_for_temperature(&accuracy, 0.001, 23, true, false, false);
        assert!(final_stage.temperature_anneal.is_none());
        assert_eq!(final_stage.electronic_temperature, 0.001);
        assert_eq!(final_stage.max_iterations, 23);
        assert!(final_stage.compute_gradient);
        assert!(!final_stage.include_stabilizers);
        assert_eq!(final_stage.energy_threshold, accuracy.energy_threshold);
        assert_eq!(final_stage.density_threshold, accuracy.density_threshold);
    }

    fn two_water_structure(distance_bohr: Real) -> Structure {
        let mut path = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        path.push("../../bench_data/water.xyz");
        let single = read_structure(&path, None, CoordinateUnit::Angstrom)
            .expect("water fixture must parse");
        let mut elements = single.elements.clone();
        elements.extend(single.elements.iter().copied());
        let mut positions = single.positions.clone();
        for position in &single.positions {
            let mut shifted = *position;
            shifted.x += distance_bohr;
            positions.push(shifted);
        }
        Structure::new(elements, positions).expect("two-water structure")
    }

    fn read_periodic_parity_structure(filename: &str) -> Structure {
        let mut path = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        path.push("../../tests/parity_systems");
        path.push(filename);
        let structure = read_structure(&path, None, CoordinateUnit::Angstrom).unwrap();
        assert_ne!(structure.periodic, mctc::io::PeriodicBoundary::None);
        structure
    }

    #[test]
    fn hard_pbc_gfn2_policy_keeps_autotrah_disabled_without_wip_gate() {
        let mut structure = read_periodic_parity_structure("MnO2_pyrolusite.poscar");
        structure.num_unpaired = 6;
        let calc = XtbCalculator::new_gfn2(&structure)
            .unwrap()
            .with_spin_polarization(&structure);
        let mut settings = crate::scf::types::ScfSettings::default();

        with_trah_env(None, false, || {
            apply_hard_pbc_trah_policy(&structure, &calc, &mut settings);
        });

        assert!(!settings.auto_trah.enabled);
        assert!(!settings.trah.enabled);
    }

    #[test]
    fn hard_pbc_gfn2_policy_uses_reproducible_trah_starts_when_wip_gate_is_enabled() {
        let mut structure = read_periodic_parity_structure("MnO2_pyrolusite.poscar");
        structure.num_unpaired = 6;
        let calc = XtbCalculator::new_gfn2(&structure)
            .unwrap()
            .with_spin_polarization(&structure);
        let mut settings = crate::scf::types::ScfSettings::default();

        with_trah_env(Some("1"), false, || {
            apply_hard_pbc_trah_policy(&structure, &calc, &mut settings);
        });

        assert!(settings.auto_trah.enabled);
        assert!(settings.trah.pseudo_random);
    }

    #[test]
    fn hard_pbc_gfn2_singlepoint_auto_enables_early_trah() {
        let mut structure = read_periodic_parity_structure("MnO2_pyrolusite.poscar");
        structure.num_unpaired = 6;
        let calc = XtbCalculator::new_gfn2(&structure)
            .unwrap()
            .with_spin_polarization(&structure);
        let mut wfn = Wavefunction::new(&calc.basis, &structure).unwrap();

        let result = {
            let mut result = None;
            with_trah_env(Some("1"), false, || {
                result = Some(
                    xtb_singlepoint(
                        &structure,
                        &calc,
                        &mut wfn,
                        AccuracySettings {
                            max_iterations: 8,
                            ..AccuracySettings::default()
                        },
                    )
                    .unwrap(),
                );
            });
            result.expect("hard PBC AutoTRAH result")
        };

        assert!(!result.converged);
        assert_eq!(result.iterations, 8);
        assert!(
            result.scf_trah_steps > 0,
            "hard GFN2 PBC singlepoint should enter TRAH without explicit test-only settings"
        );
        assert!(
            result.scf_trah_accepted_steps > 0,
            "hard GFN2 PBC singlepoint should accept at least one TRAH step"
        );
    }

    #[test]
    fn accuracy_settings_can_enable_block_symmetrization_without_env() {
        let env_key = "TB_SCF_SYMMETRIZE_BLOCKS";
        let old_env = std::env::var_os(env_key);
        std::env::remove_var(env_key);

        let mut structure = two_water_structure(120.0);
        structure.total_charge = 1.0;
        structure.num_unpaired = 1;
        let calc = XtbCalculator::new_gfn2(&structure)
            .unwrap()
            .with_spin_polarization(&structure);

        let mut baseline_wfn = Wavefunction::new(&calc.basis, &structure).unwrap();
        let baseline = xtb_singlepoint(
            &structure,
            &calc,
            &mut baseline_wfn,
            AccuracySettings::default(),
        )
        .unwrap();

        let mut sym_wfn = Wavefunction::new(&calc.basis, &structure).unwrap();
        let sym = xtb_singlepoint(
            &structure,
            &calc,
            &mut sym_wfn,
            AccuracySettings {
                symmetrize_blocks: true,
                ..AccuracySettings::default()
            },
        )
        .unwrap();

        if let Some(value) = old_env {
            std::env::set_var(env_key, value);
        }

        assert!(baseline.converged);
        assert!(sym.converged);
        assert!(sym.iterations < baseline.iterations);
        assert!((sym.energy - baseline.energy).abs() < 1.0e-5);
    }

    #[test]
    fn test_xtb_runtime_odd_electron_without_spin_polarization_is_restricted() {
        let mut structure =
            Structure::new(vec![Element::Hydrogen], vec![Point3::new(0.0, 0.0, 0.0)]).unwrap();
        structure.num_unpaired = 1;
        let spin =
            validate_spin_occupation_runtime(&structure, structure.nelectrons(), false).unwrap();
        assert_eq!(spin.nspin, 1);
        assert_eq!(spin.nuhf, 1);
        assert_eq!(spin.nalpha, 1);
        assert_eq!(spin.nbeta, 0);
    }

    #[test]
    fn test_xtb_runtime_spin_polarized_even_electron_forces_two_spin_channels() {
        let structure = Structure::new(
            vec![Element::Hydrogen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(0.8, 0.0, 0.0)],
        )
        .unwrap();
        let spin =
            validate_spin_occupation_runtime(&structure, structure.nelectrons(), true).unwrap();
        assert_eq!(spin.nspin, 2);
        assert_eq!(spin.nalpha, 1);
        assert_eq!(spin.nbeta, 1);
    }

    #[test]
    fn xtb_singlepoint_exposes_final_hamiltonian_matching_mo_energies() {
        let structure = Structure::new(
            vec![Element::Hydrogen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.4, 0.0, 0.0)],
        )
        .unwrap();
        let calc = XtbCalculator::new_gfn2(&structure).unwrap();
        let mut wfn = Wavefunction::new(&calc.basis, &structure).unwrap();

        let (result, matrices) = xtb_singlepoint_with_electronic_matrices(
            &structure,
            &calc,
            &mut wfn,
            AccuracySettings::default(),
            true,
        )
        .unwrap();

        assert!(result.converged);
        assert_eq!(matrices.overlap.dim(), (calc.basis.nao(), calc.basis.nao()));
        let hamiltonians = matrices.hamiltonian.as_ref().expect("hamiltonian");
        assert_eq!(hamiltonians.len(), wfn.nspin);
        let hamiltonian = &hamiltonians[0];
        assert_eq!(hamiltonian.dim(), (calc.basis.nao(), calc.basis.nao()));
        assert_symmetric(hamiltonian, 1.0e-12);

        let coeff = &wfn.coeff[0];
        for band in 0..wfn.emo[0].len() {
            let mut projected = 0.0;
            for mu in 0..coeff.nrows() {
                for nu in 0..coeff.nrows() {
                    projected += coeff[[mu, band]] * hamiltonian[[mu, nu]] * coeff[[nu, band]];
                }
            }
            assert!(
                (projected - wfn.emo[0][band]).abs() < 1.0e-9,
                "band {band}: c^T H c = {projected:.16e}, epsilon = {:.16e}",
                wfn.emo[0][band]
            );
        }
    }

    fn assert_symmetric(matrix: &Array2<Real>, tolerance: Real) {
        for row in 0..matrix.nrows() {
            for col in 0..matrix.ncols() {
                assert!(
                    (matrix[[row, col]] - matrix[[col, row]]).abs() <= tolerance,
                    "matrix is not symmetric at ({row}, {col})"
                );
            }
        }
    }

    #[test]
    fn test_xtb_runtime_uses_reference_electron_count_for_spin_parity() {
        let mut structure =
            Structure::new(vec![Element::Helium], vec![Point3::new(0.0, 0.0, 0.0)]).unwrap();
        structure.total_charge = -1.0;
        structure.num_unpaired = 1;

        let spin = validate_spin_occupation_runtime(&structure, 3, false).unwrap();

        assert_eq!(spin.nspin, 1);
        assert_eq!(spin.nuhf, 1);
        assert_eq!(spin.nalpha, 2);
        assert_eq!(spin.nbeta, 1);
    }

    #[test]
    fn test_xtb_configure_wavefunction_spin_occupation_rhf_writes_raw_channels() {
        let structure = Structure::new(
            vec![
                Element::from_symbol("H").unwrap(),
                Element::from_symbol("H").unwrap(),
            ],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(0.8, 0.0, 0.0)],
        )
        .unwrap();
        let calc = XtbCalculator::new_gfn2(&structure).unwrap();
        let mut wfn = Wavefunction::new(&calc.basis, &structure).unwrap();
        let spin =
            validate_spin_occupation_runtime(&structure, structure.nelectrons(), false).unwrap();

        configure_wavefunction_spin_occupation(&mut wfn, structure.nelectrons(), spin);

        assert_eq!(wfn.nspin, 1);
        assert_eq!(wfn.nel, vec![1.0, 1.0]);
        assert_eq!(wfn.focc.len(), 2);
        assert!((wfn.focc[0].sum() - 1.0).abs() < 1.0e-12);
        assert!((wfn.focc[1].sum() - 1.0).abs() < 1.0e-12);
        assert_eq!(wfn.focc[0][0], 1.0);
        assert_eq!(wfn.focc[1][0], 1.0);
        assert_eq!(wfn.focc[0], wfn.focc[1]);
    }

    #[test]
    fn test_xtb_configure_wavefunction_odd_electron_restricted_writes_raw_channels() {
        let mut structure = Structure::new(
            vec![Element::from_symbol("H").unwrap()],
            vec![Point3::new(0.0, 0.0, 0.0)],
        )
        .unwrap();
        structure.num_unpaired = 1;
        let calc = XtbCalculator::new_gfn2(&structure).unwrap();
        let mut wfn = Wavefunction::new(&calc.basis, &structure).unwrap();
        let spin =
            validate_spin_occupation_runtime(&structure, structure.nelectrons(), false).unwrap();

        configure_wavefunction_spin_occupation(&mut wfn, structure.nelectrons(), spin);

        assert_eq!(wfn.nspin, 1);
        assert_eq!(wfn.nel, vec![1.0, 0.0]);
        assert_eq!(wfn.focc.len(), 2);
        assert!((wfn.focc[0].sum() - 1.0).abs() < 1.0e-12);
        assert!(wfn.focc[1].sum().abs() < 1.0e-12);
        assert_eq!(wfn.focc[0][0], 1.0);
        assert_eq!(wfn.focc[1][0], 0.0);
    }

    #[test]
    fn test_xtb_singlepoint_rejects_invalid_spin_parity_mismatch() {
        let mut structure = Structure::new(
            vec![Element::Hydrogen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(0.8, 0.0, 0.0)],
        )
        .unwrap();
        structure.num_unpaired = 1;
        let calc = XtbCalculator::new_gfn2(&structure).unwrap();
        let mut wfn = Wavefunction::new(&calc.basis, &structure).unwrap();

        let err = match xtb_singlepoint(&structure, &calc, &mut wfn, AccuracySettings::default()) {
            Ok(_) => panic!("invalid parity input must be rejected explicitly"),
            Err(err) => err,
        };

        match err {
            Error::InvalidInput(msg) => assert!(msg.contains("electron/spin parity mismatch")),
            other => panic!("expected InvalidInput, got {:?}", other),
        }
    }

    #[test]
    fn test_gxtb_internal_coordination_derivatives_match_central_difference() {
        let structure = Structure::new(
            vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen],
            vec![
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(1.4335500175893154, 0.0, 0.9529586490280941),
                Point3::new(-1.4335500175893154, 0.0, 0.9529586490280941),
            ],
        )
        .unwrap();
        let translations = Array2::zeros((1, 3));
        let (_, dcndr, _) =
            gxtb_internal_coordination_numbers_with_derivatives(&structure, translations.view())
                .unwrap();
        let step = 1.0e-5;

        for moved in 0..structure.natoms {
            for cart in 0..3 {
                let mut plus = structure.clone();
                let mut minus = structure.clone();
                match cart {
                    0 => {
                        plus.positions[moved].x += step;
                        minus.positions[moved].x -= step;
                    }
                    1 => {
                        plus.positions[moved].y += step;
                        minus.positions[moved].y -= step;
                    }
                    _ => {
                        plus.positions[moved].z += step;
                        minus.positions[moved].z -= step;
                    }
                }
                let cn_plus =
                    gxtb_internal_coordination_numbers_with_derivatives(&plus, translations.view())
                        .unwrap()
                        .0;
                let cn_minus = gxtb_internal_coordination_numbers_with_derivatives(
                    &minus,
                    translations.view(),
                )
                .unwrap()
                .0;

                for target in 0..structure.natoms {
                    let numerical = (cn_plus[target] - cn_minus[target]) / (2.0 * step);
                    let analytic = dcndr[[cart, moved, target]];
                    assert!(
                        (numerical - analytic).abs() < 1.0e-7,
                        "dCN[{target}]/dR[{moved},{cart}] numerical={numerical:.16e} analytic={analytic:.16e}"
                    );
                }
            }
        }
    }

    #[test]
    fn test_gxtb_experimental_gradient_request_runs_and_returns_finite_gradient() {
        let _env_lock = crate::scf::test_env::gxtb_env_guard();
        let _experimental_gradient =
            crate::scf::test_env::EnvVarGuard::set("TB_GXTB_EXPERIMENTAL_GRADIENT", "1");

        let structure = Structure::new(
            vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen],
            vec![
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(1.4335500175893154, 0.0, 0.9529586490280941),
                Point3::new(-1.4335500175893154, 0.0, 0.9529586490280941),
            ],
        )
        .unwrap();
        let calc = XtbCalculator::gxtb(&structure).unwrap();
        let mut wfn = Wavefunction::new(&calc.basis, &structure).unwrap();
        let mut accuracy = AccuracySettings::default();
        accuracy.compute_gradient = true;
        accuracy.energy_threshold = 1.0e-8;
        accuracy.density_threshold = 1.0e-7;
        accuracy.max_iterations = 300;

        let result = xtb_singlepoint(&structure, &calc, &mut wfn, accuracy).unwrap();
        assert!(
            result.converged,
            "g-xTB water gradient SCF did not converge"
        );
        let gradient = result.gradient.expect("gradient must be present");
        assert_eq!(gradient.dim(), (structure.natoms, 3));
        assert!(gradient.iter().all(|value| value.is_finite()));
        let norm = gradient
            .iter()
            .map(|value| value * value)
            .sum::<Real>()
            .sqrt();
        assert!(norm.is_finite() && norm > 0.0);
    }

    #[test]
    fn test_gxtb_singlepoint_uses_zero_electronic_temperature() {
        let mut oxygen =
            Structure::new(vec![Element::Oxygen], vec![Point3::new(0.0, 0.0, 0.0)]).unwrap();
        oxygen.num_unpaired = 2;
        let gxtb_calc = XtbCalculator::gxtb(&oxygen).unwrap();
        let mut accuracy = AccuracySettings::default();
        accuracy.electronic_temperature = 1.0e-3;
        assert_eq!(
            effective_electronic_temperature(&gxtb_calc, &accuracy),
            GXTB_ELECTRONIC_TEMPERATURE_AU
        );

        let hydrogen = Structure::new(
            vec![Element::Hydrogen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(0.8, 0.0, 0.0)],
        )
        .unwrap();
        let gfn2_calc = XtbCalculator::new_gfn2(&hydrogen).unwrap();
        assert_eq!(
            effective_electronic_temperature(&gfn2_calc, &accuracy),
            accuracy.electronic_temperature
        );
    }

    #[test]
    fn test_run_scf_restores_wavefunction_after_restart_move_error() {
        let structure = Structure::new(
            vec![Element::Hydrogen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(0.8, 0.0, 0.0)],
        )
        .unwrap();
        let calc = XtbCalculator::new_gfn2(&structure).unwrap();
        let mut wfn = Wavefunction::new(&calc.basis, &structure).unwrap();
        wfn.initialize_occupation(structure.nelectrons(), 1);
        wfn.coeff[0][[0, 0]] = 7.0;
        let baseline = wfn.clone();
        let mut runtime = build_singlepoint_runtime(
            &structure,
            &calc,
            false,
            AccuracySettings::default().integral_cutoff,
        )
        .unwrap();

        let env_key = "TB_TEST_FAIL_SCF_AFTER_RESTART_MOVE";
        let prev = std::env::var_os(env_key);
        std::env::set_var(env_key, "1");
        let result = run_scf(
            &structure,
            &calc,
            &mut wfn,
            &AccuracySettings::default(),
            &mut runtime,
        );
        if let Some(value) = prev {
            std::env::set_var(env_key, value);
        } else {
            std::env::remove_var(env_key);
        }

        assert!(result.is_err());
        assert_eq!(wfn.nspin, baseline.nspin);
        assert_eq!(wfn.nel, baseline.nel);
        assert_eq!(wfn.coeff[0], baseline.coeff[0]);
        assert_eq!(wfn.density[0], baseline.density[0]);
    }

    #[test]
    fn test_cecl3_cycle3_frontier_occupation_matches_tblite_reference() {
        let mut path = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        path.push("../../tests/parity_systems/CeCl3.xyz");
        let structure = read_structure(&path, None, CoordinateUnit::Angstrom).unwrap();
        let calc = XtbCalculator::new_gfn2(&structure)
            .unwrap()
            .with_spin_polarization(&structure);
        let mut wfn = Wavefunction::new(&calc.basis, &structure).unwrap();
        let mut accuracy = AccuracySettings::default();
        accuracy.max_iterations = 3;

        let result = xtb_singlepoint(&structure, &calc, &mut wfn, accuracy).unwrap();

        assert!(!result.converged);
        assert_eq!(result.iterations, 3);
        assert!((wfn.focc[0][12] - 6.890_036_871_112_901e-1).abs() < 1.0e-12);
        assert!((wfn.focc[1][12] - 6.890_036_871_112_901e-1).abs() < 1.0e-12);
    }

    #[test]
    fn test_cecl3_sparse_qsh_matches_direct_dense_mulliken_from_same_density() {
        let mut path = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        path.push("../../tests/parity_systems/CeCl3.xyz");
        let structure = read_structure(&path, None, CoordinateUnit::Angstrom).unwrap();
        let calc = XtbCalculator::new_gfn2(&structure)
            .unwrap()
            .with_spin_polarization(&structure);
        let mut wfn = Wavefunction::new(&calc.basis, &structure).unwrap();
        let mut accuracy = AccuracySettings::default();
        accuracy.max_iterations = 500;
        let mut runtime =
            build_singlepoint_runtime(&structure, &calc, false, accuracy.integral_cutoff).unwrap();
        calc.dispersion
            .update(&structure, &mut runtime.dispersion_cache)
            .unwrap();
        calc.interactions
            .update(&structure, &mut runtime.interaction_cache)
            .unwrap();

        let result = run_scf(&structure, &calc, &mut wfn, &accuracy, &mut runtime).unwrap();
        assert!(result.converged);

        let (_, _, _, _, geometry, _, _, _, _, _, _, _, _, _, _) = runtime.scf.borrow_parts();
        let geometry = geometry.expect("expected prepared SCF geometry");
        let direct_qsh = dense_fortran_style_qsh(&wfn, &geometry.integrals.overlap);

        assert_eq!(wfn.qsh.len(), direct_qsh.len());
        for (actual, expected) in wfn.qsh.iter().zip(direct_qsh.iter()) {
            assert_eq!(actual.dim(), expected.dim());
            let max_diff = actual
                .iter()
                .zip(expected.iter())
                .map(|(lhs, rhs)| (lhs - rhs).abs())
                .fold(0.0_f64, f64::max);
            assert!(
                max_diff < 1.0e-12,
                "sparse Mulliken shell charges drift from dense contraction: {max_diff:e}"
            );
        }
    }
}
