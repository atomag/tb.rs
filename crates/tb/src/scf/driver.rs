use crate::basis::BasisSet;
use crate::container::{ContainerCache, InteractionList};
use crate::coulomb::{EffectiveCoulomb, Multipole, ShellCoulombCache, ThirdOrderInteraction};
use crate::disp::D4Dispersion;
use crate::electronic::fermi::{
    fermi_occupation_at_slice, fermi_tail_selected_count, get_fermi_occupation_at,
};
use crate::electronic::{apply_fermi_occupation, ElectronicState, OCC_TAIL_CUTOFF};
use crate::error::{Error, Result};
use crate::scf::auto_trah::{AutoTrahMonitor, AutoTrahRecommendation};
use crate::scf::block_solver::ScfBlockEigensolver;
use crate::scf::convergence::ConvergenceStatus;
use crate::scf::debug::{
    debug_print_atomic_multipoles_if_requested, debug_print_coeff_array_if_requested,
    debug_print_fock_if_requested, debug_print_potential_if_requested,
    debug_print_projectors_if_requested, debug_print_wavefunction_arrays_if_requested,
    ReducedDebugSolution,
};
use crate::scf::dense_fock::{DenseFockContribution, DenseFockInput, DenseFockStateGeneration};
use crate::scf::energy::compute_scf_energy_with_method_hooks;
use crate::scf::execution::{PendingScfFockChannels, ScfExecutionFockInput};
use crate::scf::fock::{
    build_restricted_fock_upper_from_scratch_integrals_cached,
    build_spin_polarized_updown_fock_pair_from_charge_magnetization_scratch,
    prepare_shell_potential_for_fock,
};
use crate::scf::fock_diis::{
    gxtb_convergence_status_for_cycle, FockDiisMixer, GxtbConvergenceLatch, GxtbScfPolicy,
    GXTB_DEFAULT_DENSITY_CONVERGENCE, GXTB_DEFAULT_ENERGY_CONVERGENCE,
};
use crate::scf::geometry::{build_scf_geometry_cache, compute_wavefunction_dipole};
use crate::scf::guess::{
    apply_atom_resolved_initial_magnetic_moments, initial_guess_ceh, initial_guess_eeq,
    initial_guess_gxtb_eeqbc_seed, initial_guess_restart, initial_guess_sad, initial_guess_zero,
    reference_electron_count, reference_electron_occupation,
};
use crate::scf::info::{PotentialInfo, ScfInfo, ScfMacrocycleTrace, ScfTrahStepRecord};
use crate::scf::kdiis::KdiisOrbitalController;
use crate::scf::mixed_state::{
    active_mixer_info, for_each_mixed_state_segment, mixed_state_vector_from_wfn,
    mixer_diff_from_wfn, mixer_dimension, mixer_get_into_wfn, mixer_set_from_wfn,
};
use crate::scf::mixer::{AdaptiveBroydenMixer, BroydenMixer, LinearMixer, Mixer, PulayMixer};
use crate::scf::model::{NoScfMethodHooks, ScfMethodHooks, ScfMethodResponseInput};
use crate::scf::orbital_rotation::{
    apply_orbital_rotation, canonicalize_inactive_orbitals, rotated_projected_fock_diagonal,
    vector_norm, OrbitalRotationProblem,
};
use crate::scf::periodic_translation_blocks::{
    PeriodicTranslationBlockSolver, TranslationBlockCycle,
};
use crate::scf::potential::ScfPotentialScratch;
use crate::scf::problem::ScfProblem;
use crate::scf::runtime::{
    prepare_disp_vat_buffer, GxtbSinglepointScfRuntime, PreparedMethodScfRuntimeMut,
    PreparedSinglepointScfState, RestartWavefunctionGuard, ScfScratch, ScfTimingSummary,
};
use crate::scf::scc_potential::update_scc_potential_for_fock_with_method_hooks;
use crate::scf::solver::{GeneralizedEigenSolver, ScfEigensolver};
use crate::scf::spin::{validate_spin_occupation_model, SpinOccupation};
use crate::scf::subspace_solver::{ScfSubspaceSolver, SubspaceAcceptanceInput};
use crate::scf::trah::{TrahAoResponse, TrahOrbitalController};
use crate::scf::types::{
    InitialGuess, MixerSettings, ScfProgress, ScfResult, ScfSettings, ScfTrahInactiveMOs,
    ScfTrahOrbitalUpdate, ScfTrahSettings, ScfTranslationBlockPolicy,
};
use crate::spin::SpinPolarization;
use crate::time::Instant;
use crate::xtb::gfn2::scf::prepare_runtime;
#[cfg(test)]
use crate::xtb::gxtb::charge::Expansion;
#[cfg(test)]
use crate::xtb::gxtb::multipole::Electrostatics;
use crate::xtb::gxtb::scf::hooks::GxtbScfHooks;
#[cfg(test)]
use crate::xtb::gxtb::scf::RuntimeCache;
#[cfg(test)]
use crate::xtb::gxtb::spin;
#[cfg(test)]
use crate::xtb::gxtb::{Model, PreparedSystem};
use crate::xtb::h0::{CoreHamiltonian, CoreMethod};
use mctc::io::Structure;
use ndarray::{Array1, Array2, ArrayView1};
#[cfg(test)]
use std::cell::Cell;
use std::time::Duration;

#[cfg(test)]
thread_local! {
    static TRAH_AO_SIGMA_RESPONSE_CALLS: Cell<usize> = const { Cell::new(0) };
    static TRAH_AO_SIGMA_FD_FOCK_BUILDS: Cell<usize> = const { Cell::new(0) };
}

#[cfg(test)]
fn reset_trah_ao_sigma_response_calls() {
    TRAH_AO_SIGMA_RESPONSE_CALLS.with(|counter| counter.set(0));
}

#[cfg(test)]
fn trah_ao_sigma_response_calls() -> usize {
    TRAH_AO_SIGMA_RESPONSE_CALLS.with(Cell::get)
}

#[cfg(test)]
fn increment_trah_ao_sigma_response_calls() {
    TRAH_AO_SIGMA_RESPONSE_CALLS.with(|counter| counter.set(counter.get() + 1));
}

#[cfg(test)]
fn reset_trah_ao_sigma_fd_fock_builds() {
    TRAH_AO_SIGMA_FD_FOCK_BUILDS.with(|counter| counter.set(0));
}

#[cfg(test)]
fn trah_ao_sigma_fd_fock_builds() -> usize {
    TRAH_AO_SIGMA_FD_FOCK_BUILDS.with(Cell::get)
}

#[cfg(test)]
fn increment_trah_ao_sigma_fd_fock_builds() {
    TRAH_AO_SIGMA_FD_FOCK_BUILDS.with(|counter| counter.set(counter.get() + 1));
}

const TRAH_AO_SIGMA_FD_STEP: f64 = 1.0e-4;
const TRAH_ACCEPT_MIN_RATIO: f64 = 0.10;
const TRAH_POOR_MODEL_RATIO: f64 = 0.25;
const TRAH_GOOD_MODEL_RATIO: f64 = 0.75;
const TRAH_TRUST_SHRINK: f64 = 0.25;
const TRAH_TRUST_GROW: f64 = 2.0;
const TRAH_MIN_TRUST_RADIUS: f64 = 1.0e-8;
const TRAH_MAX_TRUST_RADIUS: f64 = 4.0;
const TRAH_MAX_SAME_MACROCYCLE_RETRIES: usize = 3;
const TRAH_OCCUPATION_RESPONSE_MAX_ITERS: usize = 8;
const TRAH_OCCUPATION_RESPONSE_DENSITY_TOL: f64 = 1.0e-10;

include!("driver/iteration_policy.rs");

fn scf_env_flag(name: &str) -> bool {
    crate::diagnostics::flag(name)
}

fn print_macrocycle_matrix_jsonl(trace: &ScfMacrocycleTrace) {
    eprint!(
        "{{\"event\":\"rust_macrocycle_trace\",\"iteration\":{},\"energy\":{:.17e},\"delta_energy\":{:.17e},\"density_rmsd\":{:.17e},\"diis_applied\":{}",
        trace.iteration, trace.energy, trace.delta_energy, trace.density_rmsd, trace.diis_applied
    );
    for (name, value) in [
        ("input_fock_rmsd", trace.input_fock_rmsd),
        ("returned_state_fock_rmsd", trace.returned_state_fock_rmsd),
    ] {
        eprint!(",\"{name}\":");
        match value {
            Some(value) => eprint!("{value:.17e}"),
            None => eprint!("null"),
        }
    }
    eprint!(",\"level_shift\":");
    match trace.level_shift {
        Some(value) => eprint!("{:.17e}", value),
        None => eprint!("null"),
    }
    eprint!(",\"homo_lumo_gap\":");
    match trace.homo_lumo_gap {
        Some(value) => eprint!("{:.17e}", value),
        None => eprint!("null"),
    }
    eprint!(
        ",\"diis_coefficients_accepted\":{}",
        trace.diis_coefficients_accepted
    );
    eprint!(",\"diis_coeff_abs_sum\":");
    match trace.diis_coeff_abs_sum {
        Some(value) => eprint!("{:.17e}", value),
        None => eprint!("null"),
    }
    print_matrix_channels_json("source_density", &trace.source_density);
    print_vector_json("mixer_source_vector", &trace.mixer_source_vector);
    print_vector_json("mixer_output_vector", &trace.mixer_output_vector);
    print_vector_json("mixer_residual_vector", &trace.mixer_residual_vector);
    if let Some(coefficients) = trace.diis_coefficients.as_ref() {
        print_vector_json("diis_coefficients", coefficients);
    } else {
        eprint!(",\"diis_coefficients\":null");
    }
    print_vector_channels_json("source_atomic_charges", &trace.source_atomic_charges);
    print_vector_channels_json("source_shell_charges", &trace.source_shell_charges);
    print_matrix_channels_json("source_dipoles", &trace.source_dipoles);
    print_matrix_channels_json(
        "source_quadrupoles_fortran",
        &trace.source_quadrupoles_fortran,
    );
    print_matrix_channels_json("raw_fock", &trace.raw_fock);
    print_matrix_channels_json("raw_h1_delta_fock", &trace.raw_h1_delta_fock);
    print_matrix_channels_json("diis_fock", &trace.diis_fock);
    print_matrix_channels_json("solved_fock", &trace.solved_fock);
    print_matrix_channels_json("density", &trace.density);
    print_vector_channels_json("atomic_charges", &trace.atomic_charges);
    print_vector_channels_json("shell_charges", &trace.shell_charges);
    print_vector_channels_json("orbital_energies", &trace.orbital_energies);
    print_vector_channels_json("occupations", &trace.occupations);
    eprintln!("}}");
}

fn print_matrix_channels_json(name: &str, channels: &[Array2<f64>]) {
    eprint!(",\"{}\":[", name);
    for (ich, matrix) in channels.iter().enumerate() {
        if ich > 0 {
            eprint!(",");
        }
        eprint!(
            "{{\"channel\":{},\"nrows\":{},\"ncols\":{},\"values_colmajor\":[",
            ich,
            matrix.nrows(),
            matrix.ncols()
        );
        let mut first = true;
        for j in 0..matrix.ncols() {
            for i in 0..matrix.nrows() {
                if !first {
                    eprint!(",");
                }
                first = false;
                eprint!("{:.17e}", matrix[[i, j]]);
            }
        }
        eprint!("]}}");
    }
    eprint!("]");
}

fn print_vector_json(name: &str, vector: &Array1<f64>) {
    eprint!(",\"{}\":{{\"len\":{},\"values\":[", name, vector.len());
    for (idx, value) in vector.iter().enumerate() {
        if idx > 0 {
            eprint!(",");
        }
        eprint!("{:.17e}", value);
    }
    eprint!("]}}");
}

fn print_vector_channels_json(name: &str, channels: &[Array1<f64>]) {
    eprint!(",\"{}\":[", name);
    for (ich, vector) in channels.iter().enumerate() {
        if ich > 0 {
            eprint!(",");
        }
        eprint!(
            "{{\"channel\":{},\"len\":{},\"values\":[",
            ich,
            vector.len()
        );
        for (idx, value) in vector.iter().enumerate() {
            if idx > 0 {
                eprint!(",");
            }
            eprint!("{:.17e}", value);
        }
        eprint!("]}}");
    }
    eprint!("]");
}

include!("driver/occupations.rs");

include!("driver/fock_provider.rs");

include!("driver/orbital_control.rs");
include!("driver/energy_difference.rs");

include!("driver/convergence.rs");

#[path = "../xtb/gxtb/backend/webgpu/resident_driver.rs"]
mod resident_gpu;

include!("driver/state_machine.rs");

#[cfg(test)]
mod tests;
