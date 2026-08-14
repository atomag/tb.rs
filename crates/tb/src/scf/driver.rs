use crate::basis::BasisSet;
use crate::container::{ContainerCache, InteractionList};
use crate::coulomb::{EffectiveCoulomb, Multipole, ShellCoulombCache, ThirdOrderInteraction};
use crate::disp::r#type::DispersionType;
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
use crate::scf::energy::compute_scf_energy_fortran;
use crate::scf::fock::{
    build_restricted_fock_upper_from_scratch_integrals_cached,
    build_spin_polarized_updown_fock_pair_from_charge_magnetization_scratch,
    prepare_shell_potential_for_fock, OrthogonalFockCache,
};
use crate::scf::fock_diis::{
    gxtb_convergence_status_for_cycle, FockDiisMixer, GxtbReleasedConvergenceLatch, GxtbScfPolicy,
    GXTB_DEFAULT_DENSITY_CONVERGENCE, GXTB_DEFAULT_ENERGY_CONVERGENCE,
};
use crate::scf::geometry::{
    build_scf_geometry_cache, compute_wavefunction_dipole, prepare_gfn2_scf_runtime,
};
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
use crate::scf::orbital_rotation::{
    apply_orbital_rotation, canonicalize_inactive_orbitals, rotated_projected_fock_diagonal,
    vector_norm, OrbitalRotationProblem,
};
use crate::scf::periodic_spatial_replay::{self, PeriodicSpatialReplay};
use crate::scf::periodic_translation_blocks::{
    self, ActivationPolicy, PeriodicTranslationBlockSolver, TranslationBlockCycle,
};
use crate::scf::potential::ScfPotentialScratch;
use crate::scf::runtime::{
    prepare_disp_vat_buffer, PreparedGfn2ScfRuntime, PreparedSinglepointScfState,
    RestartWavefunctionGuard, ScfGeometryCache, ScfScratch, ScfTimingSummary,
};
use crate::scf::scc_potential::update_scc_potential_for_fock;
use crate::scf::solver::{GeneralizedEigenSolver, ScfEigensolver};
use crate::scf::spatial_projector::{
    DiagnosticSpatialProjector, DiagnosticSpatialProjectorConfig, SpatialProjectorCycle,
};
use crate::scf::spin::{validate_spin_occupation_model, SpinOccupation};
use crate::scf::subspace_solver::{ScfSubspaceSolver, SubspaceAcceptanceInput};
use crate::scf::trah::{TrahAoResponse, TrahOrbitalController};
use crate::scf::types::{
    InitialGuess, MixerSettings, ScfProgress, ScfResult, ScfSettings, ScfTrahInactiveMOs,
    ScfTrahOrbitalUpdate, ScfTrahSettings,
};
use crate::spin::SpinPolarization;
use crate::time::Instant;
use crate::wavefunction::fermi::{
    fermi_occupation_at_slice, fermi_tail_selected_count, get_fermi_occupation_at,
};
use crate::wavefunction::{apply_fermi_occupation, Wavefunction, OCC_TAIL_CUTOFF};
use crate::xtb::gxtb::{GxtbModel, GxtbModelCache, GxtbPreparedPreScfComponents};
use crate::xtb::gxtb_aes::GxtbAnisotropicElectrostatics;
use crate::xtb::gxtb_shell_tb::GxtbShellTbRuntime;
use crate::xtb::gxtb_spin::GxtbSpinPolarization;
use crate::xtb::h0::CoreHamiltonian;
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

fn scf_env_flag(name: &str) -> bool {
    std::env::var(name)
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

fn print_macrocycle_matrix_jsonl(trace: &ScfMacrocycleTrace) {
    eprint!(
        "{{\"event\":\"rust_macrocycle_trace\",\"iteration\":{},\"energy\":{:.17e},\"delta_energy\":{:.17e},\"density_rmsd\":{:.17e},\"diis_applied\":{},\"level_shift\":",
        trace.iteration,
        trace.energy,
        trace.delta_energy,
        trace.density_rmsd,
        trace.diis_applied
    );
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

fn build_mixer(settings: &MixerSettings, mixer_dim: usize) -> Box<dyn Mixer> {
    match settings {
        MixerSettings::None => Box::new(LinearMixer::new(mixer_dim, 1.0)),
        MixerSettings::Linear { alpha } => Box::new(LinearMixer::new(mixer_dim, *alpha)),
        MixerSettings::Broyden { memory, damping } => {
            Box::new(BroydenMixer::new(mixer_dim, *memory, *damping))
        }
        MixerSettings::AdaptiveBroyden {
            memory,
            damping,
            min_damping,
            max_damping,
            growth,
            shrink,
        } => Box::new(AdaptiveBroydenMixer::new(
            mixer_dim,
            *memory,
            *damping,
            *min_damping,
            *max_damping,
            *growth,
            *shrink,
        )),
        MixerSettings::Pulay {
            max_vectors,
            damping,
        } => Box::new(PulayMixer::new(mixer_dim, *max_vectors, *damping)),
        MixerSettings::Auto { memory, damping } => {
            let memory = BroydenMixer::cache_resident_auto_memory_limit(mixer_dim, *memory);
            Box::new(BroydenMixer::new(mixer_dim, memory, *damping))
        }
    }
}

fn range_i_nocc_target(wfn: &Wavefunction, ispin: usize) -> f64 {
    assert_eq!(
        wfn.nel.len(),
        2,
        "SCF range solver needs alpha and beta electron counts"
    );
    if wfn.nspin == 1 {
        wfn.nel[0].max(wfn.nel[1])
    } else {
        assert!(ispin < 2, "SCF spin index is out of range");
        wfn.nel[ispin]
    }
}

fn range_i_initial_iu(
    target: f64,
    temperature: f64,
    ncols: usize,
    eigensolver: ScfEigensolver,
) -> usize {
    let occupied = target.ceil().max(1.0) as usize;
    let frontier = if temperature > 0.0 {
        eigensolver.thermal_vector_frontier()
    } else if matches!(eigensolver, ScfEigensolver::Sygvd) {
        0
    } else {
        2
    };
    occupied.saturating_add(frontier).min(ncols).max(1)
}

fn range_i_grow_iu(target: f64, current: usize, ncols: usize) -> usize {
    let occupied = target.ceil().max(1.0) as usize;
    let frontier = current.saturating_sub(occupied).max(16);
    current.saturating_add(frontier).min(ncols)
}

fn range_i_boundary_focc(
    target: f64,
    temperature: f64,
    eigenvalues: &Array1<f64>,
    iu: usize,
    ncols: usize,
) -> Option<f64> {
    if temperature <= 0.0 || iu == 0 || iu >= ncols || eigenvalues.len() < ncols {
        return None;
    }
    get_fermi_occupation_at(target, temperature, eigenvalues, iu - 1)
}

fn range_i_boundary_active(
    target: f64,
    temperature: f64,
    eigenvalues: &Array1<f64>,
    iu: usize,
    ncols: usize,
) -> bool {
    range_i_boundary_focc(target, temperature, eigenvalues, iu, ncols)
        .map(|occ| !occ.is_finite() || occ.abs() > OCC_TAIL_CUTOFF)
        .unwrap_or(false)
}

fn scale_half_exposed_unrestricted_solver_eigenvalues(
    eigenvalues: &mut Array1<f64>,
    half_exposed_unrestricted_fock: bool,
) {
    if half_exposed_unrestricted_fock {
        eigenvalues.mapv_inplace(|value| 2.0 * value);
    }
}

fn resolve_auto_mixer(
    settings: &MixerSettings,
    mixer_dim: usize,
    _structure: &Structure,
    hamiltonian: &CoreHamiltonian,
    _spin: SpinOccupation,
    _spin_polarization: Option<&SpinPolarization>,
) -> MixerSettings {
    match settings {
        MixerSettings::Auto { memory, damping } => {
            if hamiltonian.is_gxtb() {
                MixerSettings::None
            } else {
                MixerSettings::Broyden {
                    memory: BroydenMixer::cache_resident_auto_memory_limit(mixer_dim, *memory),
                    damping: *damping,
                }
            }
        }
        other => other.clone(),
    }
}

fn wavefunction_min_homo_lumo_gap(wfn: &Wavefunction) -> Option<f64> {
    assert_eq!(
        wfn.nel.len(),
        2,
        "SCF gap analysis needs alpha and beta electron counts"
    );
    assert!(
        wfn.emo.len() >= wfn.nspin,
        "SCF gap analysis is missing an orbital-energy channel"
    );
    let mut gap: Option<f64> = None;
    for ispin in 0..wfn.nspin {
        let energies = &wfn.emo[ispin];
        let nel = if wfn.nspin == 1 {
            0.5 * wfn.nel.iter().sum::<f64>()
        } else {
            wfn.nel[ispin]
        };
        let nocc = nel.ceil() as usize;
        if nocc == 0 || nocc >= energies.len() {
            continue;
        }
        let candidate = energies[nocc] - energies[nocc - 1];
        if candidate.is_finite() && candidate >= 0.0 {
            gap = Some(gap.map_or(candidate, |old| old.min(candidate)));
        }
    }
    gap
}

fn apply_virtual_level_shift(
    fock: &mut Array2<f64>,
    overlap: &Array2<f64>,
    previous_coeff: &Array2<f64>,
    previous_occ: &[f64],
    shift: f64,
) {
    if shift <= 0.0 {
        return;
    }
    assert_eq!(
        fock.dim(),
        overlap.dim(),
        "level-shift Fock and overlap shape mismatch"
    );
    assert_eq!(
        previous_coeff.nrows(),
        overlap.nrows(),
        "level-shift coefficient row count mismatch"
    );
    assert_eq!(
        previous_coeff.ncols(),
        previous_occ.len(),
        "level-shift occupation length mismatch"
    );
    let nao = fock.nrows();
    let norb = previous_coeff.ncols();
    if norb == 0 {
        return;
    }
    let sc = overlap.dot(previous_coeff);
    for iorb in 0..norb {
        let occ = previous_occ[iorb].clamp(0.0, 2.0);
        let virtual_weight = (1.0 - 0.5 * occ).clamp(0.0, 1.0);
        if virtual_weight <= 1.0e-12 {
            continue;
        }
        let scale = shift * virtual_weight;
        for mu in 0..nao {
            let left = sc[[mu, iorb]] * scale;
            if left.abs() <= 0.0 {
                continue;
            }
            for nu in 0..nao {
                fock[[mu, nu]] += left * sc[[nu, iorb]];
            }
        }
    }
}

fn previous_occupation_for_logical_spin(wfn: &Wavefunction, ispin: usize) -> Option<Vec<f64>> {
    if wfn.nspin == 1 {
        let alpha = wfn.focc.first()?;
        let beta = wfn.focc.get(1)?;
        if alpha.len() != beta.len() {
            return None;
        }
        Some(alpha.iter().zip(beta.iter()).map(|(a, b)| a + b).collect())
    } else {
        wfn.focc
            .get(ispin)
            .map(|occ| occ.iter().map(|value| 2.0 * value).collect())
    }
}

#[derive(Debug, Clone)]
struct OrbitalUpdateReference {
    coefficients: Vec<Array2<f64>>,
    energies: Vec<Array1<f64>>,
    occupations: Vec<Array1<f64>>,
}

fn build_ao_fock_channels_from_scratch(
    focks: &mut [Array2<f64>],
    nspin: usize,
    expose_full_unrestricted_potential: bool,
    h0_matrix: &Array2<f64>,
    overlap: &Array2<f64>,
    potential: &ScfPotentialScratch,
    basis: &BasisSet,
    integrals: &crate::xtb::h0::HamiltonianIntegrals,
    sparse_cache: &crate::xtb::h0::SparseIntegralKernelCache,
) -> Result<()> {
    let nspin = nspin.max(1);
    if focks.len() < nspin {
        return Err(Error::InvalidInput(format!(
            "AO Fock assembly needs {nspin} channels, got {}",
            focks.len()
        )));
    }
    if nspin == 2 {
        let (up, down) = focks.split_at_mut(1);
        build_spin_polarized_updown_fock_pair_from_charge_magnetization_scratch(
            &mut up[0],
            &mut down[0],
            h0_matrix,
            overlap,
            potential,
            basis,
            integrals,
            sparse_cache,
        )?;
        if expose_full_unrestricted_potential {
            // Released g-xTB x86 `add_pot_to_h1_.V` calls the potential-dual
            // `updown_to_magnet_3` map before its final `add_kao_to_h1` tail:
            // F_alpha = F_charge + F_magnet and
            // F_beta  = F_charge - F_magnet.  The shared helper above retains
            // tblite's half-exposed solver staging, so undo that exact 1/2 at
            // this named g-xTB boundary before dense exchange is added.
            up[0].mapv_inplace(|value| 2.0 * value);
            down[0].mapv_inplace(|value| 2.0 * value);
        }
    } else {
        // The released x86 HF(2.5 Angstrom) cycle-2 raw-Fock capture in
        // `var/gxtb_recovery/convergence_hf_r2p50_released_A_cycles1_4.jsonl`
        // has exact zeros at (2, 4)/(4, 2).  This upper-triangle builder owns
        // the scratch buffer, so discard stale MO coefficients before writing.
        focks[0].fill(0.0);
        build_restricted_fock_upper_from_scratch_integrals_cached(
            &mut focks[0],
            h0_matrix,
            overlap,
            potential,
            basis,
            0,
            1.0,
            integrals,
            sparse_cache,
        );
    }
    Ok(())
}

fn symmetrize_fock_storage(matrix: &mut Array2<f64>) {
    let n = matrix.nrows().min(matrix.ncols());
    for row in 0..n {
        for col in row + 1..n {
            let upper = matrix[[row, col]];
            let lower = matrix[[col, row]];
            if upper != 0.0 || lower == 0.0 {
                matrix[[col, row]] = upper;
            } else {
                matrix[[row, col]] = lower;
            }
        }
    }
}

struct RawFockBuild {
    focks: Vec<Array2<f64>>,
    potential: ScfPotentialScratch,
}

#[allow(clippy::too_many_arguments)]
fn build_raw_focks_for_wavefunction(
    wfn: &Wavefunction,
    hamiltonian: &CoreHamiltonian,
    structure: &Structure,
    basis: &BasisSet,
    h0_matrix: &Array2<f64>,
    overlap: &Array2<f64>,
    integrals: &crate::xtb::h0::HamiltonianIntegrals,
    sparse_cache: &crate::xtb::h0::SparseIntegralKernelCache,
    coulomb: Option<&EffectiveCoulomb>,
    shell_cache: Option<&mut ShellCoulombCache>,
    generic_spin_polarization: Option<&SpinPolarization>,
    gxtb_spin_polarization: Option<&GxtbSpinPolarization>,
    gxtb_aes: Option<&GxtbAnisotropicElectrostatics>,
    gxtb_pre_scf_components: Option<&GxtbPreparedPreScfComponents>,
    gxtb_model: Option<&GxtbModel>,
    gxtb_model_cache: Option<&mut GxtbModelCache>,
    shell_tb_runtime: Option<&mut GxtbShellTbRuntime>,
    cn: Option<&[f64]>,
    third_order: Option<&ThirdOrderInteraction>,
    multipole: Option<&Multipole>,
    interactions: Option<&InteractionList>,
    include_stabilizers: bool,
    dispersion: Option<&dyn DispersionType>,
    external_electric_field: Option<[f64; 3]>,
    dcache: Option<&mut ContainerCache>,
    icache: Option<&mut ContainerCache>,
) -> Result<RawFockBuild> {
    let nspin = wfn.nspin.max(1);
    let mut scratch = ScfScratch::new(structure, basis, basis.nao(), nspin);
    if hamiltonian.is_gfn2() && multipole.is_none() {
        scratch.multipole = Some(Multipole::from_gfn2(structure, cn)?);
    }
    update_scc_potential_for_fock(
        hamiltonian,
        wfn,
        structure,
        basis,
        coulomb,
        shell_cache,
        generic_spin_polarization,
        gxtb_spin_polarization,
        gxtb_aes,
        gxtb_pre_scf_components,
        gxtb_model,
        gxtb_model_cache,
        shell_tb_runtime,
        cn,
        third_order,
        multipole,
        interactions,
        include_stabilizers,
        dispersion,
        external_electric_field,
        dcache,
        icache,
        &mut scratch,
    )?;

    let mut focks = vec![Array2::<f64>::zeros((overlap.nrows(), overlap.ncols())); nspin];
    build_ao_fock_channels_from_scratch(
        &mut focks,
        nspin,
        hamiltonian.is_gxtb(),
        h0_matrix,
        overlap,
        &scratch.scc_potential,
        basis,
        integrals,
        sparse_cache,
    )?;
    for fock in &mut focks {
        symmetrize_fock_storage(fock);
    }
    Ok(RawFockBuild {
        focks,
        potential: scratch.scc_potential,
    })
}

fn add_dense_fock_contribution_to_channels(
    contribution: &mut dyn DenseFockContribution,
    structure: &Structure,
    basis: &BasisSet,
    overlap: &Array2<f64>,
    density: &[Array2<f64>],
    nspin: usize,
    charge_shell_charges: Option<ArrayView1<'_, f64>>,
    generation: Option<DenseFockStateGeneration>,
    focks: &mut [Array2<f64>],
) -> Result<()> {
    contribution.add_fock_for_generation(
        DenseFockInput {
            structure,
            basis,
            overlap,
            density,
            nspin,
            charge_shell_charges,
        },
        focks,
        generation,
    )
}

fn dense_fock_reborrow<'a>(
    dense_fock: &'a mut Option<&mut dyn DenseFockContribution>,
) -> Option<&'a mut dyn DenseFockContribution> {
    dense_fock
        .as_mut()
        .map(|contribution| &mut **contribution as &mut dyn DenseFockContribution)
}

struct ScfAoSigmaResponse<'a> {
    base_wfn: &'a Wavefunction,
    hamiltonian: &'a CoreHamiltonian,
    structure: &'a Structure,
    basis: &'a BasisSet,
    overlap: &'a Array2<f64>,
    integrals: &'a crate::xtb::h0::HamiltonianIntegrals,
    sparse_cache: &'a crate::xtb::h0::SparseIntegralKernelCache,
    projection_cache: &'a crate::xtb::h0::MullikenProjectionCache,
    coulomb: Option<&'a EffectiveCoulomb>,
    local_shell_coulomb_cache: Option<ShellCoulombCache>,
    spin_polarization: Option<&'a SpinPolarization>,
    gxtb_spin_polarization: Option<&'a GxtbSpinPolarization>,
    gxtb_aes: Option<&'a GxtbAnisotropicElectrostatics>,
    gxtb_pre_scf_components: Option<&'a GxtbPreparedPreScfComponents>,
    gxtb_model: Option<&'a GxtbModel>,
    cn: Option<&'a [f64]>,
    third_order: Option<&'a ThirdOrderInteraction>,
    multipole: Option<&'a Multipole>,
    interactions: Option<&'a InteractionList>,
    include_stabilizers: bool,
    dispersion: Option<&'a dyn DispersionType>,
    external_electric_field: Option<[f64; 3]>,
    local_dispersion_cache: Option<ContainerCache>,
    local_interaction_cache: Option<ContainerCache>,
    dense_fock: Option<&'a mut dyn DenseFockContribution>,
    scratch: ScfScratch,
    zero_h0: Array2<f64>,
    local_shell_tb_runtime: Option<GxtbShellTbRuntime>,
    local_gxtb_model_cache: Option<GxtbModelCache>,
    temperature: f64,
    timing: Option<&'a mut ScfTimingSummary>,
}

impl<'a> ScfAoSigmaResponse<'a> {
    #[allow(clippy::too_many_arguments)]
    fn new(
        base_wfn: &'a Wavefunction,
        hamiltonian: &'a CoreHamiltonian,
        structure: &'a Structure,
        basis: &'a BasisSet,
        overlap: &'a Array2<f64>,
        integrals: &'a crate::xtb::h0::HamiltonianIntegrals,
        sparse_cache: &'a crate::xtb::h0::SparseIntegralKernelCache,
        projection_cache: &'a crate::xtb::h0::MullikenProjectionCache,
        coulomb: Option<&'a EffectiveCoulomb>,
        spin_polarization: Option<&'a SpinPolarization>,
        gxtb_spin_polarization: Option<&'a GxtbSpinPolarization>,
        gxtb_aes: Option<&'a GxtbAnisotropicElectrostatics>,
        gxtb_pre_scf_components: Option<&'a GxtbPreparedPreScfComponents>,
        gxtb_model: Option<&'a GxtbModel>,
        cn: Option<&'a [f64]>,
        third_order: Option<&'a ThirdOrderInteraction>,
        multipole: Option<&'a Multipole>,
        interactions: Option<&'a InteractionList>,
        include_stabilizers: bool,
        dispersion: Option<&'a dyn DispersionType>,
        external_electric_field: Option<[f64; 3]>,
        dense_fock: Option<&'a mut dyn DenseFockContribution>,
        temperature: f64,
        timing: Option<&'a mut ScfTimingSummary>,
    ) -> Result<Self> {
        let nao = overlap.nrows();
        let nspin = base_wfn.nspin.max(1);
        let local_shell_tb_runtime = if hamiltonian.is_gxtb() {
            let cn = cn.ok_or_else(|| {
                Error::InvalidInput("g-xTB TRAH AO sigma response requires CN state".to_string())
            })?;
            Some(match gxtb_pre_scf_components {
                Some(components) => GxtbShellTbRuntime::from_gxtb_tables_with_translations(
                    structure,
                    basis,
                    cn,
                    components.state.translations(),
                )?,
                None if structure.periodic == mctc::io::PeriodicBoundary::None => {
                    GxtbShellTbRuntime::from_gxtb_tables(structure, basis, cn)?
                }
                None => {
                    return Err(Error::InvalidInput(
                        "periodic g-xTB TRAH response requires the shared pre-SCF lattice translations"
                            .to_string(),
                    ));
                }
            })
        } else {
            None
        };
        let local_gxtb_model_cache = gxtb_model.map(|model| model.new_cache());
        let local_shell_coulomb_cache = if hamiltonian.is_gfn2() {
            coulomb
                .map(|model| ShellCoulombCache::new(model, structure, basis))
                .transpose()?
        } else {
            None
        };
        let local_dispersion_cache = if let Some(dispersion) = dispersion {
            let mut cache = ContainerCache::new();
            dispersion.update(structure, &mut cache)?;
            Some(cache)
        } else {
            None
        };

        Ok(Self {
            base_wfn,
            hamiltonian,
            structure,
            basis,
            overlap,
            integrals,
            sparse_cache,
            projection_cache,
            coulomb,
            local_shell_coulomb_cache,
            spin_polarization,
            gxtb_spin_polarization,
            gxtb_aes,
            gxtb_pre_scf_components,
            gxtb_model,
            cn,
            third_order,
            multipole,
            interactions,
            include_stabilizers,
            dispersion,
            external_electric_field,
            local_dispersion_cache,
            local_interaction_cache: interactions.map(|_| ContainerCache::new()),
            dense_fock,
            scratch: ScfScratch::new(structure, basis, nao, nspin),
            zero_h0: Array2::<f64>::zeros((nao, nao)),
            local_shell_tb_runtime,
            local_gxtb_model_cache,
            temperature,
            timing,
        })
    }

    fn response_wavefunction(
        &self,
        problem: &OrbitalRotationProblem,
        density_response: &[Array2<f64>],
    ) -> Result<Wavefunction> {
        let nspin = problem.nspin();
        if self.base_wfn.density.len() < nspin || density_response.len() < nspin {
            return Err(Error::InvalidInput(format!(
                "TRAH AO sigma needs {nspin} density channels, got base={} response={}",
                self.base_wfn.density.len(),
                density_response.len()
            )));
        }
        let mut response_wfn = self.base_wfn.clone();
        response_wfn.nspin = nspin;
        for (spin, delta) in density_response.iter().enumerate().take(nspin) {
            let base = self.base_wfn.density.get(spin).ok_or_else(|| {
                Error::InvalidInput(format!("missing base density channel {spin}"))
            })?;
            if base.dim() != delta.dim() {
                return Err(Error::InvalidInput(format!(
                    "TRAH AO sigma density channel {spin} shape mismatch: base {:?}, response {:?}",
                    base.dim(),
                    delta.dim()
                )));
            }
            response_wfn.density[spin] = delta.clone();
        }
        response_wfn.refresh_mulliken_channels_from_integrals_precomputed(
            self.integrals,
            self.sparse_cache,
            self.projection_cache,
        );
        remove_static_reference_charges_from_response(&mut response_wfn);
        Ok(response_wfn)
    }

    fn shifted_wavefunction(
        &self,
        problem: &OrbitalRotationProblem,
        density_response: &[Array2<f64>],
        scale: f64,
    ) -> Result<Wavefunction> {
        let nspin = problem.nspin();
        if self.base_wfn.density.len() < nspin || density_response.len() < nspin {
            return Err(Error::InvalidInput(format!(
                "TRAH AO sigma needs {nspin} density channels, got base={} response={}",
                self.base_wfn.density.len(),
                density_response.len()
            )));
        }
        let mut response_wfn = self.base_wfn.clone();
        response_wfn.nspin = nspin;
        for (spin, delta) in density_response.iter().enumerate().take(nspin) {
            let base = self.base_wfn.density.get(spin).ok_or_else(|| {
                Error::InvalidInput(format!("missing base density channel {spin}"))
            })?;
            if base.dim() != delta.dim() {
                return Err(Error::InvalidInput(format!(
                    "TRAH AO sigma density channel {spin} shape mismatch: base {:?}, response {:?}",
                    base.dim(),
                    delta.dim()
                )));
            }
            let mut density = base.clone();
            density.scaled_add(scale, delta);
            response_wfn.density[spin] = density;
        }
        response_wfn.refresh_mulliken_channels_from_integrals_precomputed(
            self.integrals,
            self.sparse_cache,
            self.projection_cache,
        );
        Ok(response_wfn)
    }

    fn build_density_dependent_focks(
        &mut self,
        response_wfn: &Wavefunction,
        nspin: usize,
    ) -> Result<Vec<Array2<f64>>> {
        #[cfg(test)]
        increment_trah_ao_sigma_fd_fock_builds();
        let started = Instant::now();
        let nao = self.overlap.nrows();
        let shell_cache = self.local_shell_coulomb_cache.as_mut();
        update_scc_potential_for_fock(
            self.hamiltonian,
            response_wfn,
            self.structure,
            self.basis,
            self.coulomb,
            shell_cache,
            self.spin_polarization,
            self.gxtb_spin_polarization,
            self.gxtb_aes,
            self.gxtb_pre_scf_components,
            self.gxtb_model,
            self.local_gxtb_model_cache.as_mut(),
            self.local_shell_tb_runtime.as_mut(),
            self.cn,
            self.third_order,
            self.multipole,
            self.interactions,
            self.include_stabilizers,
            self.dispersion,
            self.external_electric_field,
            self.local_dispersion_cache.as_mut(),
            self.local_interaction_cache.as_mut(),
            &mut self.scratch,
        )?;

        let mut response_focks = vec![Array2::<f64>::zeros((nao, nao)); nspin.max(1)];
        build_ao_fock_channels_from_scratch(
            &mut response_focks,
            nspin,
            self.hamiltonian.is_gxtb(),
            &self.zero_h0,
            self.overlap,
            &self.scratch.scc_potential,
            self.basis,
            self.integrals,
            self.sparse_cache,
        )?;
        for fock in &mut response_focks {
            symmetrize_fock_storage(fock);
        }
        if let Some(contribution) = self.dense_fock.as_deref_mut() {
            let active_nspin = nspin.max(1);
            if response_focks.len() != active_nspin {
                return Err(Error::InvalidInput(format!(
                    "TRAH response Fock channel mismatch: got {}, expected {active_nspin}",
                    response_focks.len()
                )));
            }
            add_dense_fock_contribution_to_channels(
                contribution,
                self.structure,
                self.basis,
                self.overlap,
                &response_wfn.density,
                active_nspin,
                response_wfn.qsh.first().map(|charges| charges.view()),
                None,
                &mut response_focks[..active_nspin],
            )?;
        }
        if let Some(stats) = self.timing.as_deref_mut() {
            stats.trah_sigma_fock_time += started.elapsed();
            stats.trah_sigma_fock_builds += 1;
        }
        Ok(response_focks)
    }

    fn finite_difference_response_focks(
        &mut self,
        problem: &OrbitalRotationProblem,
        density_response: &[Array2<f64>],
        scale: f64,
    ) -> Result<Vec<Array2<f64>>> {
        let plus_wfn = self.shifted_wavefunction(problem, density_response, scale)?;
        let minus_wfn = self.shifted_wavefunction(problem, density_response, -scale)?;
        let plus_focks = self.build_density_dependent_focks(&plus_wfn, problem.nspin())?;
        let minus_focks = self.build_density_dependent_focks(&minus_wfn, problem.nspin())?;
        let denom = 2.0 * scale;
        Ok(plus_focks
            .into_iter()
            .zip(minus_focks)
            .map(|(mut plus, minus)| {
                plus -= &minus;
                plus.mapv_inplace(|value| value / denom);
                plus
            })
            .collect())
    }

    fn finite_difference_scale(&self, density_response: &[Array2<f64>]) -> Result<Option<f64>> {
        let mut max_abs = 0.0_f64;
        for density in density_response {
            for value in density {
                if !value.is_finite() {
                    return Err(Error::Numerical(
                        "TRAH AO sigma density response contains a non-finite value".to_string(),
                    ));
                }
                max_abs = max_abs.max(value.abs());
            }
        }
        if max_abs <= 0.0 {
            return Ok(None);
        }
        Ok(Some(TRAH_AO_SIGMA_FD_STEP / max_abs.max(1.0)))
    }

    fn analytic_gfn2_response_focks(
        &mut self,
        problem: &OrbitalRotationProblem,
        density_response: &[Array2<f64>],
    ) -> Result<Option<Vec<Array2<f64>>>> {
        if self.has_uncovered_analytic_response_terms() {
            return Ok(None);
        }
        if !self.hamiltonian.is_gfn2()
            || problem.nspin() > 2
            || self.gxtb_spin_polarization.is_some()
            || self.gxtb_aes.is_some()
            || self.gxtb_pre_scf_components.is_some()
            || self.gxtb_model.is_some()
        {
            return Ok(None);
        }
        let (Some(third_order), Some(multipole)) = (self.third_order, self.multipole) else {
            return Ok(None);
        };
        if self.local_shell_coulomb_cache.is_none() {
            return Ok(None);
        }

        let response_wfn = self.response_wavefunction(problem, density_response)?;
        self.scratch
            .ensure_scc_potential(self.structure, self.basis, problem.nspin());
        let shell_cache = self
            .local_shell_coulomb_cache
            .as_mut()
            .expect("GFN2 analytic response shell cache checked above");
        let ScfScratch {
            scc_potential,
            multipole_input,
            disp_vat,
            ..
        } = &mut self.scratch;
        scc_potential.reset();
        let qsh = response_wfn.qsh.first().ok_or_else(|| {
            Error::InvalidInput("GFN2 analytic response needs a shell-charge channel".to_string())
        })?;
        shell_cache.accumulate_potential_into(qsh, scc_potential.vsh.column_mut(0))?;
        add_third_order_response_potential(
            third_order,
            self.base_wfn,
            &response_wfn,
            self.structure,
            scc_potential,
        );
        let nat = self.structure.natoms;
        if scc_potential.vat.nrows() != nat {
            return Err(Error::InvalidInput(format!(
                "GFN2 analytic response needs {nat} atom-potential rows, got {}",
                scc_potential.vat.nrows()
            )));
        }
        if nat > 0 {
            let inputs = multipole_input.prepare(&response_wfn, nat, 0)?;
            multipole.accumulate_potential_into(
                inputs.charges.as_ref(),
                inputs.dipoles,
                inputs.quadrupoles_fortran,
                scc_potential,
                0,
            );
        }
        if let Some(interaction) = self.spin_polarization {
            interaction.add_potential(self.structure, &response_wfn, scc_potential);
        }
        if let Some(dispersion) = self.dispersion {
            let Some(dcache) = self.local_dispersion_cache.as_mut() else {
                return Ok(None);
            };
            prepare_disp_vat_buffer(disp_vat, self.structure.natoms);
            let handled = dispersion.get_potential_response_into(
                &crate::context::Context::default(),
                self.structure,
                dcache,
                self.base_wfn,
                &response_wfn,
                disp_vat,
            )?;
            if !handled {
                return Ok(None);
            }
            for (iat, v) in disp_vat
                .iter()
                .copied()
                .enumerate()
                .take(self.structure.natoms.min(scc_potential.vat.nrows()))
            {
                scc_potential.vat[[iat, 0]] += v;
            }
        }
        prepare_shell_potential_for_fock(scc_potential, self.basis, self.structure);

        let nao = self.overlap.nrows();
        let mut response_focks = vec![Array2::<f64>::zeros((nao, nao)); problem.nspin().max(1)];
        build_ao_fock_channels_from_scratch(
            &mut response_focks,
            problem.nspin(),
            self.hamiltonian.is_gxtb(),
            &self.zero_h0,
            self.overlap,
            scc_potential,
            self.basis,
            self.integrals,
            self.sparse_cache,
        )?;
        for fock in &mut response_focks {
            symmetrize_fock_storage(fock);
        }
        Ok(Some(response_focks))
    }

    fn has_uncovered_analytic_response_terms(&self) -> bool {
        self.interactions
            .map(|interactions| !interactions.is_empty())
            .unwrap_or(false)
            || self.external_electric_field.is_some()
            || self.dense_fock.is_some()
    }

    fn response_focks_for_density_response(
        &mut self,
        problem: &OrbitalRotationProblem,
        density_response: &[Array2<f64>],
    ) -> Result<Vec<Array2<f64>>> {
        let Some(scale) = self.finite_difference_scale(density_response)? else {
            let nao = self.overlap.nrows();
            return Ok(vec![
                Array2::<f64>::zeros((nao, nao));
                problem.nspin().max(1)
            ]);
        };
        if let Some(response_focks) =
            self.analytic_gfn2_response_focks(problem, density_response)?
        {
            return Ok(response_focks);
        }
        self.finite_difference_response_focks(problem, density_response, scale)
    }

    fn record_sigma_call(&mut self, started: Instant) {
        if let Some(stats) = self.timing.as_deref_mut() {
            stats.trah_sigma_calls += 1;
            stats.trah_sigma_time += started.elapsed();
        }
    }
}

fn remove_static_reference_charges_from_response(wfn: &mut Wavefunction) {
    let nref = wfn.n0sh.len();
    assert_eq!(
        wfn.qsh.len(),
        wfn.nspin.max(1),
        "response shell-charge channel count mismatch"
    );
    assert_eq!(
        wfn.qat.len(),
        wfn.nspin.max(1),
        "response atom-charge channel count mismatch"
    );
    assert_eq!(
        wfn.shell_to_atom.len(),
        nref,
        "response shell-to-atom map length mismatch"
    );
    let qsh = &mut wfn.qsh[0];
    let qat = &mut wfn.qat[0];
    assert_eq!(
        qsh.len(),
        nref,
        "response shell-charge length does not match reference populations"
    );
    for ish in 0..nref {
        let reference = wfn.n0sh[ish];
        qsh[ish] -= reference;
        let iat = wfn.shell_to_atom[ish];
        assert!(
            iat < qat.len(),
            "response shell-to-atom index {iat} is out of range for {} atoms",
            qat.len()
        );
        qat[iat] -= reference;
    }
}

fn add_third_order_response_potential(
    third_order: &ThirdOrderInteraction,
    base_wfn: &Wavefunction,
    response_wfn: &Wavefunction,
    structure: &Structure,
    potential: &mut ScfPotentialScratch,
) {
    const ISPIN: usize = 0;
    // Spin channel ISPIN only; with ISPIN == 0 this is the "channel absent" test.
    const _: () = assert!(ISPIN == 0, "guard below assumes spin channel 0");
    if third_order.shell_resolved {
        assert!(
            potential.nspin > ISPIN,
            "GFN2 third-order response needs a spin channel"
        );
        let base_qsh = base_wfn
            .qsh
            .get(ISPIN)
            .expect("GFN2 third-order response needs base shell charges");
        let response_qsh = response_wfn
            .qsh
            .get(ISPIN)
            .expect("GFN2 third-order response needs response shell charges");
        let nsh = potential.vsh.nrows();
        assert_eq!(
            third_order.ish_at.len(),
            structure.natoms,
            "GFN2 third-order response needs one shell offset per atom"
        );
        assert_eq!(
            third_order.nsh_at.len(),
            structure.natoms,
            "GFN2 third-order response needs one shell count per atom"
        );
        assert_eq!(
            base_qsh.len(),
            nsh,
            "GFN2 third-order response base charges have the wrong shell count"
        );
        assert_eq!(
            response_qsh.len(),
            nsh,
            "GFN2 third-order response charges have the wrong shell count"
        );
        for iat in 0..structure.natoms {
            let izp = structure.elements[iat].atomic_number() as usize - 1;
            let derivs = &third_order.hubbard_derivs[izp];
            let offset = third_order.ish_at[iat];
            for local_ish in 0..third_order.nsh_at[iat] {
                let sh = offset + local_ish;
                potential.vsh[[sh, ISPIN]] +=
                    2.0 * base_qsh[sh] * response_qsh[sh] * derivs[local_ish];
            }
        }
    } else {
        if potential.nspin == 0 {
            return;
        }
        let (Some(base_qat), Some(response_qat)) =
            (base_wfn.qat.get(ISPIN), response_wfn.qat.get(ISPIN))
        else {
            return;
        };
        let nat = potential
            .vat
            .nrows()
            .min(structure.natoms)
            .min(base_qat.len())
            .min(response_qat.len());
        for iat in 0..nat {
            let izp = structure.elements[iat].atomic_number() as usize - 1;
            let Some(derivs) = third_order.hubbard_derivs.get(izp) else {
                continue;
            };
            let Some(&gamma) = derivs.first() else {
                continue;
            };
            potential.vat[[iat, ISPIN]] += 2.0 * base_qat[iat] * response_qat[iat] * gamma;
        }
    }
}

fn orbital_step_is_acceptable(
    problem: &OrbitalRotationProblem,
    step: ArrayView1<'_, f64>,
    max_norm: f64,
) -> bool {
    if step.len() != problem.layout.len() || max_norm.is_nan() || max_norm <= 0.0 {
        return false;
    }
    let mut norm_sq = 0.0_f64;
    let mut directional_derivative = 0.0_f64;
    for (&value, &gradient) in step.iter().zip(problem.gradient.iter()) {
        if !value.is_finite() || !gradient.is_finite() {
            return false;
        }
        norm_sq += value * value;
        directional_derivative += gradient * value;
    }
    let norm = norm_sq.sqrt();
    if !norm.is_finite() || norm <= 0.0 {
        return false;
    }
    if max_norm.is_finite() && norm > max_norm * (1.0 + 1.0e-8) {
        return false;
    }
    let gradient_norm = problem.gradient_norm();
    if !gradient_norm.is_finite() || gradient_norm <= 0.0 {
        return false;
    }
    let descent_margin = 1.0e-12 * gradient_norm.max(1.0) * norm.max(1.0);
    directional_derivative < -descent_margin
}

fn first_order_orbital_step_energy_is_acceptable(
    iter: usize,
    previous_energy: f64,
    energy: f64,
) -> bool {
    if !energy.is_finite() {
        return false;
    }
    if iter == 0 || !previous_energy.is_finite() {
        return false;
    }
    let delta = energy - previous_energy;
    let jump_limit = 2.0_f64.max(0.25 * previous_energy.abs().max(1.0));
    delta.abs() <= jump_limit && delta <= 1.0
}

#[derive(Debug, Clone, Copy)]
struct TrahPhaseState {
    active: bool,
    trust_radius: f64,
}

impl TrahPhaseState {
    fn new(settings: ScfTrahSettings) -> Self {
        let mut phase = Self {
            active: false,
            trust_radius: normalized_trust_radius(settings.trust_radius),
        };
        if settings.enabled {
            phase.activate(settings);
        }
        phase
    }

    fn active(&self) -> bool {
        self.active
    }

    fn activate(&mut self, settings: ScfTrahSettings) {
        self.active = true;
        self.trust_radius = normalized_trust_radius(settings.trust_radius);
    }

    fn suspend_mixer_extrapolation(&self) -> bool {
        self.active
    }

    fn allow_fock_diis(&self) -> bool {
        !self.active
    }

    fn allow_kdiis(&self) -> bool {
        !self.active
    }

    fn trust_radius(&self) -> f64 {
        self.trust_radius
    }

    fn settings_for_micro_solve(&self, mut settings: ScfTrahSettings) -> ScfTrahSettings {
        settings.enabled = true;
        settings.trust_radius = self.trust_radius;
        settings
    }

    fn apply_acceptance(&mut self, decision: TrahStepAcceptanceDecision) {
        self.trust_radius = normalized_trust_radius(decision.next_trust_radius);
    }
}

fn apply_autotrah_recommendation(
    recommendation: Option<AutoTrahRecommendation>,
    settings: ScfTrahSettings,
    trah_phase: &mut TrahPhaseState,
    trah_active: &mut bool,
    trah_activated_this_macrocycle: &mut bool,
    effective_level_shift: &mut Option<f64>,
) -> bool {
    if recommendation.is_none() {
        return false;
    }
    trah_phase.activate(settings);
    *trah_active = trah_phase.active();
    *trah_activated_this_macrocycle = true;
    *effective_level_shift = None;
    true
}

#[derive(Debug, Clone, Copy)]
struct TrahStepDiagnostics {
    previous_energy: f64,
    previous_gradient: f64,
    predicted_reduction: f64,
    step_norm: f64,
    trust_radius: f64,
    trust_radius_hit: bool,
}

#[derive(Debug, Clone, Copy)]
struct TrahStepAcceptanceInput {
    previous_energy: f64,
    trial_energy: f64,
    previous_gradient: f64,
    trial_gradient: f64,
    predicted_reduction: f64,
    step_norm: f64,
    trust_radius: f64,
    trust_radius_hit: bool,
}

#[derive(Debug, Clone, Copy)]
struct TrahStepAcceptanceDecision {
    accept: bool,
    ratio: f64,
    next_trust_radius: f64,
}

fn normalized_trust_radius(radius: f64) -> f64 {
    if radius.is_finite() && radius > 0.0 {
        radius.clamp(TRAH_MIN_TRUST_RADIUS, TRAH_MAX_TRUST_RADIUS)
    } else {
        TRAH_MIN_TRUST_RADIUS
    }
}

fn trah_step_acceptance(input: TrahStepAcceptanceInput) -> TrahStepAcceptanceDecision {
    let trust_radius = normalized_trust_radius(input.trust_radius);
    let predicted = input.predicted_reduction;
    let actual = input.previous_energy - input.trial_energy;
    let ratio = if predicted.is_finite() && predicted > 0.0 && actual.is_finite() {
        actual / predicted
    } else {
        f64::NEG_INFINITY
    };
    let gradients_finite = input.previous_gradient.is_finite() && input.trial_gradient.is_finite();
    let gradient_ok = gradients_finite
        && input.trial_gradient <= input.previous_gradient.max(TRAH_MIN_TRUST_RADIUS) * 1.25;
    let step_finite = input.step_norm.is_finite() && input.step_norm > 0.0;
    let accept = ratio >= TRAH_ACCEPT_MIN_RATIO && gradient_ok && step_finite;
    let mut next_trust_radius = trust_radius;
    if !accept || ratio < TRAH_POOR_MODEL_RATIO {
        let shrink_base = if input.step_norm.is_finite() && input.step_norm > 0.0 {
            input.step_norm.min(trust_radius)
        } else {
            trust_radius
        };
        next_trust_radius = shrink_base * TRAH_TRUST_SHRINK;
    } else if input.trust_radius_hit && ratio > TRAH_GOOD_MODEL_RATIO {
        next_trust_radius = trust_radius * TRAH_TRUST_GROW;
    }
    TrahStepAcceptanceDecision {
        accept,
        ratio,
        next_trust_radius: normalized_trust_radius(next_trust_radius),
    }
}

fn record_trah_step_monitor(
    scf_info: &mut ScfInfo,
    iteration: usize,
    attempt: usize,
    input: TrahStepAcceptanceInput,
    decision: TrahStepAcceptanceDecision,
) {
    let actual_reduction = input.previous_energy - input.trial_energy;
    let record = ScfTrahStepRecord {
        iteration,
        attempt,
        predicted_reduction: input.predicted_reduction,
        actual_reduction,
        ratio: decision.ratio,
        trust_radius: normalized_trust_radius(input.trust_radius),
        next_trust_radius: normalized_trust_radius(decision.next_trust_radius),
        previous_gradient_norm: input.previous_gradient,
        trial_gradient_norm: input.trial_gradient,
        step_norm: input.step_norm,
        trust_radius_hit: input.trust_radius_hit,
        accepted: decision.accept,
    };
    if diagnostic_env_var_os!("TB_DEBUG_TRAH").is_some() {
        eprintln!(
            "DBG_TRAH_STEP iter={} attempt={} predicted={:.16e} actual={:.16e} ratio={:.16e} delta={:.16e} next_delta={:.16e} g0={:.16e} g1={:.16e} step={:.16e} accepted={}",
            record.iteration,
            record.attempt,
            record.predicted_reduction,
            record.actual_reduction,
            record.ratio,
            record.trust_radius,
            record.next_trust_radius,
            record.previous_gradient_norm,
            record.trial_gradient_norm,
            record.step_norm,
            record.accepted,
        );
    }
    scf_info.record_trah_step(record);
}

fn orbital_gradient_norm_from_focks_and_wavefunction(
    focks: &[Array2<f64>],
    wfn: &Wavefunction,
    min_gap: f64,
) -> Result<f64> {
    let reference = capture_orbital_update_reference(wfn)?;
    let nspin = wfn.nspin.max(1);
    if focks.len() != nspin {
        return Err(Error::InvalidInput(format!(
            "orbital-gradient Fock channel mismatch: got {}, expected {nspin}",
            focks.len()
        )));
    }
    Ok(OrbitalRotationProblem::build(
        focks,
        &reference.coefficients,
        &reference.energies,
        &reference.occupations,
        nspin,
        min_gap,
    )?
    .gradient_norm())
}

fn trah_trial_wavefunction_from_step(
    base_wfn: &Wavefunction,
    reference: &OrbitalUpdateReference,
    focks: &[Array2<f64>],
    problem: &OrbitalRotationProblem,
    step: ArrayView1<'_, f64>,
    nspin: usize,
    settings: ScfTrahSettings,
) -> Result<Wavefunction> {
    let rotated = apply_orbital_rotation(
        &reference.coefficients,
        &problem.layout,
        step,
        nspin,
        settings.orbital_update,
    )?;
    let (rotated, orbital_energies) = if settings.inactive_mos == ScfTrahInactiveMOs::Canonical {
        canonicalize_inactive_orbitals(focks, &rotated, &reference.occupations, nspin)?
    } else {
        let orbital_energies = rotated_projected_fock_diagonal(focks, &rotated, nspin)?;
        (rotated, orbital_energies)
    };
    let mut trial = base_wfn.clone();
    assign_rotated_orbital_update(&mut trial, rotated, orbital_energies)?;
    assign_orbital_update_occupations(&mut trial, &reference.occupations)?;
    trial.update_density();
    Ok(trial)
}

fn refresh_trah_trial_occupations_from_focks(
    wfn: &mut Wavefunction,
    focks: &[Array2<f64>],
    nspin: usize,
    temperature: f64,
) -> Result<bool> {
    if temperature <= 0.0 {
        return Ok(false);
    }
    let expected_nspin = wfn.nspin.max(1);
    if nspin != expected_nspin
        || focks.len() != expected_nspin
        || wfn.coeff.len() != expected_nspin
        || wfn.emo.len() != expected_nspin
    {
        return Err(Error::InvalidInput(format!(
            "TRAH post-step channel mismatch: requested={nspin}, wavefunction={expected_nspin}, Focks={}, coefficients={}, energies={}",
            focks.len(),
            wfn.coeff.len(),
            wfn.emo.len()
        )));
    }
    let orbital_energies = rotated_projected_fock_diagonal(focks, &wfn.coeff, expected_nspin)?;
    if orbital_energies.len() != expected_nspin {
        return Err(Error::InvalidInput(format!(
            "TRAH projected orbital-energy channel mismatch: got {}, expected {expected_nspin}",
            orbital_energies.len()
        )));
    }
    for ispin in 0..expected_nspin {
        if wfn.emo[ispin].len() != orbital_energies[ispin].len() {
            return Err(Error::InvalidInput(format!(
                "TRAH post-step orbital-energy channel {ispin} has length {}, expected {}",
                orbital_energies[ispin].len(),
                wfn.emo[ispin].len()
            )));
        }
        wfn.emo[ispin].assign(&orbital_energies[ispin]);
    }

    let previous_occupations = wfn.focc.clone();
    apply_fermi_occupation(wfn, temperature);
    let changed = previous_occupations.len() != wfn.focc.len()
        || previous_occupations
            .iter()
            .zip(wfn.focc.iter())
            .any(|(before, after)| {
                before.len() != after.len()
                    || before
                        .iter()
                        .zip(after.iter())
                        .any(|(lhs, rhs)| (lhs - rhs).abs() > 1.0e-14)
            });
    if changed {
        wfn.update_density();
    }
    Ok(changed)
}

struct OrbitalTrialPostStep {
    post_build: RawFockBuild,
    gradient: f64,
}

struct TrahTrialEvaluation {
    energy: f64,
    post_step: OrbitalTrialPostStep,
}

#[allow(clippy::too_many_arguments)]
fn evaluate_wavefunction_scf_energy(
    iteration: usize,
    wfn: &Wavefunction,
    structure: &Structure,
    basis: &BasisSet,
    overlap: &Array2<f64>,
    h0_matrix: &Array2<f64>,
    hamiltonian: &CoreHamiltonian,
    coulomb: Option<&EffectiveCoulomb>,
    shell_cache: Option<&mut ShellCoulombCache>,
    shell_tb_runtime: Option<&mut GxtbShellTbRuntime>,
    generic_spin_polarization: Option<&SpinPolarization>,
    gxtb_spin_polarization: Option<&GxtbSpinPolarization>,
    gxtb_aes: Option<&GxtbAnisotropicElectrostatics>,
    gxtb_pre_scf_components: Option<&GxtbPreparedPreScfComponents>,
    gxtb_model: Option<&GxtbModel>,
    gxtb_model_cache: Option<&mut GxtbModelCache>,
    cn: Option<&[f64]>,
    third_order: Option<&ThirdOrderInteraction>,
    interactions: Option<&InteractionList>,
    include_stabilizers: bool,
    temperature: f64,
    dispersion: Option<&dyn DispersionType>,
    dcache: Option<&mut ContainerCache>,
    icache: Option<&mut ContainerCache>,
    multipole_input: &mut crate::coulomb::multipole::MultipoleInputScratch,
    multipole: Option<&Multipole>,
    external_electric_field: Option<[f64; 3]>,
    dense_fock: Option<&mut dyn DenseFockContribution>,
    dense_fock_generation: Option<DenseFockStateGeneration>,
    dense_fock_elapsed: Option<&mut Duration>,
) -> Result<f64> {
    let e_dense_fock = if let Some(contribution) = dense_fock {
        let started = dense_fock_elapsed.as_ref().map(|_| Instant::now());
        let value = contribution.energy_for_generation(
            DenseFockInput {
                structure,
                basis,
                overlap,
                density: &wfn.density,
                nspin: wfn.nspin,
                charge_shell_charges: wfn.qsh.first().map(|charges| charges.view()),
            },
            dense_fock_generation,
        )?;
        if let (Some(slot), Some(started)) = (dense_fock_elapsed, started) {
            *slot += started.elapsed();
        }
        value
    } else {
        0.0
    };

    compute_scf_energy_fortran(
        iteration,
        h0_matrix,
        wfn,
        hamiltonian,
        structure,
        basis,
        coulomb,
        shell_cache,
        shell_tb_runtime,
        generic_spin_polarization,
        gxtb_spin_polarization,
        gxtb_aes,
        gxtb_pre_scf_components,
        gxtb_model,
        gxtb_model_cache,
        cn,
        third_order,
        interactions,
        include_stabilizers,
        temperature,
        dispersion,
        dcache,
        icache,
        multipole_input,
        multipole,
        external_electric_field,
        e_dense_fock,
    )
}

#[allow(clippy::too_many_arguments)]
fn evaluate_orbital_trial_post_step(
    wfn: &Wavefunction,
    hamiltonian: &CoreHamiltonian,
    structure: &Structure,
    basis: &BasisSet,
    h0_matrix: &Array2<f64>,
    overlap: &Array2<f64>,
    integrals: &crate::xtb::h0::HamiltonianIntegrals,
    sparse_cache: &crate::xtb::h0::SparseIntegralKernelCache,
    coulomb: Option<&EffectiveCoulomb>,
    shell_cache: Option<&mut ShellCoulombCache>,
    generic_spin_polarization: Option<&SpinPolarization>,
    gxtb_spin_polarization: Option<&GxtbSpinPolarization>,
    gxtb_aes: Option<&GxtbAnisotropicElectrostatics>,
    gxtb_pre_scf_components: Option<&GxtbPreparedPreScfComponents>,
    gxtb_model: Option<&GxtbModel>,
    gxtb_model_cache: Option<&mut GxtbModelCache>,
    shell_tb_runtime: Option<&mut GxtbShellTbRuntime>,
    cn: Option<&[f64]>,
    third_order: Option<&ThirdOrderInteraction>,
    multipole: Option<&Multipole>,
    interactions: Option<&InteractionList>,
    include_stabilizers: bool,
    dispersion: Option<&dyn DispersionType>,
    external_electric_field: Option<[f64; 3]>,
    dcache: Option<&mut ContainerCache>,
    icache: Option<&mut ContainerCache>,
    dense_fock: Option<&mut dyn DenseFockContribution>,
    min_gap: f64,
) -> Result<OrbitalTrialPostStep> {
    let mut post_build = build_raw_focks_for_wavefunction(
        wfn,
        hamiltonian,
        structure,
        basis,
        h0_matrix,
        overlap,
        integrals,
        sparse_cache,
        coulomb,
        shell_cache,
        generic_spin_polarization,
        gxtb_spin_polarization,
        gxtb_aes,
        gxtb_pre_scf_components,
        gxtb_model,
        gxtb_model_cache,
        shell_tb_runtime,
        cn,
        third_order,
        multipole,
        interactions,
        include_stabilizers,
        dispersion,
        external_electric_field,
        dcache,
        icache,
    )?;
    if let Some(contribution) = dense_fock {
        let nspin = wfn.nspin.max(1);
        if post_build.focks.len() != nspin {
            return Err(Error::InvalidInput(format!(
                "orbital-trial Fock channel mismatch: got {}, expected {nspin}",
                post_build.focks.len()
            )));
        }
        add_dense_fock_contribution_to_channels(
            contribution,
            structure,
            basis,
            overlap,
            &wfn.density,
            nspin,
            wfn.qsh.first().map(|charges| charges.view()),
            None,
            &mut post_build.focks[..nspin],
        )?;
    }
    let gradient =
        orbital_gradient_norm_from_focks_and_wavefunction(&post_build.focks, wfn, min_gap)?;
    Ok(OrbitalTrialPostStep {
        post_build,
        gradient,
    })
}

#[allow(clippy::too_many_arguments)]
fn timed_evaluate_wavefunction_scf_energy(
    iteration: usize,
    wfn: &Wavefunction,
    structure: &Structure,
    basis: &BasisSet,
    overlap: &Array2<f64>,
    h0_matrix: &Array2<f64>,
    hamiltonian: &CoreHamiltonian,
    coulomb: Option<&EffectiveCoulomb>,
    shell_cache: Option<&mut ShellCoulombCache>,
    shell_tb_runtime: Option<&mut GxtbShellTbRuntime>,
    generic_spin_polarization: Option<&SpinPolarization>,
    gxtb_spin_polarization: Option<&GxtbSpinPolarization>,
    gxtb_aes: Option<&GxtbAnisotropicElectrostatics>,
    gxtb_pre_scf_components: Option<&GxtbPreparedPreScfComponents>,
    gxtb_model: Option<&GxtbModel>,
    gxtb_model_cache: Option<&mut GxtbModelCache>,
    cn: Option<&[f64]>,
    third_order: Option<&ThirdOrderInteraction>,
    interactions: Option<&InteractionList>,
    include_stabilizers: bool,
    temperature: f64,
    dispersion: Option<&dyn DispersionType>,
    dcache: Option<&mut ContainerCache>,
    icache: Option<&mut ContainerCache>,
    multipole_input: &mut crate::coulomb::multipole::MultipoleInputScratch,
    multipole: Option<&Multipole>,
    external_electric_field: Option<[f64; 3]>,
    dense_fock: Option<&mut dyn DenseFockContribution>,
    dense_fock_generation: Option<DenseFockStateGeneration>,
    timing: Option<&mut ScfTimingSummary>,
) -> Result<f64> {
    let started = timing.as_ref().map(|_| Instant::now());
    let mut dense_fock_elapsed = Duration::default();
    let dense_fock_slot = timing.as_ref().map(|_| &mut dense_fock_elapsed);
    let energy = evaluate_wavefunction_scf_energy(
        iteration,
        wfn,
        structure,
        basis,
        overlap,
        h0_matrix,
        hamiltonian,
        coulomb,
        shell_cache,
        shell_tb_runtime,
        generic_spin_polarization,
        gxtb_spin_polarization,
        gxtb_aes,
        gxtb_pre_scf_components,
        gxtb_model,
        gxtb_model_cache,
        cn,
        third_order,
        interactions,
        include_stabilizers,
        temperature,
        dispersion,
        dcache,
        icache,
        multipole_input,
        multipole,
        external_electric_field,
        dense_fock,
        dense_fock_generation,
        dense_fock_slot,
    )?;
    if let (Some(stats), Some(started)) = (timing, started) {
        stats.energy_time += started.elapsed();
        stats.dense_fock_energy_time += dense_fock_elapsed;
        if dense_fock_elapsed > Duration::default() {
            stats.dense_fock_energy_calls += 1;
        }
    }
    Ok(energy)
}

#[allow(clippy::too_many_arguments)]
fn evaluate_trah_trial_state(
    iteration: usize,
    wfn: &mut Wavefunction,
    initial_energy: Option<f64>,
    hamiltonian: &CoreHamiltonian,
    structure: &Structure,
    basis: &BasisSet,
    h0_matrix: &Array2<f64>,
    overlap: &Array2<f64>,
    integrals: &crate::xtb::h0::HamiltonianIntegrals,
    sparse_cache: &crate::xtb::h0::SparseIntegralKernelCache,
    projection_cache: &crate::xtb::h0::MullikenProjectionCache,
    coulomb: Option<&EffectiveCoulomb>,
    mut shell_cache: Option<&mut ShellCoulombCache>,
    generic_spin_polarization: Option<&SpinPolarization>,
    gxtb_spin_polarization: Option<&GxtbSpinPolarization>,
    gxtb_aes: Option<&GxtbAnisotropicElectrostatics>,
    gxtb_pre_scf_components: Option<&GxtbPreparedPreScfComponents>,
    gxtb_model: Option<&GxtbModel>,
    mut gxtb_model_cache: Option<&mut GxtbModelCache>,
    mut shell_tb_runtime: Option<&mut GxtbShellTbRuntime>,
    cn: Option<&[f64]>,
    third_order: Option<&ThirdOrderInteraction>,
    energy_multipole: Option<&Multipole>,
    post_step_multipole: Option<&Multipole>,
    interactions: Option<&InteractionList>,
    include_stabilizers: bool,
    temperature: f64,
    dispersion: Option<&dyn DispersionType>,
    external_electric_field: Option<[f64; 3]>,
    mut dcache: Option<&mut ContainerCache>,
    mut icache: Option<&mut ContainerCache>,
    multipole_input: &mut crate::coulomb::multipole::MultipoleInputScratch,
    dense_fock: &mut Option<&mut dyn DenseFockContribution>,
    mut timing: Option<&mut ScfTimingSummary>,
    min_gap: f64,
) -> Result<TrahTrialEvaluation> {
    let mut energy = match initial_energy {
        Some(energy) => energy,
        None => timed_evaluate_wavefunction_scf_energy(
            iteration,
            wfn,
            structure,
            basis,
            overlap,
            h0_matrix,
            hamiltonian,
            coulomb,
            shell_cache.as_deref_mut(),
            shell_tb_runtime.as_deref_mut(),
            generic_spin_polarization,
            gxtb_spin_polarization,
            gxtb_aes,
            gxtb_pre_scf_components,
            gxtb_model,
            gxtb_model_cache.as_deref_mut(),
            cn,
            third_order,
            interactions,
            include_stabilizers,
            temperature,
            dispersion,
            dcache.as_deref_mut(),
            icache.as_deref_mut(),
            multipole_input,
            energy_multipole,
            external_electric_field,
            dense_fock_reborrow(dense_fock),
            None,
            timing.as_deref_mut(),
        )?,
    };
    let mut post_step = evaluate_orbital_trial_post_step(
        wfn,
        hamiltonian,
        structure,
        basis,
        h0_matrix,
        overlap,
        integrals,
        sparse_cache,
        coulomb,
        shell_cache.as_deref_mut(),
        generic_spin_polarization,
        gxtb_spin_polarization,
        gxtb_aes,
        gxtb_pre_scf_components,
        gxtb_model,
        gxtb_model_cache.as_deref_mut(),
        shell_tb_runtime.as_deref_mut(),
        cn,
        third_order,
        post_step_multipole,
        interactions,
        include_stabilizers,
        dispersion,
        external_electric_field,
        dcache.as_deref_mut(),
        icache.as_deref_mut(),
        dense_fock_reborrow(dense_fock),
        min_gap,
    )?;
    let refreshed_occupations = refresh_trah_trial_occupations_from_focks(
        wfn,
        &post_step.post_build.focks,
        wfn.nspin,
        temperature,
    )?;
    if refreshed_occupations {
        wfn.refresh_mulliken_channels_from_integrals_precomputed(
            integrals,
            sparse_cache,
            projection_cache,
        );
        energy = timed_evaluate_wavefunction_scf_energy(
            iteration,
            wfn,
            structure,
            basis,
            overlap,
            h0_matrix,
            hamiltonian,
            coulomb,
            shell_cache.as_deref_mut(),
            shell_tb_runtime.as_deref_mut(),
            generic_spin_polarization,
            gxtb_spin_polarization,
            gxtb_aes,
            gxtb_pre_scf_components,
            gxtb_model,
            gxtb_model_cache.as_deref_mut(),
            cn,
            third_order,
            interactions,
            include_stabilizers,
            temperature,
            dispersion,
            dcache.as_deref_mut(),
            icache.as_deref_mut(),
            multipole_input,
            energy_multipole,
            external_electric_field,
            dense_fock_reborrow(dense_fock),
            None,
            timing.as_deref_mut(),
        )?;
        post_step = evaluate_orbital_trial_post_step(
            wfn,
            hamiltonian,
            structure,
            basis,
            h0_matrix,
            overlap,
            integrals,
            sparse_cache,
            coulomb,
            shell_cache.as_deref_mut(),
            generic_spin_polarization,
            gxtb_spin_polarization,
            gxtb_aes,
            gxtb_pre_scf_components,
            gxtb_model,
            gxtb_model_cache.as_deref_mut(),
            shell_tb_runtime.as_deref_mut(),
            cn,
            third_order,
            post_step_multipole,
            interactions,
            include_stabilizers,
            dispersion,
            external_electric_field,
            dcache.as_deref_mut(),
            icache.as_deref_mut(),
            dense_fock_reborrow(dense_fock),
            min_gap,
        )?;
    }
    Ok(TrahTrialEvaluation { energy, post_step })
}

fn mixed_state_rmsd_between_wavefunctions(
    lhs: &Wavefunction,
    rhs: &Wavefunction,
    basis: &BasisSet,
    nat: usize,
    info: PotentialInfo,
) -> f64 {
    let mut left = Vec::new();
    let mut right = Vec::new();
    for_each_mixed_state_segment(lhs, basis, nat, info, |_, values| {
        left.extend_from_slice(values);
    });
    for_each_mixed_state_segment(rhs, basis, nat, info, |_, values| {
        right.extend_from_slice(values);
    });
    assert_eq!(
        left.len(),
        right.len(),
        "mixed-state RMSD vector length mismatch"
    );
    let len = left.len();
    if len == 0 {
        return 0.0;
    }
    let sum_sq = left
        .iter()
        .zip(right.iter())
        .map(|(a, b)| {
            let diff = a - b;
            diff * diff
        })
        .sum::<f64>();
    (sum_sq / len as f64).sqrt()
}

fn scf_convergence_status(
    energy_converged: bool,
    density_converged: bool,
    trah_active: bool,
    trah_orbital_state_converged: bool,
) -> ConvergenceStatus {
    let orbital_state_converged = if trah_active {
        trah_orbital_state_converged
    } else {
        density_converged
    };
    match (energy_converged, orbital_state_converged) {
        (true, true) => ConvergenceStatus::FullyConverged,
        (true, false) => ConvergenceStatus::EnergyConverged,
        (false, true) => ConvergenceStatus::DensityConverged,
        (false, false) => ConvergenceStatus::NotConverged,
    }
}

fn trah_scc_guard_allows_convergence(
    density_converged: bool,
    _delta_p: f64,
    _previous_delta_p: Option<f64>,
    _convergence_density: f64,
) -> bool {
    density_converged
}

fn trah_can_replace_diagonalization(
    trah_active: bool,
    _activated_this_macrocycle: bool,
    _zero_based_iteration: usize,
    _direct_molecular_trah_start: bool,
) -> bool {
    trah_active
}

impl TrahAoResponse for ScfAoSigmaResponse<'_> {
    fn response_focks(
        &mut self,
        problem: &OrbitalRotationProblem,
        step: ArrayView1<'_, f64>,
    ) -> Result<Vec<Array2<f64>>> {
        let sigma_started = Instant::now();
        #[cfg(test)]
        increment_trah_ao_sigma_response_calls();
        let mut density_response = problem.density_response(step)?;
        let mut response_focks =
            self.response_focks_for_density_response(problem, &density_response)?;
        if self.temperature <= 0.0 {
            self.record_sigma_call(sigma_started);
            return Ok(response_focks);
        }

        for _ in 0..TRAH_OCCUPATION_RESPONSE_MAX_ITERS {
            let next_density_response = problem.density_response_with_response_focks(
                step,
                &response_focks,
                self.temperature,
            )?;
            let delta = max_density_response_delta(&density_response, &next_density_response)?;
            density_response = next_density_response;
            response_focks =
                self.response_focks_for_density_response(problem, &density_response)?;
            if delta <= TRAH_OCCUPATION_RESPONSE_DENSITY_TOL {
                break;
            }
        }
        self.record_sigma_call(sigma_started);
        Ok(response_focks)
    }
}

fn max_density_response_delta(lhs: &[Array2<f64>], rhs: &[Array2<f64>]) -> Result<f64> {
    if lhs.len() != rhs.len() {
        return Err(Error::InvalidInput(format!(
            "TRAH occupation-response density channel count mismatch: lhs={} rhs={}",
            lhs.len(),
            rhs.len()
        )));
    }
    let mut max_delta = 0.0_f64;
    for (spin, (left, right)) in lhs.iter().zip(rhs.iter()).enumerate() {
        if left.dim() != right.dim() {
            return Err(Error::InvalidInput(format!(
                "TRAH occupation-response density channel {spin} shape mismatch: left {:?} right {:?}",
                left.dim(),
                right.dim()
            )));
        }
        for (a, b) in left.iter().zip(right.iter()) {
            let diff = (a - b).abs();
            if !diff.is_finite() {
                return Err(Error::Numerical(
                    "TRAH occupation-response density update produced a non-finite value"
                        .to_string(),
                ));
            }
            max_delta = max_delta.max(diff);
        }
    }
    Ok(max_delta)
}

fn capture_orbital_update_reference(wfn: &Wavefunction) -> Result<OrbitalUpdateReference> {
    let nspin = wfn.nspin.max(1);
    if !matches!(wfn.nspin, 1 | 2) {
        return Err(Error::InvalidInput(format!(
            "orbital update requires one or two spin channels, got {}",
            wfn.nspin
        )));
    }
    if wfn.coeff.len() != nspin || wfn.emo.len() != nspin {
        return Err(Error::InvalidInput(format!(
            "orbital-update reference channel mismatch: nspin={nspin}, coefficients={}, energies={}",
            wfn.coeff.len(),
            wfn.emo.len()
        )));
    }
    if wfn.focc.len() != wfn.raw_spin_channels() {
        return Err(Error::InvalidInput(format!(
            "orbital-update occupation-channel mismatch: got {}, expected {}",
            wfn.focc.len(),
            wfn.raw_spin_channels()
        )));
    }
    let mut occupations = Vec::with_capacity(nspin);
    for ispin in 0..nspin {
        let occupation = wfn.logical_occupation(ispin).ok_or_else(|| {
            Error::InvalidInput(format!(
                "orbital-update reference is missing logical occupation channel {ispin}"
            ))
        })?;
        if occupation.len() != wfn.coeff[ispin].ncols() || occupation.len() != wfn.emo[ispin].len()
        {
            return Err(Error::InvalidInput(format!(
                "orbital-update channel {ispin} length mismatch: occupations={}, coefficient columns={}, energies={}",
                occupation.len(),
                wfn.coeff[ispin].ncols(),
                wfn.emo[ispin].len()
            )));
        }
        occupations.push(occupation);
    }
    Ok(OrbitalUpdateReference {
        coefficients: wfn.coeff.clone(),
        energies: wfn.emo.clone(),
        occupations,
    })
}

fn assign_rotated_orbital_update(
    wfn: &mut Wavefunction,
    rotated_coefficients: Vec<Array2<f64>>,
    orbital_energies: Vec<Array1<f64>>,
) -> Result<()> {
    let nspin = wfn.nspin.max(1);
    if wfn.coeff.len() != nspin
        || wfn.emo.len() != nspin
        || rotated_coefficients.len() != nspin
        || orbital_energies.len() != nspin
    {
        return Err(Error::InvalidInput(format!(
            "rotated orbital-update channel mismatch: nspin={nspin}, coefficients={}, energies={}, rotated coefficients={}, rotated energies={}",
            wfn.coeff.len(),
            wfn.emo.len(),
            rotated_coefficients.len(),
            orbital_energies.len()
        )));
    }
    for ispin in 0..nspin {
        if rotated_coefficients[ispin].dim() != wfn.coeff[ispin].dim() {
            return Err(Error::InvalidInput(format!(
                "rotated coefficient channel {ispin} has dimension {:?}, expected {:?}",
                rotated_coefficients[ispin].dim(),
                wfn.coeff[ispin].dim()
            )));
        }
        if orbital_energies[ispin].len() != wfn.emo[ispin].len() {
            return Err(Error::InvalidInput(format!(
                "rotated orbital-energy channel {ispin} has length {}, expected {}",
                orbital_energies[ispin].len(),
                wfn.emo[ispin].len()
            )));
        }
        wfn.coeff[ispin].assign(&rotated_coefficients[ispin]);
        wfn.emo[ispin].assign(&orbital_energies[ispin]);
    }
    Ok(())
}

fn assign_orbital_update_occupations(
    wfn: &mut Wavefunction,
    occupations: &[Array1<f64>],
) -> Result<()> {
    let nspin = wfn.nspin.max(1);
    if wfn.focc.len() != wfn.raw_spin_channels() || occupations.len() != nspin {
        return Err(Error::InvalidInput(format!(
            "orbital-update occupation-channel mismatch: logical={nspin}, raw occupations={}, supplied={}",
            wfn.focc.len(),
            occupations.len()
        )));
    }
    for ispin in 0..nspin {
        if occupations[ispin].len() != wfn.focc[ispin].len() {
            return Err(Error::InvalidInput(format!(
                "orbital-update occupation channel {ispin} has length {}, expected {}",
                occupations[ispin].len(),
                wfn.focc[ispin].len()
            )));
        }
        wfn.focc[ispin].assign(&occupations[ispin]);
    }
    Ok(())
}

fn clone_fock_trace_snapshot(focks: &[Array2<f64>], nspin: usize) -> Vec<Array2<f64>> {
    focks
        .iter()
        .take(nspin.max(1))
        .map(|matrix| {
            let mut cloned = matrix.clone();
            symmetrize_fock_storage(&mut cloned);
            cloned
        })
        .collect()
}

fn clone_raw_h1_delta_trace_snapshot(
    focks: &[Array2<f64>],
    h0: &Array2<f64>,
    nspin: usize,
) -> Vec<Array2<f64>> {
    clone_fock_trace_snapshot(focks, nspin)
        .into_iter()
        .map(|fock| {
            if fock.dim() == h0.dim() {
                fock - h0
            } else {
                fock
            }
        })
        .collect()
}

fn should_apply_initial_magnetic_moment_seed(
    reused_in_memory_restart: bool,
    initial_guess: &InitialGuess,
) -> bool {
    !reused_in_memory_restart && !matches!(initial_guess, InitialGuess::Restart { .. })
}

/// Run SCF iterations
pub fn scf_iterate(
    structure: &Structure,
    basis: &BasisSet,
    hamiltonian: &CoreHamiltonian,
    settings: &ScfSettings,
) -> Result<ScfResult> {
    scf_iterate_with_cn(structure, basis, hamiltonian, settings, None)
}

/// Run SCF iterations with optional precomputed coordination numbers.
pub fn scf_iterate_with_cn(
    structure: &Structure,
    basis: &BasisSet,
    hamiltonian: &CoreHamiltonian,
    settings: &ScfSettings,
    cn: Option<&[f64]>,
) -> Result<ScfResult> {
    scf_iterate_with_cn_dispersion(structure, basis, hamiltonian, settings, cn, None, None)
}

/// Run SCF iterations with optional coordination numbers and dispersion runtime.
pub fn scf_iterate_with_cn_dispersion(
    structure: &Structure,
    basis: &BasisSet,
    hamiltonian: &CoreHamiltonian,
    settings: &ScfSettings,
    cn: Option<&[f64]>,
    dispersion: Option<&dyn DispersionType>,
    dcache: Option<&mut ContainerCache>,
) -> Result<ScfResult> {
    let mut settings_owned = settings.clone();
    if hamiltonian.is_gfn2() {
        let prepared = prepare_gfn2_scf_runtime(structure, basis, hamiltonian, cn)?;
        return scf_iterate_prepared_gfn2(
            structure,
            basis,
            hamiltonian,
            &mut settings_owned,
            cn,
            &prepared,
            dispersion,
            dcache,
        );
    }
    scf_iterate_with_coulomb_model(
        structure,
        basis,
        hamiltonian,
        None, // coulomb
        None, // spin_polarization
        &mut settings_owned,
        None, // shell_cache
        cn,
        None, // shell_selfenergy
        None, // multipole
        None, // third_order
        None, // geometry_cache
        None, // gxtb_aes
        None, // gxtb_pre_scf_components
        None, // gxtb_model
        None, // gxtb_model_cache
        None, // shell_tb_runtime
        None, // gxtb_spin_polarization
        None, // dense_fock
        None, // interactions
        dispersion,
        dcache,
        None, // icache
    )
}

pub(crate) fn scf_iterate_prepared_gfn2(
    structure: &Structure,
    basis: &BasisSet,
    hamiltonian: &CoreHamiltonian,
    settings: &mut ScfSettings,
    cn: Option<&[f64]>,
    prepared: &PreparedGfn2ScfRuntime,
    dispersion: Option<&dyn DispersionType>,
    dcache: Option<&mut ContainerCache>,
) -> Result<ScfResult> {
    debug_assert!(hamiltonian.is_gfn2());
    scf_iterate_with_coulomb_model(
        structure,
        basis,
        hamiltonian,
        None,
        None,
        settings,
        None,
        cn,
        None,
        Some(prepared.multipole()),
        Some(prepared.third_order()),
        Some(prepared.geometry()),
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        dispersion,
        dcache,
        None,
    )
}

pub(crate) fn scf_iterate_with_coulomb_model(
    structure: &Structure,
    basis: &BasisSet,
    hamiltonian: &CoreHamiltonian,
    coulomb: Option<&EffectiveCoulomb>,
    spin_polarization: Option<&SpinPolarization>,
    settings: &mut ScfSettings,
    mut shell_cache: Option<&mut ShellCoulombCache>,
    cn: Option<&[f64]>,
    shell_selfenergy: Option<&[f64]>,
    multipole: Option<&Multipole>,
    third_order: Option<&ThirdOrderInteraction>,
    geometry_cache: Option<&ScfGeometryCache>,
    gxtb_aes: Option<&GxtbAnisotropicElectrostatics>,
    gxtb_pre_scf_components: Option<&GxtbPreparedPreScfComponents>,
    gxtb_model: Option<&GxtbModel>,
    mut gxtb_model_cache: Option<&mut GxtbModelCache>,
    mut shell_tb_runtime: Option<&mut GxtbShellTbRuntime>,
    gxtb_spin_polarization: Option<&GxtbSpinPolarization>,
    mut dense_fock: Option<&mut dyn DenseFockContribution>,
    interactions: Option<&InteractionList>,
    dispersion: Option<&dyn DispersionType>,
    mut dcache: Option<&mut ContainerCache>,
    mut icache: Option<&mut ContainerCache>,
) -> Result<ScfResult> {
    if hamiltonian.is_gfn2() && third_order.is_none() {
        return Err(Error::InvalidInput(
            "missing prepared GFN2 third-order interaction".to_string(),
        ));
    }

    let target_electrons = reference_electron_count(hamiltonian, basis, structure);
    let target_occupation = reference_electron_occupation(hamiltonian, basis, structure);
    let spin =
        validate_spin_occupation_model(structure, target_electrons, spin_polarization.is_some())?;
    let generic_spin_polarization = if hamiltonian.is_gxtb() {
        None
    } else {
        spin_polarization
    };
    let nat = structure.natoms;
    let mixer_info = active_mixer_info(
        coulomb,
        third_order,
        generic_spin_polarization,
        dispersion,
        interactions,
        shell_tb_runtime.is_some() || gxtb_spin_polarization.is_some(),
        gxtb_aes.is_some(),
    );
    let mixer_block_dim = mixer_dimension(basis, nat, mixer_info).max(1);
    let mixer_dim = (spin.nspin.max(1) * mixer_block_dim).max(1);
    let owned_geometry_cache;
    let geometry = if let Some(cache) = geometry_cache {
        cache
    } else {
        owned_geometry_cache =
            build_scf_geometry_cache(hamiltonian, basis, structure, cn, shell_selfenergy, None)?;
        &owned_geometry_cache
    };

    let max_iter = settings.convergence.max_iter;
    let mut convergence_energy = settings.convergence.energy;
    if hamiltonian.is_gxtb() && (convergence_energy - 1.0e-6).abs() <= f64::EPSILON {
        convergence_energy = GXTB_DEFAULT_ENERGY_CONVERGENCE;
    }
    let mut convergence_density = settings.convergence.density;
    if hamiltonian.is_gxtb() && (convergence_density - 1.0e-5).abs() <= f64::EPSILON {
        convergence_density = GXTB_DEFAULT_DENSITY_CONVERGENCE;
    }
    let initial_guess = settings.initial_guess.clone();
    let level_shift = settings.level_shift;
    let temperature = settings.temperature;
    let gxtb_scf_policy = hamiltonian.is_gxtb().then(GxtbScfPolicy::recovered_default);
    let level_shift_projection_requested = level_shift
        .filter(|shift| shift.is_finite() && *shift > 0.0)
        .is_some()
        || gxtb_scf_policy
            .as_ref()
            .and_then(|policy| policy.automatic_level_shift)
            .filter(|shift| shift.is_finite() && *shift > 0.0)
            .is_some();
    let eigensolver_algorithm = settings.eigensolver;
    let build_xmat = settings.build_xmat;
    let collect_info = settings.collect_info;
    let collect_macrocycle_traces =
        settings.collect_macrocycle_traces || scf_env_flag("TB_SCF_TRACE_MACROCYCLES");
    let external_electric_field = settings.external_electric_field;

    let mut scf_info = ScfInfo::new(max_iter);
    let mut timing = ScfTimingSummary::from_env();
    let mut scratch = ScfScratch::new(structure, basis, basis.nao(), spin.nspin.max(1));

    if hamiltonian.is_gfn2() && multipole.is_none() {
        scratch.multipole = Some(Multipole::from_gfn2(structure, cn)?);
    }

    let resolved_mixer = resolve_auto_mixer(
        &settings.mixer,
        mixer_dim,
        structure,
        hamiltonian,
        spin,
        generic_spin_polarization,
    );
    let mut mixer = build_mixer(&resolved_mixer, mixer_dim);

    let reused_restart = settings.restart_wfn.is_some();
    let mut initial_wfn = if let Some(restart_wfn) = settings.restart_wfn.take() {
        restart_wfn
    } else {
        match &initial_guess {
            InitialGuess::Zero => {
                initial_guess_zero(hamiltonian, basis, structure, spin, target_electrons)?
            }
            InitialGuess::Sad => {
                if hamiltonian.is_gxtb() {
                    if let Some(components) = gxtb_pre_scf_components {
                        initial_guess_gxtb_eeqbc_seed(
                            hamiltonian,
                            basis,
                            structure,
                            spin,
                            target_electrons,
                            components.state.eeqbc_charges(),
                        )?
                    } else {
                        initial_guess_sad(hamiltonian, basis, structure, spin, target_electrons)?
                    }
                } else {
                    initial_guess_sad(hamiltonian, basis, structure, spin, target_electrons)?
                }
            }
            InitialGuess::Eeq => {
                if hamiltonian.is_gxtb() {
                    if let Some(components) = gxtb_pre_scf_components {
                        initial_guess_gxtb_eeqbc_seed(
                            hamiltonian,
                            basis,
                            structure,
                            spin,
                            target_electrons,
                            components.state.eeqbc_charges(),
                        )?
                    } else {
                        initial_guess_eeq(
                            hamiltonian,
                            basis,
                            structure,
                            geometry,
                            spin,
                            target_electrons,
                        )?
                    }
                } else {
                    initial_guess_eeq(
                        hamiltonian,
                        basis,
                        structure,
                        geometry,
                        spin,
                        target_electrons,
                    )?
                }
            }
            InitialGuess::Ceh => initial_guess_ceh(
                hamiltonian,
                basis,
                structure,
                spin,
                target_electrons,
                eigensolver_algorithm,
            )?,
            InitialGuess::Restart { path } => {
                initial_guess_restart(path, hamiltonian, basis, structure, spin, target_electrons)?
            }
        }
    };
    if should_apply_initial_magnetic_moment_seed(reused_restart, &initial_guess) {
        if let Some(moments) = settings.initial_magnetic_moments.as_deref() {
            if !hamiltonian.is_gxtb() {
                return Err(Error::InvalidInput(
                    "atom-resolved initial magnetic moments are supported only for g-xTB"
                        .to_string(),
                ));
            }
            apply_atom_resolved_initial_magnetic_moments(
                &mut initial_wfn,
                basis,
                structure,
                spin.nuhf,
                moments,
            )?;
        }
    }
    let mut wfn = RestartWavefunctionGuard::new(&mut settings.restart_wfn, initial_wfn);
    wfn.set_fractional_electron_occupation(target_occupation);
    let mut fock_diis = gxtb_scf_policy
        .as_ref()
        .map(|policy| FockDiisMixer::from_policy(basis.nao(), wfn.nspin.max(1), policy));
    let mut kdiis_controller = KdiisOrbitalController::new(settings.kdiis.clone());
    let mut autotrah_monitor = AutoTrahMonitor::new(settings.auto_trah);
    let mut trah_phase = TrahPhaseState::new(settings.trah);
    let mut trah_active: bool;

    #[cfg(test)]
    if std::env::var_os("TB_TEST_FAIL_SCF_AFTER_RESTART_MOVE").is_some() {
        return Err(Error::InvalidInput(
            "forced SCF failure after restart move".to_string(),
        ));
    }

    let integral_bundle = &geometry.integrals;
    let sparse_kernel_cache = &geometry.sparse_kernel_cache;
    let mulliken_projection_cache = &geometry.mulliken_projection_cache;
    let overlap = &integral_bundle.overlap;
    let h0_matrix = &geometry.h0_matrix;
    let spatial_projector_config = DiagnosticSpatialProjectorConfig::from_env()?;
    let periodic_replay_requested = periodic_spatial_replay::requested();
    let translation_blocks_policy = periodic_translation_blocks::activation_policy()?;
    let translation_blocks_requested = matches!(
        translation_blocks_policy,
        ActivationPolicy::Enabled | ActivationPolicy::ForcedDiagnostic
    );
    if periodic_replay_requested && translation_blocks_requested {
        return Err(Error::InvalidInput(
            "periodic spatial replay and periodic translation blocks are mutually exclusive"
                .to_string(),
        ));
    }
    if spatial_projector_config.is_some()
        && (periodic_replay_requested || translation_blocks_requested)
    {
        return Err(Error::InvalidInput(
            "molecular spatial projection and periodic eigensolver diagnostics are mutually exclusive"
                .to_string(),
        ));
    }
    let conflicting_scf_solver =
        settings.kdiis.enabled || settings.auto_trah.enabled || settings.trah.enabled;
    if (spatial_projector_config.is_some()
        || periodic_replay_requested
        || translation_blocks_requested)
        && conflicting_scf_solver
    {
        return Err(Error::InvalidInput(
            "g-xTB eigensolver diagnostics are incompatible with KDIIS/AutoTRAH/TRAH".to_string(),
        ));
    }
    if (spatial_projector_config.is_some()
        || periodic_replay_requested
        || translation_blocks_requested)
        && eigensolver_algorithm != ScfEigensolver::Sygvd
    {
        return Err(Error::InvalidInput(
            "g-xTB eigensolver diagnostics require the full SYGVD canonical audit".to_string(),
        ));
    }
    let range_i_requested = scf_env_flag("TB_GXTB_RANGE_I");
    if (periodic_replay_requested || translation_blocks_requested) && range_i_requested {
        return Err(Error::InvalidInput(
            "periodic g-xTB eigensolver diagnostics are incompatible with TB_GXTB_RANGE_I"
                .to_string(),
        ));
    }
    let translation_blocks_eligible = spatial_projector_config.is_none()
        && !periodic_replay_requested
        && !conflicting_scf_solver
        && eigensolver_algorithm == ScfEigensolver::Sygvd
        && !range_i_requested;
    let mut translation_block_solver = match translation_blocks_policy {
        ActivationPolicy::Disabled => None,
        ActivationPolicy::ForcedDiagnostic => Some(PeriodicTranslationBlockSolver::new(
            structure,
            basis,
            overlap,
            hamiltonian.is_gxtb(),
            temperature,
            wfn.nspin.max(1),
        )?),
        ActivationPolicy::Automatic | ActivationPolicy::Enabled if translation_blocks_eligible => {
            PeriodicTranslationBlockSolver::new_if_applicable(
                structure,
                basis,
                overlap,
                hamiltonian.is_gxtb(),
                temperature,
                wfn.nspin.max(1),
            )?
        }
        ActivationPolicy::Automatic | ActivationPolicy::Enabled => None,
    };
    let translation_blocks_active = translation_block_solver.is_some();
    if let Some(contribution) = dense_fock.as_deref_mut() {
        contribution.set_periodic_translation_blocks_active(translation_blocks_active);
    }
    let periodic_diagnostic_requested = periodic_replay_requested || translation_blocks_active;
    let eigensolver_diagnostic_requested =
        spatial_projector_config.is_some() || periodic_diagnostic_requested;
    let mut periodic_replay = if periodic_replay_requested {
        Some(PeriodicSpatialReplay::new(
            structure,
            basis,
            overlap,
            hamiltonian.is_gxtb(),
            temperature,
            wfn.nspin.max(1),
        )?)
    } else {
        None
    };
    let mut spatial_projector = spatial_projector_config
        .map(|config| {
            DiagnosticSpatialProjector::new(
                config,
                structure,
                basis,
                overlap,
                target_electrons,
                hamiltonian.is_gxtb(),
                temperature,
                wfn.nspin,
            )
        })
        .transpose()?;
    let dense_fock_active = dense_fock.is_some();
    let dense_fock_preserves_exact_blocks = dense_fock
        .as_deref()
        .map(DenseFockContribution::preserves_exact_scf_blocks)
        .unwrap_or(true);
    let orthogonal_fock_requested = !dense_fock_active
        && std::env::var_os("TB_EXPERIMENT_ORTHOGONAL_FOCK").is_some()
        && matches!(eigensolver_algorithm, ScfEigensolver::Sygvd)
        && level_shift.is_none();

    let block_prepare_started = timing.as_ref().map(|_| Instant::now());
    let mut block_eigensolver = if eigensolver_diagnostic_requested
        || orthogonal_fock_requested
        || (dense_fock_active && !dense_fock_preserves_exact_blocks)
    {
        None
    } else {
        ScfBlockEigensolver::from_exact_scf_graph(
            basis,
            integral_bundle,
            h0_matrix,
            eigensolver_algorithm,
        )?
    };
    if let (Some(stats), Some(started)) = (timing.as_mut(), block_prepare_started) {
        if block_eigensolver.is_some() {
            stats.eigensolver_prepare_time += started.elapsed();
        }
    }

    let eigensolver_prepare_started = timing.as_ref().map(|_| Instant::now());
    let mut eigensolver = if block_eigensolver.is_none() {
        let mut solver =
            GeneralizedEigenSolver::with_algorithm(overlap.nrows(), eigensolver_algorithm)?;
        solver.prepare_overlap(overlap)?;
        Some(solver)
    } else {
        None
    };
    if let (Some(stats), Some(started)) = (timing.as_mut(), eigensolver_prepare_started) {
        if eigensolver.is_some() {
            stats.eigensolver_prepare_time += started.elapsed();
        }
    }

    const PARALLEL_SPIN_SUBTEAM_MIN_AO: usize = 1024;
    let parallel_spin_solve_requested = crate::parallel::thread_count(2, 2, 1) > 1;
    let parallel_spin_subteam_workers = (overlap.nrows() >= PARALLEL_SPIN_SUBTEAM_MIN_AO)
        .then(algebra::threading::requested_thread_budget)
        .flatten()
        .map(|budget| budget / 2)
        .filter(|&workers| workers >= 2);
    let parallel_spin_prepare_started = timing.as_ref().map(|_| Instant::now());
    let mut parallel_spin_eigensolvers = if parallel_spin_solve_requested
        && !eigensolver_diagnostic_requested
        && block_eigensolver.is_none()
        && !orthogonal_fock_requested
        && wfn.nspin > 1
    {
        let mut solvers = Vec::with_capacity(wfn.nspin);
        for _ in 0..wfn.nspin {
            let mut solver =
                GeneralizedEigenSolver::with_algorithm(overlap.nrows(), eigensolver_algorithm)?;
            solver.prepare_overlap(overlap)?;
            solvers.push(solver);
        }
        Some(solvers)
    } else {
        None
    };
    if let (Some(stats), Some(started)) = (timing.as_mut(), parallel_spin_prepare_started) {
        if parallel_spin_eigensolvers.is_some() {
            stats.eigensolver_prepare_time += started.elapsed();
        }
    }

    let mut subspace_eigensolver = if !eigensolver_diagnostic_requested
        && block_eigensolver.is_none()
        && parallel_spin_eigensolvers.is_none()
        && !orthogonal_fock_requested
        && wfn.nspin == 1
    {
        ScfSubspaceSolver::maybe_new(overlap.nrows(), eigensolver_algorithm)?
    } else {
        None
    };

    let mut orthogonal_fock_cache = if orthogonal_fock_requested {
        let orthogonal_started = timing.as_ref().map(|_| Instant::now());
        let dense_eigensolver = eigensolver
            .as_mut()
            .expect("orthogonal Fock cache requires the dense SCF eigensolver");
        let cache = OrthogonalFockCache::new_with_transform(
            h0_matrix,
            overlap,
            basis,
            integral_bundle,
            |matrix| dense_eigensolver.reduce_prepared_symmetric_in_place(matrix),
        )?;
        if let (Some(stats), Some(started)) = (timing.as_mut(), orthogonal_started) {
            stats.eigensolver_prepare_time += started.elapsed();
        }
        Some(cache)
    } else {
        None
    };
    let use_standard_fock = orthogonal_fock_cache.is_some();
    if let Some(block_solver) = block_eigensolver.as_ref() {
        if diagnostic_env_var_os!("TB_DEBUG_BLOCK_SCF").is_some() {
            eprintln!(
                "DBG_BLOCK_SCF blocks={} max_block_size={} sizes={:?} nao={}",
                block_solver.block_count(),
                block_solver.max_block_size(),
                block_solver.block_sizes(),
                overlap.nrows()
            );
        }
    }
    let mut range_i_fock_backups: Vec<Array2<f64>> = Vec::new();

    debug_print_atomic_multipoles_if_requested(
        &wfn,
        structure,
        "iter-0-initial",
        Some(0),
        "initial",
    );

    let symmetrize_blocks_enabled =
        settings.symmetrize_blocks || scf_env_flag("TB_SCF_SYMMETRIZE_BLOCKS");
    let gxtb_range_i_enabled = scf_env_flag("TB_GXTB_RANGE_I");
    if gxtb_range_i_enabled
        && hamiltonian.is_gxtb()
        && (eigensolver_algorithm != ScfEigensolver::Sygvd || temperature > 0.0)
    {
        return Err(Error::InvalidInput(
            "TB_GXTB_RANGE_I requires the zero-temperature g-xTB sygvd path".to_string(),
        ));
    }
    let debug_scf_experiments = diagnostic_env_var_os!("TB_DEBUG_SCF_EXPERIMENTS").is_some();
    if debug_scf_experiments {
        eprintln!(
            "DBG_SCF_EXPERIMENTS symmetrize_blocks={} kt={:.6e}",
            symmetrize_blocks_enabled, temperature,
        );
    }

    let mut energy_prev = 0.0;
    let mut previous_delta_p: Option<f64> = None;
    let mut previous_gap: Option<f64> = None;
    let mut gxtb_convergence_latch = GxtbReleasedConvergenceLatch::default();
    let mut range_i_last_limits: Vec<Option<usize>> = vec![None; wfn.nspin.max(1)];
    let mut next_dense_fock_generation: Option<DenseFockStateGeneration> = None;
    for iter in 0..max_iter {
        if iter + 1 == max_iter
            && translation_block_solver
                .as_ref()
                .is_some_and(|solver| solver.cycle() == TranslationBlockCycle::Constrained)
        {
            translation_block_solver
                .as_mut()
                .expect("iteration-limit audit requires translation solver state")
                .begin_iteration_limit_audit();
            gxtb_convergence_latch = GxtbReleasedConvergenceLatch::default();
        }
        let translation_block_cycle = translation_block_solver
            .as_ref()
            .map(PeriodicTranslationBlockSolver::cycle);
        let mut translation_block_density_current = false;
        let iter_started = timing.as_ref().map(|_| Instant::now());
        let mut trace_source_density: Option<Vec<Array2<f64>>> = None;
        let mut trace_source_atomic_charges: Option<Vec<Array1<f64>>> = None;
        let mut trace_source_shell_charges: Option<Vec<Array1<f64>>> = None;
        let mut trace_source_dipoles: Option<Vec<Array2<f64>>> = None;
        let mut trace_source_quadrupoles_fortran: Option<Vec<Array2<f64>>> = None;
        let mut trace_mixer_source_vector: Option<Array1<f64>> = None;
        let mut trace_mixer_output_vector: Option<Array1<f64>> = None;
        let mut trace_mixer_residual_vector: Option<Array1<f64>> = None;
        let mut trace_raw_fock: Option<Vec<Array2<f64>>> = None;
        let mut trace_raw_h1_delta_fock: Option<Vec<Array2<f64>>> = None;
        let mut trace_diis_fock: Option<Vec<Array2<f64>>> = None;
        let mut trace_solved_fock: Option<Vec<Array2<f64>>> = None;
        let mut trace_diis_applied = false;
        let mut trace_diis_coefficients: Option<Array1<f64>> = None;
        let mut trace_diis_coefficients_accepted = false;
        let mut gxtb_fock_error_rmsd: Option<f64> = None;
        let mut trah_activated_this_macrocycle = false;
        let spatial_cycle = spatial_projector
            .as_ref()
            .map(DiagnosticSpatialProjector::cycle);
        trah_active = trah_phase.active();
        if iter > 0 && !hamiltonian.is_gxtb() && !trah_phase.suspend_mixer_extrapolation() {
            let mixer_next_started = timing.as_ref().map(|_| Instant::now());
            mixer.next()?;
            if let (Some(stats), Some(started)) = (timing.as_mut(), mixer_next_started) {
                stats.mixer_next_time += started.elapsed();
            }
            let mixer_get_started = timing.as_ref().map(|_| Instant::now());
            mixer_get_into_wfn(&*mixer, &mut wfn, basis, nat, mixer_info);
            if let (Some(stats), Some(started)) = (timing.as_mut(), mixer_get_started) {
                stats.mixer_get_time += started.elapsed();
            }
        }

        if symmetrize_blocks_enabled {
            if let Some(block_solver) = block_eigensolver.as_ref() {
                let projected =
                    block_solver.symmetrize_equivalent_block_state(&mut wfn, basis, structure)?;
                if projected {
                    next_dense_fock_generation = None;
                }
                if debug_scf_experiments && projected {
                    eprintln!("DBG_SCF_EXPERIMENTS iter={} symmetrized=input", iter + 1);
                }
            }
        }

        if let Some(ref mut multipole) = scratch.multipole {
            let _ = multipole.update(structure, cn);
        }

        let mut effective_level_shift = gxtb_scf_policy
            .as_ref()
            .and_then(|policy| policy.level_shift_for_cycle(iter, previous_gap, level_shift))
            .or(level_shift.filter(|shift| !hamiltonian.is_gxtb() && *shift > 0.0));
        let level_shift_inputs =
            if iter > 0 && effective_level_shift.is_some_and(|shift| shift > 0.0) {
                let nspin = wfn.nspin.max(1);
                if wfn.coeff.len() != nspin {
                    return Err(Error::InvalidInput(format!(
                        "level-shift coefficient-channel mismatch: got {}, expected {nspin}",
                        wfn.coeff.len()
                    )));
                }
                let mut inputs = Vec::with_capacity(nspin);
                for ispin in 0..nspin {
                    let occupation =
                        previous_occupation_for_logical_spin(&wfn, ispin).ok_or_else(|| {
                            Error::InvalidInput(format!(
                                "level shift is missing occupation channel {ispin}"
                            ))
                        })?;
                    inputs.push((ispin, wfn.coeff[ispin].clone(), occupation));
                }
                Some(inputs)
            } else {
                None
            };
        let orbital_update_requested =
            settings.kdiis.enabled || settings.auto_trah.enabled || trah_active;
        let orbital_update_rollback_wfn = orbital_update_requested.then(|| wfn.clone());
        let orbital_update_reference = if orbital_update_requested {
            Some(capture_orbital_update_reference(&wfn)?)
        } else {
            None
        };

        if let Some(subspace_solver) = subspace_eigensolver.as_mut() {
            subspace_solver.capture_from_wavefunction(&wfn, temperature, iter);
        }

        if collect_macrocycle_traces {
            let source_nspin = wfn.nspin.max(1);
            if wfn.density.len() != source_nspin
                || wfn.qat.len() != source_nspin
                || wfn.qsh.len() != source_nspin
                || wfn.dpat.len() != source_nspin
                || wfn.qpat.len() != source_nspin
            {
                return Err(Error::InvalidInput(format!(
                    "macrocycle trace channel mismatch: nspin={source_nspin}, density={}, atom charges={}, shell charges={}, dipoles={}, quadrupoles={}",
                    wfn.density.len(),
                    wfn.qat.len(),
                    wfn.qsh.len(),
                    wfn.dpat.len(),
                    wfn.qpat.len()
                )));
            }
            trace_source_density = Some(wfn.density.clone());
            trace_source_atomic_charges = Some(wfn.qat.clone());
            trace_source_shell_charges = Some(wfn.qsh.clone());
            trace_source_dipoles = Some(wfn.dpat.clone());
            trace_source_quadrupoles_fortran = Some(wfn.qpat.clone());
            trace_mixer_source_vector =
                Some(mixed_state_vector_from_wfn(&wfn, basis, nat, mixer_info));
        }

        if matches!(spatial_cycle, Some(SpatialProjectorCycle::Approximate)) {
            let projector = spatial_projector
                .as_mut()
                .expect("spatial projector cycle requires spatial projector state");
            let coefficients = wfn.coeff.first_mut().ok_or_else(|| {
                Error::InvalidInput(
                    "spatial projector is missing the restricted coefficient buffer".to_string(),
                )
            })?;
            projector.swap_coefficients_before_fock(coefficients);
        }

        let build_started = timing.as_ref().map(|_| Instant::now());
        let potential_started = timing.as_ref().map(|_| Instant::now());
        {
            let dcache_mut = dcache.as_deref_mut();
            let icache_mut = icache.as_deref_mut();
            update_scc_potential_for_fock(
                hamiltonian,
                &wfn,
                structure,
                basis,
                coulomb,
                shell_cache.as_deref_mut(),
                generic_spin_polarization,
                gxtb_spin_polarization,
                gxtb_aes,
                gxtb_pre_scf_components,
                gxtb_model,
                gxtb_model_cache.as_deref_mut(),
                shell_tb_runtime.as_deref_mut(),
                cn,
                third_order,
                multipole,
                interactions,
                settings.include_stabilizers,
                dispersion,
                external_electric_field,
                dcache_mut,
                icache_mut,
                &mut scratch,
            )?;
        }
        let potential_elapsed = potential_started.map(|started| started.elapsed());
        debug_print_potential_if_requested(iter + 1, &scratch.scc_potential);

        let h0_assembly_started = timing.as_ref().map(|_| Instant::now());
        if let Some(orthogonal_fock_cache) = orthogonal_fock_cache.as_mut() {
            if wfn.nspin == 2 {
                if wfn.coeff.len() < 2 {
                    return Err(Error::InvalidInput(
                        "missing spin-channel coefficient buffers".to_string(),
                    ));
                }
                let potential = &scratch.scc_potential;
                let (up_slice, down_slice) = wfn.coeff.split_at_mut(1);
                orthogonal_fock_cache.build_spin_polarized_updown_pair_into(
                    &mut up_slice[0],
                    &mut down_slice[0],
                    potential,
                )?;
            } else {
                if wfn.coeff.is_empty() {
                    return Err(Error::InvalidInput(
                        "missing coefficient buffer for closed-shell SCF".to_string(),
                    ));
                }
                let potential = &scratch.scc_potential;
                orthogonal_fock_cache.build_restricted_into(&mut wfn.coeff[0], potential, 0);
            }
        } else {
            let nspin = wfn.nspin;
            build_ao_fock_channels_from_scratch(
                &mut wfn.coeff,
                nspin,
                hamiltonian.is_gxtb(),
                h0_matrix,
                overlap,
                &scratch.scc_potential,
                basis,
                integral_bundle,
                sparse_kernel_cache,
            )?;
        }
        if let (Some(stats), Some(started)) = (timing.as_mut(), h0_assembly_started) {
            stats.fock_h0_assembly_time += started.elapsed();
        }
        let dense_add_started = timing.as_ref().map(|_| Instant::now());
        if let Some(contribution) = dense_fock.as_mut() {
            let nspin = wfn.nspin;
            let Wavefunction {
                density,
                coeff,
                qsh,
                ..
            } = &mut *wfn;
            let charge_shell_charges = qsh.first().map(|charges| charges.view());
            add_dense_fock_contribution_to_channels(
                *contribution,
                structure,
                basis,
                overlap,
                density,
                nspin,
                charge_shell_charges,
                next_dense_fock_generation.take(),
                &mut coeff[..nspin],
            )?;
            if let (Some(stats), Some(started)) = (timing.as_mut(), dense_add_started) {
                stats.dense_fock_add_time += started.elapsed();
                stats.dense_fock_add_calls += 1;
            }
        }
        // Rust Fock builders may leave the redundant triangle in scratch
        // storage. The released g-xTB mixer consumes a complete symmetric AO
        // matrix, so canonicalize the physical buffer before both the raw-Fock
        // boundary capture and the full-Fock DIIS handoff.
        if fock_diis.is_some() {
            let nspin = wfn.nspin.max(1);
            for fock in wfn.coeff.iter_mut().take(nspin) {
                symmetrize_fock_storage(fock);
            }
        }
        let trace_nspin = wfn.nspin.max(1);
        if wfn.coeff.len() != trace_nspin {
            return Err(Error::InvalidInput(format!(
                "SCF Fock channel mismatch: got {}, expected {trace_nspin}",
                wfn.coeff.len()
            )));
        }
        if collect_macrocycle_traces {
            trace_raw_fock = Some(clone_fock_trace_snapshot(&wfn.coeff, trace_nspin));
            trace_raw_h1_delta_fock = Some(clone_raw_h1_delta_trace_snapshot(
                &wfn.coeff,
                h0_matrix,
                trace_nspin,
            ));
        }
        if settings.auto_trah.enabled && !trah_active {
            if let Some(reference) = orbital_update_reference.as_ref() {
                let raw_focks = trace_raw_fock
                    .as_ref()
                    .cloned()
                    .unwrap_or_else(|| clone_fock_trace_snapshot(&wfn.coeff, trace_nspin));
                if raw_focks.len() != trace_nspin {
                    return Err(Error::InvalidInput(format!(
                        "AutoTRAH Fock channel mismatch: got {}, expected {trace_nspin}",
                        raw_focks.len()
                    )));
                }
                let problem = OrbitalRotationProblem::build(
                    &raw_focks,
                    &reference.coefficients,
                    &reference.energies,
                    &reference.occupations,
                    trace_nspin,
                    settings.trah.min_gap,
                )?;
                let raw_gradient_norm = problem.gradient_norm();
                let recommendation = autotrah_monitor.record_gradient(iter + 1, raw_gradient_norm);
                if diagnostic_env_var_os!("TB_DEBUG_AUTOTRAH").is_some() {
                    eprintln!(
                        "DBG_AUTOTRAH iter={} pairs={} first_g={:.6e} raw_gradient={:.6e} recommend={:?}",
                        iter + 1,
                        problem.layout.len(),
                        problem.gradient.first().copied().unwrap_or(0.0),
                        raw_gradient_norm,
                        recommendation
                    );
                }
                if apply_autotrah_recommendation(
                    recommendation,
                    settings.trah,
                    &mut trah_phase,
                    &mut trah_active,
                    &mut trah_activated_this_macrocycle,
                    &mut effective_level_shift,
                ) {
                    kdiis_controller.reset();
                    mixer.reset();
                    if let Some(fock_diis) = fock_diis.as_mut() {
                        fock_diis.reset();
                    }
                }
            }
        }
        if trah_phase.allow_fock_diis() {
            if let Some(fock_diis) = fock_diis.as_mut() {
                let nspin = wfn.nspin.max(1);
                if wfn.coeff.len() != nspin {
                    return Err(Error::InvalidInput(format!(
                        "Fock-DIIS channel mismatch: got {}, expected {nspin}",
                        wfn.coeff.len()
                    )));
                }
                trace_diis_applied =
                    fock_diis.extrapolate_for_cycle(iter, &mut wfn.coeff[..nspin], previous_gap)?;
                trace_diis_coefficients_accepted = fock_diis.last_coefficients_accepted();
                trace_diis_coefficients = fock_diis.last_coefficients().cloned();
                gxtb_fock_error_rmsd = fock_diis.latest_error_rmsd();
            }
        }
        if collect_macrocycle_traces {
            trace_diis_fock = Some(clone_fock_trace_snapshot(&wfn.coeff, trace_nspin));
        }
        if trah_phase.active() {
            effective_level_shift = None;
        }
        if let (Some(shift), Some(inputs)) = (effective_level_shift, level_shift_inputs.as_ref()) {
            for (ispin, previous_coeff, previous_occ) in inputs {
                apply_virtual_level_shift(
                    &mut wfn.coeff[*ispin],
                    overlap,
                    previous_coeff,
                    previous_occ,
                    shift,
                );
            }
        }
        if collect_macrocycle_traces {
            trace_solved_fock = Some(clone_fock_trace_snapshot(&wfn.coeff, trace_nspin));
        }
        let periodic_replay_focks = periodic_replay
            .as_ref()
            .map(|_| clone_fock_trace_snapshot(&wfn.coeff, trace_nspin));
        let orbital_problem_requested =
            settings.kdiis.enabled || settings.auto_trah.enabled || trah_active;
        let orbital_fock_snapshot =
            orbital_problem_requested.then(|| clone_fock_trace_snapshot(&wfn.coeff, trace_nspin));
        let orbital_problem = if let (Some(reference), Some(focks)) = (
            orbital_update_reference.as_ref(),
            orbital_fock_snapshot.as_ref(),
        ) {
            if focks.len() != trace_nspin {
                return Err(Error::InvalidInput(format!(
                    "orbital-update Fock channel mismatch: got {}, expected {trace_nspin}",
                    focks.len()
                )));
            }
            let min_gap = if trah_active {
                settings.trah.min_gap
            } else {
                settings.kdiis.min_gap
            };
            Some(OrbitalRotationProblem::build(
                focks,
                &reference.coefficients,
                &reference.energies,
                &reference.occupations,
                trace_nspin,
                min_gap,
            )?)
        } else {
            None
        };
        let mut orbital_gradient = if let Some(problem) = orbital_problem.as_ref() {
            problem.gradient_norm()
        } else if collect_info || settings.progress_callback.is_some() {
            let nspin = wfn.nspin.max(1);
            if wfn.coeff.len() != nspin || wfn.density.len() != nspin {
                return Err(Error::InvalidInput(format!(
                    "orbital-gradient channel mismatch: nspin={nspin}, Focks={}, densities={}",
                    wfn.coeff.len(),
                    wfn.density.len()
                )));
            }
            let gradient_focks = clone_fock_trace_snapshot(&wfn.coeff, nspin);
            crate::scf::orbital_gradient::spin_orbital_gradient_stats(
                &gradient_focks,
                &wfn.density,
                overlap.view(),
                nspin,
            )?
            .rms
        } else {
            0.0
        };
        if let Some(stats) = timing.as_mut() {
            if let Some(started) = build_started {
                stats.fock_build_time += started.elapsed();
            }
            if let Some(elapsed) = potential_elapsed {
                stats.scc_potential_time += elapsed;
            }
            stats.fock_calls += 1;
        }
        if let Some(fock) = wfn.coeff.first() {
            debug_print_fock_if_requested(iter + 1, fock);
        }

        if !hamiltonian.is_gxtb() && !trah_phase.suspend_mixer_extrapolation() {
            let mixer_set_started = timing.as_ref().map(|_| Instant::now());
            mixer_set_from_wfn(&mut *mixer, &wfn, basis, nat, mixer_info);
            if let (Some(stats), Some(started)) = (timing.as_mut(), mixer_set_started) {
                stats.mixer_set_time += started.elapsed();
            }
        }

        let debug_projectors_requested = diagnostic_env_var!("TB_DEBUG_PROJECTOR").is_ok();
        let mut reduced_debug_solutions: Vec<Option<ReducedDebugSolution>> =
            Vec::with_capacity(wfn.nspin.max(1));
        let mut range_i_limits: Vec<Option<usize>> = vec![None; wfn.nspin.max(1)];
        let mut orbital_update_applied = false;
        let mut orbital_update_density_current = false;
        let mut orbital_update_occupations: Option<Vec<Array1<f64>>> = None;
        let mut trah_step_diagnostics: Option<TrahStepDiagnostics> = None;
        let mut accepted_trah_step_norm: Option<f64> = None;
        let mut trah_diagonalization_suspended = false;
        if let (Some(problem), Some(reference), Some(focks)) = (
            orbital_problem.as_ref(),
            orbital_update_reference.as_ref(),
            orbital_fock_snapshot.as_ref(),
        ) {
            let nspin = trace_nspin;
            let direct_molecular_trah_start = settings.trah.enabled
                && iter == 0
                && structure.periodic == mctc::io::PeriodicBoundary::None;
            let trah_can_replace_diagonalization = trah_can_replace_diagonalization(
                trah_active,
                trah_activated_this_macrocycle,
                iter,
                direct_molecular_trah_start,
            );
            trah_diagonalization_suspended = trah_can_replace_diagonalization;
            let mut proposed_trah_diagnostics: Option<TrahStepDiagnostics> = None;
            let proposed_step = if trah_can_replace_diagonalization {
                let trah_settings = trah_phase.settings_for_micro_solve(settings.trah);
                let trah_controller = TrahOrbitalController::new(trah_settings);
                if trah_controller.enabled() {
                    let trah_previous_energy = if iter == 0 {
                        let effective_multipole = scratch.multipole.as_ref().or(multipole);
                        evaluate_wavefunction_scf_energy(
                            iter + 1,
                            &wfn,
                            structure,
                            basis,
                            overlap,
                            h0_matrix,
                            hamiltonian,
                            coulomb,
                            shell_cache.as_deref_mut(),
                            shell_tb_runtime.as_deref_mut(),
                            generic_spin_polarization,
                            gxtb_spin_polarization,
                            gxtb_aes,
                            gxtb_pre_scf_components,
                            gxtb_model,
                            gxtb_model_cache.as_deref_mut(),
                            cn,
                            third_order,
                            interactions,
                            settings.include_stabilizers,
                            temperature,
                            dispersion,
                            dcache.as_deref_mut(),
                            icache.as_deref_mut(),
                            &mut scratch.multipole_input,
                            effective_multipole,
                            external_electric_field,
                            dense_fock_reborrow(&mut dense_fock),
                            None,
                            None,
                        )?
                    } else {
                        energy_prev
                    };
                    let trah_multipole = multipole.or(scratch.multipole.as_ref());
                    let mut ao_response = ScfAoSigmaResponse::new(
                        &wfn,
                        hamiltonian,
                        structure,
                        basis,
                        overlap,
                        integral_bundle,
                        sparse_kernel_cache,
                        mulliken_projection_cache,
                        coulomb,
                        generic_spin_polarization,
                        gxtb_spin_polarization,
                        gxtb_aes,
                        gxtb_pre_scf_components,
                        gxtb_model,
                        cn,
                        third_order,
                        trah_multipole,
                        interactions,
                        settings.include_stabilizers,
                        dispersion,
                        external_electric_field,
                        dense_fock_reborrow(&mut dense_fock),
                        temperature,
                        timing.as_mut(),
                    )?;
                    match trah_controller.solve(problem, Some(&mut ao_response))? {
                        Some(result) => {
                            let _micro_residual = result.residual_norm;
                            let _micro_iterations = result.iterations;
                            let _micro_alpha = result.alpha;
                            let step_norm = vector_norm(result.step.view());
                            proposed_trah_diagnostics = Some(TrahStepDiagnostics {
                                previous_energy: trah_previous_energy,
                                previous_gradient: problem.gradient_norm(),
                                predicted_reduction: result.predicted_reduction,
                                step_norm,
                                trust_radius: trah_phase.trust_radius(),
                                trust_radius_hit: result.trust_radius_hit,
                            });
                            Some(result.step)
                        }
                        None => None,
                    }
                } else {
                    None
                }
            } else if trah_phase.allow_kdiis()
                && kdiis_controller.enabled()
                && iter + 1 >= settings.kdiis.start_iteration.max(1)
            {
                kdiis_controller.proposed_step(problem)?
            } else {
                None
            };

            if nspin > 0 {
                if let Some(step) = proposed_step {
                    let max_rotation_norm = if trah_active {
                        trah_phase.trust_radius()
                    } else {
                        settings.kdiis.max_rotation_norm
                    };
                    if !orbital_step_is_acceptable(problem, step.view(), max_rotation_norm) {
                        if trah_active {
                            if let Some(diagnostics) = proposed_trah_diagnostics {
                                let rejection_input = TrahStepAcceptanceInput {
                                    previous_energy: diagnostics.previous_energy,
                                    trial_energy: f64::INFINITY,
                                    previous_gradient: diagnostics.previous_gradient,
                                    trial_gradient: f64::INFINITY,
                                    predicted_reduction: diagnostics.predicted_reduction,
                                    step_norm: diagnostics.step_norm,
                                    trust_radius: diagnostics.trust_radius,
                                    trust_radius_hit: diagnostics.trust_radius_hit,
                                };
                                let rejection = trah_step_acceptance(rejection_input);
                                record_trah_step_monitor(
                                    &mut scf_info,
                                    iter + 1,
                                    0,
                                    rejection_input,
                                    rejection,
                                );
                                trah_phase.apply_acceptance(rejection);
                            }
                        } else {
                            kdiis_controller.reset();
                        }
                    } else {
                        if trah_active {
                            let trah_settings = trah_phase.settings_for_micro_solve(settings.trah);
                            let trial = trah_trial_wavefunction_from_step(
                                &wfn,
                                reference,
                                focks,
                                problem,
                                step.view(),
                                nspin,
                                trah_settings,
                            )?;
                            *wfn = trial;
                            orbital_update_density_current = true;
                        } else {
                            let rotated = apply_orbital_rotation(
                                &reference.coefficients,
                                &problem.layout,
                                step.view(),
                                nspin,
                                ScfTrahOrbitalUpdate::Taylor,
                            )?;
                            let orbital_energies =
                                rotated_projected_fock_diagonal(focks, &rotated, nspin)?;
                            assign_rotated_orbital_update(&mut wfn, rotated, orbital_energies)?;
                            orbital_update_occupations =
                                Some(reference.occupations.iter().take(nspin).cloned().collect());
                        }
                        trah_step_diagnostics = proposed_trah_diagnostics;
                        for slot in range_i_last_limits.iter_mut().take(nspin) {
                            *slot = Some(overlap.nrows());
                        }
                        orbital_update_applied = true;
                    }
                }
            }
        }
        let mut spatial_local_report = None;
        if let (Some(cycle), Some(projector)) = (spatial_cycle, spatial_projector.as_mut()) {
            match cycle {
                SpatialProjectorCycle::CanonicalSeed => {
                    let fock = wfn.coeff.first().ok_or_else(|| {
                        Error::InvalidInput(
                            "spatial projector is missing the seed Fock buffer".to_string(),
                        )
                    })?;
                    spatial_local_report = Some(projector.capture_seed_local_state(fock)?);
                }
                SpatialProjectorCycle::Approximate => {
                    let update_result = {
                        let Wavefunction { coeff, density, .. } = &mut *wfn;
                        let fock = coeff.first().ok_or_else(|| {
                            Error::InvalidInput(
                                "spatial projector is missing the approximate Fock buffer"
                                    .to_string(),
                            )
                        })?;
                        let density = density.first_mut().ok_or_else(|| {
                            Error::InvalidInput(
                                "spatial projector is missing the restricted density buffer"
                                    .to_string(),
                            )
                        })?;
                        projector.advance_density(fock, density, overlap)
                    };
                    // Restore the last canonical coefficient matrix even when a
                    // local solve reports an error; the diagnostic never leaves
                    // the restart wavefunction holding a Fock scratch matrix.
                    let coefficients = wfn.coeff.first_mut().ok_or_else(|| {
                        Error::InvalidInput(
                            "spatial projector is missing the coefficient buffer".to_string(),
                        )
                    })?;
                    projector.restore_coefficients_after_fock(coefficients);
                    spatial_local_report = Some(update_result?);
                }
                SpatialProjectorCycle::CanonicalValidation => {}
            }
        }
        let spatial_approximate_cycle =
            matches!(spatial_cycle, Some(SpatialProjectorCycle::Approximate));

        let parallel_spin_solve_active = wfn.nspin == 2
            && !debug_projectors_requested
            && parallel_spin_eigensolvers
                .as_ref()
                .map(|solvers| solvers.len() >= 2)
                .unwrap_or(false);
        if spatial_approximate_cycle {
            // The local exact-complement update has already advanced the
            // density and restored the last canonical coefficient matrix.
        } else if orbital_update_applied {
            assert_eq!(
                wfn.coeff.len(),
                wfn.nspin.max(1),
                "orbital-update coefficient-channel mismatch"
            );
            for ispin in 0..wfn.nspin.max(1) {
                debug_print_coeff_array_if_requested(iter + 1, ispin, &wfn.coeff[ispin]);
            }
        } else if trah_diagonalization_suspended {
            if let Some(rollback_wfn) = orbital_update_rollback_wfn.as_ref() {
                *wfn = rollback_wfn.clone();
            }
        } else if matches!(
            translation_block_cycle,
            Some(TranslationBlockCycle::Constrained)
        ) {
            let solver_started = timing.as_ref().map(|_| Instant::now());
            let sector_solver = translation_block_solver
                .as_mut()
                .expect("translation-block cycle requires translation solver state");
            let nspin = wfn.nspin.max(1);
            let wfn_ref: &mut Wavefunction = &mut wfn;
            let Wavefunction {
                coeff: coeff_channels,
                emo: emo_channels,
                density: density_channels,
                focc: occupation_channels,
                ..
            } = wfn_ref;
            if coeff_channels.len() < nspin
                || emo_channels.len() < nspin
                || density_channels.len() < nspin
                || occupation_channels.len() < nspin.max(2)
            {
                return Err(Error::InvalidInput(
                    "translation-block eigensolver spin-channel mismatch".to_string(),
                ));
            }
            for ispin in 0..nspin {
                let fock = &mut coeff_channels[ispin];
                let emo = &mut emo_channels[ispin];
                let density = &mut density_channels[ispin];
                let occupations = &occupation_channels[ispin];
                let paired_occupations = if nspin == 1 {
                    Some(&occupation_channels[1])
                } else {
                    None
                };
                crate::scf::debug::debug_print_fock_array_if_requested(iter + 1, ispin, fock);
                sector_solver.solve_into(
                    iter + 1,
                    ispin,
                    fock,
                    emo,
                    occupations,
                    paired_occupations,
                    density,
                )?;
                debug_print_coeff_array_if_requested(iter + 1, ispin, fock);
                if let Some(slot) = range_i_last_limits.get_mut(ispin) {
                    *slot = Some(overlap.nrows());
                }
            }
            translation_block_density_current = true;
            if let (Some(stats), Some(started)) = (timing.as_mut(), solver_started) {
                stats.eigensolver_time += started.elapsed();
                stats.solver_calls += nspin;
            }
        } else if parallel_spin_solve_active {
            let solver_started = timing.as_ref().map(|_| Instant::now());
            let spin_started = Instant::now();
            let solvers = parallel_spin_eigensolvers
                .as_mut()
                .expect("parallel spin eigensolvers should be prepared");
            let (solver0_slice, solver1_slice) = solvers.split_at_mut(1);
            let solver0 = &mut solver0_slice[0];
            let solver1 = &mut solver1_slice[0];

            let wfn_ref: &mut Wavefunction = &mut wfn;
            let Wavefunction {
                coeff: coeff_channels,
                emo: emo_channels,
                ..
            } = wfn_ref;
            let (coeff0_slice, coeff1_slice) = coeff_channels.split_at_mut(1);
            let fock0 = &mut coeff0_slice[0];
            let fock1 = &mut coeff1_slice[0];
            let (emo0_slice, emo1_slice) = emo_channels.split_at_mut(1);
            let emo0 = &mut emo0_slice[0];
            let emo1 = &mut emo1_slice[0];
            let half_exposed_unrestricted_fock = !hamiltonian.is_gxtb();

            crate::scf::debug::debug_print_fock_array_if_requested(iter + 1, 0, fock0);
            crate::scf::debug::debug_print_fock_array_if_requested(iter + 1, 1, fock1);

            std::thread::scope(|scope| -> Result<()> {
                let h0 = scope.spawn(|| -> Result<()> {
                    let mut solve = || -> Result<()> {
                        if use_standard_fock {
                            solver0.solve_standard_values_into_prepared_in_place(fock0, emo0)?;
                        } else {
                            solver0.solve_values_into_prepared_in_place(fock0, overlap, emo0)?;
                        }
                        scale_half_exposed_unrestricted_solver_eigenvalues(
                            emo0,
                            half_exposed_unrestricted_fock,
                        );
                        Ok(())
                    };
                    if let Some(workers) = parallel_spin_subteam_workers {
                        algebra::threading::with_parallel_subteam(0, workers, solve)
                    } else {
                        solve()
                    }
                });
                let h1 = scope.spawn(|| -> Result<()> {
                    let mut solve = || -> Result<()> {
                        if use_standard_fock {
                            solver1.solve_standard_values_into_prepared_in_place(fock1, emo1)?;
                        } else {
                            solver1.solve_values_into_prepared_in_place(fock1, overlap, emo1)?;
                        }
                        scale_half_exposed_unrestricted_solver_eigenvalues(
                            emo1,
                            half_exposed_unrestricted_fock,
                        );
                        Ok(())
                    };
                    if let Some(workers) = parallel_spin_subteam_workers {
                        algebra::threading::with_parallel_subteam(1, workers, solve)
                    } else {
                        solve()
                    }
                });
                h0.join().map_err(|_| {
                    Error::Numerical("parallel spin eigensolver worker 0 panicked".to_string())
                })??;
                h1.join().map_err(|_| {
                    Error::Numerical("parallel spin eigensolver worker 1 panicked".to_string())
                })??;
                Ok(())
            })?;

            debug_print_coeff_array_if_requested(iter + 1, 0, fock0);
            debug_print_coeff_array_if_requested(iter + 1, 1, fock1);
            for slot in range_i_last_limits.iter_mut().take(2) {
                *slot = Some(overlap.nrows());
            }
            if let (Some(stats), Some(started)) = (timing.as_mut(), solver_started) {
                stats.eigensolver_time += started.elapsed();
                stats.solver_calls += 2;
            }
            if diagnostic_env_var_os!("TB_DEBUG_SCF_SPIN_PARALLEL").is_some() {
                eprintln!(
                    "DBG_SCF_SPIN_PARALLEL iter={} nspin=2 n={} ms={:.3}",
                    iter + 1,
                    overlap.nrows(),
                    1.0e3 * spin_started.elapsed().as_secs_f64()
                );
            }
        } else {
            for ispin in 0..wfn.nspin {
                let solver_started = timing.as_ref().map(|_| Instant::now());
                let unrestricted_solver = wfn.nspin == 2;
                let half_exposed_unrestricted_fock = unrestricted_solver && !hamiltonian.is_gxtb();
                let nocc_target = range_i_nocc_target(&wfn, ispin);
                // At zero temperature the density and energy-weighted density
                // use only occupied columns.  The sygvd route still computes
                // every f64 eigenvalue, but this opt-in avoids forming and
                // backtransforming virtual eigenvectors.
                let range_i_iu = if block_eigensolver.is_some()
                    || (hamiltonian.is_gxtb() && !gxtb_range_i_enabled)
                {
                    None
                } else {
                    eigensolver_algorithm
                        .supports_index_range()
                        .then(|| !level_shift_projection_requested)
                        .filter(|enabled| *enabled)
                        .map(|_| {
                            let ncols = overlap.nrows();
                            let baseline = range_i_initial_iu(
                                nocc_target,
                                temperature,
                                ncols,
                                eigensolver_algorithm,
                            );
                            let cached = range_i_last_limits
                                .get(ispin)
                                .and_then(|limit| *limit)
                                .unwrap_or(0)
                                .min(ncols);
                            baseline.max(cached)
                        })
                        .filter(|&iu| {
                            eigensolver_algorithm.index_range_is_profitable(iu, overlap.nrows())
                        })
                };
                let subspace_acceptance = if subspace_eigensolver.is_some() {
                    previous_occupation_for_logical_spin(&wfn, ispin).map(|previous_logical_occ| {
                        assert_eq!(
                            wfn.nel.len(),
                            2,
                            "subspace acceptance needs alpha and beta electron counts"
                        );
                        let target_alpha = wfn.nel[ispin];
                        let target_beta = if wfn.nspin == 1 {
                            wfn.nel.get(1).copied()
                        } else {
                            None
                        };
                        SubspaceAcceptanceInput {
                            target_alpha,
                            target_beta,
                            temperature,
                            previous_logical_occ,
                        }
                    })
                } else {
                    None
                };
                let wfn_ref: &mut Wavefunction = &mut wfn;
                let Wavefunction {
                    coeff: coeff_channels,
                    emo: emo_channels,
                    ..
                } = wfn_ref;
                let fock = coeff_channels
                    .get_mut(ispin)
                    .ok_or_else(|| Error::InvalidInput("missing Fock matrix".to_string()))?;
                let emo = emo_channels
                    .get_mut(ispin)
                    .ok_or_else(|| Error::InvalidInput("missing MO energy buffer".to_string()))?;
                crate::scf::debug::debug_print_fock_array_if_requested(iter + 1, ispin, fock);
                let mut subspace_accepted_limit = None;
                if let Some(subspace_solver) = subspace_eigensolver.as_mut() {
                    if !unrestricted_solver
                        && subspace_solver.should_try(iter, ispin, previous_delta_p)
                    {
                        subspace_accepted_limit = subspace_solver.try_solve_for_spin(
                            iter,
                            ispin,
                            fock,
                            overlap,
                            emo,
                            subspace_acceptance.as_ref(),
                        )?;
                    }
                }
                if let Some(limit) = subspace_accepted_limit {
                    if let Some(slot) = range_i_limits.get_mut(ispin) {
                        *slot = Some(limit);
                    }
                    if let Some(slot) = range_i_last_limits.get_mut(ispin) {
                        *slot = Some(limit);
                    }
                } else if let Some(block_solver) = block_eigensolver.as_mut() {
                    block_solver.solve_into_for_spin(ispin, fock, emo)?;
                    scale_half_exposed_unrestricted_solver_eigenvalues(
                        emo,
                        half_exposed_unrestricted_fock,
                    );
                } else {
                    let eigensolver = eigensolver
                        .as_mut()
                        .expect("dense SCF eigensolver must be prepared for the dense SCF path");
                    if let Some(iu) = range_i_iu {
                        let accepted_limit = if eigensolver_algorithm == ScfEigensolver::Sygvd
                            && temperature > 0.0
                            && !unrestricted_solver
                        {
                            let debug_range_i =
                                diagnostic_env_var_os!("TB_DEBUG_RANGE_I_SCF").is_some();
                            let mut select_limit = |eigenvalues: &[f64], initial_limit: usize| {
                                let selected = fermi_tail_selected_count(
                                    nocc_target,
                                    temperature,
                                    eigenvalues,
                                    initial_limit,
                                    OCC_TAIL_CUTOFF,
                                );
                                if debug_range_i && selected != initial_limit {
                                    let boundary_occ = fermi_occupation_at_slice(
                                        nocc_target,
                                        temperature,
                                        eigenvalues,
                                        initial_limit.saturating_sub(1),
                                    )
                                    .unwrap_or(f64::NAN);
                                    eprintln!(
                                        "DBG_RANGE_I_SCF iter={} spin={} iu={} boundary_occ={:.6e} selected_iu={}",
                                        iter + 1,
                                        ispin,
                                        initial_limit,
                                        boundary_occ,
                                        selected
                                    );
                                }
                                selected
                            };
                            let limit = if use_standard_fock {
                                eigensolver.solve_standard_values_up_to_selected_prepared_in_place(
                                    fock,
                                    emo,
                                    iu,
                                    &mut select_limit,
                                )?
                            } else {
                                eigensolver.solve_values_up_to_selected_prepared_in_place(
                                    fock,
                                    overlap,
                                    emo,
                                    iu,
                                    &mut select_limit,
                                )?
                            };
                            scale_half_exposed_unrestricted_solver_eigenvalues(
                                emo,
                                half_exposed_unrestricted_fock,
                            );
                            Some(limit.min(fock.ncols()).min(emo.len()))
                        } else {
                            let mut iu = iu;
                            let fock_backup_available = if temperature > 0.0 {
                                if range_i_fock_backups.len() <= ispin {
                                    range_i_fock_backups
                                        .resize_with(ispin + 1, || Array2::zeros((0, 0)));
                                }
                                if range_i_fock_backups[ispin].dim() != fock.dim() {
                                    range_i_fock_backups[ispin] = Array2::zeros(fock.dim());
                                }
                                range_i_fock_backups[ispin].assign(fock);
                                true
                            } else {
                                false
                            };
                            loop {
                                if use_standard_fock {
                                    eigensolver.solve_standard_values_up_to_prepared_in_place(
                                        fock, emo, iu,
                                    )?;
                                } else {
                                    eigensolver.solve_values_up_to_prepared_in_place(
                                        fock, overlap, emo, iu,
                                    )?;
                                }
                                scale_half_exposed_unrestricted_solver_eigenvalues(
                                    emo,
                                    half_exposed_unrestricted_fock,
                                );
                                if !range_i_boundary_active(
                                    nocc_target,
                                    temperature,
                                    emo,
                                    iu,
                                    overlap.nrows(),
                                ) {
                                    break Some(iu.min(fock.ncols()).min(emo.len()));
                                }

                                let next_iu = range_i_grow_iu(nocc_target, iu, overlap.nrows());
                                if diagnostic_env_var_os!("TB_DEBUG_RANGE_I_SCF").is_some() {
                                    let boundary_occ = range_i_boundary_focc(
                                        nocc_target,
                                        temperature,
                                        emo,
                                        iu,
                                        overlap.nrows(),
                                    )
                                    .unwrap_or(f64::NAN);
                                    eprintln!(
                                        "DBG_RANGE_I_SCF iter={} spin={} iu={} boundary_occ={:.6e} next_iu={}",
                                        iter + 1,
                                        ispin,
                                        iu,
                                        boundary_occ,
                                        next_iu
                                    );
                                }
                                if fock_backup_available {
                                    fock.assign(&range_i_fock_backups[ispin]);
                                }
                                if next_iu <= iu || next_iu >= fock.ncols() {
                                    if use_standard_fock {
                                        eigensolver.solve_standard_values_into_prepared_in_place(
                                            fock, emo,
                                        )?;
                                    } else {
                                        eigensolver.solve_values_into_prepared_in_place(
                                            fock, overlap, emo,
                                        )?;
                                    }
                                    scale_half_exposed_unrestricted_solver_eigenvalues(
                                        emo,
                                        half_exposed_unrestricted_fock,
                                    );
                                    break None;
                                }
                                iu = next_iu;
                            }
                        };
                        if let Some(limit) = accepted_limit {
                            if let Some(slot) = range_i_limits.get_mut(ispin) {
                                *slot = Some(limit);
                            }
                            if let Some(slot) = range_i_last_limits.get_mut(ispin) {
                                *slot = Some(limit);
                            }
                        } else if let Some(slot) = range_i_last_limits.get_mut(ispin) {
                            *slot = Some(overlap.nrows());
                        }
                    } else {
                        if use_standard_fock {
                            eigensolver.solve_standard_values_into_prepared_in_place(fock, emo)?;
                        } else {
                            eigensolver.solve_values_into_prepared_in_place(fock, overlap, emo)?;
                        }
                        scale_half_exposed_unrestricted_solver_eigenvalues(
                            emo,
                            half_exposed_unrestricted_fock,
                        );
                    }
                }
                debug_print_coeff_array_if_requested(iter + 1, ispin, fock);
                if let (Some(stats), Some(started)) = (timing.as_mut(), solver_started) {
                    stats.eigensolver_time += started.elapsed();
                    stats.solver_calls += 1;
                }
                if debug_projectors_requested {
                    reduced_debug_solutions.push(crate::lapack::take_last_sygvr_reduced_solution());
                }
            }
        }

        let occupation_started = timing.as_ref().map(|_| Instant::now());
        if orbital_update_applied {
            if let Some(occupations) = orbital_update_occupations.as_ref() {
                assign_orbital_update_occupations(&mut wfn, occupations)?;
            }
        } else if trah_diagonalization_suspended {
        } else if temperature > 0.0 {
            apply_fermi_occupation(&mut wfn, temperature);
        }
        for (ispin, limit) in range_i_limits.iter().enumerate() {
            if let Some(limit) = *limit {
                wfn.trim_occ_tail_from(ispin, limit);
            }
        }
        if let (Some(stats), Some(started)) = (timing.as_mut(), occupation_started) {
            stats.occupation_time += started.elapsed();
        }
        let mut current_gap = wavefunction_min_homo_lumo_gap(&wfn);
        mixer.set_gap(current_gap);
        previous_gap = current_gap;

        let density_started = timing.as_ref().map(|_| Instant::now());
        if spatial_approximate_cycle {
            // Density was advanced in-place by the spatial control variate.
        } else if orbital_update_applied && orbital_update_density_current {
            // The TRAH trial helper has already rebuilt the density from rotated orbitals.
        } else if trah_diagonalization_suspended {
            // Active TRAH owns this macrocycle; if no step was accepted, preserve the
            // pre-Fock wavefunction instead of falling back to a diagonalization update.
        } else if translation_block_density_current {
            // The translation-sector solver has already assembled the exact
            // density from the occupied sector projectors. Avoid a duplicate
            // global coefficient-times-coefficient transpose.
        } else if orbital_update_applied {
            wfn.update_density();
        } else if let Some(block_solver) = block_eigensolver.as_mut() {
            block_solver.update_wavefunction_density(&mut wfn)?;
        } else {
            wfn.update_density();
        }
        if let (Some(stats), Some(started)) = (timing.as_mut(), density_started) {
            stats.density_build_time += started.elapsed();
        }
        if let (Some(cycle), Some(projector)) = (spatial_cycle, spatial_projector.as_mut()) {
            match cycle {
                SpatialProjectorCycle::CanonicalSeed => projector.finish_seed_cycle(),
                SpatialProjectorCycle::Approximate => {}
                SpatialProjectorCycle::CanonicalValidation => {
                    projector.record_canonical_validation_cycle()
                }
            }
            projector.emit_cycle(iter + 1, cycle, spatial_local_report);
        }
        if let Some(cycle) = translation_block_cycle {
            let translation_solver = translation_block_solver
                .as_mut()
                .expect("translation-block cycle requires solver state");
            match cycle {
                TranslationBlockCycle::CanonicalSeed => {
                    translation_solver.finish_canonical_seed_cycle()
                }
                TranslationBlockCycle::Constrained => {}
                TranslationBlockCycle::CanonicalValidation => {
                    translation_solver.record_canonical_validation_cycle()
                }
            }
        }
        if let (Some(replay), Some(focks)) =
            (periodic_replay.as_mut(), periodic_replay_focks.as_ref())
        {
            replay.observe(iter + 1, focks, &wfn)?;
        }
        debug_print_wavefunction_arrays_if_requested(iter + 1, &wfn);
        debug_print_projectors_if_requested(iter + 1, &wfn, &reduced_debug_solutions);
        let mulliken_started = timing.as_ref().map(|_| Instant::now());
        wfn.refresh_mulliken_channels_from_integrals_precomputed(
            integral_bundle,
            sparse_kernel_cache,
            mulliken_projection_cache,
        );
        if let (Some(stats), Some(started)) = (timing.as_mut(), mulliken_started) {
            stats.mulliken_refresh_time += started.elapsed();
        }
        if symmetrize_blocks_enabled {
            if let Some(block_solver) = block_eigensolver.as_ref() {
                let projected =
                    block_solver.symmetrize_equivalent_block_state(&mut wfn, basis, structure)?;
                if debug_scf_experiments && projected {
                    eprintln!("DBG_SCF_EXPERIMENTS iter={} symmetrized=output", iter + 1);
                }
            }
        }

        let effective_multipole = scratch.multipole.as_ref().or(multipole);
        let energy_generation =
            (!orbital_update_requested).then(|| DenseFockStateGeneration::new((iter + 1) as u64));
        let mut energy = timed_evaluate_wavefunction_scf_energy(
            iter + 1,
            &wfn,
            structure,
            basis,
            overlap,
            h0_matrix,
            hamiltonian,
            coulomb,
            shell_cache.as_deref_mut(),
            shell_tb_runtime.as_deref_mut(),
            generic_spin_polarization,
            gxtb_spin_polarization,
            gxtb_aes,
            gxtb_pre_scf_components,
            gxtb_model,
            gxtb_model_cache.as_deref_mut(),
            cn,
            third_order,
            interactions,
            settings.include_stabilizers,
            temperature,
            dispersion,
            dcache.as_deref_mut(),
            icache.as_deref_mut(),
            &mut scratch.multipole_input,
            effective_multipole,
            external_electric_field,
            dense_fock_reborrow(&mut dense_fock),
            energy_generation,
            timing.as_mut(),
        )?;
        next_dense_fock_generation = energy_generation;

        let mut orbital_update_rejected = false;
        if orbital_update_applied {
            if let Some(diagnostics) = trah_step_diagnostics {
                let evaluation = evaluate_trah_trial_state(
                    iter + 1,
                    &mut wfn,
                    Some(energy),
                    hamiltonian,
                    structure,
                    basis,
                    h0_matrix,
                    overlap,
                    integral_bundle,
                    sparse_kernel_cache,
                    mulliken_projection_cache,
                    coulomb,
                    shell_cache.as_deref_mut(),
                    generic_spin_polarization,
                    gxtb_spin_polarization,
                    gxtb_aes,
                    gxtb_pre_scf_components,
                    gxtb_model,
                    gxtb_model_cache.as_deref_mut(),
                    shell_tb_runtime.as_deref_mut(),
                    cn,
                    third_order,
                    effective_multipole,
                    multipole,
                    interactions,
                    settings.include_stabilizers,
                    temperature,
                    dispersion,
                    external_electric_field,
                    dcache.as_deref_mut(),
                    icache.as_deref_mut(),
                    &mut scratch.multipole_input,
                    &mut dense_fock,
                    timing.as_mut(),
                    settings.trah.min_gap,
                )?;
                energy = evaluation.energy;
                let trial_gradient = evaluation.post_step.gradient;
                orbital_gradient = trial_gradient;
                let acceptance_input = TrahStepAcceptanceInput {
                    previous_energy: diagnostics.previous_energy,
                    trial_energy: energy,
                    previous_gradient: diagnostics.previous_gradient,
                    trial_gradient,
                    predicted_reduction: diagnostics.predicted_reduction,
                    step_norm: diagnostics.step_norm,
                    trust_radius: diagnostics.trust_radius,
                    trust_radius_hit: diagnostics.trust_radius_hit,
                };
                let decision = trah_step_acceptance(acceptance_input);
                record_trah_step_monitor(&mut scf_info, iter + 1, 0, acceptance_input, decision);
                trah_phase.apply_acceptance(decision);
                if !decision.accept {
                    if let Some(rollback_wfn) = orbital_update_rollback_wfn.as_ref() {
                        let mut retry_accepted = false;
                        if let (Some(problem), Some(reference), Some(focks)) = (
                            orbital_problem.as_ref(),
                            orbital_update_reference.as_ref(),
                            orbital_fock_snapshot.as_ref(),
                        ) {
                            let nspin = trace_nspin;
                            if rollback_wfn.coeff.len() != nspin || rollback_wfn.emo.len() != nspin
                            {
                                return Err(Error::InvalidInput(format!(
                                    "TRAH rollback channel mismatch: coefficients={}, energies={}, expected {nspin}",
                                    rollback_wfn.coeff.len(),
                                    rollback_wfn.emo.len()
                                )));
                            }
                            for attempt in 1..=TRAH_MAX_SAME_MACROCYCLE_RETRIES {
                                let trah_settings =
                                    trah_phase.settings_for_micro_solve(settings.trah);
                                let trah_controller = TrahOrbitalController::new(trah_settings);
                                if !trah_controller.enabled() {
                                    break;
                                }
                                let trah_multipole = multipole.or(scratch.multipole.as_ref());
                                let mut ao_response = ScfAoSigmaResponse::new(
                                    rollback_wfn,
                                    hamiltonian,
                                    structure,
                                    basis,
                                    overlap,
                                    integral_bundle,
                                    sparse_kernel_cache,
                                    mulliken_projection_cache,
                                    coulomb,
                                    generic_spin_polarization,
                                    gxtb_spin_polarization,
                                    gxtb_aes,
                                    gxtb_pre_scf_components,
                                    gxtb_model,
                                    cn,
                                    third_order,
                                    trah_multipole,
                                    interactions,
                                    settings.include_stabilizers,
                                    dispersion,
                                    external_electric_field,
                                    dense_fock_reborrow(&mut dense_fock),
                                    temperature,
                                    timing.as_mut(),
                                )?;
                                let Some(retry_result) =
                                    trah_controller.solve(problem, Some(&mut ao_response))?
                                else {
                                    break;
                                };
                                let retry_step_norm = vector_norm(retry_result.step.view());
                                let retry_diagnostics = TrahStepDiagnostics {
                                    previous_energy: diagnostics.previous_energy,
                                    previous_gradient: problem.gradient_norm(),
                                    predicted_reduction: retry_result.predicted_reduction,
                                    step_norm: retry_step_norm,
                                    trust_radius: trah_phase.trust_radius(),
                                    trust_radius_hit: retry_result.trust_radius_hit,
                                };
                                if !orbital_step_is_acceptable(
                                    problem,
                                    retry_result.step.view(),
                                    trah_phase.trust_radius(),
                                ) {
                                    let retry_input = TrahStepAcceptanceInput {
                                        previous_energy: retry_diagnostics.previous_energy,
                                        trial_energy: f64::INFINITY,
                                        previous_gradient: retry_diagnostics.previous_gradient,
                                        trial_gradient: f64::INFINITY,
                                        predicted_reduction: retry_diagnostics.predicted_reduction,
                                        step_norm: retry_diagnostics.step_norm,
                                        trust_radius: retry_diagnostics.trust_radius,
                                        trust_radius_hit: retry_diagnostics.trust_radius_hit,
                                    };
                                    let retry_decision = trah_step_acceptance(retry_input);
                                    record_trah_step_monitor(
                                        &mut scf_info,
                                        iter + 1,
                                        attempt,
                                        retry_input,
                                        retry_decision,
                                    );
                                    trah_phase.apply_acceptance(retry_decision);
                                    continue;
                                }

                                let mut trial_wfn = trah_trial_wavefunction_from_step(
                                    rollback_wfn,
                                    reference,
                                    focks,
                                    problem,
                                    retry_result.step.view(),
                                    nspin,
                                    settings.trah,
                                )?;
                                trial_wfn.refresh_mulliken_channels_from_integrals_precomputed(
                                    integral_bundle,
                                    sparse_kernel_cache,
                                    mulliken_projection_cache,
                                );
                                let effective_multipole = scratch.multipole.as_ref().or(multipole);
                                let retry_evaluation = evaluate_trah_trial_state(
                                    iter + 1,
                                    &mut trial_wfn,
                                    None,
                                    hamiltonian,
                                    structure,
                                    basis,
                                    h0_matrix,
                                    overlap,
                                    integral_bundle,
                                    sparse_kernel_cache,
                                    mulliken_projection_cache,
                                    coulomb,
                                    shell_cache.as_deref_mut(),
                                    generic_spin_polarization,
                                    gxtb_spin_polarization,
                                    gxtb_aes,
                                    gxtb_pre_scf_components,
                                    gxtb_model,
                                    gxtb_model_cache.as_deref_mut(),
                                    shell_tb_runtime.as_deref_mut(),
                                    cn,
                                    third_order,
                                    effective_multipole,
                                    multipole,
                                    interactions,
                                    settings.include_stabilizers,
                                    temperature,
                                    dispersion,
                                    external_electric_field,
                                    dcache.as_deref_mut(),
                                    icache.as_deref_mut(),
                                    &mut scratch.multipole_input,
                                    &mut dense_fock,
                                    timing.as_mut(),
                                    settings.trah.min_gap,
                                )?;
                                let retry_gradient = retry_evaluation.post_step.gradient;
                                let retry_input = TrahStepAcceptanceInput {
                                    previous_energy: retry_diagnostics.previous_energy,
                                    trial_energy: retry_evaluation.energy,
                                    previous_gradient: retry_diagnostics.previous_gradient,
                                    trial_gradient: retry_gradient,
                                    predicted_reduction: retry_diagnostics.predicted_reduction,
                                    step_norm: retry_diagnostics.step_norm,
                                    trust_radius: retry_diagnostics.trust_radius,
                                    trust_radius_hit: retry_diagnostics.trust_radius_hit,
                                };
                                let retry_decision = trah_step_acceptance(retry_input);
                                record_trah_step_monitor(
                                    &mut scf_info,
                                    iter + 1,
                                    attempt,
                                    retry_input,
                                    retry_decision,
                                );
                                trah_phase.apply_acceptance(retry_decision);
                                if retry_decision.accept {
                                    *wfn = trial_wfn;
                                    energy = retry_evaluation.energy;
                                    orbital_gradient = retry_gradient;
                                    accepted_trah_step_norm = Some(retry_diagnostics.step_norm);
                                    current_gap = wavefunction_min_homo_lumo_gap(&wfn);
                                    mixer.set_gap(current_gap);
                                    previous_gap = current_gap;
                                    scratch.scc_potential =
                                        retry_evaluation.post_step.post_build.potential;
                                    retry_accepted = true;
                                    break;
                                }
                            }
                        }
                        if !retry_accepted {
                            *wfn = rollback_wfn.clone();
                            energy = diagnostics.previous_energy;
                            orbital_gradient = diagnostics.previous_gradient;
                            current_gap = wavefunction_min_homo_lumo_gap(&wfn);
                            mixer.set_gap(current_gap);
                            previous_gap = current_gap;
                            orbital_update_rejected = true;
                            kdiis_controller.reset();
                        }
                    }
                } else {
                    accepted_trah_step_norm = Some(diagnostics.step_norm);
                    scratch.scc_potential = evaluation.post_step.post_build.potential;
                }
            } else if !first_order_orbital_step_energy_is_acceptable(iter, energy_prev, energy) {
                if let Some(rollback_wfn) = orbital_update_rollback_wfn.as_ref() {
                    *wfn = rollback_wfn.clone();
                    energy = energy_prev;
                    current_gap = wavefunction_min_homo_lumo_gap(&wfn);
                    mixer.set_gap(current_gap);
                    previous_gap = current_gap;
                    orbital_update_rejected = true;
                    kdiis_controller.reset();
                }
            }
        }

        let delta_e = (energy - energy_prev).abs();

        let label = format!("iter-{}-pre-mix", iter + 1);
        debug_print_atomic_multipoles_if_requested(
            &wfn,
            structure,
            &label,
            Some(iter + 1),
            "pre_mix",
        );

        if collect_macrocycle_traces {
            let output = mixed_state_vector_from_wfn(&wfn, basis, nat, mixer_info);
            let residual = trace_mixer_source_vector
                .as_ref()
                .filter(|source| source.len() == output.len())
                .map(|source| &output - source)
                .unwrap_or_else(|| Array1::<f64>::zeros(output.len()));
            trace_mixer_output_vector = Some(output);
            trace_mixer_residual_vector = Some(residual);
        }

        let mixer_diff_started = timing.as_ref().map(|_| Instant::now());
        let previous_delta_p_for_guard = previous_delta_p;
        let state_delta_p = if hamiltonian.is_gxtb() {
            // Released g-xTB owns convergence through the full-Fock residual;
            // its solved density/charge state is handed directly to the next
            // cycle and never enters the generic SCC state mixer.
            0.0
        } else if orbital_update_rejected {
            f64::INFINITY
        } else if trah_phase.suspend_mixer_extrapolation() {
            let error = orbital_update_rollback_wfn
                .as_ref()
                .map(|source| {
                    mixed_state_rmsd_between_wavefunctions(source, &wfn, basis, nat, mixer_info)
                })
                .unwrap_or(0.0);
            error
        } else {
            mixer_diff_from_wfn(&mut *mixer, &wfn, basis, nat, mixer_info);
            let error = mixer.get_error();
            error
        };
        let delta_p = if hamiltonian.is_gxtb() && !orbital_update_rejected {
            gxtb_fock_error_rmsd.ok_or_else(|| {
                Error::InvalidInput(
                    "missing released g-xTB full-Fock convergence residual".to_string(),
                )
            })?
        } else {
            state_delta_p
        };
        previous_delta_p = Some(delta_p);
        if !hamiltonian.is_gxtb()
            && !orbital_update_rejected
            && !trah_phase.suspend_mixer_extrapolation()
        {
            if let (Some(stats), Some(started)) = (timing.as_mut(), mixer_diff_started) {
                stats.mixer_diff_time += started.elapsed();
            }
        }
        if diagnostic_env_var_os!("TB_DEBUG_SCF_CONV").is_some() {
            eprintln!(
                "DBG_SCF_CONV iter={} energy={:.16e} delta_e={:.16e} delta_p={:.16e}",
                iter + 1,
                energy,
                delta_e,
                delta_p
            );
        }
        if collect_macrocycle_traces {
            let macrocycle_trace = ScfMacrocycleTrace {
                iteration: iter + 1,
                source_density: trace_source_density.unwrap_or_default(),
                source_atomic_charges: trace_source_atomic_charges.unwrap_or_default(),
                source_shell_charges: trace_source_shell_charges.unwrap_or_default(),
                source_dipoles: trace_source_dipoles.unwrap_or_default(),
                source_quadrupoles_fortran: trace_source_quadrupoles_fortran.unwrap_or_default(),
                mixer_source_vector: trace_mixer_source_vector.unwrap_or_default(),
                mixer_output_vector: trace_mixer_output_vector.unwrap_or_default(),
                mixer_residual_vector: trace_mixer_residual_vector.unwrap_or_default(),
                raw_fock: trace_raw_fock.unwrap_or_default(),
                raw_h1_delta_fock: trace_raw_h1_delta_fock.unwrap_or_default(),
                diis_fock: trace_diis_fock.unwrap_or_default(),
                solved_fock: trace_solved_fock.unwrap_or_default(),
                density: wfn.density.iter().take(wfn.nspin.max(1)).cloned().collect(),
                atomic_charges: wfn.qat.iter().take(wfn.nspin.max(1)).cloned().collect(),
                shell_charges: wfn.qsh.iter().take(wfn.nspin.max(1)).cloned().collect(),
                orbital_energies: wfn.emo.iter().take(wfn.nspin.max(1)).cloned().collect(),
                occupations: wfn.focc.iter().take(wfn.nspin.max(1)).cloned().collect(),
                energy,
                delta_energy: delta_e,
                density_rmsd: delta_p,
                homo_lumo_gap: current_gap,
                diis_applied: trace_diis_applied,
                diis_coefficients_accepted: trace_diis_coefficients_accepted,
                diis_coeff_abs_sum: trace_diis_coefficients
                    .as_ref()
                    .map(|coefficients| coefficients.iter().map(|value| value.abs()).sum()),
                diis_coefficients: trace_diis_coefficients,
                level_shift: effective_level_shift,
            };
            if scf_env_flag("TB_SCF_TRACE_MACROCYCLE_MATRICES_JSONL") {
                print_macrocycle_matrix_jsonl(&macrocycle_trace);
            }
            scf_info.record_macrocycle_trace(macrocycle_trace);
        }
        let label = format!("iter-{}-post-mix", iter + 1);
        debug_print_atomic_multipoles_if_requested(
            &wfn,
            structure,
            &label,
            Some(iter + 1),
            "post_mix",
        );

        let base_status = if hamiltonian.is_gxtb() {
            gxtb_convergence_status_for_cycle(
                iter + 1,
                delta_e,
                delta_p,
                convergence_energy,
                convergence_density,
            )
        } else {
            let energy_converged = delta_e < convergence_energy;
            let density_converged = delta_p < convergence_density;
            scf_convergence_status(energy_converged, density_converged, false, false)
        };
        let energy_converged = matches!(
            base_status,
            ConvergenceStatus::FullyConverged | ConvergenceStatus::EnergyConverged
        );
        let density_converged = matches!(
            base_status,
            ConvergenceStatus::FullyConverged | ConvergenceStatus::DensityConverged
        );
        let trah_gradient_converged =
            trah_active && orbital_gradient < settings.trah.gradient_tolerance;
        let trah_zero_rotation_converged = trah_active
            && trah_diagonalization_suspended
            && !orbital_update_applied
            && !orbital_update_rejected
            && trah_gradient_converged;
        let trah_step_converged = trah_active
            && (accepted_trah_step_norm
                .map(|step_norm| step_norm < settings.trah.step_tolerance)
                .unwrap_or(false)
                || trah_zero_rotation_converged);
        let trah_scc_guard_converged = trah_active
            && trah_scc_guard_allows_convergence(
                density_converged,
                delta_p,
                previous_delta_p_for_guard,
                convergence_density,
            );
        let trah_orbital_state_converged =
            trah_gradient_converged && trah_step_converged && trah_scc_guard_converged;
        let status = scf_convergence_status(
            energy_converged,
            density_converged,
            trah_active,
            trah_orbital_state_converged,
        );
        let convergence_accepted = if hamiltonian.is_gxtb() {
            let released_accepted = gxtb_convergence_latch.observe(iter + 1, status);
            if let Some(cycle) = spatial_cycle {
                match cycle {
                    SpatialProjectorCycle::CanonicalSeed => {
                        // The seed establishes the exact global control
                        // variate. Convergence evidence starts with the changed
                        // trajectory, not with the seed macrocycle.
                        gxtb_convergence_latch = GxtbReleasedConvergenceLatch::default();
                        false
                    }
                    SpatialProjectorCycle::Approximate if released_accepted => {
                        spatial_projector
                            .as_mut()
                            .expect("approximate spatial cycle requires projector state")
                            .begin_canonical_validation();
                        // Final validation must independently satisfy the
                        // ordinary latch after a full canonical solve.
                        gxtb_convergence_latch = GxtbReleasedConvergenceLatch::default();
                        false
                    }
                    SpatialProjectorCycle::Approximate => false,
                    SpatialProjectorCycle::CanonicalValidation => released_accepted,
                }
            } else {
                match translation_block_cycle {
                    Some(TranslationBlockCycle::CanonicalSeed) => {
                        // The checked-in canonical initialization establishes
                        // the ordinary full-density starting point. Only the
                        // following constrained trajectory may trigger its
                        // independent final canonical audit.
                        gxtb_convergence_latch = GxtbReleasedConvergenceLatch::default();
                        false
                    }
                    Some(TranslationBlockCycle::Constrained) if released_accepted => {
                        translation_block_solver
                            .as_mut()
                            .expect("translation-block cycle requires solver state")
                            .begin_canonical_validation();
                        // The independent full canonical audit must satisfy the
                        // ordinary checked-in convergence latch from a clean state.
                        gxtb_convergence_latch = GxtbReleasedConvergenceLatch::default();
                        false
                    }
                    Some(TranslationBlockCycle::Constrained) => false,
                    Some(TranslationBlockCycle::CanonicalValidation) => released_accepted,
                    None => released_accepted,
                }
            }
        } else {
            matches!(status, ConvergenceStatus::FullyConverged)
        };

        if let Some(callback) = settings.progress_callback.as_ref() {
            callback.emit(ScfProgress {
                iteration: iter + 1,
                max_iterations: max_iter,
                electronic_temperature: temperature,
                energy,
                delta_e,
                density_rmsd: delta_p,
                orbital_gradient,
                status,
            });
        }
        if collect_info {
            let dipole_started = timing.as_ref().map(|_| Instant::now());
            let dipole = compute_wavefunction_dipole(&wfn, integral_bundle);
            if let (Some(stats), Some(started)) = (timing.as_mut(), dipole_started) {
                stats.dipole_diagnostics_time += started.elapsed();
            }
            scf_info.record_iteration(
                iter + 1,
                energy,
                delta_e,
                delta_p,
                orbital_gradient,
                &wfn,
                Some(dipole),
            );
        }

        if let (Some(stats), Some(started)) = (timing.as_mut(), iter_started) {
            stats.scf_loop_time += started.elapsed();
        }

        energy_prev = energy;

        if convergence_accepted {
            if let Some(replay) = periodic_replay.as_ref() {
                replay.emit_summary();
            }
            if let Some(solver) = translation_block_solver.as_ref() {
                solver.emit_summary(true);
            }
            if let Some(projector) = spatial_projector.as_ref() {
                projector.emit_summary(true);
            }
            debug_print_atomic_multipoles_if_requested(&wfn, structure, "converged", None, "final");
            if collect_info {
                let dipole_started = timing.as_ref().map(|_| Instant::now());
                let final_dipole = compute_wavefunction_dipole(&wfn, integral_bundle);
                if let (Some(stats), Some(started)) = (timing.as_mut(), dipole_started) {
                    stats.dipole_diagnostics_time += started.elapsed();
                }
                scf_info.finalize(energy, &wfn, Some(final_dipole));
            }
            if let Some(contribution) = dense_fock.as_deref_mut() {
                contribution.clear_transient_cache();
            }

            drop(eigensolver);
            drop(mixer);
            drop(range_i_fock_backups);
            let crate::scf::runtime::ScfScratch {
                scc_potential: final_potential,
                ..
            } = scratch;
            let mut wfn_final = wfn.into_inner();
            if build_xmat {
                if let Some(block_solver) = block_eigensolver.as_mut() {
                    block_solver.update_wavefunction_energy_weighted_density(&mut wfn_final)?;
                } else {
                    wfn_final.update_energy_weighted_density();
                }
            } else {
                wfn_final.clear_energy_weighted_density();
            }
            if let Some(subspace_solver) = subspace_eigensolver.as_ref() {
                if diagnostic_env_var_os!("TB_DEBUG_SCF_SUBSPACE").is_some() {
                    let stats = subspace_solver.stats();
                    eprintln!(
                        "DBG_SCF_SUBSPACE_SUMMARY attempts={} accepted={} rejected={} forced_full={} davidson_attempts={} davidson_accepted={} davidson_corrections={} lobpcg_prev_used={} lobpcg_prev_kept={} lobpcg_cycles={} lobpcg_inner_accepted={} occupation_rejected={} density_rejected={}",
                        stats.attempts,
                        stats.accepted,
                        stats.rejected,
                        stats.forced_full,
                        stats.davidson_attempts,
                        stats.davidson_accepted,
                        stats.davidson_corrections,
                        stats.lobpcg_prev_used,
                        stats.lobpcg_prev_kept,
                        stats.lobpcg_cycles,
                        stats.lobpcg_inner_accepted,
                        stats.occupation_rejected,
                        stats.density_rejected
                    );
                }
            }
            if let Some(stats) = timing.as_ref() {
                stats.emit(iter + 1, wfn_final.nspin.max(1));
            }

            return Ok(ScfResult {
                status,
                iterations: iter + 1,
                energy,
                wavefunction: wfn_final,
                final_potential,
                delta_e,
                delta_p,
                info: scf_info,
            });
        }
    }

    if let Some(replay) = periodic_replay.as_ref() {
        replay.emit_summary();
    }
    if let Some(solver) = translation_block_solver.as_ref() {
        solver.emit_summary(false);
    }
    if let Some(projector) = spatial_projector.as_ref() {
        projector.emit_summary(false);
    }
    debug_print_atomic_multipoles_if_requested(&wfn, structure, "max-iter", None, "final");
    if collect_info {
        let dipole_started = timing.as_ref().map(|_| Instant::now());
        let final_dipole = compute_wavefunction_dipole(&wfn, integral_bundle);
        if let (Some(stats), Some(started)) = (timing.as_mut(), dipole_started) {
            stats.dipole_diagnostics_time += started.elapsed();
        }
        scf_info.finalize(energy_prev, &wfn, Some(final_dipole));
    }
    if let Some(contribution) = dense_fock.as_deref_mut() {
        contribution.clear_transient_cache();
    }

    drop(eigensolver);
    drop(mixer);
    drop(range_i_fock_backups);
    let crate::scf::runtime::ScfScratch {
        scc_potential: final_potential,
        ..
    } = scratch;
    let mut wfn_final = wfn.into_inner();
    if build_xmat {
        if let Some(block_solver) = block_eigensolver.as_mut() {
            block_solver.update_wavefunction_energy_weighted_density(&mut wfn_final)?;
        } else {
            wfn_final.update_energy_weighted_density();
        }
    } else {
        wfn_final.clear_energy_weighted_density();
    }
    if let Some(subspace_solver) = subspace_eigensolver.as_ref() {
        if diagnostic_env_var_os!("TB_DEBUG_SCF_SUBSPACE").is_some() {
            let stats = subspace_solver.stats();
            eprintln!(
                "DBG_SCF_SUBSPACE_SUMMARY attempts={} accepted={} rejected={} forced_full={} davidson_attempts={} davidson_accepted={} davidson_corrections={} lobpcg_prev_used={} lobpcg_prev_kept={} lobpcg_cycles={} lobpcg_inner_accepted={} occupation_rejected={} density_rejected={}",
                stats.attempts,
                stats.accepted,
                stats.rejected,
                stats.forced_full,
                stats.davidson_attempts,
                stats.davidson_accepted,
                stats.davidson_corrections,
                stats.lobpcg_prev_used,
                stats.lobpcg_prev_kept,
                stats.lobpcg_cycles,
                stats.lobpcg_inner_accepted,
                stats.occupation_rejected,
                stats.density_rejected
            );
        }
    }
    if let Some(stats) = timing.as_ref() {
        stats.emit(max_iter, wfn_final.nspin.max(1));
    }

    Ok(ScfResult {
        status: ConvergenceStatus::MaxIterationsReached,
        iterations: max_iter,
        energy: energy_prev,
        wavefunction: wfn_final,
        final_potential,
        delta_e: 0.0,
        delta_p: 0.0,
        info: scf_info,
    })
}

pub(crate) fn run_prepared_coulomb_scf(
    structure: &Structure,
    basis: &BasisSet,
    hamiltonian: &CoreHamiltonian,
    coulomb: Option<&EffectiveCoulomb>,
    spin_polarization: Option<&SpinPolarization>,
    settings: &mut ScfSettings,
    prepared: &mut PreparedSinglepointScfState,
    interactions: Option<&InteractionList>,
    dispersion: Option<&dyn DispersionType>,
    dcache: Option<&mut ContainerCache>,
    icache: Option<&mut ContainerCache>,
) -> Result<ScfResult> {
    let (
        cn,
        shell_selfenergy,
        multipole,
        third_order,
        geometry,
        shell_cache,
        gxtb_aes,
        shell_tb_runtime,
        gxtb_spin_polarization,
        gxtb_pre_scf_components,
        gxtb_model,
        gxtb_model_cache,
        dense_fock,
        prepared_dispersion,
        prepared_dcache,
    ) = prepared.borrow_parts();
    // The prepared state owns the binary-wired g-xTB D4 object, while the
    // singlepoint runtime owns the sole reusable D4 cache. An explicitly
    // supplied dispersion still keeps its original cache semantics; only a
    // prepared dispersion may consume an externally owned cache.
    let (dispersion, dcache) = match dispersion {
        Some(dispersion) => (Some(dispersion), dcache),
        None => (prepared_dispersion, dcache.or(prepared_dcache)),
    };
    scf_iterate_with_coulomb_model(
        structure,
        basis,
        hamiltonian,
        coulomb,
        spin_polarization,
        settings,
        shell_cache,
        cn,
        shell_selfenergy,
        multipole,
        third_order,
        geometry,
        gxtb_aes,
        gxtb_pre_scf_components,
        gxtb_model,
        gxtb_model_cache,
        shell_tb_runtime,
        gxtb_spin_polarization,
        dense_fock,
        interactions,
        dispersion,
        dcache,
        icache,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::basis::r#type::Cgto;
    use crate::basis::BasisSet;
    use crate::container::ContainerCache;
    use crate::context::Context;
    use crate::coulomb::effective::EffectiveCoulomb;
    use crate::coulomb::multipole::MultipoleInputScratch;
    use crate::disp::d4::D4Dispersion;
    use crate::disp::r#type::DispersionType;
    use crate::scf::dense_fock::{DenseFockContribution, DenseFockInput};
    use crate::scf::energy::compute_scf_energy_fortran;
    use crate::scf::fock::prepare_shell_potential_for_fock;
    use crate::scf::geometry::{build_scf_geometry_cache, prepare_gfn2_scf_runtime};
    use crate::scf::runtime::PreparedSinglepointScfState;
    use crate::scf::scc_potential::build_scc_potential_with_coulomb;
    use crate::xtb::gxtb::{GxtbModel, GxtbRepulsionInput};
    use crate::xtb::gxtb_exchange::GxtbMfxOfxDenseFock;
    use crate::xtb::gxtb_shell_tb::GxtbShellTbRuntime;
    use mctc::io::{read_structure, CoordinateUnit, Element, Lattice, PeriodicBoundary};
    use nalgebra::{Matrix3, Point3};
    use ndarray::{array, Array1, Array2};
    use std::cell::RefCell;
    use std::collections::BTreeMap;
    use std::fs;
    use std::path::PathBuf;
    use std::rc::Rc;

    fn assert_close(label: &str, actual: f64, expected: f64, tol: f64) {
        let diff = (actual - expected).abs();
        assert!(
            diff <= tol,
            "{label}: got {actual:.16e}, expected {expected:.16e}, diff {diff:.3e}, tol {tol:.3e}"
        );
    }

    fn max_abs_matrix_diff(lhs: &Array2<f64>, rhs: &Array2<f64>) -> f64 {
        assert_eq!(lhs.dim(), rhs.dim());
        lhs.iter()
            .zip(rhs.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max)
    }

    fn fixture_column_major_matrix(value: &serde_json::Value) -> Array2<f64> {
        let nrows = value["nrows"].as_u64().expect("fixture matrix nrows") as usize;
        let ncols = value["ncols"].as_u64().expect("fixture matrix ncols") as usize;
        let values = value["values_colmajor"]
            .as_array()
            .expect("fixture column-major values");
        assert_eq!(values.len(), nrows * ncols);
        Array2::from_shape_fn((nrows, ncols), |(row, col)| {
            values[col * nrows + row]
                .as_f64()
                .expect("numeric fixture matrix value")
        })
    }

    fn x86_descriptor_matrix_channel(value: &serde_json::Value, channel: usize) -> Array2<f64> {
        let shape = value["shape"]
            .as_array()
            .expect("x86 descriptor shape")
            .iter()
            .map(|extent| extent.as_u64().expect("x86 descriptor extent") as usize)
            .collect::<Vec<_>>();
        assert!(
            shape.len() == 2 || shape.len() == 3,
            "x86 matrix descriptor shape {shape:?}"
        );
        let nrows = shape[0];
        let ncols = shape[1];
        let channels = shape.get(2).copied().unwrap_or(1);
        assert!(
            channel < channels,
            "x86 matrix descriptor channel {channel} outside {channels}"
        );
        let values = value["values"].as_array().expect("x86 descriptor values");
        assert_eq!(values.len(), nrows * ncols * channels);
        let offset = channel * nrows * ncols;
        Array2::from_shape_fn((nrows, ncols), |(row, col)| {
            values[offset + col * nrows + row]
                .as_f64()
                .expect("numeric x86 descriptor value")
        })
    }

    fn x86_descriptor_matrix(value: &serde_json::Value) -> Array2<f64> {
        x86_descriptor_matrix_channel(value, 0)
    }

    fn x86_cycle_records(path: &std::path::Path) -> BTreeMap<(usize, String), serde_json::Value> {
        let contents = fs::read_to_string(path)
            .unwrap_or_else(|error| panic!("read {}: {error}", path.display()));
        let mut records = BTreeMap::new();
        for (line_index, line) in contents.lines().enumerate() {
            if line.trim().is_empty() {
                continue;
            }
            let record: serde_json::Value = serde_json::from_str(line).unwrap_or_else(|error| {
                panic!("parse {} line {}: {error}", path.display(), line_index + 1)
            });
            assert_eq!(record["tag"], "O9_CYCLE_CAPTURE");
            let cycle = record["cycle"].as_u64().expect("x86 cycle") as usize;
            let label = record["label"].as_str().expect("x86 label").to_string();
            assert!(records.insert((cycle, label), record).is_none());
        }
        records
    }

    fn assert_symmetric_matrix(label: &str, matrix: &Array2<f64>, tol: f64) {
        assert_eq!(matrix.nrows(), matrix.ncols(), "{label} is not square");
        let n = matrix.nrows();
        let mut max_diff = 0.0;
        for row in 0..n {
            for col in 0..n {
                let diff = (matrix[[row, col]] - matrix[[col, row]]).abs();
                if diff > max_diff {
                    max_diff = diff;
                }
            }
        }
        assert!(
            max_diff <= tol,
            "{label}: symmetry residual {max_diff:.3e} exceeds {tol:.3e}"
        );
    }

    fn assert_trah_step_records_are_well_formed(result: &ScfResult) {
        assert!(
            !result.info.trah_step_history.is_empty(),
            "forced TRAH run should record at least one trust-region trial"
        );
        for record in &result.info.trah_step_history {
            assert!(record.iteration <= result.iterations);
            assert!(record.predicted_reduction.is_finite());
            assert!(record.actual_reduction.is_finite() || !record.accepted);
            assert!(record.ratio.is_finite() || !record.accepted);
            assert!(record.trust_radius.is_finite() && record.trust_radius > 0.0);
            assert!(record.next_trust_radius.is_finite() && record.next_trust_radius > 0.0);
            assert!(record.previous_gradient_norm.is_finite());
            assert!(record.trial_gradient_norm.is_finite() || !record.accepted);
            assert!(record.step_norm.is_finite());
        }
    }

    #[test]
    fn orbital_step_acceptance_rejects_uphill_and_oversized_steps() {
        let focks = vec![array![[0.0, 0.05], [0.05, 1.0]]];
        let coefficients = vec![array![[1.0, 0.0], [0.0, 1.0]]];
        let energies = vec![array![0.0, 1.0]];
        let occupations = vec![array![2.0, 0.0]];
        let problem =
            OrbitalRotationProblem::build(&focks, &coefficients, &energies, &occupations, 1, 1e-6)
                .expect("build two-level orbital-rotation problem");

        assert!(problem.gradient[0] > 0.0);
        let downhill = array![-0.01];
        let uphill = array![0.01];
        let oversized = array![-0.03];

        assert!(orbital_step_is_acceptable(&problem, downhill.view(), 0.02));
        assert!(!orbital_step_is_acceptable(&problem, uphill.view(), 0.02));
        assert!(!orbital_step_is_acceptable(
            &problem,
            oversized.view(),
            0.02
        ));
    }

    #[test]
    fn trah_orbital_convergence_replaces_density_only_after_scc_guard() {
        assert_eq!(
            scf_convergence_status(true, false, true, true),
            ConvergenceStatus::FullyConverged
        );
        assert_eq!(
            scf_convergence_status(false, false, true, true),
            ConvergenceStatus::DensityConverged
        );
        assert_eq!(
            scf_convergence_status(true, true, true, false),
            ConvergenceStatus::EnergyConverged
        );
        assert_eq!(
            scf_convergence_status(true, true, true, true),
            ConvergenceStatus::FullyConverged
        );
        assert_eq!(
            scf_convergence_status(true, true, false, false),
            ConvergenceStatus::FullyConverged
        );
    }

    #[test]
    fn trah_scc_guard_requires_converged_charge_state() {
        assert!(trah_scc_guard_allows_convergence(
            true, 1.0e-3, None, 1.0e-6
        ));
        assert!(!trah_scc_guard_allows_convergence(
            false, 5.0e-6, None, 1.0e-6
        ));
        assert!(!trah_scc_guard_allows_convergence(
            false,
            9.5e-4,
            Some(1.0e-3),
            1.0e-6
        ));
        assert!(!trah_scc_guard_allows_convergence(
            false,
            1.2e-3,
            Some(1.0e-3),
            1.0e-6
        ));
        assert!(!trah_scc_guard_allows_convergence(
            false,
            f64::INFINITY,
            Some(1.0e-3),
            1.0e-6
        ));
    }

    #[test]
    fn autotrah_activation_runs_trah_in_triggering_macrocycle() {
        assert!(trah_can_replace_diagonalization(true, true, 20, false));
        assert!(trah_can_replace_diagonalization(true, false, 21, false));
        assert!(trah_can_replace_diagonalization(true, false, 0, true));
    }

    #[test]
    fn autotrah_triggering_macrocycle_suppresses_level_shift() {
        let settings = ScfTrahSettings {
            enabled: false,
            trust_radius: 0.05,
            ..ScfTrahSettings::default()
        };
        let mut phase = TrahPhaseState::new(settings);
        let mut trah_active = false;
        let mut activated_this_macrocycle = false;
        let mut effective_level_shift = Some(0.25);
        let recommendation = AutoTrahRecommendation {
            iteration: 7,
            slope_per_iteration: -1.0e-3,
            decades_decrease: 0.01,
        };

        assert!(apply_autotrah_recommendation(
            Some(recommendation),
            settings,
            &mut phase,
            &mut trah_active,
            &mut activated_this_macrocycle,
            &mut effective_level_shift,
        ));
        assert!(phase.active());
        assert!(trah_active);
        assert!(activated_this_macrocycle);
        assert!(effective_level_shift.is_none());
        assert!(!phase.allow_fock_diis());
    }

    #[test]
    fn active_trah_never_falls_back_to_diagonalization_gate() {
        assert!(trah_can_replace_diagonalization(true, false, 0, false));
    }

    #[test]
    fn trah_phase_suspends_standard_scf_accelerators() {
        let settings = ScfTrahSettings::default();
        let mut phase = TrahPhaseState::new(settings);

        assert!(!phase.active());
        assert!(!phase.suspend_mixer_extrapolation());
        assert!(phase.allow_fock_diis());
        assert!(phase.allow_kdiis());

        phase.activate(settings);

        assert!(phase.active());
        assert!(phase.suspend_mixer_extrapolation());
        assert!(!phase.allow_fock_diis());
        assert!(!phase.allow_kdiis());
        assert_close(
            "TRAH phase initial trust radius",
            phase.trust_radius(),
            settings.trust_radius,
            1.0e-15,
        );
    }

    #[test]
    fn trah_acceptance_uses_model_ratio_to_reject_and_shrink() {
        let decision = trah_step_acceptance(TrahStepAcceptanceInput {
            previous_energy: -10.0,
            trial_energy: -9.99,
            previous_gradient: 0.1,
            trial_gradient: 0.12,
            predicted_reduction: 1.0e-2,
            step_norm: 0.4,
            trust_radius: 0.4,
            trust_radius_hit: true,
        });

        assert!(!decision.accept);
        assert!(decision.ratio < 0.0);
        assert!(decision.next_trust_radius < 0.4);
    }

    #[test]
    fn trah_acceptance_grows_boundary_step_with_good_model_ratio() {
        let decision = trah_step_acceptance(TrahStepAcceptanceInput {
            previous_energy: -10.0,
            trial_energy: -10.009,
            previous_gradient: 0.1,
            trial_gradient: 0.04,
            predicted_reduction: 1.0e-2,
            step_norm: 0.4,
            trust_radius: 0.4,
            trust_radius_hit: true,
        });

        assert!(decision.accept);
        assert!(decision.ratio > 0.75);
        assert!(decision.next_trust_radius > 0.4);
    }

    #[test]
    fn trah_trial_refreshes_fermi_occupations_from_post_step_fock() {
        let mut trial = Wavefunction::default();
        trial.nspin = 2;
        trial.nocc = 2.0;
        trial.nel = vec![1.0, 1.0];
        trial.coeff = vec![Array2::eye(2), Array2::eye(2)];
        trial.emo = vec![array![-0.01, 0.01], array![-0.01, 0.01]];
        trial.focc = vec![array![0.55, 0.45], array![0.55, 0.45]];
        trial.density = vec![Array2::zeros((2, 2)), Array2::zeros((2, 2))];
        trial.qat = vec![Array1::zeros(1), Array1::zeros(1)];
        trial.qsh = vec![Array1::zeros(1), Array1::zeros(1)];
        trial.dpat = vec![Array2::zeros((3, 1)), Array2::zeros((3, 1))];
        trial.qpat = vec![Array2::zeros((6, 1)), Array2::zeros((6, 1))];
        let frozen_alpha = trial.focc[0].clone();
        let frozen_beta = trial.focc[1].clone();
        let post_focks = vec![
            array![[-0.05, 0.0], [0.0, 0.05]],
            array![[-0.05, 0.0], [0.0, 0.05]],
        ];

        let changed =
            refresh_trah_trial_occupations_from_focks(&mut trial, &post_focks, 2, 0.05).unwrap();

        assert!(changed);
        assert_ne!(trial.focc[0], frozen_alpha);
        assert_ne!(trial.focc[1], frozen_beta);
        assert!((trial.focc[0].sum() - 1.0).abs() < 1.0e-12);
        assert!((trial.focc[1].sum() - 1.0).abs() < 1.0e-12);
    }

    fn assert_macrocycle_traces_close(
        lhs: &ScfMacrocycleTrace,
        rhs: &ScfMacrocycleTrace,
        tol: f64,
        label: &str,
    ) {
        assert_eq!(lhs.iteration, rhs.iteration, "{label} iteration");
        assert_eq!(lhs.diis_applied, rhs.diis_applied, "{label} DIIS flag");
        assert_eq!(
            lhs.diis_coefficients_accepted, rhs.diis_coefficients_accepted,
            "{label} DIIS coefficient acceptance flag"
        );
        assert_eq!(lhs.level_shift, rhs.level_shift, "{label} level shift");
        assert_close(label, lhs.energy, rhs.energy, tol);
        assert_close(label, lhs.delta_energy, rhs.delta_energy, tol);
        assert_close(label, lhs.density_rmsd, rhs.density_rmsd, tol);
        match (lhs.homo_lumo_gap, rhs.homo_lumo_gap) {
            (Some(a), Some(b)) => assert_close(label, a, b, tol),
            (None, None) => {}
            other => panic!("{label} HOMO-LUMO gap mismatch: {other:?}"),
        }

        match (lhs.diis_coeff_abs_sum, rhs.diis_coeff_abs_sum) {
            (Some(a), Some(b)) => assert_close(label, a, b, tol),
            (None, None) => {}
            other => panic!("{label} DIIS coefficient abs-sum mismatch: {other:?}"),
        }
        match (&lhs.diis_coefficients, &rhs.diis_coefficients) {
            (Some(a), Some(b)) => {
                assert_eq!(a.len(), b.len(), "{label} DIIS coefficient length");
                let diff = a
                    .iter()
                    .zip(b.iter())
                    .map(|(x, y)| (x - y).abs())
                    .fold(0.0, f64::max);
                assert!(
                    diff <= tol,
                    "{label} DIIS coefficient max diff {diff:.3e} exceeds {tol:.3e}"
                );
            }
            (None, None) => {}
            other => panic!("{label} DIIS coefficient mismatch: {other:?}"),
        }

        for (left, right, name) in [
            (
                &lhs.mixer_source_vector,
                &rhs.mixer_source_vector,
                "mixer_source_vector",
            ),
            (
                &lhs.mixer_output_vector,
                &rhs.mixer_output_vector,
                "mixer_output_vector",
            ),
            (
                &lhs.mixer_residual_vector,
                &rhs.mixer_residual_vector,
                "mixer_residual_vector",
            ),
        ] {
            assert_eq!(left.len(), right.len(), "{label} {name} length");
            let diff = left
                .iter()
                .zip(right.iter())
                .map(|(x, y)| (x - y).abs())
                .fold(0.0, f64::max);
            assert!(
                diff <= tol,
                "{label} {name} max diff {diff:.3e} exceeds {tol:.3e}"
            );
        }

        let matrix_groups = [
            (&lhs.source_density, &rhs.source_density, "source_density"),
            (&lhs.source_dipoles, &rhs.source_dipoles, "source_dipoles"),
            (
                &lhs.source_quadrupoles_fortran,
                &rhs.source_quadrupoles_fortran,
                "source_quadrupoles_fortran",
            ),
            (&lhs.raw_fock, &rhs.raw_fock, "raw_fock"),
            (
                &lhs.raw_h1_delta_fock,
                &rhs.raw_h1_delta_fock,
                "raw_h1_delta_fock",
            ),
            (&lhs.diis_fock, &rhs.diis_fock, "diis_fock"),
            (&lhs.solved_fock, &rhs.solved_fock, "solved_fock"),
            (&lhs.density, &rhs.density, "density"),
        ];
        for (left, right, group) in matrix_groups {
            assert_eq!(left.len(), right.len(), "{label} {group} channel count");
            for (ispin, (left_matrix, right_matrix)) in left.iter().zip(right.iter()).enumerate() {
                let diff = max_abs_matrix_diff(left_matrix, right_matrix);
                assert!(
                    diff <= tol,
                    "{label} {group} spin {ispin} max diff {diff:.3e} exceeds {tol:.3e}"
                );
            }
        }

        let vector_groups = [
            (
                &lhs.source_atomic_charges,
                &rhs.source_atomic_charges,
                "source_atomic_charges",
            ),
            (
                &lhs.source_shell_charges,
                &rhs.source_shell_charges,
                "source_shell_charges",
            ),
            (&lhs.atomic_charges, &rhs.atomic_charges, "atomic_charges"),
            (&lhs.shell_charges, &rhs.shell_charges, "shell_charges"),
            (
                &lhs.orbital_energies,
                &rhs.orbital_energies,
                "orbital_energies",
            ),
            (&lhs.occupations, &rhs.occupations, "occupations"),
        ];
        for (left, right, group) in vector_groups {
            assert_eq!(left.len(), right.len(), "{label} {group} channel count");
            for (ispin, (left_vector, right_vector)) in left.iter().zip(right.iter()).enumerate() {
                assert_eq!(
                    left_vector.len(),
                    right_vector.len(),
                    "{label} {group} spin {ispin} length"
                );
                let diff = left_vector
                    .iter()
                    .zip(right_vector.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0, f64::max);
                assert!(
                    diff <= tol,
                    "{label} {group} spin {ispin} max diff {diff:.3e} exceeds {tol:.3e}"
                );
            }
        }
    }

    fn water_structure_for_gxtb_trace() -> Structure {
        Structure::new(
            vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen],
            vec![
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(1.4335500175893154, 0.0, 0.9529586490280941),
                Point3::new(-1.4335500175893154, 0.0, 0.9529586490280941),
            ],
        )
        .unwrap()
    }

    fn water_structure_for_gfn2_trace() -> Structure {
        Structure::new(
            vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen],
            vec![
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(0.758602, 0.0, 0.504284),
                Point3::new(-0.758602, 0.0, 0.504284),
            ],
        )
        .unwrap()
    }

    fn water_cation_structure_for_gxtb_trace() -> Structure {
        let mut structure = water_structure_for_gxtb_trace();
        structure.total_charge = 1.0;
        structure.num_unpaired = 1;
        structure
    }

    fn stretched_hf_structure_for_gxtb_trace() -> Structure {
        const BOHR_PER_ANGSTROM: f64 = 1.889_726_124_620_440_4;
        Structure::new(
            vec![Element::Hydrogen, Element::Fluorine],
            vec![
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(0.0, 0.0, 2.5 * BOHR_PER_ANGSTROM),
            ],
        )
        .unwrap()
    }

    fn fe3o4_pbc_structure_for_gxtb_trace() -> Structure {
        let lattice = Lattice::new(Matrix3::new(
            8.360999932267,
            0.0,
            0.0,
            0.0,
            8.360999932267,
            0.0,
            0.0,
            0.0,
            8.360999932267,
        ));
        let mut structure = Structure::new(
            vec![
                Element::Iron,
                Element::Iron,
                Element::Iron,
                Element::Oxygen,
                Element::Oxygen,
                Element::Oxygen,
                Element::Oxygen,
            ],
            vec![
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(4.1804999661335, 4.1804999661335, 4.1804999661335),
                Point3::new(2.09024998306675, 2.09024998306675, 2.09024998306675),
                Point3::new(1.045124991533375, 1.045124991533375, 3.135374974600125),
                Point3::new(3.135374974600125, 7.315874940733625, 1.045124991533375),
                Point3::new(7.315874940733625, 3.135374974600125, 7.315874940733625),
                Point3::new(5.225624957666875, 5.225624957666875, 5.225624957666875),
            ],
        )
        .unwrap();
        structure.lattice = Some(lattice);
        structure.periodic = PeriodicBoundary::Bulk;
        structure.num_unpaired = 4;
        structure
    }

    fn prepare_gxtb_trace_state(
        structure: &Structure,
    ) -> (
        BasisSet,
        CoreHamiltonian,
        EffectiveCoulomb,
        PreparedSinglepointScfState,
    ) {
        let model = GxtbModel::from_gxtb_tables(structure).expect("build g-xTB model");
        let components = model
            .prepare_pre_scf_components_with_gxtb_defaults(structure, structure.total_charge)
            .expect("prepare g-xTB pre-SCF components");
        let basis = components.acp_basis.clone();
        let h0 = CoreHamiltonian::new_gxtb(structure, &basis).expect("build g-xTB H0");
        let cn = components.state.coordination_numbers().internal().to_vec();

        let mut coulomb_model = EffectiveCoulomb::from_gfn1();
        if structure.periodic != PeriodicBoundary::None {
            coulomb_model
                .enable_periodic(structure, 1.0e-6)
                .expect("enable PBC Coulomb model");
        }

        let mut prepared = PreparedSinglepointScfState::default();
        prepared.set_cn(Some(cn));
        prepared.set_gxtb_pre_scf_components(Some(components.clone().into()));
        prepared
            .prepare(structure, &basis, &h0, &coulomb_model)
            .expect("prepare g-xTB SCF runtime");
        prepared
            .set_gxtb_dispersion_for_tests(
                Some(D4Dispersion::from_gxtb_binary_wired(structure)),
                structure,
            )
            .expect("prepare trace-only g-xTB D4 cache");
        (basis, h0, coulomb_model, prepared)
    }

    fn read_periodic_parity_structure_for_scf_driver(filename: &str) -> Structure {
        let mut path = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        path.push("../../tests/parity_systems");
        path.push(filename);
        let structure = read_structure(&path, None, CoordinateUnit::Angstrom)
            .unwrap_or_else(|err| panic!("read {filename}: {err}"));
        assert_ne!(
            structure.periodic,
            PeriodicBoundary::None,
            "{filename} must be parsed as a periodic fixture"
        );
        structure
    }

    fn prepare_gfn2_trace_state(
        structure: &Structure,
    ) -> (
        BasisSet,
        CoreHamiltonian,
        EffectiveCoulomb,
        PreparedSinglepointScfState,
    ) {
        let basis = BasisSet::new_gfn2(structure).expect("build GFN2 basis");
        let h0 = CoreHamiltonian::new_gfn2(structure, &basis).expect("build GFN2 H0");
        let mut coulomb_model = EffectiveCoulomb::from_gfn2(structure);
        if structure.periodic != PeriodicBoundary::None {
            coulomb_model
                .enable_periodic(structure, 1.0e-6)
                .expect("enable GFN2 PBC Coulomb model");
        }
        let mut prepared = PreparedSinglepointScfState::default();
        prepared
            .prepare(structure, &basis, &h0, &coulomb_model)
            .expect("prepare GFN2 SCF runtime");
        (basis, h0, coulomb_model, prepared)
    }

    fn deterministic_sigma_probe_step(problem: &OrbitalRotationProblem) -> Array1<f64> {
        let mut step = Array1::<f64>::zeros(problem.layout.len());
        if step.len() == 1 {
            step[0] = 1.0;
            return step;
        }
        for (idx, value) in step.iter_mut().enumerate() {
            let bucket = ((idx.wrapping_mul(37).wrapping_add(11)) % 23) as f64;
            *value = (bucket - 11.0) / 11.0;
        }
        let norm = vector_norm(step.view());
        assert!(
            norm.is_finite() && norm > 0.0,
            "sigma probe step must be finite and nonzero"
        );
        step.mapv_inplace(|value| value / norm);
        step
    }

    #[allow(clippy::too_many_arguments)]
    fn gfn2_trial_orbital_gradient_vector(
        base_wfn: &Wavefunction,
        reference: &OrbitalUpdateReference,
        focks: &[Array2<f64>],
        problem: &OrbitalRotationProblem,
        step: ArrayView1<'_, f64>,
        structure: &Structure,
        basis: &BasisSet,
        hamiltonian: &CoreHamiltonian,
        coulomb_model: &EffectiveCoulomb,
        spin_polarization: Option<&SpinPolarization>,
        geometry: &ScfGeometryCache,
        third_order: Option<&ThirdOrderInteraction>,
        multipole: Option<&Multipole>,
        trah_settings: ScfTrahSettings,
    ) -> Result<Array1<f64>> {
        let nspin = base_wfn.nspin.max(1);
        assert_eq!(focks.len(), nspin);
        let mut trial_wfn = trah_trial_wavefunction_from_step(
            base_wfn,
            reference,
            focks,
            problem,
            step,
            nspin,
            trah_settings,
        )?;
        trial_wfn.refresh_mulliken_channels_from_integrals_precomputed(
            &geometry.integrals,
            &geometry.sparse_kernel_cache,
            &geometry.mulliken_projection_cache,
        );
        let mut local_shell_cache = ShellCoulombCache::new(coulomb_model, structure, basis)?;
        let post_build = build_raw_focks_for_wavefunction(
            &trial_wfn,
            hamiltonian,
            structure,
            basis,
            &geometry.h0_matrix,
            &geometry.integrals.overlap,
            &geometry.integrals,
            &geometry.sparse_kernel_cache,
            Some(coulomb_model),
            Some(&mut local_shell_cache),
            spin_polarization,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            third_order,
            multipole,
            None,
            false,
            None,
            None,
            None,
            None,
        )?;
        let trial_reference = capture_orbital_update_reference(&trial_wfn)
            .expect("trial wavefunction should carry orbital occupations");
        let trial_nspin = trial_wfn.nspin.max(1);
        assert_eq!(post_build.focks.len(), trial_nspin);
        Ok(OrbitalRotationProblem::build(
            &post_build.focks,
            &trial_reference.coefficients,
            &trial_reference.energies,
            &trial_reference.occupations,
            trial_nspin,
            trah_settings.min_gap,
        )?
        .gradient)
    }

    fn fixed_fock_trial_orbital_gradient_vector(
        base_wfn: &Wavefunction,
        reference: &OrbitalUpdateReference,
        focks: &[Array2<f64>],
        problem: &OrbitalRotationProblem,
        step: ArrayView1<'_, f64>,
        trah_settings: ScfTrahSettings,
    ) -> Result<Array1<f64>> {
        let nspin = base_wfn.nspin.max(1);
        assert_eq!(focks.len(), nspin);
        let trial_wfn = trah_trial_wavefunction_from_step(
            base_wfn,
            reference,
            focks,
            problem,
            step,
            nspin,
            trah_settings,
        )?;
        let trial_reference = capture_orbital_update_reference(&trial_wfn)
            .expect("trial wavefunction should carry orbital occupations");
        Ok(OrbitalRotationProblem::build(
            focks,
            &trial_reference.coefficients,
            &trial_reference.energies,
            &trial_reference.occupations,
            nspin,
            trah_settings.min_gap,
        )?
        .gradient)
    }

    fn assert_gfn2_pbc_sigma_matches_finite_difference_gradient(
        label: &str,
        filename: &str,
        num_unpaired: usize,
    ) {
        let mut structure = read_periodic_parity_structure_for_scf_driver(filename);
        structure.num_unpaired = num_unpaired;
        let (basis, h0, coulomb_model, mut prepared) = prepare_gfn2_trace_state(&structure);
        let spin_polarization = SpinPolarization::new(&structure, &basis);
        let mut settings = ScfSettings::default();
        settings.convergence.max_iter = 1;
        settings.convergence.energy = -1.0;
        settings.convergence.density = -1.0;
        settings.collect_macrocycle_traces = true;

        let result = run_prepared_coulomb_scf(
            &structure,
            &basis,
            &h0,
            Some(&coulomb_model),
            Some(&spin_polarization),
            &mut settings,
            &mut prepared,
            None,
            None,
            None,
            None,
        )
        .unwrap_or_else(|err| panic!("run one-cycle {label} GFN2 baseline: {err}"));
        let (
            cn,
            _shell_selfenergy,
            multipole,
            third_order,
            geometry,
            _shell_cache,
            _gxtb_aes,
            _shell_tb_runtime,
            _gxtb_spin_polarization,
            _gxtb_pre_scf_components,
            _gxtb_model,
            _gxtb_model_cache,
            _dense_fock,
            _prepared_dispersion,
            _prepared_dcache,
        ) = prepared.borrow_parts();
        let geometry = geometry.expect("prepared GFN2 geometry cache should be present");
        let mut base_shell_cache = ShellCoulombCache::new(&coulomb_model, &structure, &basis)
            .expect("build base GFN2 shell Coulomb cache");
        let base_build = build_raw_focks_for_wavefunction(
            &result.wavefunction,
            &h0,
            &structure,
            &basis,
            &geometry.h0_matrix,
            &geometry.integrals.overlap,
            &geometry.integrals,
            &geometry.sparse_kernel_cache,
            Some(&coulomb_model),
            Some(&mut base_shell_cache),
            Some(&spin_polarization),
            None,
            None,
            None,
            None,
            None,
            None,
            cn,
            third_order,
            multipole,
            None,
            false,
            None,
            None,
            None,
            None,
        )
        .unwrap_or_else(|err| panic!("build consistent {label} base Fock: {err}"));
        let reference = capture_orbital_update_reference(&result.wavefunction)
            .expect("baseline wavefunction should carry orbital occupations");
        let nspin = result.wavefunction.nspin.max(1);
        assert_eq!(base_build.focks.len(), nspin);
        let problem = OrbitalRotationProblem::build(
            &base_build.focks,
            &reference.coefficients,
            &reference.energies,
            &reference.occupations,
            nspin,
            1.0e-6,
        )
        .unwrap_or_else(|err| panic!("build {label} orbital response problem: {err}"));
        assert!(
            !problem.layout.is_empty(),
            "{label} should expose occupied-virtual TRAH pairs"
        );
        let step = deterministic_sigma_probe_step(&problem);
        reset_trah_ao_sigma_fd_fock_builds();
        let mut ao_response = ScfAoSigmaResponse::new(
            &result.wavefunction,
            &h0,
            &structure,
            &basis,
            &geometry.integrals.overlap,
            &geometry.integrals,
            &geometry.sparse_kernel_cache,
            &geometry.mulliken_projection_cache,
            Some(&coulomb_model),
            Some(&spin_polarization),
            None,
            None,
            None,
            None,
            cn,
            third_order,
            multipole,
            None,
            false,
            None,
            None,
            None,
            0.0,
            None,
        )
        .unwrap_or_else(|err| panic!("construct {label} AO sigma response: {err}"));
        let density_response = problem
            .density_response(step.view())
            .unwrap_or_else(|err| panic!("build {label} density response: {err}"));
        assert!(
            ao_response
                .analytic_gfn2_response_focks(&problem, &density_response)
                .unwrap_or_else(|err| panic!("build {label} analytic response Focks: {err}"))
                .is_some(),
            "{label} GFN2 PBC TRAH AO sigma should have an analytic response path"
        );
        let response_focks = ao_response
            .response_focks(&problem, step.view())
            .unwrap_or_else(|err| panic!("build {label} AO response Focks: {err}"));
        assert_eq!(
            trah_ao_sigma_fd_fock_builds(),
            0,
            "{label} GFN2 PBC TRAH AO sigma should use the analytic response path"
        );
        let response_fock_norm = response_focks
            .iter()
            .flat_map(|fock| fock.iter())
            .map(|value| value * value)
            .sum::<f64>()
            .sqrt();
        let sigma = problem
            .sigma_from_response_focks(step.view(), &response_focks)
            .unwrap_or_else(|err| panic!("project {label} AO sigma vector: {err}"));
        let diagonal_sigma = &problem.hessian_diagonal * &step;
        let response_sigma = &sigma - &diagonal_sigma;
        let trah_settings = ScfTrahSettings {
            orbital_update: ScfTrahOrbitalUpdate::Cayley,
            inactive_mos: ScfTrahInactiveMOs::NotSet,
            ..ScfTrahSettings::default()
        };
        let epsilon = 1.0e-4;
        let plus_step = step.mapv(|value| epsilon * value);
        let minus_step = step.mapv(|value| -epsilon * value);
        let plus_gradient = gfn2_trial_orbital_gradient_vector(
            &result.wavefunction,
            &reference,
            &base_build.focks,
            &problem,
            plus_step.view(),
            &structure,
            &basis,
            &h0,
            &coulomb_model,
            Some(&spin_polarization),
            geometry,
            third_order,
            multipole,
            trah_settings,
        )
        .unwrap_or_else(|err| panic!("finite-difference plus gradient for {label}: {err}"));
        let minus_gradient = gfn2_trial_orbital_gradient_vector(
            &result.wavefunction,
            &reference,
            &base_build.focks,
            &problem,
            minus_step.view(),
            &structure,
            &basis,
            &h0,
            &coulomb_model,
            Some(&spin_polarization),
            geometry,
            third_order,
            multipole,
            trah_settings,
        )
        .unwrap_or_else(|err| panic!("finite-difference minus gradient for {label}: {err}"));
        let finite_difference =
            (&plus_gradient - &minus_gradient).mapv(|value| value / (2.0 * epsilon));
        let fixed_plus_gradient = fixed_fock_trial_orbital_gradient_vector(
            &result.wavefunction,
            &reference,
            &base_build.focks,
            &problem,
            plus_step.view(),
            trah_settings,
        )
        .unwrap_or_else(|err| panic!("fixed-Fock plus gradient for {label}: {err}"));
        let fixed_minus_gradient = fixed_fock_trial_orbital_gradient_vector(
            &result.wavefunction,
            &reference,
            &base_build.focks,
            &problem,
            minus_step.view(),
            trah_settings,
        )
        .unwrap_or_else(|err| panic!("fixed-Fock minus gradient for {label}: {err}"));
        let fixed_fock_finite_difference =
            (&fixed_plus_gradient - &fixed_minus_gradient).mapv(|value| value / (2.0 * epsilon));
        let diagonal_diff_norm =
            vector_norm((&diagonal_sigma - &fixed_fock_finite_difference).view());
        let max_abs = sigma
            .iter()
            .zip(finite_difference.iter())
            .map(|(actual, expected)| (actual - expected).abs())
            .fold(0.0, f64::max);
        let sigma_norm_raw = vector_norm(sigma.view());
        let fd_norm_raw = vector_norm(finite_difference.view());
        let sigma_norm = sigma_norm_raw.max(1.0);
        let fd_norm = fd_norm_raw.max(1.0);
        let diff_norm = vector_norm((&sigma - &finite_difference).view());
        let dot = sigma.dot(&finite_difference);
        let cosine = dot / (sigma_norm * fd_norm);
        let relative = max_abs / sigma_norm;
        let relative_l2 = diff_norm / sigma_norm.max(fd_norm);
        assert!(
            max_abs <= 5.0e-4 || (relative <= 5.0e-3 && relative_l2 <= 5.0e-2),
            "{label} TRAH AO sigma mismatch vs finite-difference gradient: max_abs={max_abs:.3e}, relative={relative:.3e}, relative_l2={relative_l2:.3e}, sigma_norm={sigma_norm_raw:.3e}, fd_norm={fd_norm_raw:.3e}, diag_norm={:.3e}, fixed_fd_norm={:.3e}, diag_diff_norm={diagonal_diff_norm:.3e}, response_norm={:.3e}, response_fock_norm={response_fock_norm:.3e}, diff_norm={diff_norm:.3e}, cosine={cosine:.6e}",
            vector_norm(diagonal_sigma.view()),
            vector_norm(fixed_fock_finite_difference.view()),
            vector_norm(response_sigma.view())
        );
    }

    #[test]
    fn zero_temperature_range_i_requests_only_occupied_sygvd_prefix() {
        assert_eq!(range_i_initial_iu(5.0, 0.0, 16, ScfEigensolver::Sygvd), 5);
        assert_eq!(range_i_initial_iu(5.2, 0.0, 16, ScfEigensolver::Sygvd), 6);
        assert_eq!(range_i_initial_iu(5.0, 0.0, 16, ScfEigensolver::Sygvr), 7);
        assert_eq!(
            range_i_initial_iu(5.0, 300.0, 16, ScfEigensolver::Sygvd),
            13
        );
    }

    #[test]
    fn test_unrestricted_eigenvalue_scaling_matches_doubled_matrix_solve() {
        let overlap = Array2::from_shape_vec(
            (3, 3),
            vec![1.0, 0.08, 0.02, 0.08, 1.0, -0.04, 0.02, -0.04, 1.0],
        )
        .unwrap();
        let hamiltonian = Array2::from_shape_vec(
            (3, 3),
            vec![-0.7, 0.04, -0.02, 0.04, -0.2, 0.03, -0.02, 0.03, 0.4],
        )
        .unwrap();

        let mut doubled_solver =
            GeneralizedEigenSolver::with_algorithm(3, ScfEigensolver::Sygvd).unwrap();
        doubled_solver.prepare_overlap(&overlap).unwrap();
        let mut doubled_hamiltonian = hamiltonian.mapv(|value| 2.0 * value);
        let mut doubled_eigenvalues = Array1::zeros(3);
        let mut doubled_vectors = Array2::zeros((3, 3));
        doubled_solver
            .solve_into_prepared_in_place(
                &mut doubled_hamiltonian,
                &overlap,
                &mut doubled_eigenvalues,
                &mut doubled_vectors,
            )
            .unwrap();

        let mut scaled_solver =
            GeneralizedEigenSolver::with_algorithm(3, ScfEigensolver::Sygvd).unwrap();
        scaled_solver.prepare_overlap(&overlap).unwrap();
        let mut scaled_hamiltonian = hamiltonian.clone();
        let mut scaled_eigenvalues = Array1::zeros(3);
        let mut scaled_vectors = Array2::zeros((3, 3));
        scaled_solver
            .solve_into_prepared_in_place(
                &mut scaled_hamiltonian,
                &overlap,
                &mut scaled_eigenvalues,
                &mut scaled_vectors,
            )
            .unwrap();
        scale_half_exposed_unrestricted_solver_eigenvalues(&mut scaled_eigenvalues, true);

        for i in 0..3 {
            assert_close(
                "scaled unrestricted eigenvalue",
                scaled_eigenvalues[i],
                doubled_eigenvalues[i],
                1.0e-11,
            );
        }
        let scaled_projector = scaled_vectors.dot(&scaled_vectors.t());
        let doubled_projector = doubled_vectors.dot(&doubled_vectors.t());
        for (actual, expected) in scaled_projector.iter().zip(doubled_projector.iter()) {
            assert!((actual - expected).abs() < 1.0e-11);
        }
    }

    #[test]
    fn test_scf_iteration() {
        let structure = Structure::new(
            vec![Element::Hydrogen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.0, 0.0, 0.0)],
        )
        .unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let h0 = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();
        let settings = ScfSettings::default();

        let result = scf_iterate(&structure, &basis, &h0, &settings).unwrap();
        assert_eq!(result.status, ConvergenceStatus::FullyConverged);
        assert!(result.iterations <= settings.convergence.max_iter);
    }

    #[test]
    fn initial_moment_seed_never_overwrites_in_memory_or_file_restart() {
        assert!(!should_apply_initial_magnetic_moment_seed(
            true,
            &InitialGuess::Sad
        ));
        assert!(!should_apply_initial_magnetic_moment_seed(
            false,
            &InitialGuess::Restart {
                path: "state.npz".to_string(),
            }
        ));
        assert!(should_apply_initial_magnetic_moment_seed(
            false,
            &InitialGuess::Sad
        ));
    }

    #[test]
    fn gxtb_shell_tb_runtime_participates_in_driver_potential_mixing_and_energy() {
        let _env_lock = crate::scf::test_env::gxtb_env_guard();

        let structure = water_structure_for_gfn2_trace();
        let model = GxtbModel::from_gxtb_tables(&structure).expect("build g-xTB model");
        let components = model
            .prepare_finite_pre_scf_components_with_gxtb_defaults(&structure, 0.0)
            .expect("prepare finite g-xTB components");
        let basis = components.acp_basis.clone();
        let h0 = CoreHamiltonian::new_gxtb(&structure, &basis).unwrap();
        let coordination_numbers = components.state.coordination_numbers().internal().to_vec();
        let mut restart = Wavefunction::new(&basis, &structure).unwrap();
        let atom_charges = array![0.15, -0.05, -0.10];
        let mut shell_charges = Array1::<f64>::zeros(basis.nsh);
        for (shell, atom) in basis.sh2at.iter().copied().enumerate() {
            shell_charges[shell] = atom_charges[atom] / basis.nsh_at[atom] as f64;
        }
        restart.qat[0] = atom_charges;
        restart.qsh[0] = shell_charges;

        let mut settings = ScfSettings::default();
        settings.convergence.max_iter = 1;
        settings.mixer = MixerSettings::None;
        settings.initial_guess = InitialGuess::Restart {
            path: "in-memory".to_string(),
        };
        settings.restart_wfn = Some(restart.clone());

        let coulomb_model = EffectiveCoulomb::from_gfn1();
        let mut prepared = PreparedSinglepointScfState::default();
        prepared.set_cn(Some(coordination_numbers.to_vec()));
        prepared.set_gxtb_pre_scf_components(Some(components.clone().into()));
        prepared
            .prepare(&structure, &basis, &h0, &coulomb_model)
            .expect("prepare g-xTB SCF geometry");
        let prepared_h0_matrix;
        {
            let (
                _,
                _,
                _,
                _,
                geometry,
                _,
                gxtb_aes,
                _,
                gxtb_spin,
                _gxtb_pre_scf_components,
                gxtb_model,
                gxtb_model_cache,
                dense_exchange,
                gxtb_dispersion,
                _,
            ) = prepared.borrow_parts();
            prepared_h0_matrix = geometry.expect("prepared g-xTB geometry").h0_matrix.clone();
            assert!(
                gxtb_aes.is_some(),
                "prepared g-xTB SCF state should install AES"
            );
            assert!(
                gxtb_spin.is_some(),
                "prepared g-xTB SCF state should install spin-polarization"
            );
            assert!(
                dense_exchange.is_some(),
                "prepared g-xTB SCF state should install default MFX/OFX dense exchange"
            );
            assert!(
                gxtb_model.is_some(),
                "prepared g-xTB SCF state should install repulsion model"
            );
            assert!(
                gxtb_model_cache.is_some(),
                "prepared g-xTB SCF state should install repulsion cache"
            );
            assert!(
                gxtb_dispersion.is_some(),
                "recovered binary D4 dispersion should be installed in the default g-xTB SCF hook"
            );
        }
        prepared
            .set_gxtb_dispersion_for_tests(None, &structure)
            .expect("disable binary D4 for shell-TB isolation test");

        let result = run_prepared_coulomb_scf(
            &structure,
            &basis,
            &h0,
            None,
            None,
            &mut settings,
            &mut prepared,
            None,
            None,
            None,
            None,
        )
        .expect("run one g-xTB shell-TB SCF iteration");

        let mut expected_runtime =
            GxtbShellTbRuntime::from_gxtb_tables(&structure, &basis, &coordination_numbers)
                .unwrap();
        let gxtb_aes = GxtbAnisotropicElectrostatics::from_gxtb_tables_with_coordination_numbers(
            &structure,
            &coordination_numbers,
        )
        .unwrap();
        let mut expected_scratch = ScfScratch::new(&structure, &basis, basis.nao(), 1);
        let mut expected_multipole_input = MultipoleInputScratch::default();
        build_scc_potential_with_coulomb(
            &h0,
            &restart,
            &structure,
            &basis,
            None,
            None,
            None,
            None,
            Some(&gxtb_aes),
            Some(&coordination_numbers),
            None,
            None,
            &mut expected_scratch.scc_potential,
            &mut expected_multipole_input,
        )
        .unwrap();
        expected_runtime
            .add_potential_into(
                &structure,
                &basis,
                &restart,
                &mut expected_scratch.scc_potential,
            )
            .unwrap();
        let mut expected_repulsion_cache = model.new_cache();
        let mut expected_repulsion_vat = vec![0.0; structure.natoms];
        model
            .repulsion_charge_potential_from_pre_scf_state_with_charges(
                &components.state,
                restart.qat[0].as_slice().unwrap(),
                &mut expected_repulsion_cache,
                &mut expected_repulsion_vat,
            )
            .unwrap();
        for (iat, value) in expected_repulsion_vat.iter().copied().enumerate() {
            expected_scratch.scc_potential.vat[[iat, 0]] += value;
        }
        prepare_shell_potential_for_fock(&mut expected_scratch.scc_potential, &basis, &structure);

        for ish in 0..basis.nsh {
            assert_close(
                "driver g-xTB shell-TB final shell potential",
                result.final_potential.vsh[[ish, 0]],
                expected_scratch.scc_potential.vsh[[ish, 0]],
                1.0e-12,
            );
        }

        let geometry = build_scf_geometry_cache(
            &h0,
            &basis,
            &structure,
            Some(&coordination_numbers),
            None,
            None,
        )
        .unwrap();
        let mut base_multipole_input = MultipoleInputScratch::default();
        let base_energy = compute_scf_energy_fortran(
            1,
            &prepared_h0_matrix,
            &result.wavefunction,
            &h0,
            &structure,
            &basis,
            None,
            None,
            None,
            None,
            None,
            Some(&gxtb_aes),
            None,
            None,
            None,
            Some(&coordination_numbers),
            None,
            None,
            true,
            result.wavefunction.kt,
            None,
            None,
            None,
            &mut base_multipole_input,
            None,
            None,
            0.0,
        )
        .unwrap();
        let mut energy_runtime =
            GxtbShellTbRuntime::from_gxtb_tables(&structure, &basis, &coordination_numbers)
                .unwrap();
        let shell_tb_energy = energy_runtime.energy(&basis, &result.wavefunction).unwrap();
        let mut dense_exchange =
            GxtbMfxOfxDenseFock::from_gxtb_tables_with_gxtb_defaults(&structure, &basis).unwrap();
        let dense_exchange_energy = dense_exchange
            .energy(DenseFockInput {
                structure: &structure,
                basis: &basis,
                overlap: &geometry.integrals.overlap,
                density: &result.wavefunction.density,
                nspin: result.wavefunction.nspin,
                charge_shell_charges: result
                    .wavefunction
                    .qsh
                    .first()
                    .map(|charges| charges.view()),
            })
            .unwrap();
        let mut repulsion_energy_cache = model.new_cache();
        let repulsion_energy = model
            .repulsion_energy(
                GxtbRepulsionInput {
                    positions: components.state.positions(),
                    translations: components.state.translations(),
                    coordination_numbers: components.state.coordination_numbers().internal(),
                    charges: result.wavefunction.qat[0].as_slice().unwrap(),
                },
                &mut repulsion_energy_cache,
            )
            .unwrap();
        assert_close(
            "driver g-xTB shell-TB + dense exchange + repulsion SCF energy",
            result.energy,
            base_energy + shell_tb_energy.total + dense_exchange_energy + repulsion_energy,
            1.0e-12,
        );
    }

    #[test]
    fn gxtb_released_repulsion_owner_writes_current_charge_potential() {
        let structure = Structure::new(
            vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen],
            vec![
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(1.4335500175893154, 0.0, 0.9529586490280941),
                Point3::new(-1.4335500175893154, 0.0, 0.9529586490280941),
            ],
        )
        .unwrap();
        let model = GxtbModel::from_gxtb_tables(&structure).expect("build g-xTB model");
        let components = model
            .prepare_finite_pre_scf_components_with_gxtb_defaults(&structure, 0.0)
            .expect("prepare finite g-xTB components");
        let basis = components.acp_basis.clone();
        let h0 = CoreHamiltonian::new_gxtb(&structure, &basis).unwrap();
        let coordination_numbers = components.state.coordination_numbers().internal().to_vec();

        let mut restart = Wavefunction::new(&basis, &structure).unwrap();
        restart.initialize_occupation(reference_electron_count(&h0, &basis, &structure), 1);
        restart.qat[0] = array![
            -0.46107681143380896,
            0.23053840571690604,
            0.23053840571690604
        ];

        let mut settings = ScfSettings::default();
        settings.convergence.max_iter = 1;
        settings.mixer = MixerSettings::None;
        settings.initial_guess = InitialGuess::Restart {
            path: "in-memory".to_string(),
        };
        settings.restart_wfn = Some(restart.clone());

        let coulomb_model = EffectiveCoulomb::from_gfn1();
        let mut prepared = PreparedSinglepointScfState::default();
        prepared.set_cn(Some(coordination_numbers.clone()));
        prepared.set_gxtb_pre_scf_components(Some(components.clone().into()));
        prepared
            .prepare(&structure, &basis, &h0, &coulomb_model)
            .expect("prepare g-xTB SCF geometry");
        prepared
            .set_gxtb_dispersion_for_tests(None, &structure)
            .expect("disable binary D4 for repulsion isolation test");

        let result = run_prepared_coulomb_scf(
            &structure,
            &basis,
            &h0,
            None,
            None,
            &mut settings,
            &mut prepared,
            None,
            None,
            None,
            None,
        )
        .expect("run one g-xTB repulsion SCF iteration");

        let mut expected_runtime =
            GxtbShellTbRuntime::from_gxtb_tables(&structure, &basis, &coordination_numbers)
                .unwrap();
        let mut expected_scratch = ScfScratch::new(&structure, &basis, basis.nao(), 1);
        let mut expected_multipole_input = MultipoleInputScratch::default();
        build_scc_potential_with_coulomb(
            &h0,
            &restart,
            &structure,
            &basis,
            None,
            None,
            None,
            None,
            None,
            Some(&coordination_numbers),
            None,
            None,
            &mut expected_scratch.scc_potential,
            &mut expected_multipole_input,
        )
        .unwrap();
        expected_runtime
            .add_potential_into(
                &structure,
                &basis,
                &restart,
                &mut expected_scratch.scc_potential,
            )
            .unwrap();
        let mut repulsion_cache = model.new_cache();
        let mut repulsion_vat = vec![0.0; structure.natoms];
        model
            .repulsion_charge_potential_from_pre_scf_state_with_charges(
                &components.state,
                restart.qat[0].as_slice().unwrap(),
                &mut repulsion_cache,
                &mut repulsion_vat,
            )
            .expect("evaluate current-charge g-xTB repulsion potential");
        for (iat, value) in repulsion_vat.iter().copied().enumerate() {
            expected_scratch.scc_potential.vat[[iat, 0]] += value;
        }
        prepare_shell_potential_for_fock(&mut expected_scratch.scc_potential, &basis, &structure);

        for iat in 0..structure.natoms {
            assert_close(
                "driver g-xTB repulsion atom potential",
                result.final_potential.vat[[iat, 0]],
                expected_scratch.scc_potential.vat[[iat, 0]],
                1.0e-12,
            );
        }
        for ish in 0..basis.nsh {
            assert_close(
                "driver g-xTB repulsion shell potential",
                result.final_potential.vsh[[ish, 0]],
                expected_scratch.scc_potential.vsh[[ish, 0]],
                1.0e-12,
            );
        }

        let mut energy_cache = model.new_cache();
        let repulsion_energy = model
            .repulsion_energy(
                GxtbRepulsionInput {
                    positions: components.state.positions(),
                    translations: components.state.translations(),
                    coordination_numbers: components.state.coordination_numbers().internal(),
                    charges: result.wavefunction.qat[0].as_slice().unwrap(),
                },
                &mut energy_cache,
            )
            .unwrap();
        assert!(
            repulsion_energy.is_finite() && repulsion_energy.abs() > 1.0e-8,
            "driver g-xTB live repulsion scalar must be finite and nonzero"
        );
    }

    #[test]
    fn gxtb_spin_polarization_participates_in_driver_potential_and_energy() {
        let structure = Structure::new(
            vec![Element::Hydrogen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.4, 0.0, 0.0)],
        )
        .unwrap();
        let basis = BasisSet::from_atom_cgtos(
            &structure,
            vec![
                vec![Cgto {
                    angular: 0,
                    nprim: 1,
                    exponents: vec![1.1],
                    coefficients: vec![1.0],
                    gamma: 0.0,
                }],
                vec![Cgto {
                    angular: 0,
                    nprim: 1,
                    exponents: vec![0.9],
                    coefficients: vec![1.0],
                    gamma: 0.0,
                }],
            ],
        )
        .unwrap();
        let h0 = CoreHamiltonian::new_gxtb(&structure, &basis).unwrap();
        let coordination_numbers = [0.4, 0.7];
        let mut restart = Wavefunction::new(&basis, &structure).unwrap();
        restart.initialize_occupation(structure.nelectrons(), 2);
        restart.qat[0] = array![0.10, -0.10];
        restart.qsh[0] = array![0.10, -0.10];
        restart.qsh[1] = array![0.20, -0.05];

        let mut settings = ScfSettings::default();
        settings.convergence.max_iter = 1;
        settings.mixer = MixerSettings::None;
        settings.initial_guess = InitialGuess::Restart {
            path: "in-memory".to_string(),
        };
        settings.restart_wfn = Some(restart.clone());

        let coulomb_model = EffectiveCoulomb::from_gfn1();
        let mut prepared = PreparedSinglepointScfState::default();
        prepared.set_cn(Some(coordination_numbers.to_vec()));
        prepared
            .prepare(&structure, &basis, &h0, &coulomb_model)
            .expect("prepare g-xTB SCF geometry");
        prepared
            .set_gxtb_dispersion_for_tests(None, &structure)
            .expect("disable binary D4 for spin-polarization isolation test");
        let generic_spin_request = SpinPolarization::new(&structure, &basis);

        let result = run_prepared_coulomb_scf(
            &structure,
            &basis,
            &h0,
            None,
            Some(&generic_spin_request),
            &mut settings,
            &mut prepared,
            None,
            None,
            None,
            None,
        )
        .expect("run one spin-polarized g-xTB SCF iteration");

        let gxtb_spin =
            GxtbSpinPolarization::from_gxtb_tables(&structure, &basis).expect("build g-xTB spin");
        let mut expected_runtime =
            GxtbShellTbRuntime::from_gxtb_tables(&structure, &basis, &coordination_numbers)
                .unwrap();
        let gxtb_aes = GxtbAnisotropicElectrostatics::from_gxtb_tables_with_coordination_numbers(
            &structure,
            &coordination_numbers,
        )
        .unwrap();
        let mut expected_scratch = ScfScratch::new(&structure, &basis, basis.nao(), 2);
        let mut expected_multipole_input = MultipoleInputScratch::default();
        build_scc_potential_with_coulomb(
            &h0,
            &restart,
            &structure,
            &basis,
            None,
            None,
            None,
            Some(&gxtb_spin),
            Some(&gxtb_aes),
            Some(&coordination_numbers),
            None,
            None,
            &mut expected_scratch.scc_potential,
            &mut expected_multipole_input,
        )
        .unwrap();
        expected_runtime
            .add_potential_into(
                &structure,
                &basis,
                &restart,
                &mut expected_scratch.scc_potential,
            )
            .unwrap();
        {
            let (
                _,
                _,
                _,
                _,
                _,
                _,
                _,
                _,
                _,
                gxtb_pre_scf_components,
                gxtb_model,
                gxtb_model_cache,
                _,
                _,
                _,
            ) = prepared.borrow_parts();
            if let (Some(components), Some(model), Some(cache)) =
                (gxtb_pre_scf_components, gxtb_model, gxtb_model_cache)
            {
                let mut vat = expected_scratch.scc_potential.vat.column_mut(0);
                model
                    .repulsion_charge_potential_from_pre_scf_state_with_charges(
                        &components.state,
                        restart.qat[0].as_slice().unwrap(),
                        cache,
                        vat.as_slice_mut().unwrap(),
                    )
                    .unwrap();
            }
        }
        prepare_shell_potential_for_fock(&mut expected_scratch.scc_potential, &basis, &structure);

        for ish in 0..basis.nsh {
            assert_close(
                "driver g-xTB spin final shell potential",
                result.final_potential.vsh[[ish, 1]],
                expected_scratch.scc_potential.vsh[[ish, 1]],
                1.0e-12,
            );
        }

        let geometry = build_scf_geometry_cache(
            &h0,
            &basis,
            &structure,
            Some(&coordination_numbers),
            None,
            None,
        )
        .unwrap();
        let mut base_multipole_input = MultipoleInputScratch::default();
        let base_energy = compute_scf_energy_fortran(
            1,
            &geometry.h0_matrix,
            &result.wavefunction,
            &h0,
            &structure,
            &basis,
            None,
            None,
            None,
            None,
            None,
            Some(&gxtb_aes),
            None,
            None,
            None,
            Some(&coordination_numbers),
            None,
            None,
            true,
            result.wavefunction.kt,
            None,
            None,
            None,
            &mut base_multipole_input,
            None,
            None,
            0.0,
        )
        .unwrap();
        let mut shell_tb_runtime =
            GxtbShellTbRuntime::from_gxtb_tables(&structure, &basis, &coordination_numbers)
                .unwrap();
        let shell_tb_energy = shell_tb_runtime
            .energy(&basis, &result.wavefunction)
            .unwrap();
        let mut dense_exchange =
            GxtbMfxOfxDenseFock::from_gxtb_tables_with_gxtb_defaults(&structure, &basis).unwrap();
        let dense_exchange_energy = dense_exchange
            .energy(DenseFockInput {
                structure: &structure,
                basis: &basis,
                overlap: &geometry.integrals.overlap,
                density: &result.wavefunction.density,
                nspin: result.wavefunction.nspin,
                charge_shell_charges: result
                    .wavefunction
                    .qsh
                    .first()
                    .map(|charges| charges.view()),
            })
            .unwrap();
        let spin_energy = gxtb_spin.energy(&result.wavefunction).unwrap();
        assert_close(
            "driver g-xTB shell-TB + dense exchange + spin SCF energy",
            result.energy,
            base_energy + shell_tb_energy.total + dense_exchange_energy + spin_energy,
            1.0e-12,
        );
    }

    #[test]
    fn prepared_gxtb_d4srev_dispersion_participates_in_driver_energy_when_nonzero() {
        let structure = Structure::new(
            vec![Element::Hydrogen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.4, 0.0, 0.0)],
        )
        .unwrap();
        let basis = BasisSet::from_atom_cgtos(
            &structure,
            vec![
                vec![Cgto {
                    angular: 0,
                    nprim: 1,
                    exponents: vec![1.1],
                    coefficients: vec![1.0],
                    gamma: 0.0,
                }],
                vec![Cgto {
                    angular: 0,
                    nprim: 1,
                    exponents: vec![0.9],
                    coefficients: vec![1.0],
                    gamma: 0.0,
                }],
            ],
        )
        .unwrap();
        let h0 = CoreHamiltonian::new_gxtb(&structure, &basis).unwrap();
        let coordination_numbers = [0.4, 0.7];
        let mut restart = Wavefunction::new(&basis, &structure).unwrap();
        restart.qat[0] = array![0.15, -0.15];
        restart.qsh[0] = array![0.15, -0.15];

        let mut settings = ScfSettings::default();
        settings.convergence.max_iter = 1;
        settings.mixer = MixerSettings::None;
        settings.initial_guess = InitialGuess::Restart {
            path: "in-memory".to_string(),
        };
        settings.restart_wfn = Some(restart);

        let coulomb_model = EffectiveCoulomb::from_gfn1();
        let mut prepared = PreparedSinglepointScfState::default();
        prepared.set_cn(Some(coordination_numbers.to_vec()));
        prepared
            .prepare(&structure, &basis, &h0, &coulomb_model)
            .expect("prepare g-xTB SCF geometry");
        prepared
            .set_gxtb_dispersion_for_tests(Some(D4Dispersion::from_gxtb(&structure)), &structure)
            .expect("install nonzero D4S-rev probe");

        let result = run_prepared_coulomb_scf(
            &structure,
            &basis,
            &h0,
            None,
            None,
            &mut settings,
            &mut prepared,
            None,
            None,
            None,
            None,
        )
        .expect("run one g-xTB D4S-rev SCF iteration");

        let geometry = build_scf_geometry_cache(
            &h0,
            &basis,
            &structure,
            Some(&coordination_numbers),
            None,
            None,
        )
        .unwrap();
        let gxtb_aes = GxtbAnisotropicElectrostatics::from_gxtb_tables_with_coordination_numbers(
            &structure,
            &coordination_numbers,
        )
        .unwrap();
        let mut base_multipole_input = MultipoleInputScratch::default();
        let base_energy = compute_scf_energy_fortran(
            1,
            &geometry.h0_matrix,
            &result.wavefunction,
            &h0,
            &structure,
            &basis,
            None,
            None,
            None,
            None,
            None,
            Some(&gxtb_aes),
            None,
            None,
            None,
            Some(&coordination_numbers),
            None,
            None,
            true,
            result.wavefunction.kt,
            None,
            None,
            None,
            &mut base_multipole_input,
            None,
            None,
            0.0,
        )
        .unwrap();
        let mut shell_tb_runtime =
            GxtbShellTbRuntime::from_gxtb_tables(&structure, &basis, &coordination_numbers)
                .unwrap();
        let shell_tb_energy = shell_tb_runtime
            .energy(&basis, &result.wavefunction)
            .unwrap();
        let mut dense_exchange =
            GxtbMfxOfxDenseFock::from_gxtb_tables_with_gxtb_defaults(&structure, &basis).unwrap();
        let dense_exchange_energy = dense_exchange
            .energy(DenseFockInput {
                structure: &structure,
                basis: &basis,
                overlap: &geometry.integrals.overlap,
                density: &result.wavefunction.density,
                nspin: result.wavefunction.nspin,
                charge_shell_charges: result
                    .wavefunction
                    .qsh
                    .first()
                    .map(|charges| charges.view()),
            })
            .unwrap();
        let d4 = D4Dispersion::from_gxtb(&structure);
        let mut d4_cache = ContainerCache::new();
        d4.update(&structure, &mut d4_cache)
            .expect("update expected full D4S-rev cache");
        let dispersion_energy = d4
            .get_energy(
                &Context::default(),
                &structure,
                &mut d4_cache,
                &result.wavefunction,
            )
            .expect("evaluate expected full D4S-rev energy");
        assert!(
            dispersion_energy.abs() > 1.0e-12,
            "full D4S-rev probe should be observable in the driver energy"
        );
        assert_close(
            "prepared g-xTB D4S-rev SCF energy",
            result.energy,
            base_energy + shell_tb_energy.total + dense_exchange_energy + dispersion_energy,
            1.0e-12,
        );
    }

    #[derive(Default)]
    struct DenseProbeState {
        fock_calls: usize,
        energy_calls: usize,
        before_01: f64,
        after_01: f64,
        add_fock_shell_charges: Vec<f64>,
        energy_shell_charges: Vec<f64>,
    }

    struct ProbeDenseFock {
        matrix: Array2<f64>,
        energy: f64,
        state: Rc<RefCell<DenseProbeState>>,
    }

    impl DenseFockContribution for ProbeDenseFock {
        fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
            self
        }

        fn add_fock(&mut self, input: DenseFockInput<'_>, fock: &mut [Array2<f64>]) -> Result<()> {
            let channel = fock
                .first_mut()
                .ok_or_else(|| Error::InvalidInput("probe needs one Fock channel".to_string()))?;
            let mut state = self.state.borrow_mut();
            state.fock_calls += 1;
            state.add_fock_shell_charges = input
                .charge_shell_charges
                .ok_or_else(|| Error::InvalidInput("probe needs live shell charges".to_string()))?
                .to_vec();
            state.before_01 = channel[[0, 1]];
            *channel += &self.matrix;
            state.after_01 = channel[[0, 1]];
            Ok(())
        }

        fn energy(&mut self, input: DenseFockInput<'_>) -> Result<f64> {
            let mut state = self.state.borrow_mut();
            state.energy_calls += 1;
            state.energy_shell_charges = input
                .charge_shell_charges
                .ok_or_else(|| Error::InvalidInput("probe needs live shell charges".to_string()))?
                .to_vec();
            Ok(self.energy)
        }
    }

    struct LinearDensityDenseFock {
        scale: f64,
        calls: Rc<RefCell<usize>>,
    }

    impl DenseFockContribution for LinearDensityDenseFock {
        fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
            self
        }

        fn add_fock(&mut self, input: DenseFockInput<'_>, fock: &mut [Array2<f64>]) -> Result<()> {
            *self.calls.borrow_mut() += 1;
            let nspin = input.nspin.max(1).min(fock.len()).min(input.density.len());
            for (channel, density) in fock.iter_mut().zip(input.density.iter()).take(nspin) {
                channel.scaled_add(self.scale, density);
            }
            Ok(())
        }

        fn energy(&mut self, _input: DenseFockInput<'_>) -> Result<f64> {
            Ok(0.0)
        }
    }

    #[test]
    fn dense_fock_contribution_participates_in_driver_fock_and_energy() {
        let structure = Structure::new(
            vec![Element::Hydrogen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.4, 0.0, 0.0)],
        )
        .unwrap();
        let basis = BasisSet::from_atom_cgtos(
            &structure,
            vec![
                vec![Cgto {
                    angular: 0,
                    nprim: 1,
                    exponents: vec![1.1],
                    coefficients: vec![1.0],
                    gamma: 0.0,
                }],
                vec![Cgto {
                    angular: 0,
                    nprim: 1,
                    exponents: vec![0.9],
                    coefficients: vec![1.0],
                    gamma: 0.0,
                }],
            ],
        )
        .unwrap();
        let h0 = CoreHamiltonian::new_gxtb(&structure, &basis).unwrap();
        let coordination_numbers = [0.4, 0.7];
        let mut restart = Wavefunction::new(&basis, &structure).unwrap();
        restart.qat[0] = array![0.10, -0.10];
        restart.qsh[0] = array![0.10, -0.10];

        let mut settings = ScfSettings::default();
        settings.convergence.max_iter = 1;
        settings.mixer = MixerSettings::None;
        settings.initial_guess = InitialGuess::Restart {
            path: "in-memory".to_string(),
        };
        settings.restart_wfn = Some(restart);

        let dense_matrix = array![[0.0, 0.037], [0.037, -0.011]];
        let dense_energy = -0.0042;
        let dense_state = Rc::new(RefCell::new(DenseProbeState::default()));
        let dense = ProbeDenseFock {
            matrix: dense_matrix.clone(),
            energy: dense_energy,
            state: Rc::clone(&dense_state),
        };

        let coulomb_model = EffectiveCoulomb::from_gfn1();
        let mut prepared = PreparedSinglepointScfState::default();
        prepared.set_cn(Some(coordination_numbers.to_vec()));
        prepared.set_dense_fock_contribution(Some(Box::new(dense)));
        prepared
            .prepare(&structure, &basis, &h0, &coulomb_model)
            .expect("prepare dense-Fock SCF geometry");
        prepared
            .set_gxtb_dispersion_for_tests(None, &structure)
            .expect("disable binary D4 for dense-Fock isolation test");

        let result = run_prepared_coulomb_scf(
            &structure,
            &basis,
            &h0,
            None,
            None,
            &mut settings,
            &mut prepared,
            None,
            None,
            None,
            None,
        )
        .expect("run one dense-Fock SCF iteration");

        let state = dense_state.borrow();
        assert_eq!(state.fock_calls, 1, "dense Fock add_fock call count");
        assert_eq!(state.energy_calls, 1, "dense Fock energy call count");
        assert_eq!(
            state.add_fock_shell_charges,
            vec![0.10, -0.10],
            "dense Fock add_fock should see the live charge-channel shell charges"
        );
        assert_eq!(
            state.energy_shell_charges.len(),
            basis.nsh,
            "dense Fock energy should receive a shell-charge vector"
        );
        for ish in 0..basis.nsh {
            assert_close(
                "dense Fock energy live shell charge",
                state.energy_shell_charges[ish],
                result.wavefunction.qsh[0][ish],
                1.0e-12,
            );
        }
        assert_close(
            "dense Fock off-diagonal matrix increment",
            state.after_01 - state.before_01,
            dense_matrix[[0, 1]],
            1.0e-12,
        );

        let geometry = build_scf_geometry_cache(
            &h0,
            &basis,
            &structure,
            Some(&coordination_numbers),
            None,
            None,
        )
        .unwrap();
        let mut base_multipole_input = MultipoleInputScratch::default();
        let gxtb_aes = GxtbAnisotropicElectrostatics::from_gxtb_tables_with_coordination_numbers(
            &structure,
            &coordination_numbers,
        )
        .unwrap();
        let base_energy = compute_scf_energy_fortran(
            1,
            &geometry.h0_matrix,
            &result.wavefunction,
            &h0,
            &structure,
            &basis,
            None,
            None,
            None,
            None,
            None,
            Some(&gxtb_aes),
            None,
            None,
            None,
            Some(&coordination_numbers),
            None,
            None,
            true,
            result.wavefunction.kt,
            None,
            None,
            None,
            &mut base_multipole_input,
            None,
            None,
            0.0,
        )
        .unwrap();
        let mut shell_tb_runtime =
            GxtbShellTbRuntime::from_gxtb_tables(&structure, &basis, &coordination_numbers)
                .unwrap();
        let shell_tb_energy = shell_tb_runtime
            .energy(&basis, &result.wavefunction)
            .unwrap();
        assert_close(
            "driver dense-Fock + shell-TB SCF energy",
            result.energy,
            base_energy + dense_energy + shell_tb_energy.total,
            1.0e-12,
        );
    }

    #[test]
    fn test_scf_fails_on_missing_cgto_mapping() {
        let structure = Structure::new(
            vec![Element::Hydrogen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.0, 0.0, 0.0)],
        )
        .unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let h0 = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();

        let mut broken_basis = basis.clone();
        let ish = broken_basis.ish_at[0];
        let ityp = broken_basis.sh2type[ish];
        broken_basis.cgtos[ityp].clear();

        let err = scf_iterate(&structure, &broken_basis, &h0, &ScfSettings::default())
            .expect_err("missing shell/type mapping must fail explicitly");
        match err {
            Error::Basis(msg) => assert!(msg.contains("missing CGTO mapping")),
            other => panic!("expected Basis error, got {:?}", other),
        }
    }

    #[test]
    fn test_auto_mixer_preserves_native_broyden_for_open_shell_systems() {
        let mut structure =
            Structure::new(vec![Element::Hydrogen], vec![Point3::new(0.0, 0.0, 0.0)]).unwrap();
        structure.num_unpaired = 1;
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let h0 = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();
        let spin = validate_spin_occupation_model(&structure, 1, true).unwrap();

        let resolved = resolve_auto_mixer(
            &MixerSettings::Auto {
                memory: 250,
                damping: 0.4,
            },
            4,
            &structure,
            &h0,
            spin,
            None,
        );

        match resolved {
            MixerSettings::Broyden { memory, damping } => {
                assert_eq!(memory, 250);
                assert_eq!(damping, 0.4);
            }
            other => panic!("expected native Broyden settings, got {other:?}"),
        }
    }

    #[test]
    fn test_auto_mixer_preserves_native_broyden_for_neutral_closed_shell_systems() {
        let structure = Structure::new(
            vec![Element::Hydrogen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.0, 0.0, 0.0)],
        )
        .unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let h0 = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();
        let spin = validate_spin_occupation_model(&structure, 2, false).unwrap();

        let resolved = resolve_auto_mixer(
            &MixerSettings::Auto {
                memory: 250,
                damping: 0.4,
            },
            4,
            &structure,
            &h0,
            spin,
            None,
        );

        match resolved {
            MixerSettings::Broyden { memory, damping } => {
                assert_eq!(memory, 250);
                assert_eq!(damping, 0.4);
            }
            other => panic!("expected native Broyden settings, got {other:?}"),
        }
    }

    #[test]
    fn test_scf_collect_info_false_skips_dipole_history() {
        let structure = Structure::new(
            vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen],
            vec![
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(0.758602, 0.0, 0.504284),
                Point3::new(-0.758602, 0.0, 0.504284),
            ],
        )
        .unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let h0 = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();
        let settings = ScfSettings {
            collect_info: false,
            ..ScfSettings::default()
        };

        let result = scf_iterate(&structure, &basis, &h0, &settings).unwrap();
        assert!(result.info.dipole_history.is_empty());
        assert!(result.info.dipole_magnitude_history.is_empty());
        assert!(result.info.final_dipole.is_none());
        assert!(result.info.energy_history.is_empty());
    }

    #[test]
    fn test_scf_info_includes_dipole_history_and_final_dipole() {
        let structure = Structure::new(
            vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen],
            vec![
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(0.758602, 0.0, 0.504284),
                Point3::new(-0.758602, 0.0, 0.504284),
            ],
        )
        .unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let h0 = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();
        let settings = ScfSettings::default();

        let result = scf_iterate(&structure, &basis, &h0, &settings).unwrap();
        assert!(!result.info.dipole_history.is_empty());
        assert_eq!(
            result.info.dipole_history.len(),
            result.info.energy_history.len()
        );
        assert!(result.info.final_dipole.is_some());
        assert!(result.info.summary().contains("Dipole moment:"));
    }

    #[test]
    fn scf_info_orbital_gradient_uses_commutator_error() {
        let structure = Structure::new(
            vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen],
            vec![
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(0.758602, 0.0, 0.504284),
                Point3::new(-0.758602, 0.0, 0.504284),
            ],
        )
        .unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let h0 = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();
        let geometry = build_scf_geometry_cache(&h0, &basis, &structure, None, None, None).unwrap();
        let mut settings = ScfSettings::default();
        settings.convergence.max_iter = 2;
        settings.convergence.energy = -1.0;
        settings.convergence.density = -1.0;
        settings.collect_info = true;
        settings.collect_macrocycle_traces = true;

        let result = scf_iterate(&structure, &basis, &h0, &settings).unwrap();
        let trace = result
            .info
            .macrocycle_traces
            .get(1)
            .expect("second-cycle SCF trace");
        let record = result
            .info
            .convergence_history
            .get(1)
            .expect("second-cycle convergence record");
        let expected = crate::scf::orbital_gradient::spin_orbital_gradient_stats(
            &trace.solved_fock,
            &trace.source_density,
            geometry.integrals.overlap.view(),
            trace.nspin(),
        )
        .unwrap();

        assert_close(
            "second-cycle commutator orbital gradient",
            record.orbital_gradient,
            expected.rms,
            1.0e-12,
        );
        assert!(
            (record.orbital_gradient - record.density_rmsd).abs() > 1.0e-8,
            "orbital gradient should be a commutator norm, not the density RMSD"
        );
    }

    #[test]
    fn test_scf_water_regression_energy_charges_and_dipole() {
        let structure = Structure::new(
            vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen],
            vec![
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(0.758602, 0.0, 0.504284),
                Point3::new(-0.758602, 0.0, 0.504284),
            ],
        )
        .unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let h0 = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();

        let result = scf_iterate(&structure, &basis, &h0, &ScfSettings::default()).unwrap();
        let dipole = result.info.final_dipole.expect("expected final dipole");
        let expected_qsh = [
            0.6422236067561691,
            -1.3509089811807415,
            0.3543426872122850,
            0.3543426872122852,
        ];
        let expected_qat = [-0.7086853744245725, 0.3543426872122850, 0.3543426872122852];

        assert_close(
            "water SCF energy",
            result.energy,
            -5.1706036855545321,
            1.0e-10,
        );
        for (actual, expected) in result.wavefunction.qsh[0].iter().zip(expected_qsh) {
            assert_close("water shell charge", *actual, expected, 1.0e-10);
        }
        for (actual, expected) in result.wavefunction.qat[0].iter().zip(expected_qat) {
            assert_close("water atomic charge", *actual, expected, 1.0e-10);
        }
        assert!(dipole.x.abs() < 1.0e-10);
        assert!(dipole.y.abs() < 1.0e-10);
        assert_close("water dipole z", dipole.z, -0.6485570529982065, 1.0e-10);
    }
    fn run_water_macrocycle_trace(max_iter: usize) -> ScfResult {
        let structure = water_structure_for_gxtb_trace();
        let (basis, h0, coulomb_model, mut prepared) = prepare_gxtb_trace_state(&structure);
        prepared
            .set_gxtb_dispersion_for_tests(None, &structure)
            .expect("disable binary D4 for recovered source-handoff Fock replay test");

        let mut settings = ScfSettings::default();
        settings.convergence.max_iter = max_iter;
        settings.collect_info = false;
        settings.collect_macrocycle_traces = true;

        run_prepared_coulomb_scf(
            &structure,
            &basis,
            &h0,
            Some(&coulomb_model),
            None,
            &mut settings,
            &mut prepared,
            None,
            None,
            None,
            None,
        )
        .expect("run traced g-xTB water SCF")
    }

    #[test]
    fn gxtb_first_macrocycle_source_state_is_eeqbc_seed_before_update() {
        let structure = water_structure_for_gxtb_trace();
        let (basis, h0, coulomb_model, mut prepared) = prepare_gxtb_trace_state(&structure);
        prepared
            .set_gxtb_dispersion_for_tests(None, &structure)
            .expect("disable binary D4 for recovered source-handoff Fock replay test");

        let mut settings = ScfSettings::default();
        settings.convergence.max_iter = 2;
        settings.collect_info = false;
        settings.collect_macrocycle_traces = true;

        let result = run_prepared_coulomb_scf(
            &structure,
            &basis,
            &h0,
            Some(&coulomb_model),
            None,
            &mut settings,
            &mut prepared,
            None,
            None,
            None,
            None,
        )
        .expect("run traced g-xTB water SCF");

        let first = result
            .info
            .macrocycle_traces
            .first()
            .expect("expected first macrocycle trace");
        assert!(
            first.source_density[0].iter().all(|value| value.abs() < 1.0e-14),
            "first g-xTB macrocycle must start from the EEQBC charge seed before any accepted density"
        );

        let (
            _cn,
            _shell_selfenergy,
            _multipole,
            _third_order,
            _geometry,
            _shell_cache,
            _gxtb_aes,
            _shell_tb_runtime,
            _gxtb_spin_polarization,
            components,
            _model,
            _gxtb_model_cache,
            _dense_fock,
            _prepared_dispersion,
            _prepared_dcache,
        ) = prepared.borrow_parts();
        let components = components.expect("prepared g-xTB trace state keeps pre-SCF components");
        for (iat, (actual, expected)) in first.source_atomic_charges[0]
            .iter()
            .zip(components.state.eeqbc_charges().iter())
            .enumerate()
        {
            assert_close(
                &format!("first macrocycle EEQBC seed atom {iat}"),
                *actual,
                *expected,
                1.0e-14,
            );
        }

        let mut shell_charge_sums = vec![0.0; structure.natoms];
        for (ish, &charge) in first.source_shell_charges[0].iter().enumerate() {
            shell_charge_sums[basis.sh2at[ish]] += charge;
        }
        for (iat, (&shell_sum, &atomic_charge)) in shell_charge_sums
            .iter()
            .zip(first.source_atomic_charges[0].iter())
            .enumerate()
        {
            assert_close(
                &format!("first macrocycle shell seed sums to atom charge {iat}"),
                shell_sum,
                atomic_charge,
                1.0e-14,
            );
        }
    }

    #[test]
    fn gxtb_live_driver_hands_each_solved_state_directly_to_the_next_raw_fock_cycle() {
        let result = run_water_macrocycle_trace(12);
        assert!(
            result.info.macrocycle_traces.len() >= 2,
            "g-xTB state-handoff test requires at least two macrocycles"
        );

        for pair in result.info.macrocycle_traces.windows(2) {
            let previous = &pair[0];
            let next = &pair[1];
            for ispin in 0..previous.nspin() {
                assert!(
                    max_abs_matrix_diff(&previous.density[ispin], &next.source_density[ispin])
                        <= 1.0e-14,
                    "cycle {} solved density must be the unmodified source density for cycle {}",
                    previous.iteration,
                    next.iteration
                );
                for (actual, expected) in next.source_atomic_charges[ispin]
                    .iter()
                    .zip(previous.atomic_charges[ispin].iter())
                {
                    assert_close(
                        "next-cycle atomic-charge handoff",
                        *actual,
                        *expected,
                        1.0e-14,
                    );
                }
                for (actual, expected) in next.source_shell_charges[ispin]
                    .iter()
                    .zip(previous.shell_charges[ispin].iter())
                {
                    assert_close(
                        "next-cycle shell-charge handoff",
                        *actual,
                        *expected,
                        1.0e-14,
                    );
                }
            }
        }
    }

    #[test]
    #[cfg(feature = "binary-audit-tests")]
    // Opt-in: released-cycle Fock recovery replay; run with --features binary-audit-tests
    fn gxtb_restricted_cycle2_fock_does_not_reuse_stale_mo_triangle() {
        let structure = stretched_hf_structure_for_gxtb_trace();
        let capture_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../var/gxtb_recovery/convergence_hf_r2p50_released_A_cycles1_4.jsonl");
        let released = x86_cycle_records(&capture_path);
        let expected_raw = x86_descriptor_matrix_channel(
            &released[&(2, "raw_pre_fock_mixer".to_string())]["payload"]["fock"],
            0,
        );

        let (basis, h0, coulomb_model, mut prepared) = prepare_gxtb_trace_state(&structure);
        let mut settings = ScfSettings::default();
        settings.convergence.max_iter = 2;
        settings.convergence.energy = -1.0;
        settings.convergence.density = -1.0;
        settings.collect_info = false;
        settings.collect_macrocycle_traces = true;

        let result = run_prepared_coulomb_scf(
            &structure,
            &basis,
            &h0,
            Some(&coulomb_model),
            None,
            &mut settings,
            &mut prepared,
            None,
            None,
            None,
            None,
        )
        .expect("run two-cycle stretched-HF g-xTB trace");
        let actual_raw = &result.info.macrocycle_traces[1].raw_fock[0];
        let raw_error = max_abs_matrix_diff(actual_raw, &expected_raw);

        assert_close(
            "released stretched-HF zero Fock entry",
            expected_raw[[4, 2]],
            0.0,
            0.0,
        );
        assert!(
            raw_error <= 1.0e-12,
            "stretched-HF cycle-2 raw Fock retained stale MO storage; max diff {raw_error:.3e}, entry (4,2) actual={:.16e} expected={:.16e}",
            actual_raw[[4, 2]],
            expected_raw[[4, 2]],
        );
    }

    #[test]
    fn o10_6_live_six_case_driver_matches_raw_diis_state_and_handoff_trajectories() {
        let fixture_root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/gxtb");
        let mut worst_raw = 0.0_f64;
        let mut worst_solve = 0.0_f64;
        let mut worst_density = 0.0_f64;
        for owner in [
            "water_normal",
            "co2_linear",
            "nacl_236",
            "h2s_bent",
            "so2_bent",
            "sf6_octa",
        ] {
            let owner_root = fixture_root.join(owner);
            let structure = read_structure(
                &owner_root.join(format!("{owner}.xyz")),
                None,
                CoordinateUnit::Angstrom,
            )
            .unwrap_or_else(|error| panic!("read released {owner} geometry: {error}"));
            let fixture: serde_json::Value = serde_json::from_str(
                &fs::read_to_string(owner_root.join("scf_cycles.json"))
                    .unwrap_or_else(|error| panic!("read released {owner} trajectory: {error}")),
            )
            .unwrap_or_else(|error| panic!("parse released {owner} trajectory: {error}"));
            let released_cycles = fixture["released_fock_mixer_trajectory"]["cycles"]
                .as_array()
                .unwrap_or_else(|| panic!("released {owner} cycles"));

            let (basis, h0, coulomb_model, mut prepared) = prepare_gxtb_trace_state(&structure);
            let mut settings = ScfSettings::default();
            settings.convergence.max_iter = released_cycles.len();
            settings.collect_info = false;
            settings.collect_macrocycle_traces = true;
            let result = run_prepared_coulomb_scf(
                &structure,
                &basis,
                &h0,
                Some(&coulomb_model),
                None,
                &mut settings,
                &mut prepared,
                None,
                None,
                None,
                None,
            )
            .unwrap_or_else(|error| {
                panic!("run live {owner} trajectory through released terminal cycle: {error}")
            });
            assert!(
                result.status.is_fully_converged(),
                "live {owner} driver must reach the released convergence reason"
            );
            assert_eq!(
                result.iterations,
                released_cycles.len(),
                "{owner} iterations"
            );
            assert_eq!(
                result.info.macrocycle_traces.len(),
                released_cycles.len(),
                "{owner} trace extent"
            );

            for (actual, expected) in result.info.macrocycle_traces.iter().zip(released_cycles) {
                let expected_raw = fixture_column_major_matrix(&expected["raw_pre_mixer_fock"][0]);
                let expected_solve = fixture_column_major_matrix(&expected["mixed_solve_fock"][0]);
                let expected_density = fixture_column_major_matrix(&expected["output_density"][0]);
                let raw_error = max_abs_matrix_diff(&actual.raw_fock[0], &expected_raw);
                let solve_error = max_abs_matrix_diff(&actual.diis_fock[0], &expected_solve);
                let density_error = max_abs_matrix_diff(&actual.density[0], &expected_density);
                worst_raw = worst_raw.max(raw_error);
                worst_solve = worst_solve.max(solve_error);
                worst_density = worst_density.max(density_error);
                assert!(
                    raw_error <= 1.0e-10,
                    "{owner} cycle {} live raw Fock differs from released trajectory by {raw_error:.3e}",
                    actual.iteration
                );
                assert!(
                    solve_error <= 1.0e-10,
                    "{owner} cycle {} live DIIS Fock differs from released trajectory by {solve_error:.3e}",
                    actual.iteration
                );
                assert!(
                    density_error <= 1.0e-10,
                    "{owner} cycle {} live density differs from released trajectory by {density_error:.3e}",
                    actual.iteration
                );
            }

            for pair in result.info.macrocycle_traces.windows(2) {
                let previous = &pair[0];
                let next = &pair[1];
                assert!(
                    max_abs_matrix_diff(&previous.density[0], &next.source_density[0]) <= 1.0e-14,
                    "{owner} cycle {} solved density must be the unmodified source for cycle {}",
                    previous.iteration,
                    next.iteration
                );
            }
        }
        eprintln!(
            "O10.6 live six-case trajectory maxima: raw={worst_raw:.3e} DIIS={worst_solve:.3e} density={worst_density:.3e}"
        );
    }

    #[test]
    #[cfg(feature = "recovery-tests")]
    // Opt-in: focused O12 discovery gate: runs the complete asymmetric periodic SCF trace
    fn o12_6b_nacoo2_live_trace_reports_first_x86_boundary_divergence() {
        let structure = read_periodic_parity_structure_for_scf_driver("NaCoO2_layered.poscar");
        let capture_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../var/gxtb_recovery/o12_periodic/nacoo2_scf_cycles_x86_v.jsonl");
        let released = x86_cycle_records(&capture_path);
        let released_cycles = released
            .keys()
            .map(|(cycle, _)| *cycle)
            .max()
            .expect("released NaCoO2 cycles");
        assert_eq!(released_cycles, 90);

        let (basis, h0, coulomb_model, mut prepared) = prepare_gxtb_trace_state(&structure);
        let mut settings = ScfSettings::default();
        settings.convergence.max_iter = 110;
        settings.collect_info = false;
        settings.collect_macrocycle_traces = true;
        let result = run_prepared_coulomb_scf(
            &structure,
            &basis,
            &h0,
            Some(&coulomb_model),
            None,
            &mut settings,
            &mut prepared,
            None,
            None,
            None,
            None,
        )
        .expect("run live NaCoO2 g-xTB trace");
        assert!(
            result.status.is_fully_converged(),
            "Rust NaCoO2 convergence"
        );
        assert!(result.info.macrocycle_traces.len() >= released_cycles);

        let threshold = 1.0e-10;
        let mut first_source = None;
        let mut first_raw = None;
        let mut first_solve = None;
        let mut first_density = None;
        for trace in result.info.macrocycle_traces.iter().take(released_cycles) {
            let cycle = trace.iteration;
            let payload = |label: &str| {
                &released
                    .get(&(cycle, label.to_string()))
                    .unwrap_or_else(|| panic!("released cycle {cycle} {label}"))["payload"]
            };
            let expected_source =
                x86_descriptor_matrix(&payload("post_mixer_source_state")["density"]);
            let expected_raw = x86_descriptor_matrix(&payload("raw_pre_fock_mixer")["fock"]);
            let expected_solve = x86_descriptor_matrix(&payload("solve_input")["fock"]);
            let expected_density = x86_descriptor_matrix(&payload("output_state")["density"]);
            let source_error = max_abs_matrix_diff(&trace.source_density[0], &expected_source);
            let raw_error = max_abs_matrix_diff(&trace.raw_fock[0], &expected_raw);
            let solve_error = max_abs_matrix_diff(&trace.diis_fock[0], &expected_solve);
            let density_error = max_abs_matrix_diff(&trace.density[0], &expected_density);

            if source_error > threshold && first_source.is_none() {
                first_source = Some((cycle, source_error));
            }
            if raw_error > threshold && first_raw.is_none() {
                first_raw = Some((cycle, raw_error));
            }
            if solve_error > threshold && first_solve.is_none() {
                first_solve = Some((cycle, solve_error));
            }
            if density_error > threshold && first_density.is_none() {
                first_density = Some((cycle, density_error));
            }
            if cycle <= 4
                || first_source.is_some_and(|(first, _)| first == cycle)
                || first_raw.is_some_and(|(first, _)| first == cycle)
                || first_solve.is_some_and(|(first, _)| first == cycle)
                || first_density.is_some_and(|(first, _)| first == cycle)
            {
                eprintln!(
                    "O12.6b NaCoO2 live cycle {cycle}: source={source_error:.3e} raw={raw_error:.3e} solve={solve_error:.3e} density={density_error:.3e}"
                );
            }
        }
        eprintln!(
            "O12.6b NaCoO2 first >1e-10 boundary: source={first_source:?} raw={first_raw:?} solve={first_solve:?} density={first_density:?}; Rust cycles={} x86 cycles={released_cycles}",
            result.iterations
        );

        assert!(
            first_source.is_none_or(|(cycle, _)| cycle > 1),
            "cycle-1 source state must remain exact"
        );
        assert!(
            first_raw.is_none_or(|(cycle, _)| cycle > 1),
            "cycle-1 raw Fock must remain exact"
        );
        assert!(
            first_solve.is_none_or(|(cycle, _)| cycle > 1),
            "cycle-1 solve Fock must remain exact"
        );
        assert!(
            first_density.is_none_or(|(cycle, _)| cycle > 1),
            "cycle-1 solved density must remain exact"
        );
    }

    #[test]
    #[cfg(feature = "recovery-tests")]
    // Opt-in: focused O12 unrestricted ownership gate: runs one Fe3O4 periodic SCF cycle
    fn o12_6c_fe3o4_cycle1_full_unrestricted_fock_matches_x86() {
        let mut input_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        input_path.push("../../app/tests/fixtures/gxtb/fe3o4_pbc/Fe3O4.poscar");
        let mut structure = read_structure(&input_path, None, CoordinateUnit::Angstrom)
            .expect("read seven-atom Fe3O4 x86 fixture");
        structure.num_unpaired = 4;

        let capture_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../var/gxtb_recovery/o12_periodic/fe3o4_cycle1_x86.jsonl");
        let released = x86_cycle_records(&capture_path);
        let payload = |label: &str| {
            &released
                .get(&(1, label.to_string()))
                .unwrap_or_else(|| panic!("released Fe3O4 cycle 1 {label}"))["payload"]
        };

        let (basis, h0, coulomb_model, mut prepared) = prepare_gxtb_trace_state(&structure);
        let spin_polarization = SpinPolarization::new(&structure, &basis);
        let mut settings = ScfSettings::default();
        settings.convergence.max_iter = 1;
        settings.collect_info = false;
        settings.collect_macrocycle_traces = true;
        let result = run_prepared_coulomb_scf(
            &structure,
            &basis,
            &h0,
            Some(&coulomb_model),
            Some(&spin_polarization),
            &mut settings,
            &mut prepared,
            None,
            None,
            None,
            None,
        )
        .expect("run one live Fe3O4 g-xTB cycle");
        assert_eq!(result.info.macrocycle_traces.len(), 1);
        let trace = &result.info.macrocycle_traces[0];

        let mut source_error = 0.0_f64;
        let mut raw_error = 0.0_f64;
        let mut solve_error = 0.0_f64;
        let mut density_error = 0.0_f64;
        for spin in 0..2 {
            source_error = source_error.max(max_abs_matrix_diff(
                &trace.source_density[spin],
                &x86_descriptor_matrix_channel(
                    &payload("post_mixer_source_state")["density"],
                    spin,
                ),
            ));
            raw_error = raw_error.max(max_abs_matrix_diff(
                &trace.raw_fock[spin],
                &x86_descriptor_matrix_channel(&payload("raw_pre_fock_mixer")["fock"], spin),
            ));
            solve_error = solve_error.max(max_abs_matrix_diff(
                &trace.diis_fock[spin],
                &x86_descriptor_matrix_channel(&payload("solve_input")["fock"], spin),
            ));
            density_error = density_error.max(max_abs_matrix_diff(
                &trace.density[spin],
                &x86_descriptor_matrix_channel(&payload("output_state")["density"], spin),
            ));
        }
        eprintln!(
            "O12.6c Fe3O4 cycle 1 source={source_error:.3e} raw={raw_error:.3e} solve={solve_error:.3e} density={density_error:.3e}"
        );
        assert!(
            source_error <= 1.0e-14,
            "Fe3O4 cycle-1 source density mismatch"
        );
        assert!(
            raw_error <= 1.0e-12,
            "Fe3O4 cycle-1 raw unrestricted Fock mismatch"
        );
        assert!(
            solve_error <= 1.0e-12,
            "Fe3O4 cycle-1 solve unrestricted Fock mismatch"
        );
        assert!(
            density_error <= 1.0e-12,
            "Fe3O4 cycle-1 solved density mismatch"
        );
    }

    #[test]
    #[cfg(feature = "recovery-tests")]
    // Opt-in: focused O12 exact gate: runs one Ce2O3 periodic SCF cycle
    fn o12_6d_ce2o3_cycle1_unrestricted_fock_matches_released_x86() {
        let input_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/parity_systems/Ce2O3_a_type.poscar");
        let mut structure = read_structure(&input_path, None, CoordinateUnit::Angstrom)
            .expect("read five-atom Ce2O3 x86 fixture");
        structure.num_unpaired = 2;

        let capture_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../var/gxtb_recovery/o12_periodic/ce2o3_cycle1_x86.jsonl");
        let released = x86_cycle_records(&capture_path);
        let payload = |label: &str| {
            &released
                .get(&(1, label.to_string()))
                .unwrap_or_else(|| panic!("released Ce2O3 cycle 1 {label}"))["payload"]
        };

        let (basis, h0, coulomb_model, mut prepared) = prepare_gxtb_trace_state(&structure);
        let read_x86_matrix = |path: &PathBuf, label: &str| {
            let capture = fs::read(path).unwrap_or_else(|err| panic!("read {label}: {err}"));
            assert_eq!(
                capture.len(),
                basis.nao * basis.nao * std::mem::size_of::<f64>(),
                "{label} must contain one 44x44 f64 matrix"
            );
            Array2::from_shape_fn((basis.nao, basis.nao), |(row, col)| {
                let linear = row + basis.nao * col;
                let start = linear * std::mem::size_of::<f64>();
                f64::from_le_bytes(
                    capture[start..start + std::mem::size_of::<f64>()]
                        .try_into()
                        .expect("eight-byte x86 matrix entry"),
                )
            })
        };
        let overlap_capture_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../var/gxtb_recovery/o12_periodic/ce2o3_h0_overlap_x86_f64.bin");
        let expected_overlap =
            read_x86_matrix(&overlap_capture_path, "released Ce2O3 H0 overlap matrix");
        let components = prepared
            .gxtb_pre_scf_components()
            .expect("prepared Ce2O3 g-xTB components");
        let overlap_error =
            max_abs_matrix_diff(&components.scf_integrals.overlap, &expected_overlap);
        let spin_polarization = SpinPolarization::new(&structure, &basis);
        let mut settings = ScfSettings::default();
        settings.convergence.max_iter = 1;
        settings.collect_info = false;
        settings.collect_macrocycle_traces = true;
        let result = run_prepared_coulomb_scf(
            &structure,
            &basis,
            &h0,
            Some(&coulomb_model),
            Some(&spin_polarization),
            &mut settings,
            &mut prepared,
            None,
            None,
            None,
            None,
        )
        .expect("run one live Ce2O3 g-xTB cycle");
        assert_eq!(result.info.macrocycle_traces.len(), 1);
        let trace = &result.info.macrocycle_traces[0];

        let mut source_error = 0.0_f64;
        let mut raw_error = 0.0_f64;
        let mut solve_error = 0.0_f64;
        let mut density_error = 0.0_f64;
        for spin in 0..2 {
            let expected_raw =
                x86_descriptor_matrix_channel(&payload("raw_pre_fock_mixer")["fock"], spin);
            source_error = source_error.max(max_abs_matrix_diff(
                &trace.source_density[spin],
                &x86_descriptor_matrix_channel(
                    &payload("post_mixer_source_state")["density"],
                    spin,
                ),
            ));
            raw_error = raw_error.max(max_abs_matrix_diff(&trace.raw_fock[spin], &expected_raw));
            solve_error = solve_error.max(max_abs_matrix_diff(
                &trace.diis_fock[spin],
                &x86_descriptor_matrix_channel(&payload("solve_input")["fock"], spin),
            ));
            density_error = density_error.max(max_abs_matrix_diff(
                &trace.density[spin],
                &x86_descriptor_matrix_channel(&payload("output_state")["density"], spin),
            ));
        }
        eprintln!(
            "O12.6d Ce2O3 cycle 1 overlap={overlap_error:.3e} source={source_error:.3e} raw={raw_error:.3e} solve={solve_error:.3e} density={density_error:.3e}"
        );
        assert!(overlap_error <= 1.0e-12, "Ce2O3 SCF overlap mismatch");
        assert!(
            source_error <= 1.0e-14,
            "Ce2O3 cycle-1 source density mismatch"
        );
        assert!(
            raw_error <= 1.0e-12,
            "Ce2O3 cycle-1 raw unrestricted Fock mismatch"
        );
        assert!(
            solve_error <= 1.0e-12,
            "Ce2O3 cycle-1 solve unrestricted Fock mismatch"
        );
        assert!(
            density_error <= 1.0e-12,
            "Ce2O3 cycle-1 solved density mismatch"
        );
    }

    #[test]
    fn gxtb_explicit_level_shift_is_after_diis_and_before_eigensolve() {
        let structure = water_structure_for_gxtb_trace();
        let (basis, h0, coulomb_model, mut prepared) = prepare_gxtb_trace_state(&structure);
        prepared
            .set_gxtb_dispersion_for_tests(None, &structure)
            .expect("disable binary D4 for recovered source-handoff Fock replay test");

        let mut settings = ScfSettings::default();
        settings.convergence.max_iter = 4;
        settings.convergence.energy = -1.0;
        settings.convergence.density = -1.0;
        settings.collect_info = false;
        settings.collect_macrocycle_traces = true;
        settings.level_shift = Some(0.20);

        let result = run_prepared_coulomb_scf(
            &structure,
            &basis,
            &h0,
            Some(&coulomb_model),
            None,
            &mut settings,
            &mut prepared,
            None,
            None,
            None,
            None,
        )
        .expect("run traced g-xTB water SCF with explicit level shift");

        assert_eq!(result.info.macrocycle_traces.len(), 4);
        let first = &result.info.macrocycle_traces[0];
        assert!(first.level_shift.is_none());
        assert!(!first.diis_applied);
        assert!(
            max_abs_matrix_diff(&first.diis_fock[0], &first.solved_fock[0]) < 1.0e-14,
            "first macrocycle has no level shift and must solve the DIIS-stage Fock unchanged"
        );

        let second = &result.info.macrocycle_traces[1];
        assert_eq!(second.level_shift, Some(0.20));
        assert!(
            second.diis_applied && !second.diis_coefficients_accepted,
            "second macrocycle must use the released 0.2 full-Fock damping stage"
        );
        assert!(
            max_abs_matrix_diff(&second.raw_fock[0], &second.diis_fock[0]) > 1.0e-10,
            "cycle-2 full-Fock damping must act before the level-shift stage"
        );
        assert!(
            max_abs_matrix_diff(&second.diis_fock[0], &second.solved_fock[0]) > 1.0e-10,
            "explicit level shift must modify the Fock passed to the eigensolver"
        );

        let third = &result.info.macrocycle_traces[2];
        assert_eq!(third.level_shift, Some(0.20));
        assert!(
            third.diis_applied && !third.diis_coefficients_accepted,
            "third macrocycle must remain in the released 0.2 full-Fock damping stage"
        );
        assert!(
            max_abs_matrix_diff(&third.raw_fock[0], &third.diis_fock[0]) > 1.0e-10,
            "cycle-3 full-Fock damping must act before the level-shift stage"
        );
        assert!(
            max_abs_matrix_diff(&third.diis_fock[0], &third.solved_fock[0]) > 1.0e-10,
            "level shift must act after Fock-DIIS and before diagonalization"
        );

        let fourth = &result.info.macrocycle_traces[3];
        assert_eq!(fourth.level_shift, Some(0.20));
        assert!(
            fourth.diis_applied && fourth.diis_coefficients_accepted,
            "fourth macrocycle must be the first released constrained-Pulay DIIS stage"
        );
        assert!(
            max_abs_matrix_diff(&fourth.raw_fock[0], &fourth.diis_fock[0]) > 1.0e-10,
            "cycle-4 constrained-Pulay DIIS must act before level shifting"
        );
        assert!(
            max_abs_matrix_diff(&fourth.diis_fock[0], &fourth.solved_fock[0]) > 1.0e-10,
            "level shift must remain after constrained-Pulay DIIS"
        );
    }

    #[test]
    fn gxtb_water_cation_macrocycle_trace_pins_driver_parity_surface() {
        let structure = water_cation_structure_for_gxtb_trace();
        let (basis, h0, coulomb_model, mut prepared) = prepare_gxtb_trace_state(&structure);

        let mut settings = ScfSettings::default();
        settings.convergence.max_iter = 5;
        settings.collect_info = false;
        settings.collect_macrocycle_traces = true;
        settings.level_shift = Some(0.15);

        let spin_probe = SpinPolarization::new(&structure, &basis);
        let result = run_prepared_coulomb_scf(
            &structure,
            &basis,
            &h0,
            Some(&coulomb_model),
            Some(&spin_probe),
            &mut settings,
            &mut prepared,
            None,
            None,
            None,
            None,
        )
        .expect("run traced open-shell g-xTB water cation SCF");

        assert!(
            result.info.macrocycle_traces.len() >= 3,
            "water-cation driver parity target must expose at least three macrocycles"
        );
        assert_eq!(
            result.wavefunction.nspin, 2,
            "water cation is an unrestricted target"
        );

        let (
            _cn,
            _shell_selfenergy,
            _multipole,
            _third_order,
            geometry,
            _shell_cache,
            _gxtb_aes,
            _shell_tb_runtime,
            _gxtb_spin_polarization,
            _components,
            _model,
            _gxtb_model_cache,
            _dense_fock,
            _prepared_dispersion,
            _prepared_dcache,
        ) = prepared.borrow_parts();
        let geometry = geometry.expect("prepared g-xTB water-cation trace keeps geometry cache");

        let first = &result.info.macrocycle_traces[0];
        assert!(
            first.level_shift.is_none(),
            "first macrocycle cannot use previous-gap level shift"
        );
        assert!(
            first.source_density.iter().all(|density| density.iter().all(|value| value.abs() < 1.0e-14)),
            "first water-cation macrocycle must begin from the hidden EEQBC charge seed with zero density"
        );
        assert_eq!(
            first.mixer_source_vector.len(),
            first.mixer_output_vector.len()
        );
        assert_eq!(
            first.mixer_source_vector.len(),
            first.mixer_residual_vector.len()
        );
        assert!(
            first
                .mixer_source_vector
                .iter()
                .any(|value| value.abs() > 1.0e-12),
            "the first packed mixer source vector must contain the nonzero EEQBC charge seed"
        );

        for trace in &result.info.macrocycle_traces {
            assert_eq!(trace.raw_fock.len(), 2);
            assert_eq!(trace.raw_h1_delta_fock.len(), 2);
            assert_eq!(trace.diis_fock.len(), 2);
            assert_eq!(trace.solved_fock.len(), 2);
            for ispin in 0..2 {
                let reconstructed_h0 = &trace.raw_fock[ispin] - &trace.raw_h1_delta_fock[ispin];
                let diff = max_abs_matrix_diff(&reconstructed_h0, &geometry.h0_matrix);
                assert!(
                    diff <= 1.0e-10,
                    "cycle {} spin {ispin} raw_fock - raw_h1_delta_fock must recover hidden H0; max diff {diff:.3e}",
                    trace.iteration
                );
            }

            assert_eq!(
                trace.mixer_source_vector.len(),
                trace.mixer_output_vector.len()
            );
            assert_eq!(
                trace.mixer_source_vector.len(),
                trace.mixer_residual_vector.len()
            );
            for ((source, output), residual) in trace
                .mixer_source_vector
                .iter()
                .zip(trace.mixer_output_vector.iter())
                .zip(trace.mixer_residual_vector.iter())
            {
                assert!((*output - *source - *residual).abs() < 1.0e-12);
            }
        }

        let second = &result.info.macrocycle_traces[1];
        assert_eq!(
            second.level_shift,
            Some(0.15),
            "explicit level shift must activate after the first cycle"
        );
        assert!(
            max_abs_matrix_diff(&second.diis_fock[0], &second.solved_fock[0]) > 1.0e-10
                || max_abs_matrix_diff(&second.diis_fock[1], &second.solved_fock[1]) > 1.0e-10,
            "level shift must change the eigensolver Fock for the open-shell water cation"
        );

        let accepted = result
            .info
            .macrocycle_traces
            .iter()
            .filter(|trace| trace.diis_coefficients_accepted)
            .collect::<Vec<_>>();
        assert!(
            !accepted.is_empty(),
            "water-cation trace should expose at least one accepted Fock-DIIS coefficient set"
        );
        for trace in accepted {
            let coeffs = trace
                .diis_coefficients
                .as_ref()
                .expect("accepted DIIS trace should store coefficients");
            let sum: f64 = coeffs.iter().sum();
            assert!((sum - 1.0).abs() < 1.0e-10);
            let abs_sum: f64 = coeffs.iter().map(|value| value.abs()).sum();
            assert!(
                abs_sum.is_finite() && abs_sum <= 64.0,
                "accepted Fock-DIIS coefficients must satisfy the recovered guard"
            );
            assert_close(
                "stored DIIS coefficient abs sum",
                trace.diis_coeff_abs_sum.unwrap(),
                abs_sum,
                1.0e-12,
            );
        }
    }

    #[test]
    fn gxtb_macrocycle_trace_captures_water_fock_density_charge_spectrum_and_energy() {
        let structure = water_structure_for_gxtb_trace();
        let (basis, h0, coulomb_model, mut prepared) = prepare_gxtb_trace_state(&structure);
        prepared
            .set_gxtb_dispersion_for_tests(None, &structure)
            .expect("disable binary D4 for recovered source-handoff Fock replay test");

        let mut settings = ScfSettings::default();
        settings.convergence.max_iter = 5;
        settings.collect_info = false;
        settings.collect_macrocycle_traces = true;

        let result = run_prepared_coulomb_scf(
            &structure,
            &basis,
            &h0,
            Some(&coulomb_model),
            None,
            &mut settings,
            &mut prepared,
            None,
            None,
            None,
            None,
        )
        .expect("run traced g-xTB water SCF");

        assert_eq!(result.info.macrocycle_traces.len(), result.iterations);
        assert!(!result.info.macrocycle_traces.is_empty());
        assert!(
            result
                .info
                .macrocycle_traces
                .iter()
                .any(|trace| trace.diis_applied),
            "at least one water macrocycle should use recovered Fock-DIIS"
        );

        for trace in &result.info.macrocycle_traces {
            assert_eq!(trace.nspin(), 1, "water is closed-shell restricted");
            assert_eq!(trace.nao(), basis.nao());
            assert_eq!(trace.source_density.len(), 1);
            assert_eq!(trace.source_atomic_charges.len(), 1);
            assert_eq!(trace.source_shell_charges.len(), 1);
            assert_eq!(trace.source_dipoles.len(), 1);
            assert_eq!(trace.source_quadrupoles_fortran.len(), 1);
            assert_eq!(trace.raw_fock.len(), 1);
            assert_eq!(trace.diis_fock.len(), 1);
            assert_eq!(trace.solved_fock.len(), 1);
            assert_eq!(trace.density.len(), 1);
            assert_eq!(trace.source_atomic_charges[0].len(), structure.natoms);
            assert_eq!(trace.source_shell_charges[0].len(), basis.nsh);
            assert_eq!(trace.source_dipoles[0].dim(), (3, structure.natoms));
            assert_eq!(
                trace.source_quadrupoles_fortran[0].dim(),
                (6, structure.natoms)
            );
            assert_eq!(trace.atomic_charges[0].len(), structure.natoms);
            assert_eq!(trace.shell_charges[0].len(), basis.nsh);
            assert_eq!(trace.orbital_energies[0].len(), basis.nao());
            assert_eq!(trace.occupations[0].len(), basis.nao());

            assert_symmetric_matrix(
                "water source-density trace",
                &trace.source_density[0],
                1.0e-10,
            );
            assert_symmetric_matrix("water raw Fock trace", &trace.raw_fock[0], 1.0e-10);
            assert_symmetric_matrix("water DIIS Fock trace", &trace.diis_fock[0], 1.0e-10);
            assert_symmetric_matrix("water solved Fock trace", &trace.solved_fock[0], 1.0e-10);
            assert_symmetric_matrix("water density trace", &trace.density[0], 1.0e-10);
            for window in trace.orbital_energies[0].windows(2) {
                assert!(
                    window[0] <= window[1] + 1.0e-10,
                    "water orbital energies must be sorted"
                );
            }
        }

        let last = result.info.macrocycle_traces.last().unwrap();
        assert_close(
            "final traced water energy",
            last.energy,
            result.energy,
            1.0e-12,
        );
        assert!(
            max_abs_matrix_diff(&last.density[0], &result.wavefunction.density[0]) < 1.0e-12,
            "final traced density must match the returned wavefunction"
        );
        assert!(
            last.atomic_charges[0]
                .iter()
                .zip(result.wavefunction.qat[0].iter())
                .all(|(a, b)| (a - b).abs() < 1.0e-12),
            "final traced atomic charges must match the returned wavefunction"
        );
        assert!(
            last.orbital_energies[0]
                .iter()
                .zip(result.wavefunction.emo[0].iter())
                .all(|(a, b)| (a - b).abs() < 1.0e-12),
            "final traced orbital energies must match the returned wavefunction"
        );
        assert!(
            last.occupations[0]
                .iter()
                .zip(result.wavefunction.focc[0].iter())
                .all(|(a, b)| (a - b).abs() < 1.0e-12),
            "final traced occupations must match the returned wavefunction"
        );
    }

    #[test]
    fn gxtb_later_cycle_source_handoff_replays_mixed_source_state_and_exposes_fock_residual() {
        let structure = water_structure_for_gxtb_trace();
        let (basis, h0, coulomb_model, mut prepared) = prepare_gxtb_trace_state(&structure);
        prepared
            .set_gxtb_dispersion_for_tests(None, &structure)
            .expect("disable binary D4 for recovered source-handoff Fock replay test");

        let mut settings = ScfSettings::default();
        settings.convergence.max_iter = 6;
        settings.collect_info = false;
        settings.collect_macrocycle_traces = true;

        let result = run_prepared_coulomb_scf(
            &structure,
            &basis,
            &h0,
            Some(&coulomb_model),
            None,
            &mut settings,
            &mut prepared,
            None,
            None,
            None,
            None,
        )
        .expect("run traced g-xTB water SCF");

        let (
            _cn,
            _shell_selfenergy,
            _multipole,
            _third_order,
            geometry,
            _shell_cache,
            _gxtb_aes,
            _shell_tb_runtime,
            _gxtb_spin_polarization,
            components,
            model,
            _gxtb_model_cache,
            _dense_fock,
            _prepared_dispersion,
            _prepared_dcache,
        ) = prepared.borrow_parts();
        let geometry = geometry.expect("prepared g-xTB trace state keeps geometry cache");
        let components = components.expect("prepared g-xTB trace state keeps pre-SCF components");
        let model = model.expect("prepared g-xTB trace state keeps model");

        let later_cycles = result
            .info
            .macrocycle_traces
            .iter()
            .filter(|trace| trace.iteration >= 2)
            .take(3)
            .collect::<Vec<_>>();
        assert!(
            !later_cycles.is_empty(),
            "water SCF trace should include later macrocycles"
        );

        for trace in later_cycles {
            assert_eq!(trace.source_density.len(), 1);
            assert_eq!(trace.source_atomic_charges.len(), 1);
            assert_eq!(trace.source_shell_charges.len(), 1);
            let replay = model
                .fixed_density_fock_from_recovered_mixed_source_state(
                    &structure,
                    &basis,
                    &geometry.integrals,
                    &components.state,
                    geometry.h0_matrix.view(),
                    trace.source_density[0].view(),
                    trace.source_atomic_charges[0].view(),
                    trace.source_shell_charges[0].view(),
                    trace.source_dipoles[0].view(),
                    trace.source_quadrupoles_fortran[0].view(),
                )
                .expect("replay later-cycle g-xTB source handoff from mixed source state");

            for (idx, (actual, expected)) in replay
                .sources
                .atomic_charges
                .iter()
                .zip(trace.source_atomic_charges[0].iter())
                .enumerate()
            {
                assert_close(
                    &format!("cycle {} source atom charge {idx}", trace.iteration),
                    *actual,
                    *expected,
                    1.0e-11,
                );
            }
            for (idx, (actual, expected)) in replay
                .sources
                .shell_charges
                .iter()
                .zip(trace.source_shell_charges[0].iter())
                .enumerate()
            {
                assert_close(
                    &format!("cycle {} source shell charge {idx}", trace.iteration),
                    *actual,
                    *expected,
                    1.0e-11,
                );
            }

            let dipole_diff =
                max_abs_matrix_diff(&replay.sources.dipoles, &trace.source_dipoles[0]);
            assert!(
                dipole_diff <= 1.0e-11,
                "cycle {} source dipole max diff {dipole_diff:.3e}",
                trace.iteration
            );
            let quadrupole_diff = max_abs_matrix_diff(
                &replay.sources.quadrupoles_fortran,
                &trace.source_quadrupoles_fortran[0],
            );
            assert!(
                quadrupole_diff <= 1.0e-11,
                "cycle {} source quadrupole max diff {quadrupole_diff:.3e}",
                trace.iteration
            );

            let fock_diff = max_abs_matrix_diff(&replay.assembly.total, &trace.raw_fock[0]);
            assert!(
                fock_diff.is_finite() && fock_diff <= 2.0,
                "cycle {} recovered source handoff should expose a bounded residual while source arrays are replayed exactly; raw Fock max diff {fock_diff:.3e}",
                trace.iteration
            );
        }
    }

    #[test]
    fn gxtb_macrocycle_trace_comparator_accepts_stable_snapshot_clone() {
        let result = run_water_macrocycle_trace(5);
        let cloned_traces = result.info.macrocycle_traces.clone();
        assert_eq!(result.info.macrocycle_traces.len(), cloned_traces.len());
        for (idx, (lhs, rhs)) in result
            .info
            .macrocycle_traces
            .iter()
            .zip(cloned_traces.iter())
            .enumerate()
        {
            assert_macrocycle_traces_close(
                lhs,
                rhs,
                1.0e-12,
                &format!("water macrocycle {}", idx + 1),
            );
        }
    }

    #[test]
    fn gxtb_macrocycle_trace_captures_fe3o4_pbc_spin_channels_and_level_order() {
        let structure = fe3o4_pbc_structure_for_gxtb_trace();
        let (basis, h0, coulomb_model, mut prepared) = prepare_gxtb_trace_state(&structure);
        let spin_polarization = SpinPolarization::new(&structure, &basis);

        let mut settings = ScfSettings::default();
        settings.convergence.max_iter = 3;
        settings.collect_info = false;
        settings.collect_macrocycle_traces = true;

        let result = run_prepared_coulomb_scf(
            &structure,
            &basis,
            &h0,
            Some(&coulomb_model),
            Some(&spin_polarization),
            &mut settings,
            &mut prepared,
            None,
            None,
            None,
            None,
        )
        .expect("run traced Fe3O4 PBC spin g-xTB SCF probe");

        assert_eq!(result.wavefunction.nspin, 2);
        assert_eq!(result.info.macrocycle_traces.len(), result.iterations);
        assert_eq!(result.info.macrocycle_traces.len(), 3);

        for trace in &result.info.macrocycle_traces {
            assert_eq!(trace.nspin(), 2);
            assert_eq!(trace.source_density.len(), 2);
            assert_eq!(trace.source_atomic_charges.len(), 2);
            assert_eq!(trace.source_shell_charges.len(), 2);
            assert_eq!(trace.source_dipoles.len(), 2);
            assert_eq!(trace.source_quadrupoles_fortran.len(), 2);
            assert_eq!(trace.raw_fock.len(), 2);
            assert_eq!(trace.diis_fock.len(), 2);
            assert_eq!(trace.solved_fock.len(), 2);
            assert_eq!(trace.density.len(), 2);
            assert_eq!(trace.atomic_charges.len(), 2);
            assert_eq!(trace.shell_charges.len(), 2);
            assert_eq!(trace.orbital_energies.len(), 2);
            assert_eq!(trace.occupations.len(), 2);

            for ispin in 0..2 {
                assert_eq!(
                    trace.source_density[ispin].dim(),
                    (basis.nao(), basis.nao())
                );
                assert_eq!(trace.solved_fock[ispin].dim(), (basis.nao(), basis.nao()));
                assert_eq!(trace.density[ispin].dim(), (basis.nao(), basis.nao()));
                assert_eq!(trace.source_atomic_charges[ispin].len(), structure.natoms);
                assert_eq!(trace.source_shell_charges[ispin].len(), basis.nsh);
                assert_eq!(trace.source_dipoles[ispin].dim(), (3, structure.natoms));
                assert_eq!(
                    trace.source_quadrupoles_fortran[ispin].dim(),
                    (6, structure.natoms)
                );
                assert_eq!(trace.atomic_charges[ispin].len(), structure.natoms);
                assert_eq!(trace.shell_charges[ispin].len(), basis.nsh);
                assert_eq!(trace.orbital_energies[ispin].len(), basis.nao());
                assert_eq!(trace.occupations[ispin].len(), basis.nao());
                assert_symmetric_matrix(
                    "Fe3O4 solved Fock trace",
                    &trace.solved_fock[ispin],
                    1.0e-8,
                );
                assert_symmetric_matrix("Fe3O4 density trace", &trace.density[ispin], 1.0e-8);
            }
        }

        let first = &result.info.macrocycle_traces[0];
        assert!(
            !first.diis_applied,
            "DIIS must not alter the first macrocycle"
        );
        assert!(
            first.level_shift.is_none(),
            "level shift is never applied on the first macrocycle"
        );
        let third = &result.info.macrocycle_traces[2];
        assert!(
            third.diis_applied,
            "the third macrocycle is the first recovered Fock-DIIS cycle"
        );

        let alpha_electrons: f64 = third.occupations[0].sum();
        let beta_electrons: f64 = third.occupations[1].sum();
        assert_close(
            "Fe3O4 traced spin occupation difference",
            alpha_electrons - beta_electrons,
            structure.num_unpaired as f64,
            1.0e-12,
        );
        assert!(
            max_abs_matrix_diff(&third.density[0], &third.density[1]) > 1.0e-8,
            "Fe3O4 PBC spin trace should expose distinct alpha/beta densities"
        );
    }

    #[test]
    fn gfn2_water_trah_builds_ao_basis_sigma_response() {
        reset_trah_ao_sigma_response_calls();
        let structure = water_structure_for_gfn2_trace();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let h0 = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();
        let coulomb_model = EffectiveCoulomb::from_gfn2(&structure);
        let mut prepared = PreparedSinglepointScfState::default();
        prepared
            .prepare(&structure, &basis, &h0, &coulomb_model)
            .expect("prepare GFN2 SCF state");

        let mut settings = ScfSettings::default();
        settings.convergence.max_iter = 2;
        settings.convergence.energy = -1.0;
        settings.convergence.density = -1.0;
        settings.collect_info = true;
        settings.trah.enabled = true;
        settings.trah.trust_radius = 0.05;
        settings.trah.max_reduced_dimension = 4;
        settings.trah.min_tol_micro = 1.0e-8;

        let result = run_prepared_coulomb_scf(
            &structure,
            &basis,
            &h0,
            Some(&coulomb_model),
            None,
            &mut settings,
            &mut prepared,
            None,
            None,
            None,
            None,
        )
        .expect("run forced TRAH GFN2 water AO sigma probe");

        assert_eq!(result.wavefunction.nspin, 1);
        assert_trah_step_records_are_well_formed(&result);
        assert!(
            trah_ao_sigma_response_calls() > 0,
            "GFN2 TRAH should build AO-basis sigma response vectors"
        );
        assert!(result.energy.is_finite());
    }

    #[test]
    fn gfn2_water_trah_uses_analytic_sigma_without_finite_difference_fock_builds() {
        reset_trah_ao_sigma_response_calls();
        reset_trah_ao_sigma_fd_fock_builds();
        let structure = water_structure_for_gfn2_trace();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let h0 = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();
        let coulomb_model = EffectiveCoulomb::from_gfn2(&structure);
        let mut prepared = PreparedSinglepointScfState::default();
        prepared
            .prepare(&structure, &basis, &h0, &coulomb_model)
            .expect("prepare GFN2 SCF state");

        let mut settings = ScfSettings::default();
        settings.convergence.max_iter = 2;
        settings.convergence.energy = -1.0;
        settings.convergence.density = -1.0;
        settings.collect_info = true;
        settings.trah.enabled = true;
        settings.trah.trust_radius = 0.05;
        settings.trah.max_reduced_dimension = 4;
        settings.trah.min_tol_micro = 1.0e-8;

        let result = run_prepared_coulomb_scf(
            &structure,
            &basis,
            &h0,
            Some(&coulomb_model),
            None,
            &mut settings,
            &mut prepared,
            None,
            None,
            None,
            None,
        )
        .expect("run forced TRAH GFN2 water analytic AO sigma probe");

        assert_eq!(result.wavefunction.nspin, 1);
        assert_trah_step_records_are_well_formed(&result);
        assert!(
            trah_ao_sigma_response_calls() > 0,
            "GFN2 TRAH should build AO-basis sigma response vectors"
        );
        assert_eq!(
            trah_ao_sigma_fd_fock_builds(),
            0,
            "GFN2 TRAH AO sigma should use the analytic response path, not finite-difference Fock rebuilds"
        );
        assert!(result.energy.is_finite());
    }

    #[test]
    fn gfn2_water_trah_uses_analytic_sigma_with_empty_interactions_and_d4_dispersion() {
        reset_trah_ao_sigma_response_calls();
        reset_trah_ao_sigma_fd_fock_builds();
        let structure = water_structure_for_gfn2_trace();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let h0 = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();
        let coulomb_model = EffectiveCoulomb::from_gfn2(&structure);
        let interactions = InteractionList::new();
        let mut interaction_cache = ContainerCache::new();
        let dispersion = D4Dispersion::from_gfn2(&structure);
        let mut dispersion_cache = ContainerCache::new();
        dispersion
            .update(&structure, &mut dispersion_cache)
            .expect("prepare D4 cache");
        let mut prepared = PreparedSinglepointScfState::default();
        prepared
            .prepare(&structure, &basis, &h0, &coulomb_model)
            .expect("prepare GFN2 SCF state");

        let mut settings = ScfSettings::default();
        settings.convergence.max_iter = 2;
        settings.convergence.energy = -1.0;
        settings.convergence.density = -1.0;
        settings.collect_info = true;
        settings.trah.enabled = true;
        settings.trah.trust_radius = 0.05;
        settings.trah.max_reduced_dimension = 4;
        settings.trah.min_tol_micro = 1.0e-8;

        let result = run_prepared_coulomb_scf(
            &structure,
            &basis,
            &h0,
            Some(&coulomb_model),
            None,
            &mut settings,
            &mut prepared,
            Some(&interactions),
            Some(&dispersion),
            Some(&mut dispersion_cache),
            Some(&mut interaction_cache),
        )
        .expect("run forced TRAH GFN2 water analytic AO sigma probe with D4");

        assert_eq!(result.wavefunction.nspin, 1);
        assert_trah_step_records_are_well_formed(&result);
        assert!(
            trah_ao_sigma_response_calls() > 0,
            "GFN2 TRAH should build AO-basis sigma response vectors"
        );
        assert_eq!(
            trah_ao_sigma_fd_fock_builds(),
            0,
            "empty interactions plus GFN2 D4 must stay on the analytic AO sigma path"
        );
        assert!(result.energy.is_finite());
    }

    #[test]
    fn gfn2_water_analytic_sigma_matches_finite_difference_reference() {
        let structure = water_structure_for_gfn2_trace();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let h0 = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();
        let coulomb_model = EffectiveCoulomb::from_gfn2(&structure);
        let mut prepared_state = PreparedSinglepointScfState::default();
        prepared_state
            .prepare(&structure, &basis, &h0, &coulomb_model)
            .expect("prepare GFN2 SCF state");

        let mut settings = ScfSettings::default();
        settings.convergence.max_iter = 1;
        settings.convergence.energy = -1.0;
        settings.convergence.density = -1.0;
        settings.collect_macrocycle_traces = true;

        let result = run_prepared_coulomb_scf(
            &structure,
            &basis,
            &h0,
            Some(&coulomb_model),
            None,
            &mut settings,
            &mut prepared_state,
            None,
            None,
            None,
            None,
        )
        .expect("run one-cycle prepared GFN2 water response baseline");
        let trace = result
            .info
            .macrocycle_traces
            .last()
            .expect("one-cycle trace should be recorded");
        let nspin = result.wavefunction.nspin.max(1);
        let occupations: Vec<Array1<f64>> = (0..nspin)
            .map(|spin| {
                result
                    .wavefunction
                    .logical_occupation(spin)
                    .expect("logical occupations should be available")
            })
            .collect();
        let problem = OrbitalRotationProblem::build(
            &trace.solved_fock,
            &result.wavefunction.coeff,
            &result.wavefunction.emo,
            &occupations,
            nspin,
            1.0e-6,
        )
        .expect("build orbital response problem");
        let nao = result.wavefunction.density[0].nrows();
        let mut ao_density_response = Array2::<f64>::zeros((nao, nao));
        ao_density_response[[0, 0]] = 1.0e-3;
        if nao > 1 {
            ao_density_response[[0, 1]] = -2.0e-4;
            ao_density_response[[1, 0]] = -2.0e-4;
        }
        let density_response = vec![ao_density_response];
        let prepared_runtime =
            prepare_gfn2_scf_runtime(&structure, &basis, &h0, None).expect("prepare GFN2 runtime");
        let geometry = prepared_runtime.geometry();

        let mut analytic_response = ScfAoSigmaResponse::new(
            &result.wavefunction,
            &h0,
            &structure,
            &basis,
            &geometry.integrals.overlap,
            &geometry.integrals,
            &geometry.sparse_kernel_cache,
            &geometry.mulliken_projection_cache,
            Some(&coulomb_model),
            None,
            None,
            None,
            None,
            None,
            None,
            Some(prepared_runtime.third_order()),
            Some(prepared_runtime.multipole()),
            None,
            false,
            None,
            None,
            None,
            0.0,
            None,
        )
        .expect("construct analytic GFN2 TRAH AO sigma response");
        let mut finite_difference_response = ScfAoSigmaResponse::new(
            &result.wavefunction,
            &h0,
            &structure,
            &basis,
            &geometry.integrals.overlap,
            &geometry.integrals,
            &geometry.sparse_kernel_cache,
            &geometry.mulliken_projection_cache,
            Some(&coulomb_model),
            None,
            None,
            None,
            None,
            None,
            None,
            Some(prepared_runtime.third_order()),
            Some(prepared_runtime.multipole()),
            None,
            false,
            None,
            None,
            None,
            0.0,
            None,
        )
        .expect("construct finite-difference GFN2 TRAH AO sigma response");

        let analytic_focks = analytic_response
            .analytic_gfn2_response_focks(&problem, &density_response)
            .expect("build analytic GFN2 response focks")
            .expect("analytic GFN2 response should be available");
        let scale = finite_difference_response
            .finite_difference_scale(&density_response)
            .expect("validate finite-difference scale")
            .expect("nonzero density response should have finite-difference scale");
        let finite_difference_focks = finite_difference_response
            .finite_difference_response_focks(&problem, &density_response, scale)
            .expect("build finite-difference GFN2 response focks");

        for (analytic, finite_difference) in
            analytic_focks.iter().zip(finite_difference_focks.iter())
        {
            assert!(
                max_abs_matrix_diff(analytic, finite_difference) < 1.0e-8,
                "analytic GFN2 TRAH AO sigma should match finite-difference reference"
            );
        }
    }

    #[test]
    fn gfn2_water_analytic_sigma_with_d4_matches_finite_difference_reference() {
        let structure = water_structure_for_gfn2_trace();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let h0 = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();
        let coulomb_model = EffectiveCoulomb::from_gfn2(&structure);
        let interactions = InteractionList::new();
        let dispersion = D4Dispersion::from_gfn2(&structure);
        let mut dispersion_cache = ContainerCache::new();
        dispersion
            .update(&structure, &mut dispersion_cache)
            .expect("prepare D4 cache");
        let mut interaction_cache = ContainerCache::new();
        let mut prepared_state = PreparedSinglepointScfState::default();
        prepared_state
            .prepare(&structure, &basis, &h0, &coulomb_model)
            .expect("prepare GFN2 SCF state");

        let mut settings = ScfSettings::default();
        settings.convergence.max_iter = 1;
        settings.convergence.energy = -1.0;
        settings.convergence.density = -1.0;
        settings.collect_macrocycle_traces = true;

        let result = run_prepared_coulomb_scf(
            &structure,
            &basis,
            &h0,
            Some(&coulomb_model),
            None,
            &mut settings,
            &mut prepared_state,
            Some(&interactions),
            Some(&dispersion),
            Some(&mut dispersion_cache),
            Some(&mut interaction_cache),
        )
        .expect("run one-cycle prepared GFN2 water D4 response baseline");
        let trace = result
            .info
            .macrocycle_traces
            .last()
            .expect("one-cycle trace should be recorded");
        let nspin = result.wavefunction.nspin.max(1);
        let occupations: Vec<Array1<f64>> = (0..nspin)
            .map(|spin| {
                result
                    .wavefunction
                    .logical_occupation(spin)
                    .expect("logical occupations should be available")
            })
            .collect();
        let problem = OrbitalRotationProblem::build(
            &trace.solved_fock,
            &result.wavefunction.coeff,
            &result.wavefunction.emo,
            &occupations,
            nspin,
            1.0e-6,
        )
        .expect("build orbital response problem");
        let nao = result.wavefunction.density[0].nrows();
        let mut ao_density_response = Array2::<f64>::zeros((nao, nao));
        ao_density_response[[0, 0]] = 1.0e-3;
        if nao > 1 {
            ao_density_response[[0, 1]] = -2.0e-4;
            ao_density_response[[1, 0]] = -2.0e-4;
        }
        let density_response = vec![ao_density_response];
        let prepared_runtime =
            prepare_gfn2_scf_runtime(&structure, &basis, &h0, None).expect("prepare GFN2 runtime");
        let geometry = prepared_runtime.geometry();

        let mut analytic_response = ScfAoSigmaResponse::new(
            &result.wavefunction,
            &h0,
            &structure,
            &basis,
            &geometry.integrals.overlap,
            &geometry.integrals,
            &geometry.sparse_kernel_cache,
            &geometry.mulliken_projection_cache,
            Some(&coulomb_model),
            None,
            None,
            None,
            None,
            None,
            None,
            Some(prepared_runtime.third_order()),
            Some(prepared_runtime.multipole()),
            Some(&interactions),
            false,
            Some(&dispersion),
            None,
            None,
            0.0,
            None,
        )
        .expect("construct analytic GFN2 D4 TRAH AO sigma response");
        let mut finite_difference_response = ScfAoSigmaResponse::new(
            &result.wavefunction,
            &h0,
            &structure,
            &basis,
            &geometry.integrals.overlap,
            &geometry.integrals,
            &geometry.sparse_kernel_cache,
            &geometry.mulliken_projection_cache,
            Some(&coulomb_model),
            None,
            None,
            None,
            None,
            None,
            None,
            Some(prepared_runtime.third_order()),
            Some(prepared_runtime.multipole()),
            Some(&interactions),
            false,
            Some(&dispersion),
            None,
            None,
            0.0,
            None,
        )
        .expect("construct finite-difference GFN2 D4 TRAH AO sigma response");

        let analytic_focks = analytic_response
            .analytic_gfn2_response_focks(&problem, &density_response)
            .expect("build analytic GFN2 D4 response focks")
            .expect("analytic GFN2 D4 response should be available");
        let scale = finite_difference_response
            .finite_difference_scale(&density_response)
            .expect("validate finite-difference scale")
            .expect("nonzero density response should have finite-difference scale");
        let finite_difference_focks = finite_difference_response
            .finite_difference_response_focks(&problem, &density_response, scale)
            .expect("build finite-difference GFN2 D4 response focks");

        for (analytic, finite_difference) in
            analytic_focks.iter().zip(finite_difference_focks.iter())
        {
            assert!(
                max_abs_matrix_diff(analytic, finite_difference) < 1.0e-8,
                "analytic GFN2 D4 TRAH AO sigma should match finite-difference reference"
            );
        }
    }

    #[test]
    fn gfn2_trah_ao_sigma_zero_step_cancels_constant_potential_terms() {
        let structure = water_structure_for_gfn2_trace();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let h0 = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();

        let mut settings = ScfSettings::default();
        settings.convergence.max_iter = 1;
        settings.convergence.energy = -1.0;
        settings.convergence.density = -1.0;
        settings.collect_macrocycle_traces = true;

        let result = scf_iterate(&structure, &basis, &h0, &settings)
            .expect("run one-cycle GFN2 water response baseline");
        let trace = result
            .info
            .macrocycle_traces
            .last()
            .expect("one-cycle trace should be recorded");
        let nspin = result.wavefunction.nspin.max(1);
        let occupations: Vec<Array1<f64>> = (0..nspin)
            .map(|spin| {
                result
                    .wavefunction
                    .logical_occupation(spin)
                    .expect("logical occupations should be available")
            })
            .collect();
        let problem = OrbitalRotationProblem::build(
            &trace.solved_fock,
            &result.wavefunction.coeff,
            &result.wavefunction.emo,
            &occupations,
            nspin,
            1.0e-6,
        )
        .expect("build orbital response problem");
        let prepared =
            prepare_gfn2_scf_runtime(&structure, &basis, &h0, None).expect("prepare GFN2 runtime");
        let geometry = prepared.geometry();
        let mut ao_response = ScfAoSigmaResponse::new(
            &result.wavefunction,
            &h0,
            &structure,
            &basis,
            &geometry.integrals.overlap,
            &geometry.integrals,
            &geometry.sparse_kernel_cache,
            &geometry.mulliken_projection_cache,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            Some(prepared.third_order()),
            Some(prepared.multipole()),
            None,
            false,
            None,
            None,
            None,
            0.0,
            None,
        )
        .expect("construct reusable GFN2 TRAH AO sigma response");

        let zero_step = Array1::<f64>::zeros(problem.layout.len());
        let response_focks = ao_response
            .response_focks(&problem, zero_step.view())
            .expect("build zero-step GFN2 AO sigma response");
        for fock in response_focks {
            let zero = Array2::<f64>::zeros(fock.dim());
            assert!(
                max_abs_matrix_diff(&fock, &zero) < 1.0e-12,
                "zero GFN2 TRAH vector must not include constant density-independent Fock terms"
            );
        }
    }

    #[test]
    fn trah_ao_sigma_includes_active_dense_fock_response() {
        let structure = Structure::new(
            vec![Element::Hydrogen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.4, 0.0, 0.0)],
        )
        .unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let h0 = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();
        let prepared =
            prepare_gfn2_scf_runtime(&structure, &basis, &h0, None).expect("prepare GFN2 runtime");
        let geometry = prepared.geometry();
        let nao = basis.nao();
        assert!(
            nao > 1,
            "dense Fock sigma regression needs at least two AOs"
        );
        let nspin = 1;
        let mut base_wfn = Wavefunction::new(&basis, &structure).unwrap();
        base_wfn.initialize_occupation(2, nspin);
        base_wfn.nocc = 2.0;
        base_wfn.nel = vec![1.0, 1.0];
        for occupation in base_wfn.focc.iter_mut().take(2) {
            occupation.fill(0.0);
            occupation[0] = 1.0;
        }
        base_wfn.update_density();
        base_wfn.refresh_mulliken_channels_from_integrals_precomputed(
            &geometry.integrals,
            &geometry.sparse_kernel_cache,
            &geometry.mulliken_projection_cache,
        );

        let mut fock = Array2::<f64>::zeros((nao, nao));
        if nao > 1 {
            fock[[1, 1]] = 1.0;
        }
        let coeff = Array2::<f64>::eye(nao);
        let energies = vec![fock.diag().to_owned()];
        let mut occupation = Array1::<f64>::zeros(nao);
        occupation[0] = 2.0;
        let occupations = vec![occupation];
        let problem = OrbitalRotationProblem::build(
            &[fock],
            &[coeff],
            &energies,
            &occupations,
            nspin,
            1.0e-6,
        )
        .expect("build orbital response problem");
        let step = deterministic_sigma_probe_step(&problem);
        let density_response = problem
            .density_response(step.view())
            .expect("build density response");
        let density_response_norm = density_response
            .iter()
            .flat_map(|density| density.iter())
            .map(|value| value * value)
            .sum::<f64>()
            .sqrt();
        assert!(
            density_response_norm > 0.0,
            "dense Fock sigma regression needs a nonzero density response"
        );
        let mut baseline_response = ScfAoSigmaResponse::new(
            &base_wfn,
            &h0,
            &structure,
            &basis,
            &geometry.integrals.overlap,
            &geometry.integrals,
            &geometry.sparse_kernel_cache,
            &geometry.mulliken_projection_cache,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            Some(prepared.third_order()),
            Some(prepared.multipole()),
            None,
            false,
            None,
            None,
            None,
            0.0,
            None,
        )
        .expect("construct baseline AO sigma response");
        let calls = Rc::new(RefCell::new(0usize));
        let mut dense = LinearDensityDenseFock {
            scale: 0.25,
            calls: Rc::clone(&calls),
        };
        let mut dense_response = ScfAoSigmaResponse::new(
            &base_wfn,
            &h0,
            &structure,
            &basis,
            &geometry.integrals.overlap,
            &geometry.integrals,
            &geometry.sparse_kernel_cache,
            &geometry.mulliken_projection_cache,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            Some(prepared.third_order()),
            Some(prepared.multipole()),
            None,
            false,
            None,
            None,
            Some(&mut dense),
            0.0,
            None,
        )
        .expect("construct dense AO sigma response");
        assert!(
            dense_response.has_uncovered_analytic_response_terms(),
            "active dense Fock must disable the base analytic shortcut"
        );

        let baseline_focks = baseline_response
            .response_focks(&problem, step.view())
            .expect("build baseline response Focks");
        let dense_focks = dense_response
            .response_focks(&problem, step.view())
            .expect("build dense response Focks");

        assert!(
            *calls.borrow() > 0,
            "AO sigma response must call the active dense Fock contribution"
        );
        for ((dense_fock, baseline_fock), density) in dense_focks
            .iter()
            .zip(baseline_focks.iter())
            .zip(density_response.iter())
        {
            let expected = density.mapv(|value| 0.25 * value);
            let actual = dense_fock - baseline_fock;
            assert!(
                max_abs_matrix_diff(&actual, &expected) < 1.0e-7,
                "dense Fock derivative must participate in AO sigma"
            );
        }
    }

    #[test]
    #[cfg(feature = "recovery-tests")]
    // Opt-in: WIP g-xTB TRAH convergence probe; run with --features recovery-tests
    fn gxtb_water_trah_builds_ao_basis_sigma_response() {
        reset_trah_ao_sigma_response_calls();
        let structure = water_structure_for_gxtb_trace();
        let (basis, h0, coulomb_model, mut prepared) = prepare_gxtb_trace_state(&structure);

        let mut settings = ScfSettings::default();
        settings.convergence.max_iter = 2;
        settings.convergence.energy = -1.0;
        settings.convergence.density = -1.0;
        settings.collect_info = true;
        settings.trah.enabled = true;
        settings.trah.trust_radius = 0.05;
        settings.trah.max_reduced_dimension = 4;
        settings.trah.min_tol_micro = 1.0e-8;

        let result = run_prepared_coulomb_scf(
            &structure,
            &basis,
            &h0,
            Some(&coulomb_model),
            None,
            &mut settings,
            &mut prepared,
            None,
            None,
            None,
            None,
        )
        .expect("run forced TRAH g-xTB water AO sigma probe");

        assert_eq!(result.wavefunction.nspin, 1);
        assert!(
            trah_ao_sigma_response_calls() > 0,
            "TRAH should build AO-basis sigma response vectors"
        );
        assert!(result.energy.is_finite());
    }

    #[test]
    fn gxtb_trah_ao_sigma_zero_step_cancels_constant_potential_terms() {
        let structure = water_structure_for_gxtb_trace();
        let (basis, h0, coulomb_model, mut prepared) = prepare_gxtb_trace_state(&structure);

        let mut settings = ScfSettings::default();
        settings.convergence.max_iter = 1;
        settings.convergence.energy = -1.0;
        settings.convergence.density = -1.0;
        settings.collect_macrocycle_traces = true;

        let result = run_prepared_coulomb_scf(
            &structure,
            &basis,
            &h0,
            Some(&coulomb_model),
            None,
            &mut settings,
            &mut prepared,
            None,
            None,
            None,
            None,
        )
        .expect("run one-cycle g-xTB water response baseline");
        let trace = result
            .info
            .macrocycle_traces
            .last()
            .expect("one-cycle trace should be recorded");
        let nspin = result.wavefunction.nspin.max(1);
        let occupations: Vec<Array1<f64>> = (0..nspin)
            .map(|spin| {
                result
                    .wavefunction
                    .logical_occupation(spin)
                    .expect("logical occupations should be available")
            })
            .collect();
        let problem = OrbitalRotationProblem::build(
            &trace.solved_fock,
            &result.wavefunction.coeff,
            &result.wavefunction.emo,
            &occupations,
            nspin,
            1.0e-6,
        )
        .expect("build orbital response problem");

        let (
            cn,
            _shell_selfenergy,
            multipole,
            third_order,
            geometry,
            _shell_cache,
            gxtb_aes,
            _shell_tb_runtime,
            gxtb_spin_polarization,
            gxtb_pre_scf_components,
            gxtb_model,
            _gxtb_model_cache,
            _dense_fock,
            _prepared_dispersion,
            _prepared_dcache,
        ) = prepared.borrow_parts();
        let geometry = geometry.expect("prepared geometry cache should be present");
        let mut ao_response = ScfAoSigmaResponse::new(
            &result.wavefunction,
            &h0,
            &structure,
            &basis,
            &geometry.integrals.overlap,
            &geometry.integrals,
            &geometry.sparse_kernel_cache,
            &geometry.mulliken_projection_cache,
            Some(&coulomb_model),
            None,
            gxtb_spin_polarization,
            gxtb_aes,
            gxtb_pre_scf_components,
            gxtb_model,
            cn,
            third_order,
            multipole,
            None,
            false,
            None,
            None,
            None,
            0.0,
            None,
        )
        .expect("construct reusable TRAH AO sigma response");

        let zero_step = Array1::<f64>::zeros(problem.layout.len());
        let response_focks = ao_response
            .response_focks(&problem, zero_step.view())
            .expect("build zero-step AO sigma response");
        for fock in response_focks {
            let zero = Array2::<f64>::zeros(fock.dim());
            assert!(
                max_abs_matrix_diff(&fock, &zero) < 1.0e-12,
                "zero TRAH vector must not include constant density-independent Fock terms"
            );
        }
    }

    #[test]
    fn gfn2_fe3o4_pbc_trah_sigma_matches_finite_difference_gradient() {
        assert_gfn2_pbc_sigma_matches_finite_difference_gradient(
            "Fe3O4 magnetite",
            "Fe3O4_magnetite_primitive.poscar",
            4,
        );
    }

    #[test]
    fn gfn2_ce2o3_pbc_trah_sigma_matches_finite_difference_gradient() {
        assert_gfn2_pbc_sigma_matches_finite_difference_gradient(
            "Ce2O3 A-type",
            "Ce2O3_a_type.poscar",
            2,
        );
    }

    #[test]
    fn gfn2_mno2_pbc_trah_sigma_matches_finite_difference_gradient() {
        assert_gfn2_pbc_sigma_matches_finite_difference_gradient(
            "MnO2 pyrolusite",
            "MnO2_pyrolusite.poscar",
            6,
        );
    }

    #[test]
    #[cfg(feature = "recovery-tests")]
    // Opt-in: long WIP Fe3O4 AutoTRAH convergence probe; run with --features recovery-tests --release
    fn gxtb_fe3o4_pbc_autotrah_orbital_update_smoke() {
        let structure = fe3o4_pbc_structure_for_gxtb_trace();
        let (basis, h0, coulomb_model, mut prepared) = prepare_gxtb_trace_state(&structure);
        let spin_polarization = SpinPolarization::new(&structure, &basis);

        let mut settings = ScfSettings::default();
        settings.convergence.max_iter = 3;
        settings.convergence.energy = -1.0;
        settings.convergence.density = -1.0;
        settings.collect_info = true;
        settings.kdiis.enabled = true;
        settings.kdiis.start_iteration = 2;
        settings.kdiis.max_rotation_norm = 0.05;
        settings.auto_trah.enabled = true;
        settings.auto_trah.min_iterations = 2;
        settings.auto_trah.interpolation_points = 2;
        settings.auto_trah.trigger_decades = 100.0;
        settings.trah.trust_radius = 0.05;
        settings.trah.max_reduced_dimension = 6;
        settings.trah.min_tol_micro = 1.0e-8;

        let result = run_prepared_coulomb_scf(
            &structure,
            &basis,
            &h0,
            Some(&coulomb_model),
            Some(&spin_polarization),
            &mut settings,
            &mut prepared,
            None,
            None,
            None,
            None,
        )
        .expect("run AutoTRAH/KDIIS Fe3O4 PBC spin g-xTB SCF smoke probe");

        assert_eq!(result.wavefunction.nspin, 2);
        assert_eq!(result.iterations, 3);
        assert_eq!(result.info.convergence_history.len(), 3);
        assert!(result.energy.is_finite());
        for record in &result.info.convergence_history {
            assert!(
                record.orbital_gradient.is_finite(),
                "Fe3O4 AutoTRAH orbital gradient should be finite"
            );
        }
        for ispin in 0..2 {
            assert_symmetric_matrix(
                "Fe3O4 AutoTRAH density",
                &result.wavefunction.density[ispin],
                1.0e-8,
            );
        }
    }
}
