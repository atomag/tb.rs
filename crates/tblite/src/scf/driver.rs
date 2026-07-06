use crate::basis::BasisSet;
use crate::container::{ContainerCache, InteractionList};
use crate::coulomb::{EffectiveCoulomb, Multipole, ShellCoulombCache, ThirdOrderInteraction};
use crate::disp::r#type::DispersionType;
use crate::error::{Error, Result};
use crate::scf::block_solver::ScfBlockEigensolver;
use crate::scf::convergence::ConvergenceStatus;
use crate::scf::debug::{
    debug_print_atomic_multipoles_if_requested, debug_print_coeff_array_if_requested,
    debug_print_fock_if_requested, debug_print_potential_if_requested,
    debug_print_projectors_if_requested, debug_print_wavefunction_arrays_if_requested,
    ReducedDebugSolution,
};
use crate::scf::dense_fock::{DenseFockContribution, DenseFockInput};
use crate::scf::energy::compute_scf_energy_fortran;
use crate::scf::fock::{
    build_restricted_fock_upper_from_scratch_integrals_cached,
    build_spin_polarized_updown_fock_pair_from_charge_magnetization_scratch, OrthogonalFockCache,
};
use crate::scf::fock_diis::{
    FockDiisMixer, GxtbScfPolicy, GXTB_DEFAULT_DENSITY_CONVERGENCE, GXTB_DEFAULT_ENERGY_CONVERGENCE,
};
use crate::scf::geometry::{
    build_scf_geometry_cache, compute_wavefunction_dipole, prepare_gfn2_scf_runtime,
};
use crate::scf::guess::{
    initial_guess_ceh, initial_guess_eeq, initial_guess_gxtb_eeqbc_seed, initial_guess_restart,
    initial_guess_sad, initial_guess_zero, reference_electron_count,
};
use crate::scf::info::{ScfInfo, ScfMacrocycleTrace};
use crate::scf::mixed_state::{
    active_mixer_info, mixed_state_vector_from_wfn, mixer_diff_from_wfn, mixer_dimension,
    mixer_get_into_wfn, mixer_set_from_wfn,
};
use crate::scf::mixer::{AdaptiveBroydenMixer, BroydenMixer, LinearMixer, Mixer, PulayMixer};
use crate::scf::runtime::{
    PreparedGfn2ScfRuntime, PreparedSinglepointScfState, RestartWavefunctionGuard,
    ScfGeometryCache, ScfScratch, ScfTimingSummary,
};
use crate::scf::scc_potential::update_scc_potential_for_fock;
use crate::scf::solver::{GeneralizedEigenSolver, ScfEigensolver};
use crate::scf::spin::{validate_spin_occupation_model, SpinOccupation};
use crate::scf::subspace_solver::{ScfSubspaceSolver, SubspaceAcceptanceInput};
use crate::scf::types::{InitialGuess, MixerSettings, ScfProgress, ScfResult, ScfSettings};
use crate::spin::SpinPolarization;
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
use ndarray::{Array1, Array2};
use std::time::Instant;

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
    if wfn.nspin == 1 {
        wfn.nel
            .first()
            .copied()
            .unwrap_or(0.0)
            .max(wfn.nel.get(1).copied().unwrap_or(0.0))
    } else {
        wfn.nel.get(ispin).copied().unwrap_or(0.0)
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

fn scale_unrestricted_solver_eigenvalues(eigenvalues: &mut Array1<f64>, unrestricted_solver: bool) {
    if unrestricted_solver {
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
    let mut gap: Option<f64> = None;
    for ispin in 0..wfn.nspin.min(wfn.emo.len()) {
        let energies = &wfn.emo[ispin];
        let nel = if wfn.nspin == 1 {
            0.5 * wfn.nel.iter().sum::<f64>()
        } else {
            *wfn.nel.get(ispin).unwrap_or(&0.0)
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
    if shift <= 0.0
        || fock.nrows() != overlap.nrows()
        || fock.ncols() != overlap.ncols()
        || previous_coeff.nrows() != overlap.nrows()
    {
        return;
    }
    let nao = fock.nrows();
    let norb = previous_coeff.ncols().min(previous_occ.len());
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
        if let Some(beta) = wfn.focc.get(1) {
            Some(alpha.iter().zip(beta.iter()).map(|(a, b)| a + b).collect())
        } else {
            // Restricted g-xTB stores one spatial occupation vector.  The AO-MO
            // level-shift projector needs the logical closed-shell occupation,
            // i.e. twice the stored per-spin occupation.
            Some(alpha.iter().map(|value| 2.0 * value).collect())
        }
    } else {
        wfn.focc
            .get(ispin)
            .map(|occ| occ.iter().map(|value| 2.0 * value).collect())
    }
}

fn clone_fock_trace_snapshot(focks: &[Array2<f64>], nspin: usize) -> Vec<Array2<f64>> {
    focks
        .iter()
        .take(nspin.max(1))
        .map(|matrix| {
            let mut cloned = matrix.clone();
            let n = cloned.nrows().min(cloned.ncols());
            for row in 0..n {
                for col in row + 1..n {
                    let upper = cloned[[row, col]];
                    let lower = cloned[[col, row]];
                    if upper != 0.0 || lower == 0.0 {
                        cloned[[col, row]] = upper;
                    } else {
                        cloned[[row, col]] = lower;
                    }
                }
            }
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
    let temperature = if hamiltonian.is_gxtb() {
        crate::scf::fock_diis::gxtb_effective_temperature(settings.temperature)
    } else {
        settings.temperature
    };
    let gxtb_scf_policy = hamiltonian.is_gxtb().then(GxtbScfPolicy::from_env);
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
        scratch.multipole = Multipole::from_gfn2(structure, cn).ok();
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

    let initial_wfn = if let Some(restart_wfn) = settings.restart_wfn.take() {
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
    let mut wfn = RestartWavefunctionGuard::new(&mut settings.restart_wfn, initial_wfn);
    let mut fock_diis = gxtb_scf_policy
        .as_ref()
        .filter(|policy| policy.fock_diis_enabled)
        .map(|policy| FockDiisMixer::from_policy(basis.nao(), wfn.nspin.max(1), policy));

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
    let dense_fock_active = dense_fock.is_some();
    let orthogonal_fock_requested = !dense_fock_active
        && std::env::var_os("TB_EXPERIMENT_ORTHOGONAL_FOCK").is_some()
        && matches!(eigensolver_algorithm, ScfEigensolver::Sygvd)
        && level_shift.is_none();

    let block_prepare_started = timing.as_ref().map(|_| Instant::now());
    let mut block_eigensolver = if orthogonal_fock_requested || dense_fock_active {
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

    let parallel_spin_solve_requested =
        scf_env_flag("TB_PARALLEL_SPIN_SOLVE") || std::env::var_os("TB_SCF_SPIN_THREADS").is_some();
    let parallel_spin_prepare_started = timing.as_ref().map(|_| Instant::now());
    let mut parallel_spin_eigensolvers = if parallel_spin_solve_requested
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

    let mut subspace_eigensolver = if block_eigensolver.is_none()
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
        if std::env::var_os("TB_DEBUG_BLOCK_SCF").is_some() {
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
    let debug_scf_experiments = scf_env_flag("TB_DEBUG_SCF_EXPERIMENTS");
    if debug_scf_experiments {
        eprintln!(
            "DBG_SCF_EXPERIMENTS symmetrize_blocks={} kt={:.6e}",
            symmetrize_blocks_enabled, temperature,
        );
    }

    let mut energy_prev = 0.0;
    let mut previous_delta_p: Option<f64> = None;
    let mut previous_gap: Option<f64> = None;
    let mut range_i_last_limits: Vec<Option<usize>> = vec![None; wfn.nspin.max(1)];
    for iter in 0..max_iter {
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
        if iter > 0 {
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
                if debug_scf_experiments && projected {
                    eprintln!("DBG_SCF_EXPERIMENTS iter={} symmetrized=input", iter + 1);
                }
            }
        }

        if let Some(ref mut multipole) = scratch.multipole {
            let _ = multipole.update(structure, cn);
        }

        let effective_level_shift = gxtb_scf_policy
            .as_ref()
            .and_then(|policy| policy.level_shift_for_cycle(iter, previous_gap, level_shift))
            .or(level_shift.filter(|shift| !hamiltonian.is_gxtb() && *shift > 0.0));
        let level_shift_inputs = if iter > 0 {
            effective_level_shift.filter(|shift| *shift > 0.0).map(|_| {
                (0..wfn.nspin.min(wfn.coeff.len()))
                    .filter_map(|ispin| {
                        previous_occupation_for_logical_spin(&wfn, ispin)
                            .map(|occ| (ispin, wfn.coeff[ispin].clone(), occ))
                    })
                    .collect::<Vec<_>>()
            })
        } else {
            None
        };

        if let Some(subspace_solver) = subspace_eigensolver.as_mut() {
            subspace_solver.capture_from_wavefunction(&wfn, temperature, iter);
        }

        if collect_macrocycle_traces {
            let source_nspin = wfn.nspin.min(wfn.density.len()).max(1);
            trace_source_density = Some(wfn.density.iter().take(source_nspin).cloned().collect());
            trace_source_atomic_charges =
                Some(wfn.qat.iter().take(source_nspin).cloned().collect());
            trace_source_shell_charges = Some(wfn.qsh.iter().take(source_nspin).cloned().collect());
            trace_source_dipoles = Some(wfn.dpat.iter().take(source_nspin).cloned().collect());
            trace_source_quadrupoles_fortran =
                Some(wfn.qpat.iter().take(source_nspin).cloned().collect());
            trace_mixer_source_vector =
                Some(mixed_state_vector_from_wfn(&wfn, basis, nat, mixer_info));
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
        } else if wfn.nspin == 2 {
            if wfn.coeff.len() < 2 {
                return Err(Error::InvalidInput(
                    "missing spin-channel coefficient buffers".to_string(),
                ));
            }
            let potential = &scratch.scc_potential;
            let (up_slice, down_slice) = wfn.coeff.split_at_mut(1);
            let fock_up = &mut up_slice[0];
            let fock_down = &mut down_slice[0];
            build_spin_polarized_updown_fock_pair_from_charge_magnetization_scratch(
                fock_up,
                fock_down,
                h0_matrix,
                overlap,
                potential,
                basis,
                integral_bundle,
                sparse_kernel_cache,
            )?;
        } else {
            if wfn.coeff.is_empty() {
                return Err(Error::InvalidInput(
                    "missing coefficient buffer for closed-shell SCF".to_string(),
                ));
            }
            let potential = &scratch.scc_potential;
            build_restricted_fock_upper_from_scratch_integrals_cached(
                &mut wfn.coeff[0],
                h0_matrix,
                overlap,
                potential,
                basis,
                0,
                1.0,
                integral_bundle,
                sparse_kernel_cache,
            );
        }
        if let Some(contribution) = dense_fock.as_mut() {
            let nspin = wfn.nspin;
            let Wavefunction {
                density,
                coeff,
                qsh,
                ..
            } = &mut *wfn;
            let charge_shell_charges = qsh.first().map(|charges| charges.view());
            (*contribution).add_fock(
                DenseFockInput {
                    structure,
                    basis,
                    overlap,
                    density,
                    nspin,
                    charge_shell_charges,
                },
                &mut coeff[..nspin],
            )?;
        }
        let trace_nspin = wfn.nspin.min(wfn.coeff.len()).max(1);
        if collect_macrocycle_traces {
            trace_raw_fock = Some(clone_fock_trace_snapshot(&wfn.coeff, trace_nspin));
            trace_raw_h1_delta_fock = Some(clone_raw_h1_delta_trace_snapshot(
                &wfn.coeff,
                h0_matrix,
                trace_nspin,
            ));
        }
        if let Some(fock_diis) = fock_diis.as_mut() {
            let nspin = wfn.nspin.min(wfn.coeff.len());
            if nspin > 0 {
                trace_diis_applied =
                    fock_diis.extrapolate_for_cycle(iter, &mut wfn.coeff[..nspin], previous_gap)?;
                trace_diis_coefficients_accepted = fock_diis.last_coefficients_accepted();
                trace_diis_coefficients = fock_diis.last_coefficients().cloned();
            }
        }
        if collect_macrocycle_traces {
            trace_diis_fock = Some(clone_fock_trace_snapshot(&wfn.coeff, trace_nspin));
        }
        if let (Some(shift), Some(inputs)) = (effective_level_shift, level_shift_inputs.as_ref()) {
            for (ispin, previous_coeff, previous_occ) in inputs {
                if let Some(fock) = wfn.coeff.get_mut(*ispin) {
                    apply_virtual_level_shift(fock, overlap, previous_coeff, previous_occ, shift);
                }
            }
        }
        if collect_macrocycle_traces {
            trace_solved_fock = Some(clone_fock_trace_snapshot(&wfn.coeff, trace_nspin));
        }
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

        let mixer_set_started = timing.as_ref().map(|_| Instant::now());
        mixer_set_from_wfn(&mut *mixer, &wfn, basis, nat, mixer_info);
        if let (Some(stats), Some(started)) = (timing.as_mut(), mixer_set_started) {
            stats.mixer_set_time += started.elapsed();
        }

        let debug_projectors_requested = std::env::var("TB_DEBUG_PROJECTOR").is_ok();
        let mut reduced_debug_solutions: Vec<Option<ReducedDebugSolution>> =
            Vec::with_capacity(wfn.nspin.max(1));
        let mut range_i_limits: Vec<Option<usize>> = vec![None; wfn.nspin.max(1)];
        let parallel_spin_solve_active = wfn.nspin == 2
            && !debug_projectors_requested
            && parallel_spin_eigensolvers
                .as_ref()
                .map(|solvers| solvers.len() >= 2)
                .unwrap_or(false);
        if parallel_spin_solve_active {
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

            crate::scf::debug::debug_print_fock_array_if_requested(iter + 1, 0, fock0);
            crate::scf::debug::debug_print_fock_array_if_requested(iter + 1, 1, fock1);

            std::thread::scope(|scope| -> Result<()> {
                let h0 = scope.spawn(|| -> Result<()> {
                    if use_standard_fock {
                        solver0.solve_standard_values_into_prepared_in_place(fock0, emo0)?;
                    } else {
                        solver0.solve_values_into_prepared_in_place(fock0, overlap, emo0)?;
                    }
                    scale_unrestricted_solver_eigenvalues(emo0, true);
                    Ok(())
                });
                let h1 = scope.spawn(|| -> Result<()> {
                    if use_standard_fock {
                        solver1.solve_standard_values_into_prepared_in_place(fock1, emo1)?;
                    } else {
                        solver1.solve_values_into_prepared_in_place(fock1, overlap, emo1)?;
                    }
                    scale_unrestricted_solver_eigenvalues(emo1, true);
                    Ok(())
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
            if std::env::var_os("TB_DEBUG_SCF_SPIN_PARALLEL").is_some() {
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
                let nocc_target = range_i_nocc_target(&wfn, ispin);
                let range_i_iu = if block_eigensolver.is_some() {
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
                        let target_alpha = wfn.nel.get(ispin).copied().unwrap_or(nocc_target);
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
                    scale_unrestricted_solver_eigenvalues(emo, unrestricted_solver);
                } else {
                    let eigensolver = eigensolver
                        .as_mut()
                        .expect("dense SCF eigensolver must be prepared for the dense SCF path");
                    if let Some(iu) = range_i_iu {
                        let accepted_limit = if eigensolver_algorithm == ScfEigensolver::Sygvd
                            && temperature > 0.0
                            && !unrestricted_solver
                        {
                            let debug_range_i = std::env::var_os("TB_DEBUG_RANGE_I_SCF").is_some();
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
                            scale_unrestricted_solver_eigenvalues(emo, unrestricted_solver);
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
                                scale_unrestricted_solver_eigenvalues(emo, unrestricted_solver);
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
                                if std::env::var_os("TB_DEBUG_RANGE_I_SCF").is_some() {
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
                                    scale_unrestricted_solver_eigenvalues(emo, unrestricted_solver);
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
                        scale_unrestricted_solver_eigenvalues(emo, unrestricted_solver);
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
        if temperature > 0.0 {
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
        let current_gap = wavefunction_min_homo_lumo_gap(&wfn);
        mixer.set_gap(current_gap);
        previous_gap = current_gap;

        let density_started = timing.as_ref().map(|_| Instant::now());
        if let Some(block_solver) = block_eigensolver.as_mut() {
            block_solver.update_wavefunction_density(&mut wfn)?;
        } else {
            wfn.update_density();
        }
        if let (Some(stats), Some(started)) = (timing.as_mut(), density_started) {
            stats.density_build_time += started.elapsed();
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

        let energy_started = timing.as_ref().map(|_| Instant::now());
        let energy = {
            let dcache_mut = dcache.as_deref_mut();
            let icache_mut = icache.as_deref_mut();
            let multipole = scratch.multipole.as_ref().or(multipole);
            let e_dense_fock = if let Some(contribution) = dense_fock.as_mut() {
                (*contribution).energy(DenseFockInput {
                    structure,
                    basis,
                    overlap,
                    density: &wfn.density,
                    nspin: wfn.nspin,
                    charge_shell_charges: wfn.qsh.first().map(|charges| charges.view()),
                })?
            } else {
                0.0
            };
            compute_scf_energy_fortran(
                iter + 1,
                h0_matrix,
                &wfn,
                hamiltonian,
                structure,
                basis,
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
                dcache_mut,
                icache_mut,
                &mut scratch.multipole_input,
                multipole,
                external_electric_field,
                e_dense_fock,
            )?
        };
        if let (Some(stats), Some(started)) = (timing.as_mut(), energy_started) {
            stats.energy_time += started.elapsed();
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
        mixer_diff_from_wfn(&mut *mixer, &wfn, basis, nat, mixer_info);
        let delta_p = mixer.get_error();
        previous_delta_p = Some(delta_p);
        if let (Some(stats), Some(started)) = (timing.as_mut(), mixer_diff_started) {
            stats.mixer_diff_time += started.elapsed();
        }
        if std::env::var_os("TB_DEBUG_SCF_CONV").is_some() {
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

        let energy_converged = delta_e < convergence_energy;
        let density_converged = delta_p < convergence_density;
        let status = match (energy_converged, density_converged) {
            (true, true) => ConvergenceStatus::FullyConverged,
            (true, false) => ConvergenceStatus::EnergyConverged,
            (false, true) => ConvergenceStatus::DensityConverged,
            (false, false) => ConvergenceStatus::NotConverged,
        };

        let orbital_gradient = delta_p;
        if let Some(callback) = settings.progress_callback.as_ref() {
            callback.emit(ScfProgress {
                iteration: iter + 1,
                max_iterations: max_iter,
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

        if matches!(status, ConvergenceStatus::FullyConverged) {
            debug_print_atomic_multipoles_if_requested(&wfn, structure, "converged", None, "final");
            if collect_info {
                let dipole_started = timing.as_ref().map(|_| Instant::now());
                let final_dipole = compute_wavefunction_dipole(&wfn, integral_bundle);
                if let (Some(stats), Some(started)) = (timing.as_mut(), dipole_started) {
                    stats.dipole_diagnostics_time += started.elapsed();
                }
                scf_info.finalize(energy, &wfn, Some(final_dipole));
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
                if std::env::var_os("TB_DEBUG_SCF_SUBSPACE").is_some() {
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

    debug_print_atomic_multipoles_if_requested(&wfn, structure, "max-iter", None, "final");
    if collect_info {
        let dipole_started = timing.as_ref().map(|_| Instant::now());
        let final_dipole = compute_wavefunction_dipole(&wfn, integral_bundle);
        if let (Some(stats), Some(started)) = (timing.as_mut(), dipole_started) {
            stats.dipole_diagnostics_time += started.elapsed();
        }
        scf_info.finalize(energy_prev, &wfn, Some(final_dipole));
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
        if std::env::var_os("TB_DEBUG_SCF_SUBSPACE").is_some() {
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
    let (dispersion, dcache) = if dispersion.is_some() {
        (dispersion, dcache)
    } else {
        (prepared_dispersion, prepared_dcache)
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
    use crate::scf::geometry::build_scf_geometry_cache;
    use crate::scf::runtime::PreparedSinglepointScfState;
    use crate::scf::scc_potential::build_scc_potential_with_coulomb;
    use crate::xtb::gxtb::{GxtbModel, GxtbRepulsionInput};
    use crate::xtb::gxtb_exchange::GxtbMfxOfxDenseFock;
    use crate::xtb::gxtb_shell_tb::GxtbShellTbRuntime;
    use mctc::io::{Element, Lattice, PeriodicBoundary};
    use nalgebra::{Matrix3, Point3};
    use ndarray::{array, Array2};
    use std::cell::RefCell;
    use std::rc::Rc;
    use std::sync::MutexGuard;

    struct GxtbAutoLevelShiftEnvGuard {
        _lock: MutexGuard<'static, ()>,
        saved_auto: Option<String>,
        saved_gap: Option<String>,
    }

    impl GxtbAutoLevelShiftEnvGuard {
        fn clear() -> Self {
            let guard = Self::lock_and_save();
            std::env::remove_var("TB_GXTB_AUTO_LEVEL_SHIFT");
            std::env::remove_var("TB_GXTB_SMALL_GAP_EV");
            guard
        }

        fn set(auto: &str, gap: &str) -> Self {
            let guard = Self::lock_and_save();
            std::env::set_var("TB_GXTB_AUTO_LEVEL_SHIFT", auto);
            std::env::set_var("TB_GXTB_SMALL_GAP_EV", gap);
            guard
        }

        fn lock_and_save() -> Self {
            let lock = crate::scf::test_env::gxtb_env_guard();
            Self {
                _lock: lock,
                saved_auto: std::env::var("TB_GXTB_AUTO_LEVEL_SHIFT").ok(),
                saved_gap: std::env::var("TB_GXTB_SMALL_GAP_EV").ok(),
            }
        }
    }

    impl Drop for GxtbAutoLevelShiftEnvGuard {
        fn drop(&mut self) {
            match self.saved_auto.take() {
                Some(value) => std::env::set_var("TB_GXTB_AUTO_LEVEL_SHIFT", value),
                None => std::env::remove_var("TB_GXTB_AUTO_LEVEL_SHIFT"),
            }
            match self.saved_gap.take() {
                Some(value) => std::env::set_var("TB_GXTB_SMALL_GAP_EV", value),
                None => std::env::remove_var("TB_GXTB_SMALL_GAP_EV"),
            }
        }
    }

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

    fn water_cation_structure_for_gxtb_trace() -> Structure {
        let mut structure = water_structure_for_gxtb_trace();
        structure.total_charge = 1.0;
        structure.num_unpaired = 1;
        structure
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
        let basis = components.h0_basis.clone();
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
        prepared.set_gxtb_pre_scf_components(Some(components));
        prepared
            .prepare(structure, &basis, &h0, &coulomb_model)
            .expect("prepare g-xTB SCF runtime");
        (basis, h0, coulomb_model, prepared)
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
        scale_unrestricted_solver_eigenvalues(&mut scaled_eigenvalues, true);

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
    fn gxtb_shell_tb_runtime_participates_in_driver_potential_mixing_and_energy() {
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
        settings.restart_wfn = Some(restart.clone());

        let coulomb_model = EffectiveCoulomb::from_gfn1();
        let mut prepared = PreparedSinglepointScfState::default();
        prepared.set_cn(Some(coordination_numbers.to_vec()));
        prepared
            .prepare(&structure, &basis, &h0, &coulomb_model)
            .expect("prepare g-xTB SCF geometry");
        {
            let (
                _,
                _,
                _,
                _,
                _,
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
        let gxtb_aes = GxtbAnisotropicElectrostatics::from_gxtb_tables(&structure).unwrap();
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
        assert_close(
            "driver g-xTB shell-TB + dense exchange SCF energy",
            result.energy,
            base_energy + shell_tb_energy.total + dense_exchange_energy,
            1.0e-12,
        );
    }

    #[test]
    fn gxtb_repulsion_participates_in_driver_current_charge_potential_not_printed_energy() {
        struct ResetGxtbRepulsionRoute;
        impl Drop for ResetGxtbRepulsionRoute {
            fn drop(&mut self) {
                crate::repulsion::gxtb::set_gxtb_repulsion_variational_route_for_tests(None);
            }
        }
        crate::repulsion::gxtb::set_gxtb_repulsion_variational_route_for_tests(Some(
            crate::repulsion::gxtb::GxtbRepulsionVariationalRoute::PotentialOnly,
        ));
        let _route_guard = ResetGxtbRepulsionRoute;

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
        let basis = components.h0_basis.clone();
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
        prepared.set_gxtb_pre_scf_components(Some(components.clone()));
        prepared
            .prepare(&structure, &basis, &h0, &coulomb_model)
            .expect("prepare g-xTB SCF geometry");
        prepared
            .set_gxtb_dispersion_for_tests(None, &structure)
            .expect("disable D4S-rev for repulsion isolation test");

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
        let gxtb_aes = GxtbAnisotropicElectrostatics::from_gxtb_tables(&structure).unwrap();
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

        let mut base_multipole_input = MultipoleInputScratch::default();
        let base_energy = compute_scf_energy_fortran(
            1,
            &components.one_electron.hamiltonian,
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
                overlap: &components.integrals.overlap,
                density: &result.wavefunction.density,
                nspin: result.wavefunction.nspin,
                charge_shell_charges: result
                    .wavefunction
                    .qsh
                    .first()
                    .map(|charges| charges.view()),
            })
            .unwrap();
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
            repulsion_energy.abs() > 0.4,
            "driver g-xTB live repulsion scalar should remain available as a diagnostic"
        );
        assert_close(
            "driver g-xTB SCF energy excludes live current-charge repulsion scalar",
            result.energy,
            base_energy + shell_tb_energy.total + dense_exchange_energy,
            1.0e-12,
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
            .expect("disable D4S-rev for spin-polarization isolation test");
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
        let gxtb_aes = GxtbAnisotropicElectrostatics::from_gxtb_tables(&structure).unwrap();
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
        let gxtb_aes = GxtbAnisotropicElectrostatics::from_gxtb_tables(&structure).unwrap();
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
            .expect("disable D4S-rev for dense-Fock isolation test");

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
        let gxtb_aes = GxtbAnisotropicElectrostatics::from_gxtb_tables(&structure).unwrap();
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
        assert_close(
            "driver dense-Fock SCF energy",
            result.energy,
            base_energy + dense_energy,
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
        let mut settings = ScfSettings::default();
        settings.collect_info = false;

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
    fn gxtb_explicit_level_shift_is_after_diis_and_before_eigensolve() {
        let structure = water_structure_for_gxtb_trace();
        let (basis, h0, coulomb_model, mut prepared) = prepare_gxtb_trace_state(&structure);
        prepared
            .set_gxtb_dispersion_for_tests(None, &structure)
            .expect("disable binary D4 for recovered source-handoff Fock replay test");

        let mut settings = ScfSettings::default();
        settings.convergence.max_iter = 4;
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

        assert!(
            result.info.macrocycle_traces.len() >= 3,
            "level-shift order test requires at least three macrocycles"
        );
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
            !second.diis_applied,
            "second macrocycle has history but not DIIS yet"
        );
        assert!(
            max_abs_matrix_diff(&second.diis_fock[0], &second.solved_fock[0]) > 1.0e-10,
            "explicit level shift must modify the Fock passed to the eigensolver"
        );

        let third = &result.info.macrocycle_traces[2];
        assert_eq!(third.level_shift, Some(0.20));
        assert!(
            third.diis_applied,
            "third macrocycle is the first recovered Fock-DIIS cycle"
        );
        assert!(
            max_abs_matrix_diff(&third.raw_fock[0], &third.diis_fock[0]) > 1.0e-10,
            "Fock-DIIS must act before the level-shift stage"
        );
        assert!(
            max_abs_matrix_diff(&third.diis_fock[0], &third.solved_fock[0]) > 1.0e-10,
            "level shift must act after Fock-DIIS and before diagonalization"
        );
    }

    #[test]
    fn gxtb_water_cation_macrocycle_trace_pins_driver_parity_surface() {
        // Force the small-gap branch active for this open-shell cation so the
        // test pins the recovered activation order independent of the current
        // approximate gap.
        let _guard = GxtbAutoLevelShiftEnvGuard::set("0.15", "1000.0");

        let structure = water_cation_structure_for_gxtb_trace();
        let (basis, h0, coulomb_model, mut prepared) = prepare_gxtb_trace_state(&structure);

        let mut settings = ScfSettings::default();
        settings.convergence.max_iter = 5;
        settings.collect_info = false;
        settings.collect_macrocycle_traces = true;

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
            "forced small-gap branch must activate level shift after the first cycle"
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
        let _env_guard = GxtbAutoLevelShiftEnvGuard::clear();

        struct ResetGxtbRepulsionRoute;
        impl Drop for ResetGxtbRepulsionRoute {
            fn drop(&mut self) {
                crate::repulsion::gxtb::set_gxtb_repulsion_variational_route_for_tests(None);
            }
        }
        crate::repulsion::gxtb::set_gxtb_repulsion_variational_route_for_tests(Some(
            crate::repulsion::gxtb::GxtbRepulsionVariationalRoute::PotentialOnly,
        ));
        let _route_guard = ResetGxtbRepulsionRoute;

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
}
