use crate::error::{Error, Result};
use crate::scf::types::{ScfSettings, ScfTranslationBlockPolicy};
use mctc::io::{PeriodicBoundary, Structure};

#[cfg(all(feature = "webgpu", not(target_arch = "wasm32")))]
use crate::basis::{lowdin_orthogonalization, BasisSet};
#[cfg(all(feature = "webgpu", not(target_arch = "wasm32")))]
use crate::coulomb::multipole::MultipoleInputScratch;
#[cfg(all(feature = "webgpu", not(target_arch = "wasm32")))]
use crate::container::{ContainerCache, InteractionList};
#[cfg(all(feature = "webgpu", not(target_arch = "wasm32")))]
use crate::coulomb::EffectiveCoulomb;
#[cfg(all(feature = "webgpu", not(target_arch = "wasm32")))]
use crate::disp::r#type::DispersionType;
#[cfg(all(feature = "webgpu", not(target_arch = "wasm32")))]
use crate::scf::convergence::ConvergenceStatus;
#[cfg(all(feature = "webgpu", not(target_arch = "wasm32")))]
use crate::scf::dense_fock::{DenseFockInput, DenseFockStateGeneration};
#[cfg(all(feature = "webgpu", not(target_arch = "wasm32")))]
use crate::scf::f32_native::{
    GxtbKfockShellMetaF32, GxtbResidentScfExecutionInputF32,
};
#[cfg(all(feature = "webgpu", not(target_arch = "wasm32")))]
use crate::scf::info::ScfInfo;
#[cfg(all(feature = "webgpu", not(target_arch = "wasm32")))]
use crate::scf::model::ScfMethodInput;
#[cfg(all(feature = "webgpu", not(target_arch = "wasm32")))]
use crate::scf::runtime::{
    GxtbSinglepointScfRuntime, RestartWavefunctionGuard, ScfGeometryCache, ScfScratch,
};
#[cfg(all(feature = "webgpu", not(target_arch = "wasm32")))]
use crate::scf::types::{InitialGuess, ScfGxtbScfPolicy, ScfResult};
#[cfg(all(feature = "webgpu", not(target_arch = "wasm32")))]
use crate::spin::SpinPolarization;
#[cfg(all(feature = "webgpu", not(target_arch = "wasm32")))]
use crate::xtb::gxtb::exchange::{GxtbKfockDirectPreparedF32, GxtbMfxOfxDenseFock};
#[cfg(all(feature = "webgpu", not(target_arch = "wasm32")))]
use crate::xtb::gxtb::scf::hooks::GxtbScfHooks;
#[cfg(all(feature = "webgpu", not(target_arch = "wasm32")))]
use crate::xtb::h0::CoreHamiltonian;
#[cfg(all(feature = "webgpu", not(target_arch = "wasm32")))]
use mctc::env::Real;
#[cfg(all(feature = "webgpu", not(target_arch = "wasm32")))]
use ndarray::{Array1, Array2};

pub(super) const RESIDENT_SCF_MAX_NAO: usize = 256;

/// Complete ownership boundary for the device-resident g-xTB SCF executor.
///
/// The generic SCF state machine must never consume this policy. Keeping every
/// prepared-runtime dependency here lets later phases replace the temporary
/// boundary error with a single device-owned recurrence without re-entering
/// method hooks between macrocycles.
#[cfg(all(feature = "webgpu", not(target_arch = "wasm32")))]
pub(super) struct ResidentScfRunInput<'a> {
    pub(super) structure: &'a Structure,
    pub(super) basis: &'a BasisSet,
    pub(super) hamiltonian: &'a CoreHamiltonian,
    pub(super) coulomb: Option<&'a EffectiveCoulomb>,
    pub(super) spin_polarization: Option<&'a SpinPolarization>,
    pub(super) settings: &'a mut ScfSettings,
    pub(super) coordination_numbers: Option<&'a [Real]>,
    pub(super) shell_selfenergy: Option<&'a [Real]>,
    pub(super) geometry: Option<&'a ScfGeometryCache>,
    pub(super) runtime: &'a mut GxtbSinglepointScfRuntime,
    pub(super) interactions: Option<&'a InteractionList>,
    pub(super) dispersion: Option<&'a dyn DispersionType>,
    pub(super) dcache: Option<&'a mut ContainerCache>,
    pub(super) icache: Option<&'a mut ContainerCache>,
}

#[cfg(all(feature = "webgpu", not(target_arch = "wasm32")))]
fn checked_f32_vec(
    values: impl IntoIterator<Item = Real>,
    label: &str,
) -> Result<Vec<f32>> {
    values
        .into_iter()
        .enumerate()
        .map(|(index, value)| {
            let packed = value as f32;
            if packed.is_finite() {
                Ok(packed)
            } else {
                Err(Error::InvalidInput(format!(
                    "resident g-xTB {label}[{index}] exceeds finite f32 range"
                )))
            }
        })
        .collect()
}

#[cfg(all(feature = "webgpu", not(target_arch = "wasm32")))]
fn checked_u32_vec(
    values: impl IntoIterator<Item = usize>,
    label: &str,
) -> Result<Vec<u32>> {
    values
        .into_iter()
        .enumerate()
        .map(|(index, value)| {
            u32::try_from(value).map_err(|_| {
                Error::InvalidInput(format!(
                    "resident g-xTB {label}[{index}] exceeds u32"
                ))
            })
        })
        .collect()
}

#[cfg(all(feature = "webgpu", not(target_arch = "wasm32")))]
fn array2_from_f32(values: &[f32], n: usize, label: &str) -> Result<Array2<Real>> {
    Array2::from_shape_vec(
        (n, n),
        values.iter().copied().map(Real::from).collect(),
    )
    .map_err(|error| Error::InvalidInput(format!("reshape resident {label}: {error}")))
}

#[cfg(all(feature = "webgpu", not(target_arch = "wasm32")))]
fn resident_repulsion_charge_parameters(
    model: &crate::xtb::gxtb::Model,
) -> Result<Vec<[f32; 4]>> {
    let element = &model.repulsion().element;
    model
        .atomic_numbers()
        .iter()
        .enumerate()
        .map(|(atom, &atomic_number)| {
            let index = atomic_number.checked_sub(1).ok_or_else(|| {
                Error::InvalidInput(format!(
                    "resident repulsion requires one-based atomic number at atom {atom}"
                ))
            })?;
            let zeff = *element.rep_zeff.get(index).ok_or_else(|| {
                Error::InvalidInput(format!(
                    "resident repulsion effective-charge table misses Z={atomic_number}"
                ))
            })? as f32;
            let q_scale = *element.rep_q.get(index).ok_or_else(|| {
                Error::InvalidInput(format!(
                    "resident repulsion charge-scale table misses Z={atomic_number}"
                ))
            })? as f32;
            if !zeff.is_finite() || !q_scale.is_finite() {
                return Err(Error::InvalidInput(format!(
                    "resident repulsion parameters for atom {atom} exceed finite f32 range"
                )));
            }
            Ok([zeff, q_scale, 0.0, 0.0])
        })
        .collect()
}

/// Execute the calculation-owned resident SCF path.
///
/// Geometry-static model state is lowered once, every SCF macrocycle is encoded
/// into one indirect-dispatch budget, and all accepted terminal arrays are
/// decoded by one readback. The returned energy and potential are then
/// recomputed through the maintained f64 owners, including the charge-independent
/// D4S-rev ATM contribution that does not enter the resident Fock recurrence.
#[cfg(all(feature = "webgpu", not(target_arch = "wasm32")))]
#[allow(clippy::too_many_lines)]
pub(super) fn run_gxtb_resident_scf(input: ResidentScfRunInput<'_>) -> Result<ScfResult> {
    let ResidentScfRunInput {
        structure,
        basis,
        hamiltonian,
        coulomb,
        spin_polarization,
        settings,
        coordination_numbers,
        shell_selfenergy,
        geometry,
        runtime,
        interactions,
        dispersion,
        dcache,
        icache,
    } = input;
    if coulomb.is_some()
        || spin_polarization.is_some()
        || interactions.is_some()
        || dispersion.is_some()
        || icache.is_some() && interactions.is_some()
    {
        return Err(Error::InvalidInput(
            "resident g-xTB SCF received a host-only Coulomb, spin, interaction, or external dispersion owner"
                .to_string(),
        ));
    }

    let convergence_spec = crate::scf::convergence::ScfConvergenceSpec::from_criteria_with(
        &settings.convergence,
        |energy, density| {
            <super::GxtbIterationPolicy as super::ScfIterationPolicy>::convergence_thresholds(
                energy, density,
            )
        },
    );
    let max_cycles = convergence_spec.max_cycles;
    let energy_threshold = convergence_spec.energy_threshold;
    let density_threshold = convergence_spec.density_threshold;
    let initial_guess = settings.initial_guess.clone();
    let eigensolver = settings.eigensolver;
    let build_xmat = settings.build_xmat;
    let collect_info = settings.collect_info;
    let include_stabilizers = settings.include_stabilizers;

    let owned_geometry;
    let geometry = if let Some(geometry) = geometry {
        geometry
    } else {
        owned_geometry = super::build_scf_geometry_cache(
            hamiltonian,
            basis,
            structure,
            coordination_numbers,
            shell_selfenergy,
            None,
        )?;
        &owned_geometry
    };
    let integrals = &geometry.integrals;
    let overlap = &integrals.overlap;
    let h0_matrix = &geometry.h0_matrix;
    let basis_layout = basis.layout();
    debug_assert!(basis_layout.is_consistent());
    let n = basis_layout.nao;
    let nat = structure.natoms;

    let target_electrons = super::reference_electron_count(hamiltonian, basis, structure);
    let target_occupation =
        super::reference_electron_occupation(hamiltonian, basis, structure);
    let spin = super::validate_spin_occupation_model(structure, target_electrons, false)?;

    let GxtbSinglepointScfRuntime {
        aes,
        shell_tb_runtime,
        spin_polarization: gxtb_spin,
        dispersion: prepared_dispersion,
        dispersion_cache,
        pre_scf_components,
        model,
        model_cache,
        dense_fock,
        #[cfg(all(feature = "webgpu", not(target_arch = "wasm32")))]
        webgpu,
        ..
    } = runtime;
    let context = webgpu.as_ref().ok_or_else(|| {
        Error::InvalidInput(
            "resident g-xTB SCF requires a calculation-owned WebGPU context".to_string(),
        )
    })?;
    let initial_charge_seed = pre_scf_components
        .as_deref()
        .map(|prepared| prepared.state.eeqbc_charges());
    let initial_wfn = if let Some(restart_wfn) = settings.restart_wfn.take() {
        restart_wfn
    } else {
        match &initial_guess {
            InitialGuess::Zero => super::initial_guess_zero(
                hamiltonian,
                basis,
                structure,
                spin,
                target_electrons,
            )?,
            InitialGuess::Sad => {
                <super::GxtbIterationPolicy as super::ScfIterationPolicy>::initial_sad(
                    hamiltonian,
                    basis,
                    structure,
                    spin,
                    target_electrons,
                    initial_charge_seed,
                )?
            }
            InitialGuess::Eeq => {
                <super::GxtbIterationPolicy as super::ScfIterationPolicy>::initial_eeq(
                    hamiltonian,
                    basis,
                    structure,
                    geometry,
                    spin,
                    target_electrons,
                    initial_charge_seed,
                )?
            }
            InitialGuess::Ceh => super::initial_guess_ceh(
                hamiltonian,
                basis,
                structure,
                spin,
                target_electrons,
                eigensolver,
            )?,
            InitialGuess::Restart { path } => super::initial_guess_restart(
                path,
                hamiltonian,
                basis,
                structure,
                spin,
                target_electrons,
            )?,
        }
    };
    let mut wfn = RestartWavefunctionGuard::new(&mut settings.restart_wfn, initial_wfn);
    wfn.set_fractional_electron_occupation(target_occupation);

    let mut owned_dcache = (dcache.is_none()
        && dispersion_cache.is_none()
        && prepared_dispersion.is_some())
    .then(ContainerCache::new);
    let mut dcache = dcache
        .or_else(|| dispersion_cache.as_mut())
        .or_else(|| owned_dcache.as_mut());
    let dispersion_ref = prepared_dispersion
        .as_ref()
        .map(|value| value as &dyn DispersionType);

    let mut raw_build = {
        let mut hooks = GxtbScfHooks::new(
            aes,
            shell_tb_runtime,
            gxtb_spin,
            pre_scf_components.as_deref(),
            model,
            model_cache,
            ScfGxtbScfPolicy::CpuF64,
            None,
        );
        super::build_raw_focks_for_wavefunction_with_method_hooks(
            &wfn,
            hamiltonian,
            false,
            true,
            structure,
            basis,
            h0_matrix,
            overlap,
            integrals,
            &geometry.sparse_kernel_cache,
            coulomb,
            None,
            None,
            &mut hooks,
            coordination_numbers,
            None,
            None,
            None,
            include_stabilizers,
            dispersion_ref,
            None,
            dcache.as_deref_mut(),
            None,
        )?
    };
    {
        let contribution = dense_fock.as_deref_mut().ok_or_else(|| {
            Error::InvalidInput(
                "resident g-xTB SCF requires the released dense KFOCK owner".to_string(),
            )
        })?;
        super::add_dense_fock_contribution_to_channels(
            contribution,
            structure,
            basis,
            overlap,
            &wfn.density,
            1,
            wfn.qsh.first().map(|charges| charges.view()),
            Some(DenseFockStateGeneration::new(0)),
            &mut raw_build.focks,
        )?;
    }
    let initial_raw_fock = checked_f32_vec(
        raw_build.focks[0].iter().copied(),
        "initial raw Fock",
    )?;

    let kfock_prepared: GxtbKfockDirectPreparedF32 = {
        let contribution = dense_fock.as_deref_mut().ok_or_else(|| {
            Error::InvalidInput(
                "resident g-xTB SCF lost the released dense KFOCK owner".to_string(),
            )
        })?;
        let owner = contribution
            .as_any_mut()
            .downcast_mut::<GxtbMfxOfxDenseFock>()
            .ok_or_else(|| {
                Error::InvalidInput(
                    "resident g-xTB SCF requires the released g-xTB dense-exchange owner"
                        .to_string(),
                )
            })?;
        owner.prepare_direct_webgpu_coefficients_f32(DenseFockInput {
            structure,
            basis,
            overlap,
            density: &wfn.density,
            nspin: 1,
            charge_shell_charges: wfn.qsh.first().map(|charges| charges.view()),
        })?
    };
    if kfock_prepared.n != n
        || kfock_prepared.atom_count != nat
        || kfock_prepared.shell_owner_local.len() != basis.nsh
        || kfock_prepared.shell_ao_range.len() != basis.nsh
        || kfock_prepared.max_local_shells == 0
    {
        return Err(Error::InvalidInput(
            "resident g-xTB KFOCK metadata disagrees with the prepared basis".to_string(),
        ));
    }
    let shell_meta = (0..basis.nsh)
        .map(|shell| GxtbKfockShellMetaF32 {
            owner_local: kfock_prepared.shell_owner_local[shell],
            ao_range: kfock_prepared.shell_ao_range[shell],
            angular_pad: [0; 2],
            reserved: [0; 2],
        })
        .collect::<Vec<_>>();

    let h0_f32 = checked_f32_vec(h0_matrix.iter().copied(), "H0")?;
    let overlap_f32 = checked_f32_vec(overlap.iter().copied(), "overlap")?;
    let dipole_dense = integrals.materialize_dipole_dense(n);
    let dipole_f32 = checked_f32_vec(
        dipole_dense
            .iter()
            .flat_map(|matrix| matrix.iter().copied()),
        "dipole integrals",
    )?;
    let quadrupole_dense = integrals.materialize_quadrupole_dense(n);
    let quadrupole_f32 = checked_f32_vec(
        quadrupole_dense
            .iter()
            .flat_map(|matrix| matrix.iter().copied()),
        "quadrupole integrals",
    )?;
    let ao_to_atom = checked_u32_vec(basis_layout.ao_to_atom.iter().copied(), "AO-to-atom")?;
    let ao_to_shell = checked_u32_vec(basis_layout.ao_to_shell.iter().copied(), "AO-to-shell")?;
    let reference_shell = checked_f32_vec(wfn.n0sh.iter().copied(), "shell reference")?;
    let reference_atom = checked_f32_vec(wfn.n0at.iter().copied(), "atom reference")?;

    let mut multipole_input = MultipoleInputScratch::default();
    let _ = crate::xtb::gxtb::scf::webgpu::prepare_fused_dynamic_inputs(
        context,
        aes,
        shell_tb_runtime,
        gxtb_spin,
        ScfMethodInput {
            structure,
            basis,
            wavefunction: &wfn,
        },
        &mut multipole_input,
    )?;
    context.prepare_gxtb_scf_fock_resident_f32(
        &h0_f32,
        &overlap_f32,
        &dipole_f32,
        &quadrupole_f32,
        &ao_to_atom,
        &ao_to_shell,
        0,
        1,
        n,
        basis_layout.nshell,
        nat,
    )?;

    let orthogonalization = lowdin_orthogonalization(overlap, 1.0e-12)?;
    if orthogonalization.has_linear_deps {
        return Err(Error::InvalidInput(
            "resident g-xTB SCF does not support a rank-deficient overlap matrix".to_string(),
        ));
    }
    let orthogonalizer = checked_f32_vec(
        orthogonalization.matrix.iter().copied(),
        "Löwdin orthogonalizer",
    )?;
    let repulsion_kernel_matrix = checked_f32_vec(
        model_cache.repulsion.matrix.iter().copied(),
        "repulsion kernel matrix",
    )?;
    if repulsion_kernel_matrix.len() != nat * nat {
        return Err(Error::InvalidInput(format!(
            "resident repulsion matrix has {} entries for {nat} atoms",
            repulsion_kernel_matrix.len()
        )));
    }
    let repulsion_charge_parameters = resident_repulsion_charge_parameters(model)?;
    let d4_prepared = if let Some(dispersion) = prepared_dispersion.as_ref() {
        let cache = dcache.as_deref_mut().ok_or_else(|| {
            Error::InvalidInput(
                "resident D4S-rev requires a mutable geometry cache".to_string(),
            )
        })?;
        Some(dispersion.prepare_d4srev_resident_f32(structure, cache)?)
    } else {
        None
    };
    let half_electrons = 0.5 * target_electrons as f32;

    context.reset_telemetry();
    let resident = context.run_gxtb_resident_scf_f32(GxtbResidentScfExecutionInputF32 {
        initial_raw_fock: &initial_raw_fock,
        orthogonalizer: &orthogonalizer,
        electron_counts: [half_electrons, half_electrons],
        max_jacobi_sweeps: 32,
        jacobi_tolerance: 1.0e-6,
        mulliken: crate::scf::f32_native::GxtbMullikenInputF32 {
            overlap: &overlap_f32,
            dipole_integrals: &dipole_f32,
            quadrupole_integrals: &quadrupole_f32,
            ao_to_shell: &ao_to_shell,
            ao_to_atom: &ao_to_atom,
            reference_shell: &reference_shell,
            reference_atom: &reference_atom,
        },
        shell_meta: &shell_meta,
        atom_count: nat,
        max_local_shells: kfock_prepared.max_local_shells,
        kfock_pair_static: &kfock_prepared.resident_pair_static,
        kfock_ao_shell: &kfock_prepared.resident_ao_shell,
        kfock_ao_coefficients: &kfock_prepared.resident_ao_coefficients,
        kfock_charge_derivative: &kfock_prepared.charge_derivative,
        kfock_rotational_derivative: &kfock_prepared.rotational_derivative,
        max_cycles,
        energy_threshold: energy_threshold as f32,
        density_threshold: density_threshold as f32,
        repulsion_kernel_matrix: &repulsion_kernel_matrix,
        repulsion_charge_parameters: &repulsion_charge_parameters,
        d4_kernel_matrix: d4_prepared
            .as_ref()
            .map(|prepared| prepared.kernel_matrix.as_slice()),
        d4_charge_parameters: d4_prepared
            .as_ref()
            .map(|prepared| prepared.charge_parameters.as_slice()),
    })?;

    wfn.coeff[0] = array2_from_f32(&resident.coefficients, n, "coefficient matrix")?;
    wfn.emo[0] = Array1::from_iter(resident.orbital_energies.iter().copied().map(Real::from));
    wfn.focc[0] = Array1::from_iter(resident.alpha_occupations.iter().copied().map(Real::from));
    wfn.focc[1] = Array1::from_iter(resident.beta_occupations.iter().copied().map(Real::from));
    wfn.density[0] = array2_from_f32(&resident.density, n, "density matrix")?;
    if build_xmat {
        wfn.xmat[0] = array2_from_f32(
            &resident.weighted_density,
            n,
            "energy-weighted density matrix",
        )?;
    }
    wfn.refresh_mulliken_channels_from_integrals_precomputed(
        integrals,
        &geometry.sparse_kernel_cache,
        &geometry.mulliken_projection_cache,
    );

    let final_generation = DenseFockStateGeneration::new(resident.cycles as u64 + 1);
    let e_dense_fock = {
        let contribution = dense_fock.as_deref_mut().ok_or_else(|| {
            Error::InvalidInput("resident g-xTB SCF lost dense exchange at exit".to_string())
        })?;
        let dense_input = DenseFockInput {
            structure,
            basis,
            overlap,
            density: &wfn.density,
            nspin: 1,
            charge_shell_charges: wfn.qsh.first().map(|charges| charges.view()),
        };
        let energy = contribution.energy_for_generation(dense_input, Some(final_generation))?;
        let mut terminal_fock = vec![Array2::zeros((n, n))];
        contribution.add_fock_for_generation(
            dense_input,
            &mut terminal_fock,
            Some(final_generation),
        )?;
        energy
    };

    let mut final_scratch = ScfScratch::new(structure, basis, n, 1);
    let energy = {
        let mut hooks = GxtbScfHooks::new(
            aes,
            shell_tb_runtime,
            gxtb_spin,
            pre_scf_components.as_deref(),
            model,
            model_cache,
            ScfGxtbScfPolicy::CpuF64,
            None,
        );
        crate::scf::scc_potential::update_scc_potential_for_fock_with_method_hooks(
            hamiltonian,
            &wfn,
            structure,
            basis,
            coulomb,
            None,
            None,
            &mut hooks,
            coordination_numbers,
            None,
            None,
            None,
            include_stabilizers,
            dispersion_ref,
            None,
            dcache.as_deref_mut(),
            None,
            &mut final_scratch,
        )?;
        crate::scf::energy::compute_scf_energy_with_method_hooks(
            resident.cycles,
            h0_matrix,
            &wfn,
            hamiltonian,
            structure,
            basis,
            coulomb,
            None,
            None,
            &mut hooks,
            coordination_numbers,
            None,
            None,
            include_stabilizers,
            0.0,
            dispersion_ref,
            dcache.as_deref_mut(),
            None,
            &mut final_scratch.multipole_input,
            None,
            None,
            e_dense_fock,
        )?
    };
    let final_potential = final_scratch.scc_potential.clone();
    let delta_e = Real::from(resident.delta_energy);
    let delta_p = Real::from(resident.density_rmsd);
    let status = if resident.converged {
        ConvergenceStatus::FullyConverged
    } else {
        ConvergenceStatus::MaxIterationsReached
    };
    let mut info = ScfInfo::new(max_cycles);
    if collect_info {
        let dipole = super::compute_wavefunction_dipole(&wfn, integrals);
        info.record_iteration(
            resident.cycles,
            energy,
            delta_e,
            delta_p,
            0.0,
            &wfn,
            Some(dipole),
        );
        if resident.converged {
            info.finalize(energy, &wfn, Some(dipole));
        }
    }

    Ok(ScfResult {
        status,
        iterations: resident.cycles,
        energy,
        wavefunction: wfn.into_inner(),
        final_potential,
        delta_e,
        delta_p,
        info,
    })
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct ResidentScfEligibilityInput {
    pub(super) periodic: PeriodicBoundary,
    pub(super) nao: usize,
    pub(super) total_electrons: usize,
    pub(super) requested_unpaired: usize,
    pub(super) generic_spin_polarized: bool,
    pub(super) temperature: f64,
    pub(super) kdiis: bool,
    pub(super) auto_trah: bool,
    pub(super) trah: bool,
    pub(super) translation_blocks: ScfTranslationBlockPolicy,
    pub(super) external_field: bool,
    pub(super) symmetrize_blocks: bool,
    pub(super) macrocycle_traces: bool,
    pub(super) level_shift: bool,
    pub(super) initial_magnetic_moments: bool,
    pub(super) progress_callback: bool,
    pub(super) generic_coulomb: bool,
    pub(super) interactions: bool,
    pub(super) external_dispersion: bool,
    pub(super) dense_exchange_owner: bool,
    pub(super) webgpu_context: bool,
}

impl ResidentScfEligibilityInput {
    pub(super) fn from_runtime(
        structure: &Structure,
        nao: usize,
        total_electrons: usize,
        generic_spin_polarized: bool,
        settings: &ScfSettings,
        generic_coulomb: bool,
        interactions: bool,
        external_dispersion: bool,
        dense_exchange_owner: bool,
        webgpu_context: bool,
    ) -> Self {
        Self {
            periodic: structure.periodic,
            nao,
            total_electrons,
            requested_unpaired: structure.num_unpaired,
            generic_spin_polarized,
            temperature: settings.temperature,
            kdiis: settings.kdiis.enabled,
            auto_trah: settings.auto_trah.enabled,
            trah: settings.trah.enabled,
            translation_blocks: settings.execution.translation_blocks,
            external_field: settings.external_electric_field.is_some(),
            symmetrize_blocks: settings.symmetrize_blocks,
            macrocycle_traces: settings.collect_macrocycle_traces,
            level_shift: settings.level_shift.is_some(),
            initial_magnetic_moments: settings.initial_magnetic_moments.is_some(),
            progress_callback: settings.progress_callback.is_some(),
            generic_coulomb,
            interactions,
            external_dispersion,
            dense_exchange_owner,
            webgpu_context,
        }
    }
}

pub(super) fn validate_resident_scf_eligibility(input: ResidentScfEligibilityInput) -> Result<()> {
    if input.periodic != PeriodicBoundary::None {
        return Err(Error::InvalidInput(
            "resident g-xTB WebGPU SCF currently requires a finite structure".to_string(),
        ));
    }
    if input.nao == 0 || input.nao > RESIDENT_SCF_MAX_NAO {
        return Err(Error::InvalidInput(format!(
            "resident g-xTB WebGPU SCF requires 1..={RESIDENT_SCF_MAX_NAO} AOs, got {}",
            input.nao
        )));
    }
    if input.requested_unpaired != 0 || input.generic_spin_polarized {
        return Err(Error::InvalidInput(
            "resident g-xTB WebGPU SCF currently requires a restricted closed-shell state"
                .to_string(),
        ));
    }
    if input.total_electrons % 2 != 0 {
        return Err(Error::InvalidInput(format!(
            "resident g-xTB WebGPU SCF requires an even integer electron count, got {}",
            input.total_electrons
        )));
    }
    if !input.temperature.is_finite() || input.temperature.abs() > f64::EPSILON {
        return Err(Error::InvalidInput(format!(
            "resident g-xTB WebGPU SCF requires zero-temperature integer occupations, got {}",
            input.temperature
        )));
    }
    if input.kdiis || input.auto_trah || input.trah {
        return Err(Error::InvalidInput(
            "resident g-xTB WebGPU SCF is incompatible with host KDIIS/AutoTRAH/TRAH".to_string(),
        ));
    }
    if matches!(
        input.translation_blocks,
        ScfTranslationBlockPolicy::Enabled | ScfTranslationBlockPolicy::ForcedDiagnostic
    ) {
        return Err(Error::InvalidInput(
            "resident g-xTB WebGPU SCF does not support periodic translation-block solvers"
                .to_string(),
        ));
    }
    if input.external_field {
        return Err(Error::InvalidInput(
            "resident g-xTB WebGPU SCF does not yet support an external electric field".to_string(),
        ));
    }
    if input.symmetrize_blocks || input.macrocycle_traces {
        return Err(Error::InvalidInput(
            "resident g-xTB WebGPU SCF does not support host block projection or macrocycle traces"
                .to_string(),
        ));
    }
    if input.level_shift || input.initial_magnetic_moments || input.progress_callback {
        return Err(Error::InvalidInput(
            "resident g-xTB WebGPU SCF does not support host level shifting, initial spin seeds, or progress callbacks"
                .to_string(),
        ));
    }
    if input.generic_coulomb || input.interactions || input.external_dispersion {
        return Err(Error::InvalidInput(
            "resident g-xTB WebGPU SCF cannot embed host Coulomb, interaction-container, or external dispersion owners"
                .to_string(),
        ));
    }
    if !input.dense_exchange_owner {
        return Err(Error::InvalidInput(
            "resident g-xTB WebGPU SCF requires the released dense KFOCK owner".to_string(),
        ));
    }
    if !input.webgpu_context {
        return Err(Error::InvalidInput(
            "resident g-xTB WebGPU SCF requires a calculation-owned WebGPU context".to_string(),
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scf::types::ScfGxtbScfPolicy;

    fn eligible() -> ResidentScfEligibilityInput {
        ResidentScfEligibilityInput {
            periodic: PeriodicBoundary::None,
            nao: 66,
            total_electrons: 72,
            requested_unpaired: 0,
            generic_spin_polarized: false,
            temperature: 0.0,
            kdiis: false,
            auto_trah: false,
            trah: false,
            translation_blocks: ScfTranslationBlockPolicy::Automatic,
            external_field: false,
            symmetrize_blocks: false,
            macrocycle_traces: false,
            level_shift: false,
            initial_magnetic_moments: false,
            progress_callback: false,
            generic_coulomb: false,
            interactions: false,
            external_dispersion: false,
            dense_exchange_owner: true,
            webgpu_context: true,
        }
    }

    #[test]
    fn finite_restricted_integer_compact_request_is_eligible() {
        validate_resident_scf_eligibility(eligible()).expect("eligible resident request");
    }

    #[test]
    fn resident_request_rejects_each_unsupported_boundary() {
        let mutations: [fn(&mut ResidentScfEligibilityInput); 16] = [
            |x| x.periodic = PeriodicBoundary::Bulk,
            |x| x.nao = RESIDENT_SCF_MAX_NAO + 1,
            |x| x.total_electrons += 1,
            |x| x.requested_unpaired = 2,
            |x| x.temperature = 1.0e-6,
            |x| x.kdiis = true,
            |x| x.translation_blocks = ScfTranslationBlockPolicy::Enabled,
            |x| x.external_field = true,
            |x| x.level_shift = true,
            |x| x.initial_magnetic_moments = true,
            |x| x.progress_callback = true,
            |x| x.generic_coulomb = true,
            |x| x.interactions = true,
            |x| x.external_dispersion = true,
            |x| x.dense_exchange_owner = false,
            |x| x.webgpu_context = false,
        ];
        for mutate in mutations {
            let mut input = eligible();
            mutate(&mut input);
            assert!(validate_resident_scf_eligibility(input).is_err());
        }
    }

    #[test]
    fn resident_policy_is_not_aliased_to_another_pipeline() {
        let policy = ScfGxtbScfPolicy::WebGpuF32ResidentScfRequired;
        assert!(policy.uses_resident_scf());
        assert!(policy.uses_webgpu());
        assert!(!policy.uses_generation_pipeline());
        assert!(!policy.uses_fused_hybrid());
        assert!(!policy.uses_async_fock_overlap());
        assert!(!policy.uses_gpu_density_and_xmat());
        assert!(!policy.allows_cpu_fallback());
    }
}
