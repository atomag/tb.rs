use crate::error::{Error, Result};
use crate::scf::types::{ScfSettings, ScfTranslationBlockPolicy};
#[cfg(feature = "webgpu")]
use crate::xtb::gxtb;
use mctc::io::{PeriodicBoundary, Structure};

#[cfg(feature = "webgpu")]
use crate::basis::BasisSet;
#[cfg(feature = "webgpu")]
use crate::container::{ContainerCache, InteractionList};
#[cfg(feature = "webgpu")]
use crate::coulomb::multipole::MultipoleInputScratch;
#[cfg(feature = "webgpu")]
use crate::coulomb::EffectiveCoulomb;
#[cfg(feature = "webgpu")]
use crate::disp::D4Dispersion;
#[cfg(feature = "webgpu")]
use crate::scf::convergence::ConvergenceStatus;
#[cfg(feature = "webgpu")]
use crate::scf::dense_fock::DenseFockInput;
#[cfg(all(
    feature = "webgpu",
    feature = "runtime-diagnostics"
))]
use crate::scf::dense_fock::DenseFockStateGeneration;
#[cfg(feature = "webgpu")]
use crate::scf::f32_native::{GxtbKfockShellMetaF32, GxtbResidentScfExecutionInputF32};
#[cfg(feature = "webgpu")]
use crate::scf::info::ScfInfo;
#[cfg(feature = "webgpu")]
use crate::scf::model::ScfMethodInput;
#[cfg(feature = "webgpu")]
use crate::scf::problem::ScfProblem;
#[cfg(all(
    feature = "webgpu",
    feature = "runtime-diagnostics"
))]
use crate::scf::runtime::ScfScratch;
#[cfg(feature = "webgpu")]
use crate::scf::runtime::{GxtbSinglepointScfRuntime, RestartWavefunctionGuard};
#[cfg(feature = "webgpu")]
use crate::scf::types::{InitialGuess, ScfResult};
#[cfg(feature = "webgpu")]
use crate::spin::SpinPolarization;
#[cfg(feature = "webgpu")]
use crate::xtb::gxtb::exchange::GxtbKfockDirectPreparedF32;
#[cfg(all(
    feature = "webgpu",
    feature = "runtime-diagnostics"
))]
use crate::xtb::gxtb::scf::hooks::GxtbScfHooks;
#[cfg(feature = "webgpu")]
use crate::xtb::h0::CoreHamiltonian;
#[cfg(feature = "webgpu")]
use mctc::env::Real;
#[cfg(feature = "webgpu")]
use ndarray::{Array1, Array2};

/// Bound of the resident block-Jacobi eigensolver (u32 AO-square indexing).
pub(super) const RESIDENT_SCF_MAX_NAO: usize = 16384;

#[cfg(all(test, feature = "webgpu", not(target_arch = "wasm32")))]
#[path = "pbc_resident_tests.rs"]
mod pbc_resident_tests;

#[cfg(all(test, feature = "webgpu", not(target_arch = "wasm32")))]
#[path = "electric_field_tests.rs"]
mod electric_field_tests;

/// Complete ownership boundary for the device-resident g-xTB SCF executor.
///
/// The generic SCF state machine must never consume this policy. Keeping every
/// prepared-runtime dependency here lets later phases replace the temporary
/// boundary error with a single device-owned recurrence without re-entering
/// method hooks between macrocycles.
#[cfg(feature = "webgpu")]
pub(super) struct ResidentScfRunInput<'a> {
    pub(super) structure: &'a Structure,
    pub(super) target_electrons: usize,
    pub(super) basis: &'a BasisSet,
    pub(super) hamiltonian: &'a CoreHamiltonian,
    pub(super) coulomb: Option<&'a EffectiveCoulomb>,
    pub(super) spin_polarization: Option<&'a SpinPolarization>,
    pub(super) settings: &'a mut ScfSettings,
    pub(super) coordination_numbers: Option<&'a [Real]>,
    pub(super) geometry: Option<ScfProblem<'a>>,
    pub(super) runtime: &'a mut GxtbSinglepointScfRuntime,
    pub(super) interactions: Option<&'a InteractionList>,
    pub(super) dispersion: Option<&'a D4Dispersion>,
    pub(super) dcache: Option<&'a mut ContainerCache>,
    pub(super) icache: Option<&'a mut ContainerCache>,
}

#[cfg(feature = "webgpu")]
fn checked_f32_vec(values: impl IntoIterator<Item = Real>, label: &str) -> Result<Vec<f32>> {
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

#[cfg(feature = "webgpu")]
fn checked_u32_vec(values: impl IntoIterator<Item = usize>, label: &str) -> Result<Vec<u32>> {
    values
        .into_iter()
        .enumerate()
        .map(|(index, value)| {
            u32::try_from(value).map_err(|_| {
                Error::InvalidInput(format!("resident g-xTB {label}[{index}] exceeds u32"))
            })
        })
        .collect()
}

#[cfg(feature = "webgpu")]
fn array2_from_f32(values: &[f32], n: usize, label: &str) -> Result<Array2<Real>> {
    Array2::from_shape_vec((n, n), values.iter().copied().map(Real::from).collect())
        .map_err(|error| Error::InvalidInput(format!("reshape resident {label}: {error}")))
}

#[cfg(feature = "webgpu")]
fn density_from_f32(values: &[f32], n: usize, molecular: bool, label: &str) -> Result<Array2<Real>> {
    let mut matrix = array2_from_f32(values, n, label)?;
    // The molecular density kernel stores the same value in both orientations.
    if !molecular {
        crate::scf::f32_native::symmetrize_device_matrix(&mut matrix);
    }
    Ok(matrix)
}

#[cfg(feature = "webgpu")]
fn molecular_state(
    basis: &BasisSet,
    structure: &Structure,
    spin: crate::scf::spin::SpinOccupation,
    electrons: usize,
) -> Result<crate::electronic::ElectronicState> {
    use crate::xtb::gxtb::scf::webgpu::ATOMIC_REFERENCE;
    use crate::xtb::gxtb_xtb_param_data::{H0_REFERENCE_OCC, NSHELL};
    let n = basis.nao();
    let nat = structure.natoms;
    let channels = spin.nspin;
    if spin.nalpha > n || spin.nbeta > n || structure.elements.len() != nat
        || basis.nsh_at.len() != nat
    {
        return Err(Error::InvalidInput("invalid molecular occupation layout".into()));
    }
    let mut atoms = Vec::with_capacity(nat);
    let mut shells = Vec::with_capacity(basis.nsh);
    for (i, element) in structure.elements.iter().enumerate() {
        let z = usize::from(element.atomic_number()).wrapping_sub(1);
        if NSHELL.get(z) != Some(&basis.nsh_at[i]) {
            return Err(Error::InvalidInput("missing molecular shell references".into()));
        }
        atoms.push(ATOMIC_REFERENCE[z]);
        shells.extend_from_slice(&H0_REFERENCE_OCC[z][..NSHELL[z]]);
    }
    // These destinations receive the accepted state. The device owns the initial density.
    Ok(crate::electronic::ElectronicState::from_loaded_channels(
        basis, structure, 0.0, electrons as Real, spin.nuhf as Real, channels,
        vec![spin.nalpha as Real, spin.nbeta as Real], atoms, shells,
        vec![Array2::zeros((n, n)); channels], vec![Array2::zeros((n, n)); channels],
        vec![Array1::zeros(n); channels], vec![Array1::zeros(n); 2],
        vec![Array1::zeros(nat); channels], vec![Array1::zeros(basis.nsh); channels],
        vec![Array2::zeros((3, nat)); channels], vec![Array2::zeros((6, nat)); channels],
    ))
}

#[cfg(feature = "webgpu")]
fn magnetic_dipole_potential(records: &[[f32; 4]], atom: usize) -> &[f32; 4] {
    // AtomPotentialGpu stores six vectors per atom. The second holds the magnetic dipole.
    &records[atom * 6 + 1]
}

#[cfg(feature = "webgpu")]
fn resident_repulsion_charge_parameters(model: &crate::xtb::gxtb::Model) -> Result<Vec<[f32; 4]>> {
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
/// into one indirect-dispatch budget, and the accepted device energy, potential,
/// and electronic state are decoded by one terminal readback. Explicit parity
/// diagnostics may independently evaluate the CPU reference after acceptance.
#[cfg(feature = "webgpu")]
#[allow(clippy::too_many_lines)]
pub(super) fn run_gxtb_resident_scf(input: ResidentScfRunInput<'_>) -> Result<ScfResult> {
    let ResidentScfRunInput {
        structure,
        target_electrons,
        basis,
        hamiltonian,
        coulomb,
        spin_polarization,
        settings,
        coordination_numbers,
        geometry,
        runtime,
        interactions,
        dispersion,
        dcache,
        icache,
    } = input;
    let molecular = structure.periodic == PeriodicBoundary::None;
    if molecular && runtime.resident_restart && settings.restart_wfn.is_none() {
        return Err(Error::InvalidInput("molecular device restart requires its saved state metadata".into()));
    }
    if molecular && interactions.is_some() {
        return Err(Error::InvalidInput(
            "molecular resident SCF requires device contributions for installed interactions".into(),
        ));
    }
    if coulomb.is_some()
        || interactions.is_some_and(|terms| !terms.supports_quadratic_charge_for_scf(settings.include_stabilizers))
        || dispersion.is_some()
    {
        return Err(Error::InvalidInput(
            "resident g-xTB SCF received a host-only Coulomb, interaction, or external dispersion owner"
                .to_string(),
        ));
    }

    // Geometry preparation happens once before the resident recurrence.
    // The interaction matrix then joins the existing GPU TB2 quadratic;
    // no interaction callback or host transfer occurs inside an SCF cycle.
    let mut owned_interaction_cache = ContainerCache::new();
    let interaction_cache = icache.unwrap_or(&mut owned_interaction_cache);
    let (quadratic_charge_kernel, interaction_classical_energy) = if let Some(terms) = interactions {
        terms.update(structure, interaction_cache)?;
        let kernel = terms.quadratic_charge_kernel_for_scf(
            structure, interaction_cache, settings.include_stabilizers,
        )?.ok_or_else(|| Error::InvalidInput(
            "resident interaction lacks its declared quadratic charge kernel".into(),
        ))?;
        let classical = terms.get_engrad_nonsc(
            &crate::context::Context::default(), structure, interaction_cache, None, None,
        )?;
        (Some(kernel), classical)
    } else {
        (None, 0.0)
    };

    let max_cycles = settings.convergence.max_iter;
    let energy = settings.convergence.energy_tolerance;
    let density = settings.convergence.density_tolerance;
    let (energy_threshold, density_threshold) = if molecular {
        // Test the original binary64 default intervals before packing the controls.
        const ENERGY: std::ops::RangeInclusive<f64> = (1e-6 - f64::EPSILON)..=(1e-6 + f64::EPSILON);
        const DENSITY: std::ops::RangeInclusive<f64> = (1e-5 - f64::EPSILON)..=(1e-5 + f64::EPSILON);
        (
            if ENERGY.contains(&energy) { super::GXTB_DEFAULT_ENERGY_CONVERGENCE } else { energy },
            if DENSITY.contains(&density) { super::GXTB_DEFAULT_DENSITY_CONVERGENCE } else { density },
        )
    } else {
        <super::GxtbIterationPolicy as super::ScfIterationPolicy>::convergence_thresholds(energy, density)
    };
    let initial_guess = settings.initial_guess.clone();
    let eigensolver = settings.eigensolver;
    let force_stationarity = settings.build_xmat;
    let collect_info = settings.collect_info;
    let include_stabilizers = settings.include_stabilizers;
    let parity_diagnostics = diagnostic_env_var_os!("TB_DEBUG_RESIDENT_PARITY").is_some();
    let materialize_host_state = !runtime.defer_resident_state || collect_info || parity_diagnostics;
    let restart_device_state = runtime.resident_restart;
    let restart_spectral_basis = restart_device_state || settings.restart_wfn.is_some()
        || matches!(&initial_guess, InitialGuess::Restart { .. });

    let basis_layout = basis.layout();
    debug_assert!(basis_layout.is_consistent());
    let n = basis_layout.nao;
    let nat = structure.natoms;

    let GxtbSinglepointScfRuntime {
        aes,
        shell_tb_runtime,
        spin_polarization: gxtb_spin,
        dispersion: prepared_dispersion,
        dispersion_cache,
        resident_d4,
        pre_scf_components,
        model,
        model_cache,
        dense_fock,
        resident_state_pending,
        resident_atom_energies,
        #[cfg(feature = "webgpu")]
        webgpu,
        ..
    } = runtime;
    let has_moments = settings
        .initial_magnetic_moments
        .as_deref()
        .is_some_and(|moments| moments.iter().any(|&m| m < -1.0e-14 || m > 1.0e-14));
    let spin = super::validate_spin_occupation_model(
        structure,
        target_electrons,
        spin_polarization.is_some() || has_moments || molecular && (
            structure.num_unpaired != 0 || target_electrons % 2 != 0
                || settings.restart_wfn.as_ref().is_some_and(|w| w.nspin == 2)
        ),
    )?;
    if !molecular && aes.term_weights() != aes.fock_term_weights() {
        return Err(Error::InvalidInput(
            "resident AES energy requires matching energy and potential rank weights".into(),
        ));
    }
    let context = webgpu.as_ref().ok_or_else(|| {
        Error::InvalidInput(
            "resident g-xTB SCF requires a calculation-owned WebGPU context".to_string(),
        )
    })?;
    let prepared = pre_scf_components.as_deref().ok_or_else(|| {
        Error::InvalidInput("resident SCF requires the prepared one-electron model".into())
    })?;
    let one = prepared.device_one_electron.as_ref().ok_or_else(|| {
        Error::InvalidInput("resident SCF requires the device-prepared Hamiltonian".into())
    })?;
    let host_geometry_storage = if (collect_info || parity_diagnostics) && geometry.is_none() {
        let (h0, integrals) = context.materialize_gxtb_one_electron(basis, one)?;
        let sparse = crate::electronic::integrals::SparseIntegralKernelCache::from_integrals(&integrals);
        let projection = crate::electronic::integrals::MullikenProjectionCache::from_basis(basis, basis.nsh, nat);
        Some((h0, integrals, sparse, projection))
    } else {
        None
    };
    let host_geometry = geometry.or_else(|| host_geometry_storage.as_ref().map(|(h0, integrals, sparse, projection)| {
        crate::scf::problem::ScfProblem {
            integrals,
            h0_matrix: &h0.hamiltonian,
            sparse_kernel_cache: sparse,
            mulliken_projection_cache: projection,
        }
    }));
    let reused_restart = settings.restart_wfn.is_some();
    let mut molecular_seed = None;
    let mut initial_wfn = if let Some(restart_wfn) = settings.restart_wfn.take() {
        restart_wfn
    } else {
        match &initial_guess {
            InitialGuess::Zero | InitialGuess::Sad | InitialGuess::Eeq if molecular => {
                molecular_seed = Some(crate::scf::f32_native::MolecularSeed {
                    one,
                    eeqbc: !matches!(&initial_guess, InitialGuess::Zero),
                    moments: if spin.nspin == 2 {
                        settings.initial_magnetic_moments.as_deref()
                    } else {
                        None
                    },
                });
                molecular_state(basis, structure, spin, target_electrons)?
            }
            InitialGuess::Zero => {
                super::initial_guess_zero(hamiltonian, basis, structure, spin, target_electrons)?
            }
            InitialGuess::Sad => {
                <super::GxtbIterationPolicy as super::ScfIterationPolicy>::initial_sad(
                    hamiltonian,
                    basis,
                    structure,
                    spin,
                    target_electrons,
                    Some(prepared.state.eeqbc_charges()),
                )?
            }
            InitialGuess::Eeq => {
                super::initial_guess_gxtb_eeqbc_seed(
                    hamiltonian,
                    basis,
                    structure,
                    spin,
                    target_electrons,
                    prepared.state.eeqbc_charges(),
                )?
            }
            // CEH is a separate calculation requested explicitly by the caller.
            // No default guess or device restart enters this branch.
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
    if molecular_seed.is_none()
        && super::should_apply_initial_magnetic_moment_seed(reused_restart, &initial_guess)
    {
        if let Some(moments) = settings.initial_magnetic_moments.as_deref() {
            super::apply_atom_resolved_initial_magnetic_moments(&mut initial_wfn, basis, moments)?;
        }
    }
    let mut wfn = RestartWavefunctionGuard::new(&mut settings.restart_wfn, initial_wfn);
    if molecular {
        if wfn.nspin != spin.nspin || wfn.density.len() != spin.nspin {
            return Err(Error::InvalidInput("molecular restart spin channels do not match the SCF request".into()));
        }
        wfn.nuhf = spin.nuhf as Real;
    } else {
        wfn.set_fractional_electron_occupation(super::reference_electron_occupation(hamiltonian, basis, structure));
    }

    let mut owned_dcache =
        (dcache.is_none() && dispersion_cache.is_none() && prepared_dispersion.is_some())
            .then(ContainerCache::new);
    let mut dcache = dcache
        .or_else(|| dispersion_cache.as_mut())
        .or_else(|| owned_dcache.as_mut());
    let dispersion_ref = prepared_dispersion.as_ref();

    let kfock_prepared = if molecular {
        GxtbKfockDirectPreparedF32::molecular(structure, basis)?
    } else {
        let contribution = dense_fock.as_deref_mut().ok_or_else(|| {
            Error::InvalidInput("resident g-xTB SCF requires the released dense KFOCK owner".into())
        })?;
        let owner = contribution
            .as_any_mut()
            .downcast_mut::<gxtb::exchange::Fock>()
            .ok_or_else(|| {
                Error::InvalidInput(
                    "resident g-xTB SCF requires the released g-xTB dense-exchange owner"
                        .to_string(),
                )
            })?;
        owner.prepare_resident_webgpu_metadata_f32(structure, basis)?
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

    let ao_to_atom = checked_u32_vec(basis_layout.ao_to_atom.iter().copied(), "AO-to-atom")?;
    let bulk_ao_to_shell;
    let ao_to_shell = if molecular {
        &kfock_prepared.resident_ao_shell
    } else {
        bulk_ao_to_shell = checked_u32_vec(basis_layout.ao_to_shell.iter().copied(), "AO-to-shell")?;
        &bulk_ao_to_shell
    };
    let reference_shell = checked_f32_vec(wfn.n0sh.iter().copied(), "shell reference")?;
    let reference_atom = checked_f32_vec(wfn.n0at.iter().copied(), "atom reference")?;

    let method = ScfMethodInput { structure, basis, wavefunction: &wfn };
    if molecular {
        gxtb::scf::webgpu::ensure_finite_potential_resident(
            context, method, one, quadratic_charge_kernel.as_ref(),
        )?;
    } else {
        gxtb::scf::webgpu::ensure_potential_resident_with_quadratic(
            context, aes, shell_tb_runtime, gxtb_spin, method, Some(one), quadratic_charge_kernel.as_ref(),
        )?;
    }
    let device_seed = restart_device_state || molecular_seed.is_some();
    let initial_density = if device_seed {
        Vec::new()
    } else {
        checked_f32_vec(wfn.density[0].iter().copied(), "initial density")?
    };
    let initial_density_beta = if device_seed || spin.nspin < 2 {
        Vec::new()
    } else {
        checked_f32_vec(wfn.density[1].iter().copied(), "initial beta density")?
    };
    let initial_populations = if device_seed {
        None
    } else {
        let mut multipole_input = MultipoleInputScratch::default();
        let multipoles_charge = multipole_input.prepare(&wfn, nat, 0)?;
        let charge_dipoles = multipoles_charge.dipoles.to_owned();
        let charge_quadrupoles = multipoles_charge.quadrupoles_fortran.to_owned();
        let (magnet_dipoles, magnet_quadrupoles) = if spin.nspin == 2 {
            let multipoles_magnet = multipole_input.prepare(&wfn, nat, 1)?;
            (
                Some(multipoles_magnet.dipoles.to_owned()),
                Some(multipoles_magnet.quadrupoles_fortran.to_owned()),
            )
        } else {
            (None, None)
        };
        Some(crate::scf::f32_native::GxtbMullikenStateF32 {
            shell: (0..basis.nsh)
                .map(|sh| {
                    [
                        wfn.qsh[0][sh] as f32,
                        if spin.nspin == 2 {
                            wfn.qsh[1][sh] as f32
                        } else {
                            0.0
                        },
                    ]
                })
                .collect(),
            atom: (0..nat)
                .map(|at| {
                    [
                        wfn.qat[0][at] as f32,
                        if spin.nspin == 2 {
                            wfn.qat[1][at] as f32
                        } else {
                            0.0
                        },
                    ]
                })
                .collect(),
            dipole: (0..nat)
                .map(|atom| {
                    [
                        std::array::from_fn(|axis| charge_dipoles[[axis, atom]] as f32),
                        if let Some(mag) = magnet_dipoles.as_ref() {
                            std::array::from_fn(|axis| mag[[axis, atom]] as f32)
                        } else {
                            [0.0; 3]
                        },
                    ]
                })
                .collect(),
            quadrupole: (0..nat)
                .map(|atom| {
                    [
                        std::array::from_fn(|axis| charge_quadrupoles[[axis, atom]] as f32),
                        if let Some(mag) = magnet_quadrupoles.as_ref() {
                            std::array::from_fn(|axis| mag[[axis, atom]] as f32)
                        } else {
                            [0.0; 6]
                        },
                    ]
                })
                .collect(),
        })
    };
    if !context.gxtb_scf_fock_resident_matches(0, n, spin.nspin, basis_layout.nshell, nat) {
        context.prepare_gxtb_scf_fock_from_buffers_f32(
            one.clone(), &ao_to_atom, ao_to_shell, 0, spin.nspin, basis_layout.nshell, nat,
        )?;
    }

    let repulsion_charge_parameters = resident_repulsion_charge_parameters(model)?;
    // Geometry preparation selects the device and upgrades energy-only plans for forces.
    let d4_prepared = resident_d4.as_ref().ok_or_else(|| {
        Error::InvalidInput("resident SCF requires a prepared revD4 plan".into())
    })?;
    if force_stationarity && matches!(d4_prepared,
        crate::scf::f32_native::ScfDispersion::Finite { derivatives: None, .. })
    {
        return Err(Error::InvalidInput("missing resident revD4 derivatives".into()));
    }
    let electron_counts = if spin.nspin == 2 || molecular {
        [spin.nalpha as f32, spin.nbeta as f32]
    } else {
        [0.5 * target_electrons as f32; 2]
    };

    let external_field = if let Some(field) = settings.external_electric_field {
        // The conserved charge follows the integer occupation used by this solve.
        let neutral = gxtb::scf::webgpu::molecular_valence(structure)?;
        let charge = neutral as i64 - target_electrons as i64;
        Some(GxtbResidentScfExecutionInputF32::pack_field(field, charge))
    } else {
        None
    };
    let resident = context.run_gxtb_resident_scf_f32(GxtbResidentScfExecutionInputF32 {
        progress_callback: settings.progress_callback.as_ref(),
        external_field,
        nspin: spin.nspin,
        initial_density: &initial_density,
        initial_density_beta: &initial_density_beta,
        materialize_host_state,
        atomwise: resident_atom_energies.take().is_some(),
        restart_device_state,
        restart_spectral_basis,
        initial_populations: initial_populations.as_ref(),
        molecular_seed,
        force_stationarity,
        electron_counts,
        // Cold-cycle budget; warm cycles use a short budget and stop at a
        // fraction of the DIIS residual. Periodic band degeneracies keep 16.
        max_jacobi_sweeps: if structure.periodic == PeriodicBoundary::Bulk {
            16
        } else {
            crate::scf::f32_native::resident_block_jacobi_sweep_budget(n)
        },
        jacobi_tolerance: 1.0e-6,
        mulliken: crate::scf::f32_native::GxtbMullikenReferenceF32 {
            ao_to_shell,
            ao_to_atom: &ao_to_atom,
            reference_shell: &reference_shell,
            reference_atom: &reference_atom,
        },
        shell_meta: &shell_meta,
        atom_count: nat,
        max_local_shells: kfock_prepared.max_local_shells,
        kfock_pair_base_sp: &kfock_prepared.resident_pair_base_sp,
        kfock_pair_prefactor: &kfock_prepared.resident_pair_prefactor,
        kfock_ao_shell: &kfock_prepared.resident_ao_shell,
        kfock_ao_coefficients: &kfock_prepared.resident_ao_coefficients,
        kfock_charge_derivative: &kfock_prepared.charge_derivative,
        kfock_rotational_derivative: &kfock_prepared.rotational_derivative,
        max_cycles,
        energy_threshold: energy_threshold as f32,
        density_threshold: density_threshold as f32,
        repulsion_model: model,
        pre_scf: prepared,
        repulsion_charge_parameters: &repulsion_charge_parameters,
        d4: d4_prepared,
    })?;

    if materialize_host_state {
        wfn.coeff[0] = array2_from_f32(&resident.coefficients, n, "coefficient matrix")?;
        wfn.density[0] = density_from_f32(&resident.density, n, molecular, "density matrix")?;
        if spin.nspin == 2 {
            wfn.coeff[1] = array2_from_f32(&resident.coefficients_beta, n, "beta coefficient matrix")?;
            wfn.density[1] = density_from_f32(&resident.density_beta, n, molecular, "beta density matrix")?;
        }
    }
    // Decode the common potential word from the first atom's unused quadrupole lanes.
    // F = H - V S gives the opposite sign for the orbital energies.
    let offset = if settings.external_electric_field.is_some() {
        let [_, _, hi, lo] = resident.atom_potential[5];
        Real::from(hi) + Real::from(lo)
    } else {
        0.0
    };
    let orbital = |&value: &f32| Real::from(value) - offset;
    wfn.emo[0] = Array1::from_iter(resident.orbital_energies.iter().map(orbital));
    if spin.nspin == 2 && !resident.orbital_energies_beta.is_empty() {
        wfn.emo[1] = Array1::from_iter(resident.orbital_energies_beta.iter().map(orbital));
    }
    wfn.focc[0] = Array1::from_iter(resident.alpha_occupations.iter().copied().map(Real::from));
    wfn.focc[1] = Array1::from_iter(resident.beta_occupations.iter().copied().map(Real::from));
    wfn.nel = vec![spin.nalpha as Real, spin.nbeta as Real];
    // Device derivatives own W. Discard stale matrices from an external restart.
    for channel in &mut wfn.xmat {
        *channel = Array2::default((0, 0));
    }
    // The device populations and potential have the same accepted density
    // generation. Preserve the tblite vat/vsh and Fortran multipole layout.
    let mut final_potential = crate::scf::potential::ScfPotentialScratch::new(structure, basis, spin.nspin);
    for shell in 0..basis.nsh {
        wfn.qsh[0][shell] = Real::from(resident.mulliken.shell[shell][0]);
        final_potential.vsh[[shell, 0]] = Real::from(resident.shell_potential[shell][0]) + offset;
        if spin.nspin == 2 {
            wfn.qsh[1][shell] = Real::from(resident.mulliken.shell[shell][1]);
            final_potential.vsh[[shell, 1]] = Real::from(resident.shell_potential[shell][1]);
        }
    }
    for atom in 0..nat {
        wfn.qat[0][atom] = Real::from(resident.mulliken.atom[atom][0]);
        final_potential.vat[[atom, 0]] = Real::from(resident.atom_scalar_potential[atom]) + offset;
        if spin.nspin == 2 {
            wfn.qat[1][atom] = Real::from(resident.mulliken.atom[atom][1]);
            final_potential.vat[[atom, 1]] = 0.0;
        }
        for axis in 0..3 {
            wfn.dpat[0][[axis, atom]] = Real::from(resident.mulliken.dipole[atom][0][axis]);
            final_potential.vdp[[axis, atom, 0]] = Real::from(resident.atom_potential[atom * 6][axis]);
            if spin.nspin == 2 {
                wfn.dpat[1][[axis, atom]] = Real::from(resident.mulliken.dipole[atom][1][axis]);
                final_potential.vdp[[axis, atom, 1]] =
                    Real::from(magnetic_dipole_potential(&resident.atom_potential, atom)[axis]);
            }
        }
        for axis in 0..6 {
            wfn.qpat[0][[axis, atom]] = Real::from(resident.mulliken.quadrupole[atom][0][axis]);
            final_potential.vqp[[axis, atom, 0]] =
                Real::from(resident.atom_potential[atom * 6 + 2 + axis / 4][axis % 4]);
            if spin.nspin == 2 {
                wfn.qpat[1][[axis, atom]] = Real::from(resident.mulliken.quadrupole[atom][1][axis]);
                final_potential.vqp[[axis, atom, 1]] =
                    Real::from(resident.atom_potential[atom * 6 + 4 + axis / 4][axis % 4]);
            }
        }
    }
    // The resident shell buffer is already prepared for Fock assembly: it
    // includes the atomic scalar field, including GQ from the lifted kernel.
    // Host finalization copies this vsh directly into vao for Pulay/q-vSZP;
    // preserve it and restore GQ only in the separate atomic channel.
    if let Some(kernel) = quadratic_charge_kernel.as_ref() {
        let solvent_potential = kernel.dot(&wfn.qat[0]);
        for (atom, &value) in solvent_potential.iter().enumerate() {
            final_potential.vat[[atom, 0]] += value;
        }
    }
    let energy = resident.device_energy;

    #[cfg(feature = "runtime-diagnostics")]
    if parity_diagnostics {
        // Only the explicit CPU comparison owns a host molecular model.
        // Its geometry and caches cannot become inputs to a later device restart.
        let mut reference_state = super::PreparedSinglepointScfState::default();
        let reference_h0;
        let (hamiltonian, aes, shell_tb_runtime, gxtb_spin, model, model_cache, dense_fock,
            pre_scf_components, coordination_numbers) = if molecular {
            let components = std::sync::Arc::new(
                model.prepare_runtime_pre_scf_components_with_gxtb_defaults_for_capability(
                    structure, structure.total_charge, gxtb::ResponseLevel::Energy,
                )?,
            );
            let reference_basis = &components.acp_basis;
            reference_h0 = CoreHamiltonian::new_gxtb(structure, reference_basis)?;
            reference_state.set_cn(Some(components.state.coordination_numbers().internal().to_vec()));
            reference_state.set_gxtb_pre_scf_components(Some(components.clone()));
            reference_state.prepare_with_dispersion(
                structure, reference_basis, &reference_h0, coulomb, || None,
            )?;
            let view = reference_state.runtime_view_mut()?;
            let super::PreparedMethodScfRuntimeMut::Gxtb(host) = view.method else {
                return Err(Error::InvalidInput("missing molecular comparison model".into()));
            };
            if let (Some(d4), Some(cache)) = (dispersion_ref, dcache.as_deref_mut()) {
                d4.update(structure, cache)?;
            }
            (&reference_h0, &mut host.aes, &mut host.shell_tb_runtime,
             &mut host.spin_polarization, &mut host.model, &mut host.model_cache, &mut host.dense_fock,
             &mut host.pre_scf_components, view.cn)
        } else {
            (hamiltonian, aes, shell_tb_runtime, gxtb_spin, model, model_cache, dense_fock,
             pre_scf_components, coordination_numbers)
        };
        let prepared = pre_scf_components.as_deref()
            .ok_or_else(|| Error::InvalidInput("missing diagnostic geometry".into()))?;
        let basis = &prepared.acp_basis;
        let geometry = host_geometry.expect("requested resident diagnostic geometry");
        let integrals = geometry.integrals;
        let overlap = &integrals.overlap;
        let h0_matrix = geometry.h0_matrix;
        #[cfg(test)]
        if std::env::var_os("CTB_TEST_RETURNED_CONTRACT").is_some() {
            let raw = Array2::from_shape_vec((n,n), resident.next_raw_fock.iter()
                .copied().map(f64::from).collect()).unwrap();
            let mixed = Array2::from_shape_vec((n,n), resident.mixed_fock.iter()
                .copied().map(f64::from).collect()).unwrap();
            let rms = ((&raw-&mixed).iter().map(|v|v*v).sum::<f64>() / (n*n) as f64).sqrt();
            let fc = raw.dot(&wfn.coeff[0]);
            let sc = overlap.dot(&wfn.coeff[0]);
            let h = wfn.coeff[0].t().dot(&fc);
            let nocc = target_electrons / 2;
            let mut ov = 0.0_f64;
            let mut ao = 0.0_f64;
            for i in 0..n { for j in 0..n {
                if (i<nocc)!=(j<nocc) { ov=ov.max(h[[i,j]].abs()); }
                ao=ao.max((fc[[i,j]]-sc[[i,j]]*f64::from(resident.orbital_energies[j])).abs());
            }}
            eprintln!("RETURNED_CONTRACT {}", serde_json::json!({
                "n":n, "periodic":structure.periodic==PeriodicBoundary::Bulk,
                "converged":resident.converged, "cycles":resident.cycles,
                "requested_rms":density_threshold, "reported_historical_rms":resident.density_rmsd,
                "physical_f_minus_last_m_rms":rms, "physical_ov_max":ov,
                "physical_ao_residual_max":ao, "energy":resident.total_energy
            }));
        }
        let same_charge_tb = shell_tb_runtime.energy(basis, &wfn)?;
        eprintln!("RESIDENT_SHELL_TB_SAME_CHARGE first={:.12} second={:.12} third={:.12} fourth={:.12} total={:.12}",
            same_charge_tb.first_order_onsite + same_charge_tb.first_order_offsite,
            same_charge_tb.second_order, same_charge_tb.third_order,
            same_charge_tb.fourth_order, same_charge_tb.total);
    let mut wfn = (*wfn).clone();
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
            interactions,
            include_stabilizers,
            dispersion_ref,
            None,
            dcache.as_deref_mut(),
            Some(&mut *interaction_cache),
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
            interactions,
            include_stabilizers,
            0.0,
            dispersion_ref,
            dcache.as_deref_mut(),
            Some(&mut *interaction_cache),
            &mut final_scratch.multipole_input,
            None,
            None,
            e_dense_fock,
        )?
    };
        let mut hooks = GxtbScfHooks::new(aes, shell_tb_runtime, gxtb_spin,
            pre_scf_components.as_deref(), model, model_cache,);
        let mut reference = super::build_raw_focks_for_wavefunction_with_method_hooks(
            super::BaseFockLayout::Symmetric,
            &wfn, hamiltonian, false, true, structure, basis, h0_matrix, overlap, integrals,
            &geometry.sparse_kernel_cache, coulomb, None, None, &mut hooks,
            coordination_numbers, None, None, interactions, include_stabilizers,
            dispersion_ref, None, dcache.as_deref_mut(), Some(&mut *interaction_cache),
        )?;
        drop(hooks);
        let reference_base = reference.focks[0].clone();
        super::add_dense_fock_contribution_to_channels(
            dense_fock.as_deref_mut().expect("validated resident exchange owner"),
            structure, basis, overlap, &wfn.density, 1,
            wfn.qsh.first().map(|charges| charges.view()), Some(final_generation),
            &mut reference.focks,
        )?;
        let mut fock_error = 0.0_f64;
        let mut fock_location = (0, 0);
        for row in 0..n { for col in row..n {
            let difference = (reference.focks[0][[row,col]]-f64::from(resident.next_raw_fock[row*n+col])).abs();
            if difference > fock_error { fock_error = difference; fock_location = (row,col); }
        }}
        let mut base_error = 0.0_f64;
        let mut exchange_error = 0.0_f64;
        for row in 0..n { for col in row..n {
            let gpu_base = f64::from(resident.diagnostic_base_fock[row*n+col]);
            base_error = base_error.max((reference_base[[row,col]]-gpu_base).abs());
            exchange_error = exchange_error.max((reference.focks[0][[row,col]]-reference_base[[row,col]]
                -f64::from(resident.next_raw_fock[row*n+col])+gpu_base).abs());
        }}
        for shell in 0..basis.nsh {
            let atom = basis_layout.ao_to_atom[basis.iao_sh[shell]];
            let host = final_scratch.scc_potential.vsh[[shell,0]];
            let gpu = f64::from(resident.shell_potential[shell][0]) + offset;
            if (host-gpu).abs() > 1.0e-5 {
                eprintln!("RESIDENT_SHELL shell={shell} atom={atom} cpu={host:.10} gpu={gpu:.10} diff={:.7e} exchange_response={:.7e}",host-gpu,resident.exchange_scalar_response[shell]);
            }
        }
        let mut dipole_error = 0.0_f64;
        let mut quadrupole_error = 0.0_f64;
        for atom in 0..nat {
            for axis in 0..3 {
                dipole_error = dipole_error.max((final_scratch.scc_potential.vdp[[axis,atom,0]]
                    -f64::from(resident.atom_potential[atom*6][axis])).abs());
            }
            for axis in 0..6 {
                quadrupole_error = quadrupole_error.max((final_scratch.scc_potential.vqp[[axis,atom,0]]
                    -f64::from(resident.atom_potential[atom*6+2+axis/4][axis%4])).abs());
            }
        }
        eprintln!("RESIDENT_COMPONENT base_max={base_error:e} exchange_max={exchange_error:e} dipole_potential_max={dipole_error:e} quadrupole_potential_max={quadrupole_error:e} extra_energy={:?}",resident.diagnostic_energy_terms);
        let response = aes.dipole_response_scales();
        let shell_charge = resident.mulliken.shell.iter().map(|state| state[0]).collect::<Vec<_>>();
        let atomic_charge = resident.mulliken.atom.iter().map(|state| state[0]).collect::<Vec<_>>();
        let aes_atoms = (0..nat).map(|atom| crate::scf::f32_native::GxtbAesAtomF32 {
            charge: resident.mulliken.atom[atom][0],
            dipole: resident.mulliken.dipole[atom][0],
            quadrupole: resident.mulliken.quadrupole[atom][0],
            dipole_response: response[atom] as f32,
        }).collect::<Vec<_>>();
        let potential_bundle = context.gxtb_potential_resident_f32(
            &shell_charge, &atomic_charge, None, &aes_atoms,
        )?;
        let host_shell_tb = shell_tb_runtime.energy(basis, &wfn)?;
        let shell_to_atom_f32 = checked_u32_vec(basis.sh2at.iter().copied(), "diagnostic shell-to-atom")?;
        let onsite_f32 = shell_tb_runtime.first_order().onsite_chemical_potential()
            .iter().map(|&value| value as f32).collect::<Vec<_>>();
        let offsite_f32 = shell_tb_runtime.retained_first_order_offsite_potential(basis)?
            .iter().map(|&value| value as f32).collect::<Vec<_>>();
        let native_tb1 = crate::scf::f32_native::gxtb_first_order_energy_potential_f32(
            &shell_charge, &atomic_charge, &shell_to_atom_f32, &onsite_f32, &offsite_f32,
            crate::scf::f32_native::GxtbFirstOrderSwitchF32::default(),
        )?;
        let second_base = shell_tb_runtime.second_order_cache().amat();
        let second_kernel_f32 = (0..basis.nsh).flat_map(|row| {
            let second_base = &second_base;
            let quadratic = quadratic_charge_kernel.as_ref();
            (0..basis.nsh).map(move |col| {
                let solvent = quadratic.map_or(0.0, |g| g[[basis.sh2at[row], basis.sh2at[col]]]);
                (second_base[[row, col]] + solvent) as f32
            })
        }).collect::<Vec<_>>();
        let solvent_energy = quadratic_charge_kernel.as_ref()
            .map_or(0.0, |g| 0.5 * wfn.qat[0].dot(&g.dot(&wfn.qat[0])));
        let native_tb2 = crate::scf::f32_native::gxtb_second_order_energy_potential_f32(
            &shell_charge, &second_kernel_f32,
        )?;
        let sum_shell = |values: &[[f32; 2]]| values.iter()
            .map(|value| f64::from(value[0])).sum::<f64>();
        let tb1_energy = sum_shell(&potential_bundle.tb1_shell);
        let tb2_energy = sum_shell(&potential_bundle.tb2);
        let tb3_energy = potential_bundle.tb3.as_deref().map(sum_shell).unwrap_or(0.0);
        let tb4_energy = sum_shell(&potential_bundle.tb4);
        let mut aes_contract = 0.0_f64;
        for atom in 0..nat {
            aes_contract += f64::from(aes_atoms[atom].charge)
                * f64::from(potential_bundle.aes.atom_scalar[atom]);
            for axis in 0..3 {
                aes_contract += f64::from(aes_atoms[atom].dipole[axis])
                    * f64::from(potential_bundle.aes.atom_dipole[atom][axis]);
            }
            for (fortran, native) in [0, 1, 3, 2, 4, 5].into_iter().enumerate() {
                aes_contract += f64::from(aes_atoms[atom].quadrupole[fortran])
                    * f64::from(potential_bundle.aes.atom_quadrupole[atom][native]);
            }
        }
        eprintln!("RESIDENT_POTENTIAL_ENERGY tb1={tb1_energy:.12} tb2={tb2_energy:.12} tb3={tb3_energy:.12} tb4={tb4_energy:.12} aes={:.12}", 0.5 * aes_contract);
        eprintln!("RESIDENT_SHELL_TB_REFERENCE onsite={:.12} offsite={:.12} second={:.12} third={:.12} fourth={:.12} total={:.12}",
            host_shell_tb.first_order_onsite, host_shell_tb.first_order_offsite,
            host_shell_tb.second_order, host_shell_tb.third_order,
            host_shell_tb.fourth_order, host_shell_tb.total);
        eprintln!("RESIDENT_SHELL_TB_NATIVE_F32 first={:.12} second_with_solvent={:.12} cpu_solvent={solvent_energy:.12}",
            native_tb1.energy, native_tb2.energy);
        // scf/hooks.rs::gxtb_energy already includes charge-dependent repulsion.
        // The classical resident graph adds only atomic increments and D4 ATM.
        let host_atm = if let Some(dispersion) = dispersion_ref {
            let mut cache = ContainerCache::new();
            dispersion.update(structure, &mut cache)?;
            dispersion.non_scf_energy(structure, &mut cache)?
        } else {
            0.0
        };
        let host_classical = prepared.atomic_increment_energy + host_atm + interaction_classical_energy;
        let mut host_h0 = 0.0;
        for row in 0..n { for col in 0..n {
            host_h0 += wfn.density[0][[row, col]] * h0_matrix[[col, row]];
        }}
        let terms: Vec<f64> = resident.diagnostic_energy_terms.iter()
            .map(|pair| f64::from(pair[0]) + f64::from(pair[1])).collect();
        let device_h0 = resident.device_energy - terms.iter().sum::<f64>();
        eprintln!("RESIDENT_ENERGY_TERMS cpu_h0={host_h0:.12} device_h0={device_h0:.12} cpu_interaction={:.12} device_terms={terms:?}", energy - host_h0);
        eprintln!(
            "RESIDENT_ENERGY cpu_scf={energy:.12} device_scf={:.12} cpu_classical={host_classical:.12} device_classical={:.12} cpu_total={:.12} device_total={:.12}",
            resident.device_energy, resident.classical_energy + interaction_classical_energy,
            energy + host_classical, resident.total_energy + interaction_classical_energy,
        );
        let shell_error = wfn.qsh[0].iter().zip(&resident.mulliken.shell)
            .map(|(&q,g)| (q-f64::from(g[0])).abs()).fold(0.0_f64,f64::max);
        let atom_error = wfn.qat[0].iter().zip(&resident.mulliken.atom)
            .map(|(&q,g)| (q-f64::from(g[0])).abs()).fold(0.0_f64,f64::max);
        let mut electrons = 0.0;
        for row in 0..n { for col in 0..n { electrons += wfn.density[0][[row,col]]*overlap[[col,row]]; }}
        if !wfn.coeff[0].iter().chain(wfn.emo[0].iter()).chain(wfn.density[0].iter())
            .all(|value| value.is_finite())
        {
            return Err(Error::Numerical("resident parity state is non-finite".into()));
        }
        let sc_full = overlap.dot(&wfn.coeff[0]);
        let metric_full = wfn.coeff[0].t().dot(&sc_full);
        if !sc_full.iter().chain(metric_full.iter()).all(|value| value.is_finite()) {
            return Err(Error::Numerical("resident parity metric is non-finite".into()));
        }
        let mut full_metric_error = 0.0_f64;
        for row in 0..n { for col in 0..n {
            full_metric_error = full_metric_error.max(
                (metric_full[[row, col]] - if row == col { 1.0 } else { 0.0 }).abs(),
            );
        }}
        let mut symmetric_reference_fock = Array2::zeros((n, n));
        for row in 0..n { for col in row..n {
            let value = reference.focks[0][[row, col]];
            symmetric_reference_fock[[row, col]] = value;
            symmetric_reference_fock[[col, row]] = value;
        }}
        let fc_full = symmetric_reference_fock.dot(&wfn.coeff[0]);
        // Diagnose stationarity separately from eigenvalue and orbital gauge drift.
        // Occupied/virtual coupling changes P; rotations within either block do not.
        let raw_mo = wfn.coeff[0].t().dot(&fc_full);
        let nocc = target_electrons / 2;
        let mut ov_max = 0.0_f64;
        let mut within_max = 0.0_f64;
        let mut eigenvalue_drift = 0.0_f64;
        let mut rayleigh_residual = 0.0_f64;
        for col in 0..n {
            let rayleigh = raw_mo[[col, col]] / metric_full[[col, col]];
            eigenvalue_drift = eigenvalue_drift.max((rayleigh - wfn.emo[0][col]).abs());
            for row in 0..n {
                rayleigh_residual = rayleigh_residual.max((fc_full[[row, col]] - rayleigh * sc_full[[row, col]]).abs());
                if row != col {
                    if (row < nocc) != (col < nocc) { ov_max = ov_max.max(raw_mo[[row, col]].abs()); }
                    else { within_max = within_max.max(raw_mo[[row, col]].abs()); }
                }
            }
        }
        eprintln!("RESIDENT_STATIONARITY n={n} ov_max={ov_max:e} within_max={within_max:e} eigenvalue_drift={eigenvalue_drift:e} rayleigh_residual={rayleigh_residual:e}");
        let mixed_full = ndarray::ArrayView2::from_shape((n, n), &resident.mixed_fock)
            .map_err(|error| Error::InvalidInput(format!("resident parity Fock shape: {error}")))?
            .mapv(f64::from).dot(&wfn.coeff[0]);
        let occupied = wfn.coeff[0].slice(ndarray::s![.., ..target_electrons / 2]);
        let projector = occupied.dot(&occupied.t());
        if !fc_full.iter().chain(mixed_full.iter()).chain(projector.iter())
            .all(|value| value.is_finite())
        {
            return Err(Error::Numerical("resident parity contraction is non-finite".into()));
        }
        let mut full_residual = 0.0_f64;
        for row in 0..n { for col in 0..n {
            full_residual = full_residual.max(
                (fc_full[[row, col]] - wfn.emo[0][col] * sc_full[[row, col]]).abs(),
            );
        }}
        let mut metric_error = 0.0_f64;
        let mut residual = 0.0_f64;
        let mut mixed_residual = 0.0_f64;
        let mut full_mixed_residual = 0.0_f64;
        let mut projector_error = 0.0_f64;
        for col in 0..n {
            for row in 0..n {
                let mixed_error = (mixed_full[[row, col]]
                    - f64::from(resident.orbital_energies[col]) * sc_full[[row, col]]).abs();
                full_mixed_residual = full_mixed_residual.max(mixed_error);
                projector_error = projector_error.max((wfn.density[0][[row, col]] - 2.0 * projector[[row, col]]).abs());
                if col < target_electrons / 2 {
                    residual = residual.max((fc_full[[row, col]] - wfn.emo[0][col] * sc_full[[row, col]]).abs());
                    mixed_residual = mixed_residual.max(mixed_error);
                }
            }
            if col < target_electrons / 2 {
                metric_error = metric_error.max((metric_full[[col, col]] - 1.0).abs());
            }
        }
        eprintln!("RESIDENT_PARITY n={n} cycles={} fock_max={fock_error:e} at={fock_location:?} shell_max={shell_error:e} atom_max={atom_error:e} electrons={electrons:.12} expected={target_electrons} metric_diag={metric_error:e} metric_full={full_metric_error:e} projector_max={projector_error:e} columns={n} residual={residual:e} residual_full={full_residual:e} mixed_residual={mixed_residual:e} mixed_residual_full={full_mixed_residual:e} cpu_energy={energy:.12} device_energy={:.12} exchange={e_dense_fock:.12}", resident.cycles, resident.device_energy);
    }
    let delta_e = Real::from(resident.delta_energy);
    let delta_p = Real::from(resident.density_rmsd);
    let status = if resident.converged {
        ConvergenceStatus::FullyConverged
    } else {
        ConvergenceStatus::MaxIterationsReached
    };
    let mut info = ScfInfo::new(max_cycles);
    if collect_info {
        let dipole = super::compute_wavefunction_dipole(
            &wfn, host_geometry.expect("requested resident information geometry").integrals,
        );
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

    *resident_state_pending = !materialize_host_state;
    *resident_atom_energies = resident.atom_energies;
    let (classical_energy, total_energy) = if molecular {
        (resident.classical_energy, resident.total_energy)
    } else {
        (resident.classical_energy + interaction_classical_energy,
         resident.total_energy + interaction_classical_energy)
    };
    Ok(ScfResult {
        status,
        iterations: resident.cycles,
        energy,
        classical_energy: Some(classical_energy),
        total_energy: Some(total_energy),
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
    pub(super) external_field: Option<[f64; 3]>,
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
            external_field: settings.external_electric_field,
            symmetrize_blocks: settings.symmetrize_blocks,
            macrocycle_traces: settings.collect_macrocycle_traces,
            level_shift: settings.level_shift.is_some(),
            initial_magnetic_moments: settings.initial_magnetic_moments.is_some(),
            progress_callback: settings.progress_callback.as_ref().is_some_and(|callback| callback.needs_orbital_gradient()),
            generic_coulomb,
            interactions,
            external_dispersion,
            dense_exchange_owner,
            webgpu_context,
        }
    }
}

pub(super) fn validate_resident_scf_eligibility(input: ResidentScfEligibilityInput) -> Result<()> {
    if !matches!(input.periodic, PeriodicBoundary::None | PeriodicBoundary::Bulk) {
        return Err(Error::InvalidInput(
            "resident g-xTB WebGPU SCF supports finite or bulk Gamma-point structures".to_string(),
        ));
    }
    if input.nao == 0 || input.nao > RESIDENT_SCF_MAX_NAO {
        return Err(Error::InvalidInput(format!(
            "resident g-xTB WebGPU SCF requires 1..={RESIDENT_SCF_MAX_NAO} AOs, got {}",
            input.nao
        )));
    }
    if !input.generic_spin_polarized
        && !input.initial_magnetic_moments
        && input.requested_unpaired == 0
        && input.total_electrons % 2 != 0
    {
        return Err(Error::InvalidInput(format!(
            "resident g-xTB WebGPU SCF requires an even integer electron count for restricted closed-shell states, got {}",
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
    if let Some(field) = input.external_field {
        if input.periodic != PeriodicBoundary::None {
            return Err(Error::InvalidInput(
                "resident g-xTB uniform electric field requires a finite structure".into(),
            ));
        }
        if !field.iter().all(|value| (*value as f32).is_finite()) {
            return Err(Error::InvalidInput(
                "resident g-xTB electric field exceeds finite f32 range".into(),
            ));
        }
    }
    if input.symmetrize_blocks || input.macrocycle_traces {
        return Err(Error::InvalidInput(
            "resident g-xTB WebGPU SCF does not support host block projection or macrocycle traces"
                .to_string(),
        ));
    }
    if input.level_shift || input.progress_callback {
        return Err(Error::InvalidInput(
            "resident g-xTB WebGPU SCF does not support host level shifting or orbital-gradient progress callbacks"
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
            external_field: None,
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

    #[cfg(all(feature = "webgpu", not(target_arch = "wasm32")))]
    #[test]
    fn caffeine_terminal_state_is_device_owned_and_scheduling_is_bounded() {
        use crate::xtb::{Gxtb, ScfOptions};

        use mctc::io::{read_structure, CoordinateUnit};

        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../bench_data/caffeine.xyz");
        let structure = read_structure(&path, None, CoordinateUnit::Angstrom).unwrap();
        let options = ScfOptions::default();
        let mut reference = Gxtb::default().prepare(structure.clone()).unwrap();
        let expected = reference.energy(&options).unwrap();
        let mut resident = Gxtb::default()
            .with_execution(gxtb::scf::ExecutionPolicy::resident_webgpu_required())
            .prepare(structure)
            .unwrap();
        let prepared_telemetry = resident.gpu_telemetry().unwrap();
        assert_eq!(prepared_telemetry.readback_calls, 0);
        assert_eq!(prepared_telemetry.hard_waits, 0);
        let first = resident.energy(&options).unwrap();
        let first_scalar = resident.gpu_telemetry().unwrap().delta_since(prepared_telemetry);
        let plane_bytes = (resident.basis().nao().pow(2) * size_of::<f32>()) as u64;
        assert!(first_scalar.readback_bytes < plane_bytes);
        let first_density = resident.state().unwrap().unwrap().density[0].clone();
        assert!(first.convergence.converged && expected.convergence.converged);
        assert!((1..=options.max_iter).contains(&first.convergence.iterations));
        // Cross-precision rounding can shift a threshold crossing; same-backend
        // reset determinism is checked below, with the physical error gate unchanged.
        assert!((first.total - expected.total).abs() < 2.0e-5);
        eprintln!("RESIDENT_PUBLIC cpu_cycles={} gpu_cycles={} energy_error={:e}",
            expected.convergence.iterations, first.convergence.iterations,
            (first.total - expected.total).abs());

        resident.reset_state();
        let before = resident.gpu_telemetry().unwrap();
        let warm = resident.energy(&options).unwrap();
        let telemetry = resident.gpu_telemetry().unwrap().delta_since(before);
        assert_eq!(warm.total, first.total);
        assert_eq!(warm.convergence.iterations, first.convergence.iterations);
        // Scalar checkpoints bound queued commands independently of the maximum
        // iteration budget. Terminal matrices remain device-owned.
        let checkpoints = warm.convergence.iterations.div_ceil(8)
            .min((options.max_iter - 1) / 8) as u64;
        // The final state and eigensolver-status reads add a constant number of
        // submissions; the count must not grow with the iteration budget.
        let bound = checkpoints + 4;
        assert!(telemetry.submissions <= bound, "{telemetry:?}");
        assert!(telemetry.hard_waits <= bound, "{telemetry:?}");
        assert!(telemetry.readback_calls <= bound, "{telemetry:?}");
        // Energy-only results transfer O(n) channels; both AO-square planes stay resident.
        assert!(telemetry.readback_bytes < plane_bytes);
        assert_eq!(telemetry.pipeline_compilations, 0);
        assert_eq!(telemetry.buffer_allocations, 0);
        let before_state = resident.gpu_telemetry().unwrap();
        let state = resident.state().unwrap().unwrap();
        assert_eq!(state.density[0], first_density);
        let density_pointer = state.density[0].as_ptr();
        let state_io = resident.gpu_telemetry().unwrap().delta_since(before_state);
        assert_eq!(state_io.readback_calls, 1);
        assert_eq!(state_io.readback_bytes, 2 * plane_bytes);
        let before_cached = resident.gpu_telemetry().unwrap();
        assert_eq!(resident.state().unwrap().unwrap().density[0].as_ptr(), density_pointer);
        assert_eq!(resident.gpu_telemetry().unwrap().delta_since(before_cached).readback_calls, 0);
        // A host Mulliken refresh produces f64 contractions here. The accepted
        // device populations must survive the public-state boundary unchanged.
        for &value in state.qsh[0].iter().chain(state.qat[0].iter())
            .chain(state.dpat[0].iter()).chain(state.qpat[0].iter())
        {
            assert_eq!(value, f64::from(value as f32));
        }
        assert!(state.qat[0].iter().any(|q| q.abs() > 0.1));
        assert!(state.qat[0].sum().abs() < 2.0e-5);

        let before = resident.gpu_telemetry().unwrap();
        let overlap = resident.overlap().expect("explicit device overlap read");
        let pointer = overlap.as_ptr();
        let cpu_overlap = reference.overlap().unwrap();
        assert_eq!(overlap.dim(), cpu_overlap.dim());
        let overlap_error = overlap.iter().zip(cpu_overlap.iter())
            .map(|(a, b)| (a - b).abs()).fold(0.0_f64, f64::max);
        assert!(overlap_error < 2.0e-6);
        let telemetry = resident.gpu_telemetry().unwrap().delta_since(before);
        assert_eq!(telemetry.readback_calls, 1);
        assert_eq!(telemetry.readback_bytes, (first_density.len() * size_of::<f32>()) as u64);
        let before = resident.gpu_telemetry().unwrap();
        assert_eq!(resident.overlap().unwrap().as_ptr(), pointer);
        assert_eq!(resident.gpu_telemetry().unwrap().delta_since(before).readback_calls, 0);

        let before = resident.gpu_telemetry().unwrap();
        let reference_classical = reference.classical_components().unwrap();
        let resident_classical = resident.classical_components().unwrap();
        assert!((resident_classical.repulsion_energy - reference_classical.repulsion_energy).abs() < 1.0e-12);
        assert_eq!(resident.state().unwrap().unwrap().density[0], first_density);
        assert_eq!(resident.gpu_telemetry().unwrap().delta_since(before).readback_calls, 0);

        resident.energy(&options).unwrap();
        let before_restart = resident.gpu_telemetry().unwrap();
        let restart = resident.energy(&options).unwrap();
        let restart_io = resident.gpu_telemetry().unwrap().delta_since(before_restart);
        assert!(restart.convergence.converged);
        // Restart improves on a fresh solve; its precise threshold-crossing cycle
        // depends on f32 rounding and is measured separately from physical accuracy.
        assert!(restart.convergence.iterations < first.convergence.iterations);
        eprintln!("RESIDENT_RESTART fresh_cycles={} restart_cycles={} energy_change={:e}",
            first.convergence.iterations, restart.convergence.iterations,
            (restart.total - first.total).abs());
        assert!((restart.total - first.total).abs() < 2.0e-5);
        assert!(restart_io.upload_bytes < plane_bytes);
        assert!(restart_io.readback_bytes < plane_bytes);
        assert!(restart_io.buffer_allocations <= 1);
        assert!(restart_io.readback_calls <= restart.convergence.iterations.div_ceil(8) as u64 + 4);

        let changed_budget = ScfOptions { max_iter: options.max_iter - 1, ..options };
        let changed = resident.energy(&changed_budget).unwrap();
        assert!(changed.convergence.converged);
        assert!((changed.total - first.total).abs() < 2.0e-5);
        assert!(resident.state().unwrap().unwrap().density[0].iter().all(|value| value.is_finite()));

        for max_iterations in [15, 16, 17, 31, 32, 33, 64] {
            let bounded = ScfOptions { max_iter: max_iterations, ..changed_budget.clone() };
            assert!(resident.energy(&bounded).unwrap().convergence.converged);
            let before = resident.gpu_telemetry().unwrap();
            let result = resident.energy(&bounded).unwrap();
            let io = resident.gpu_telemetry().unwrap().delta_since(before);
            assert!(result.convergence.converged);
            assert!((result.total - first.total).abs() < 2.0e-5);
            let joins = result.convergence.iterations.div_ceil(8)
                .min((max_iterations - 1) / 8).max(1) as u64;
            // Host joins stay proportional to the checkpoint count; the exact
            // count depends on where the f32 threshold crossing lands.
            assert!(io.submissions <= joins + 2, "{io:?}");
            assert!(io.hard_waits <= joins + 2, "{io:?}");
            assert!(io.readback_calls <= joins + 2, "{io:?}");
            assert!(io.buffer_allocations <= 1, "{io:?}");
        }

        resident.energy(&changed_budget).unwrap();
        let before_geometry = resident.gpu_telemetry().unwrap();
        let mut invalid = resident.structure().clone();
        invalid.total_charge += 1.0;
        assert!(resident.replace_structure(invalid, crate::xtb::StateReuse::Preserve).is_err());
        assert_eq!(resident.gpu_telemetry().unwrap().delta_since(before_geometry).readback_calls, 0);
        let geometry = resident.structure().clone();
        for displacement in [0.002, 0.004, 0.006] {
            let before_geometry = resident.gpu_telemetry().unwrap();
            let mut moved = geometry.clone();
            moved.positions[0].x += displacement;
            resident.replace_structure(moved.clone(), crate::xtb::StateReuse::Preserve).unwrap();
            let geometry_io = resident.gpu_telemetry().unwrap().delta_since(before_geometry);
            assert_eq!(geometry_io.buffer_allocations, 0);
            assert_eq!(geometry_io.buffer_bytes, 0);
            assert_eq!(geometry_io.staging_allocations, 0);
            assert_eq!(geometry_io.readback_calls, 0);
            assert_eq!(geometry_io.readback_bytes, 0);
            let before_energy = resident.gpu_telemetry().unwrap();
            let actual = resident.energy(&changed_budget).unwrap();
            let energy_io = resident.gpu_telemetry().unwrap().delta_since(before_energy);
            assert!(energy_io.readback_calls <= actual.convergence.iterations.div_ceil(8) as u64 + 2);
            // Each checkpoint reads the scalar control block, never a matrix plane.
            assert!(energy_io.readback_bytes < energy_io.readback_calls * plane_bytes);
            let mut independent = Gxtb::default().prepare(moved).unwrap();
            let expected = independent.energy(&changed_budget).unwrap();
            assert!(actual.convergence.converged && expected.convergence.converged);
            assert!((actual.total - expected.total).abs() < 2.0e-5);
        }
    }

    #[test]
    fn finite_restricted_integer_compact_request_is_eligible() {
        validate_resident_scf_eligibility(eligible()).expect("eligible resident request");
    }

    #[test]
    fn finite_electric_field_is_eligible_and_nonfinite_fields_fail() {
        for field in [[0.0; 3], [0.001, -0.002, 0.0005]] {
            let mut input = eligible();
            input.external_field = Some(field);
            validate_resident_scf_eligibility(input).unwrap();
        }
        for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, f64::MAX] {
            let mut input = eligible();
            input.external_field = Some([value, 0.0, 0.0]);
            assert!(validate_resident_scf_eligibility(input).is_err());
        }
    }

    #[test]
    fn resident_request_rejects_each_unsupported_boundary() {
        for mutate in [
            |x: &mut ResidentScfEligibilityInput| x.requested_unpaired = 2,
            |x: &mut ResidentScfEligibilityInput| x.generic_spin_polarized = true,
            |x: &mut ResidentScfEligibilityInput| x.initial_magnetic_moments = true,
            |x: &mut ResidentScfEligibilityInput| {
                x.total_electrons += 1;
                x.requested_unpaired = 1;
            },
        ] {
            let mut input = eligible();
            mutate(&mut input);
            validate_resident_scf_eligibility(input).expect("unrestricted resident request is eligible");
        }
        let mutations: [fn(&mut ResidentScfEligibilityInput); 14] = [
            |x| x.periodic = PeriodicBoundary::Slab,
            |x| x.nao = RESIDENT_SCF_MAX_NAO + 1,
            |x| x.total_electrons += 1,
            |x| x.temperature = 1.0e-6,
            |x| x.kdiis = true,
            |x| x.translation_blocks = ScfTranslationBlockPolicy::Enabled,
            |x| { x.periodic = PeriodicBoundary::Bulk; x.external_field = Some([0.001, 0.0, 0.0]); },
            |x| x.level_shift = true,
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

    #[cfg(all(feature = "webgpu", not(target_arch = "wasm32")))]
    #[test]
    fn unrestricted_open_shell_and_initial_moments_resident_scf_matches_cpu() {
        use crate::xtb::{Gxtb, ScfOptions};
        use mctc::io::Element;
        use nalgebra::Point3;

        // Distinguish the second atom's magnetic dipole from its charge quadrupole.
        let mut records = [[0.0_f32; 4]; 12];
        records[7] = [1.0, -2.0, 3.0, 0.0];
        records[9] = [4.0, 5.0, 0.0, 0.0];
        assert_eq!(&magnetic_dipole_potential(&records, 1)[..3], &[1.0, -2.0, 3.0]);

        // 1. Open-shell triplet O2 (num_unpaired = 2): energy, spin populations, and gradient
        let mut o2 = Structure::new(
            vec![Element::Oxygen, Element::Oxygen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(0.0, 0.0, 2.28)],
        )
        .unwrap();
        o2.num_unpaired = 2;

        let options = ScfOptions::default();
        let mut cpu_o2 = Gxtb::default()
            .with_spin_polarization()
            .prepare(o2.clone())
            .unwrap();
        let cpu_o2_grad = cpu_o2.gradient(&options).unwrap();
        let cpu_o2_state = cpu_o2.state().unwrap().unwrap().clone();

        let mut gpu_o2 = Gxtb::default()
            .with_spin_polarization()
            .with_execution(gxtb::scf::ExecutionPolicy::resident_webgpu_required())
            .prepare(o2)
            .unwrap();
        let gpu_o2_grad = gpu_o2.gradient(&options).unwrap();
        let gpu_o2_state = gpu_o2.state().unwrap().unwrap();

        assert!(cpu_o2_grad.energy.convergence.converged && gpu_o2_grad.energy.convergence.converged);
        assert!(
            (gpu_o2_grad.energy.total - cpu_o2_grad.energy.total).abs() < 2.0e-5,
            "triplet O2 energy diff: {} vs {}",
            gpu_o2_grad.energy.total,
            cpu_o2_grad.energy.total
        );
        assert_eq!(gpu_o2_state.nspin, 2);
        assert_eq!(gpu_o2_state.density.len(), 2);
        for atom in 0..2 {
            assert!(
                (gpu_o2_state.qat[0][atom] - cpu_o2_state.qat[0][atom]).abs() < 1.0e-4,
                "triplet O2 charge diff at atom {atom}"
            );
            assert!(
                (gpu_o2_state.qat[1][atom] - cpu_o2_state.qat[1][atom]).abs() < 1.0e-4,
                "triplet O2 spin population diff at atom {atom}: gpu={} cpu={}",
                gpu_o2_state.qat[1][atom],
                cpu_o2_state.qat[1][atom]
            );
        }
        let max_grad_diff = gpu_o2_grad
            .gradient
            .iter()
            .zip(cpu_o2_grad.gradient.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_grad_diff < 5.0e-5,
            "triplet O2 max gradient diff: {max_grad_diff:e}"
        );

        // 2. Open-shell doublet OH radical (num_unpaired = 1)
        let mut oh = Structure::new(
            vec![Element::Oxygen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(0.0, 0.0, 1.83)],
        )
        .unwrap();
        oh.num_unpaired = 1;
        let mut cpu_oh = Gxtb::default()
            .with_spin_polarization()
            .prepare(oh.clone())
            .unwrap();
        let cpu_oh_grad = cpu_oh.gradient(&options).unwrap();
        let mut gpu_oh = Gxtb::default()
            .with_spin_polarization()
            .with_execution(gxtb::scf::ExecutionPolicy::resident_webgpu_required())
            .prepare(oh)
            .unwrap();
        let gpu_oh_grad = gpu_oh.gradient(&options).unwrap();
        assert!(cpu_oh_grad.energy.convergence.converged && gpu_oh_grad.energy.convergence.converged);
        assert!(
            (gpu_oh_grad.energy.total - cpu_oh_grad.energy.total).abs() < 2.0e-5,
            "doublet OH energy diff: {} vs {}",
            gpu_oh_grad.energy.total,
            cpu_oh_grad.energy.total
        );
        let oh_grad_diff = gpu_oh_grad
            .gradient
            .iter()
            .zip(cpu_oh_grad.gradient.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            oh_grad_diff < 5.0e-5,
            "doublet OH max gradient diff: {oh_grad_diff:e}"
        );

        // A fresh property solve must replace the immediate D4 result. Repeated
        // requests for that state must preserve all gradient and strain rows.
        assert!(gpu_oh.energy_for_properties(&options).unwrap().convergence.converged);
        let deferred = gpu_oh.retained_derivatives().unwrap();
        let repeated = gpu_oh.retained_derivatives().unwrap();
        assert_eq!(repeated, deferred);
        let expected_sigma = cpu_oh_grad.deformation_derivative.as_ref().unwrap();
        for (actual, expected) in deferred.0.iter().chain(&deferred.1)
            .zip(cpu_oh_grad.gradient.iter().chain(expected_sigma))
        {
            assert!((actual - expected).abs() < 5.0e-5);
        }
        let mut moved = gpu_oh.structure().clone();
        moved.positions[1].z += 0.1;
        gpu_oh.replace_structure(moved.clone(), crate::xtb::StateReuse::Preserve).unwrap();
        assert!(gpu_oh.retained_derivatives().is_err());
        cpu_oh.replace_structure(moved, crate::xtb::StateReuse::Preserve).unwrap();
        let reference = cpu_oh.gradient(&options).unwrap();
        let updated = gpu_oh.gradient(&options).unwrap();
        assert!(updated.energy.convergence.converged && reference.energy.convergence.converged);
        for (actual, expected) in updated.gradient.iter().zip(&reference.gradient) {
            assert!((actual - expected).abs() < 5.0e-5);
        }

        // 3. Stretched H2 with antiferromagnetic initial_magnetic_moments [1.0, -1.0] (broken symmetry)
        let h2_stretched = Structure::new(
            vec![Element::Hydrogen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(0.0, 0.0, 5.0)],
        )
        .unwrap();
        let mut bs_options = ScfOptions::default();
        bs_options.initial_magnetic_moments = Some(vec![1.0, -1.0]);

        let mut cpu_bs = Gxtb::default()
            .with_spin_polarization()
            .prepare(h2_stretched.clone())
            .unwrap();
        let cpu_bs_energy = cpu_bs.energy(&bs_options).unwrap();
        let cpu_bs_state = cpu_bs.state().unwrap().unwrap().clone();
        let cpu_bs_spin = cpu_bs.spin_contamination().unwrap().unwrap();

        let mut gpu_bs = Gxtb::default()
            .with_spin_polarization()
            .with_execution(gxtb::scf::ExecutionPolicy::resident_webgpu_required())
            .prepare(h2_stretched.clone())
            .unwrap();
        let gpu_bs_energy = gpu_bs.energy(&bs_options).unwrap();
        let gpu_bs_state = gpu_bs.state().unwrap().unwrap();
        let gpu_bs_spin = gpu_bs.spin_contamination().unwrap().unwrap();

        assert!(cpu_bs_energy.convergence.converged && gpu_bs_energy.convergence.converged);
        assert!(
            (gpu_bs_energy.total - cpu_bs_energy.total).abs() < 2.0e-5,
            "stretched H2 BS energy diff: {} vs {}",
            gpu_bs_energy.total,
            cpu_bs_energy.total
        );
        assert!(gpu_bs_state.qat[1][0] < -0.5 && gpu_bs_state.qat[1][1] > 0.5 || gpu_bs_state.qat[1][0] > 0.5 && gpu_bs_state.qat[1][1] < -0.5);
        for atom in 0..2 {
            assert!(
                (gpu_bs_state.qat[1][atom] - cpu_bs_state.qat[1][atom]).abs() < 1.0e-4,
                "stretched H2 BS spin population diff at atom {atom}"
            );
        }
        // Broken-symmetry singlet at stretched geometry has <S^2> ~ 1.0 (ideal S(S+1) = 0.0, contamination ~ 1.0)
        assert!((gpu_bs_spin.exact_s_squared - 0.0).abs() < 1.0e-5);
        assert!((gpu_bs_spin.s_squared - 1.0).abs() < 0.05, "BS <S^2> = {}", gpu_bs_spin.s_squared);
        assert!((gpu_bs_spin.contamination - 1.0).abs() < 0.05);
        assert!((gpu_bs_spin.s_squared - cpu_bs_spin.s_squared).abs() < 1.0e-4);

        // 4. High-spin triplet H2 -> flip_atom_spins(&[1]) -> Broken-Symmetry singlet on GPU
        //    Verify that both spin_contamination() and flip_atom_spins() stay GPU-resident
        //    (has_pending_matrices() == true, 8-byte scalar readback for <S^2>, 0-byte readback for flip)!
        let mut h2_hs = h2_stretched;
        h2_hs.num_unpaired = 2;
        let mut gpu_hs_to_bs = Gxtb::default()
            .with_spin_polarization()
            .with_execution(gxtb::scf::ExecutionPolicy::resident_webgpu_required())
            .prepare(h2_hs.clone())
            .unwrap();
        let hs_energy = gpu_hs_to_bs.energy(&options).unwrap();
        assert!(hs_energy.convergence.converged);
        assert!(gpu_hs_to_bs.has_pending_matrices());
        let before_spin = gpu_hs_to_bs.gpu_telemetry().unwrap();
        let hs_spin = gpu_hs_to_bs.spin_contamination().unwrap().unwrap();
        let spin_io = gpu_hs_to_bs.gpu_telemetry().unwrap().delta_since(before_spin);
        assert!(
            gpu_hs_to_bs.has_pending_matrices(),
            "spin_contamination() must keep AO matrices resident on GPU"
        );
        assert_eq!(
            spin_io.readback_bytes,
            size_of::<[f32; 2]>() as u64,
            "spin_contamination() must only read back the 8-byte compensated trace scalar"
        );
        assert!((hs_spin.exact_s_squared - 2.0).abs() < 1.0e-4);
        assert!((hs_spin.s_squared - 2.0).abs() < 1.0e-3);

        // Flip spin on atom 1 and run broken-symmetry SCF on GPU without downloading AO matrices
        let before_flip = gpu_hs_to_bs.gpu_telemetry().unwrap();
        gpu_hs_to_bs.flip_atom_spins(&[1]).unwrap();
        let flip_io = gpu_hs_to_bs.gpu_telemetry().unwrap().delta_since(before_flip);
        assert!(
            gpu_hs_to_bs.has_pending_matrices(),
            "flip_atom_spins() must keep AO matrices resident on GPU"
        );
        assert_eq!(flip_io.readback_calls, 0);
        assert_eq!(flip_io.readback_bytes, 0);
        assert_eq!(flip_io.upload_calls, 0);
        assert_eq!(flip_io.upload_bytes, 0);
        assert_eq!(gpu_hs_to_bs.structure().num_unpaired, 0);
        let flipped_bs_energy = gpu_hs_to_bs.energy(&options).unwrap();
        assert!(flipped_bs_energy.convergence.converged);
        assert!(gpu_hs_to_bs.has_pending_matrices());
        let flipped_bs_spin = gpu_hs_to_bs.spin_contamination().unwrap().unwrap();
        assert!(gpu_hs_to_bs.has_pending_matrices());
        assert!(
            (flipped_bs_energy.total - gpu_bs_energy.total).abs() < 2.0e-5,
            "spin-flipped BS energy diff: {} vs {}",
            flipped_bs_energy.total,
            gpu_bs_energy.total
        );
        assert!((flipped_bs_spin.s_squared - gpu_bs_spin.s_squared).abs() < 1.0e-4);
        let j_ab = hs_spin
            .yamaguchi_exchange_coupling(hs_energy.total, &flipped_bs_spin, flipped_bs_energy.total)
            .expect("valid Yamaguchi exchange coupling");
        assert!(j_ab.is_finite());
    }
}
