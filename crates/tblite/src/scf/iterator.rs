use crate::basis::r#type::Cgto;
use crate::basis::BasisSet;
use crate::container::ContainerCache;
use crate::context::Context;
use crate::coulomb::{
    shell_coulomb_cache, shell_coulomb_energy as model_shell_coulomb_energy,
    shell_coulomb_potential as model_shell_coulomb_potential, EffectiveCoulomb, Multipole,
    ShellCoulombCache,
};
use crate::disp::r#type::DispersionType;
use crate::error::{Error, Result};
use crate::integral::dipole::compute_dipole;
use crate::integral::kinetic::compute_kinetic;
use crate::integral::nuclear::compute_nuclear;
use crate::integral::overlap::compute_overlap;
use crate::integral::quadrupole::compute_quadrupole;
use crate::scf::convergence::{ConvergenceCriteria, ConvergenceStatus};
use crate::scf::info::ScfInfo;
use crate::scf::mixer::{BroydenMixer, LinearMixer, Mixer, PulayMixer};
use crate::scf::potential::Potential;
use crate::scf::shell_coulomb::{
    shell_coulomb_energy as legacy_shell_coulomb_energy,
    shell_coulomb_potential as legacy_shell_coulomb_potential,
};
use crate::scf::solver::solve_generalized_eigenvalue;
use crate::wavefunction::{
    apply_fermi_occupation, compute_dipoles, eeq_guess_shell_charges, load_restart_data,
    sad_guess_atomic_charges, shell_partition, updown_to_magnet_2, updown_to_magnet_3, RestartData,
    Wavefunction,
};
use crate::xtb::gfn2_coulomb_data::{GFN2_HUBBARD_DERIVS, GFN2_SHELL_HUBBARD_DERIVS};
use crate::xtb::h0::{CoreHamiltonian, HamiltonianIntegrals};
use mctc::io::Structure;
use nalgebra::Vector3;
use ndarray::{Array1, Array2, Array3};

/// Local adapter to expose `BasisSet` through the integral traits.
struct IntegralBasisAdapter<'a> {
    basis: &'a BasisSet,
    ntypes: usize,
}

impl<'a> IntegralBasisAdapter<'a> {
    fn new(basis: &'a BasisSet) -> Self {
        let ntypes = basis.nsh_id.len();
        Self { basis, ntypes }
    }

    fn validate_for_structure(basis: &BasisSet, structure: &Structure) -> Result<()> {
        if basis.nsh_id.is_empty() {
            return Err(Error::Basis(
                "basis.nsh_id is empty; cannot map shell types to species".to_string(),
            ));
        }

        for iat in 0..structure.natoms {
            let nsh_at = *basis.nsh_at.get(iat).ok_or_else(|| {
                Error::Basis(format!(
                    "missing nsh_at mapping for atom {} (natoms={})",
                    iat, structure.natoms
                ))
            })?;
            let ish_at = *basis.ish_at.get(iat).ok_or_else(|| {
                Error::Basis(format!(
                    "missing ish_at mapping for atom {} (natoms={})",
                    iat, structure.natoms
                ))
            })?;

            for local_ish in 0..nsh_at {
                let ish = ish_at + local_ish;
                let ityp = *basis.sh2type.get(ish).ok_or_else(|| {
                    Error::Basis(format!("missing sh2type mapping for global shell {}", ish))
                })?;
                if ityp >= basis.nsh_id.len() {
                    return Err(Error::Basis(format!(
                        "invalid shell type index {} for shell {} (nsh_id len {})",
                        ityp,
                        ish,
                        basis.nsh_id.len()
                    )));
                }

                let nsh_for_type = basis.nsh_id[ityp];
                if local_ish >= nsh_for_type {
                    return Err(Error::Basis(format!(
                        "local shell {} out of range for type {} (nsh_id={})",
                        local_ish, ityp, nsh_for_type
                    )));
                }

                let idx = local_ish
                    .checked_mul(basis.nsh_id.len())
                    .and_then(|v| v.checked_add(ityp))
                    .ok_or_else(|| {
                        Error::Basis(format!(
                            "cgto index overflow for local shell {} type {}",
                            local_ish, ityp
                        ))
                    })?;
                let shells = basis.cgtos.get(idx).ok_or_else(|| {
                    Error::Basis(format!(
                        "missing cgtos entry for local shell {} type {} (flat index {})",
                        local_ish, ityp, idx
                    ))
                })?;
                if shells.is_empty() {
                    return Err(Error::Basis(format!(
                        "missing CGTO mapping for local shell {} type {}",
                        local_ish, ityp
                    )));
                }
            }
        }

        Ok(())
    }
}

impl<'a> crate::integral::overlap::Basis for IntegralBasisAdapter<'a> {
    fn nao(&self) -> usize {
        self.basis.nao()
    }

    fn nsh_id(&self, izp: usize) -> usize {
        *self
            .basis
            .nsh_id
            .get(izp)
            .expect("validated basis: missing nsh_id mapping")
    }

    fn nsh_at(&self, iat: usize) -> usize {
        *self
            .basis
            .nsh_at
            .get(iat)
            .expect("validated basis: missing nsh_at mapping")
    }

    fn ish_at(&self, iat: usize) -> usize {
        *self
            .basis
            .ish_at
            .get(iat)
            .expect("validated basis: missing ish_at mapping")
    }

    fn sh2type(&self, ish: usize) -> usize {
        *self
            .basis
            .sh2type
            .get(ish)
            .expect("validated basis: missing sh2type mapping")
    }

    fn iao_sh(&self, ish: usize) -> usize {
        *self
            .basis
            .iao_sh
            .get(ish)
            .expect("validated basis: missing iao_sh mapping")
    }

    fn cgto(&self, ish: usize, izp: usize) -> &Cgto {
        let idx = ish
            .checked_mul(self.ntypes)
            .and_then(|v| v.checked_add(izp))
            .expect("validated basis: cgto index overflow");
        self.basis
            .cgtos
            .get(idx)
            .and_then(|shells| shells.first())
            .expect("validated basis: missing CGTO mapping")
    }

    fn intcut(&self) -> mctc::env::Real {
        self.basis.intcut
    }

    fn cutoff(&self) -> mctc::env::Real {
        self.basis.realspace_cutoff(None)
    }
}

impl<'a> crate::integral::kinetic::Basis for IntegralBasisAdapter<'a> {
    fn nao(&self) -> usize {
        self.basis.nao()
    }

    fn nsh_id(&self, izp: usize) -> usize {
        *self
            .basis
            .nsh_id
            .get(izp)
            .expect("validated basis: missing nsh_id mapping")
    }

    fn nsh_at(&self, iat: usize) -> usize {
        *self
            .basis
            .nsh_at
            .get(iat)
            .expect("validated basis: missing nsh_at mapping")
    }

    fn ish_at(&self, iat: usize) -> usize {
        *self
            .basis
            .ish_at
            .get(iat)
            .expect("validated basis: missing ish_at mapping")
    }

    fn sh2type(&self, ish: usize) -> usize {
        *self
            .basis
            .sh2type
            .get(ish)
            .expect("validated basis: missing sh2type mapping")
    }

    fn iao_sh(&self, ish: usize) -> usize {
        *self
            .basis
            .iao_sh
            .get(ish)
            .expect("validated basis: missing iao_sh mapping")
    }

    fn cgto(&self, ish: usize, izp: usize) -> &Cgto {
        let idx = ish
            .checked_mul(self.ntypes)
            .and_then(|v| v.checked_add(izp))
            .expect("validated basis: cgto index overflow");
        self.basis
            .cgtos
            .get(idx)
            .and_then(|shells| shells.first())
            .expect("validated basis: missing CGTO mapping")
    }

    fn intcut(&self) -> mctc::env::Real {
        self.basis.intcut
    }

    fn cutoff(&self) -> mctc::env::Real {
        self.basis.realspace_cutoff(None)
    }
}

impl<'a> crate::integral::dipole::Basis for IntegralBasisAdapter<'a> {
    fn nao(&self) -> usize {
        self.basis.nao()
    }

    fn nsh_id(&self, izp: usize) -> usize {
        *self
            .basis
            .nsh_id
            .get(izp)
            .expect("validated basis: missing nsh_id mapping")
    }

    fn nsh_at(&self, iat: usize) -> usize {
        *self
            .basis
            .nsh_at
            .get(iat)
            .expect("validated basis: missing nsh_at mapping")
    }

    fn ish_at(&self, iat: usize) -> usize {
        *self
            .basis
            .ish_at
            .get(iat)
            .expect("validated basis: missing ish_at mapping")
    }

    fn sh2type(&self, ish: usize) -> usize {
        *self
            .basis
            .sh2type
            .get(ish)
            .expect("validated basis: missing sh2type mapping")
    }

    fn iao_sh(&self, ish: usize) -> usize {
        *self
            .basis
            .iao_sh
            .get(ish)
            .expect("validated basis: missing iao_sh mapping")
    }

    fn cgto(&self, ish: usize, izp: usize) -> &Cgto {
        let idx = ish
            .checked_mul(self.ntypes)
            .and_then(|v| v.checked_add(izp))
            .expect("validated basis: cgto index overflow");
        self.basis
            .cgtos
            .get(idx)
            .and_then(|shells| shells.first())
            .expect("validated basis: missing CGTO mapping")
    }

    fn intcut(&self) -> mctc::env::Real {
        self.basis.intcut
    }

    fn cutoff(&self) -> mctc::env::Real {
        self.basis.realspace_cutoff(None)
    }
}

/// SCF iteration settings
#[derive(Debug, Clone)]
pub struct ScfSettings {
    /// Convergence criteria
    pub convergence: ConvergenceCriteria,
    /// Mixer type and settings
    pub mixer: MixerSettings,
    /// Initial guess type
    pub initial_guess: InitialGuess,
    /// Level shifting parameter
    pub level_shift: Option<f64>,
    /// Electronic temperature for smearing
    pub temperature: f64,
}

#[derive(Debug, Clone)]
pub enum MixerSettings {
    /// No mixing (for testing)
    None,
    /// Linear mixing with fixed coefficient
    Linear { alpha: f64 },
    /// tblite-style modified Broyden mixer
    Broyden { memory: usize, damping: f64 },
    /// Pulay/DIIS mixer
    Pulay { max_vectors: usize, damping: f64 },
}

#[derive(Debug, Clone)]
pub enum InitialGuess {
    /// Fortran-style SAD population guess
    Sad,
    /// Core Hamiltonian guess (H0 eigenvectors)
    Core,
    /// Atomic density superposition
    Atomic,
    /// EEQ charge-initialized SCC guess
    Eeq,
    /// Read from previous calculation
    Restart { path: String },
}

impl Default for ScfSettings {
    fn default() -> Self {
        Self {
            convergence: ConvergenceCriteria::default(),
            mixer: MixerSettings::Broyden {
                memory: ConvergenceCriteria::default().max_iter,
                damping: 0.4,
            },
            initial_guess: InitialGuess::Sad,
            level_shift: None,
            temperature: 0.0,
        }
    }
}

/// SCF iteration result
#[derive(Debug, Clone)]
pub struct ScfResult {
    /// Convergence status
    pub status: ConvergenceStatus,
    /// Number of iterations performed
    pub iterations: usize,
    /// Final energy
    pub energy: f64,
    /// Final wavefunction
    pub wavefunction: Wavefunction,
    /// Exact density-dependent potential used to build the final-cycle Fock matrix
    pub final_potential: Potential,
    /// Energy change in final iteration
    pub delta_e: f64,
    /// Density RMS in final iteration
    pub delta_p: f64,
    /// SCF diagnostic information
    pub info: ScfInfo,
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
///
/// The optional `cn` is used for the Fortran-style one-time shell selfenergy
/// construction in H0 (CN-dependent shift in `get_selfenergy`).
pub fn scf_iterate_with_cn(
    structure: &Structure,
    basis: &BasisSet,
    hamiltonian: &CoreHamiltonian,
    settings: &ScfSettings,
    cn: Option<&[f64]>,
) -> Result<ScfResult> {
    scf_iterate_with_cn_dispersion(structure, basis, hamiltonian, settings, cn, None, None)
}

/// Run SCF iterations with optional precomputed coordination numbers and
/// an optional dispersion container (Fortran `next_scf` parity path).
pub fn scf_iterate_with_cn_dispersion(
    structure: &Structure,
    basis: &BasisSet,
    hamiltonian: &CoreHamiltonian,
    settings: &ScfSettings,
    cn: Option<&[f64]>,
    dispersion: Option<&dyn DispersionType>,
    mut dcache: Option<&mut ContainerCache>,
) -> Result<ScfResult> {
    scf_iterate_with_coulomb_model(
        structure,
        basis,
        hamiltonian,
        None,
        settings,
        cn,
        dispersion,
        dcache,
    )
}

pub fn scf_iterate_with_coulomb_model(
    structure: &Structure,
    basis: &BasisSet,
    hamiltonian: &CoreHamiltonian,
    coulomb: Option<&EffectiveCoulomb>,
    settings: &ScfSettings,
    cn: Option<&[f64]>,
    dispersion: Option<&dyn DispersionType>,
    mut dcache: Option<&mut ContainerCache>,
) -> Result<ScfResult> {
    let cn_vec = cn.map(|vals| vals.to_vec());
    if std::env::var("CTB_DEBUG_CNSE").is_ok() {
        if let Some(cn_vals) = cn_vec.as_ref() {
            let norm = cn_vals.iter().map(|v| v * v).sum::<f64>().sqrt();
            let c1 = cn_vals.first().copied().unwrap_or(0.0);
            let c2 = cn_vals.get(1).copied().unwrap_or(0.0);
            eprintln!("DBG_CN_NORM {:.12}", norm);
            eprintln!("DBG_CN_12 {:.12} {:.12}", c1, c2);
        } else {
            eprintln!("DBG_CN_NORM 0.000000000000");
            eprintln!("DBG_CN_12 0.000000000000 0.000000000000");
        }
    }
    let target_electrons = reference_electron_count(hamiltonian, basis, structure);
    let spin = validate_spin_occupation_model(structure, target_electrons)?;
    IntegralBasisAdapter::validate_for_structure(basis, structure)?;
    let nat = structure.natoms;
    let mix_multipoles = hamiltonian.is_gfn2() && nat > 0;
    let mixer_block_dim = (basis.nsh() + if mix_multipoles { 9 * nat } else { 0 }).max(1);
    let mixer_dim = (spin.nspin.max(1) * mixer_block_dim).max(1);

    // Initialize SCF info tracking
    let mut scf_info = ScfInfo::new(settings.convergence.max_iter);

    // Initialize mixer
    let mut mixer: Box<dyn Mixer> = match &settings.mixer {
        MixerSettings::None => Box::new(LinearMixer::new(mixer_dim, 1.0)),
        MixerSettings::Linear { alpha } => Box::new(LinearMixer::new(mixer_dim, *alpha)),
        MixerSettings::Broyden { memory, damping } => {
            Box::new(BroydenMixer::new(mixer_dim, *memory, *damping))
        }
        MixerSettings::Pulay {
            max_vectors,
            damping,
        } => Box::new(PulayMixer::new(mixer_dim, *max_vectors, *damping)),
    };

    // Initial guess
    let mut wfn = match &settings.initial_guess {
        InitialGuess::Sad => {
            initial_guess_sad(hamiltonian, basis, structure, spin, target_electrons)?
        }
        InitialGuess::Core => initial_guess_core(
            hamiltonian,
            basis,
            structure,
            spin,
            target_electrons,
            cn_vec.as_deref(),
        )?,
        InitialGuess::Atomic => initial_guess_atomic(
            hamiltonian,
            basis,
            structure,
            spin,
            target_electrons,
            cn_vec.as_deref(),
        )?,
        InitialGuess::Eeq => initial_guess_eeq(
            hamiltonian,
            basis,
            structure,
            spin,
            target_electrons,
            cn_vec.as_deref(),
        )?,
        InitialGuess::Restart { path } => {
            initial_guess_restart(path, hamiltonian, basis, structure, spin, target_electrons)?
        }
    };

    // Compute and cache one-electron multipole integrals for this SCF cycle.
    let integral_bundle = build_integral_bundle_for_structure(basis, structure)?;
    let overlap = &integral_bundle.overlap;
    let dipole_integrals = &integral_bundle.dipole;

    // Build core Hamiltonian H0 once before SCF (Fortran: get_hamiltonian is called once).
    let h0_matrix = build_core_hamiltonian(
        hamiltonian,
        basis,
        structure,
        &integral_bundle,
        cn_vec.as_deref(),
    )?;

    if std::env::var("CTB_DEBUG_H0INTS").is_ok() {
        let ov_norm = integral_bundle
            .overlap
            .iter()
            .map(|v| v * v)
            .sum::<f64>()
            .sqrt();
        let dp_norm = integral_bundle
            .dipole
            .iter()
            .flat_map(|m| m.iter())
            .map(|v| v * v)
            .sum::<f64>()
            .sqrt();
        let qp_norm = integral_bundle
            .quadrupole
            .iter()
            .flat_map(|m| m.iter())
            .map(|v| v * v)
            .sum::<f64>()
            .sqrt();
        let h0_norm = h0_matrix.iter().map(|v| v * v).sum::<f64>().sqrt();
        eprintln!(
            "DBG_H0INTS_NORMS {:.12} {:.12} {:.12} {:.12}",
            ov_norm, dp_norm, qp_norm, h0_norm
        );
        if h0_matrix.nrows() > 0 && h0_matrix.ncols() > 0 {
            eprintln!(
                "DBG_H0INTS_11 {:.12} {:.12} {:.12} {:.12}",
                integral_bundle.overlap[[0, 0]],
                integral_bundle.dipole[0][[0, 0]],
                integral_bundle.quadrupole[0][[0, 0]],
                h0_matrix[[0, 0]]
            );
        }
        if h0_matrix.nrows() > 1 && h0_matrix.ncols() > 0 {
            eprintln!(
                "DBG_H0INTS_21 {:.12} {:.12} {:.12} {:.12}",
                integral_bundle.overlap[[1, 0]],
                integral_bundle.dipole[0][[1, 0]],
                integral_bundle.quadrupole[0][[1, 0]],
                h0_matrix[[1, 0]]
            );
        }
    }

    if std::env::var("CTB_DEBUG_ENERGY").is_ok() {
        eprintln!(
            "  [scf] overlap diagonal: {:?}",
            (0..overlap.nrows())
                .map(|i| overlap[[i, i]])
                .collect::<Vec<_>>()
        );
        eprintln!(
            "  [scf] h0 diagonal: {:?}",
            (0..h0_matrix.nrows())
                .map(|i| h0_matrix[[i, i]])
                .collect::<Vec<_>>()
        );
    }

    debug_print_atomic_multipoles_if_requested(
        &wfn,
        structure,
        "iter-0-initial",
        Some(0),
        "initial",
    );
    let mut shell_cache = if hamiltonian.is_gfn2() {
        coulomb
            .map(|model| shell_coulomb_cache(model, structure, basis))
            .transpose()?
    } else {
        None
    };

    // SCF loop
    let mut energy_prev = 0.0;
    let mut last_potential = Potential::new(structure, basis, wfn.nspin.max(1), false);

    for iter in 0..settings.convergence.max_iter {
        if iter > 0 {
            mixer.next()?;
            let mixed = mixer.get();
            unpack_mixed_state(&mut wfn, basis, nat, mix_multipoles, &mixed);
        }

        // Build Fock matrix: H0 + V_SCC (density-dependent potential)
        let (fock, cycle_potential) = {
            let dcache_mut = dcache.as_deref_mut();
            build_fock_from_h0(
                hamiltonian,
                &h0_matrix,
                &wfn,
                overlap,
                structure,
                basis,
                &integral_bundle,
                coulomb,
                shell_cache.as_mut(),
                cn_vec.as_deref(),
                dispersion,
                dcache_mut,
            )?
        };
        last_potential = cycle_potential;
        debug_print_fock_if_requested(iter + 1, &fock);

        let mixed_input = pack_mixed_state(&wfn, basis, nat, mix_multipoles);
        mixer.set(&mixed_input);

        // Solve eigenvalue problem
        let (energies, coeffs) = solve_generalized_eigenvalue(&fock, overlap)?;

        // Shared-orbital path: populate the same MO set for all spin channels.
        for ispin in 0..wfn.nspin {
            wfn.coeff[ispin] = coeffs.clone();
            wfn.emo[ispin] = energies.clone();
        }

        // Update occupation numbers (if using Fermi-Dirac)
        if settings.temperature > 0.0 {
            apply_fermi_occupation(&mut wfn, settings.temperature);
        }

        // Compute new density
        wfn.update_density();
        debug_print_projectors_if_requested(iter + 1, &wfn);
        let total_density = spin_summed_density(&wfn);
        refresh_total_charge_channels(&mut wfn, overlap, basis);
        refresh_atomic_multipole_channels(
            &mut wfn,
            basis,
            &integral_bundle.dipole,
            &integral_bundle.quadrupole,
        );

        // Compute energy: E = tr(H0*D) + E_coulomb(charges) + E_3rd_order(charges)
        // This matches Fortran: get_electronic_energy(h0, density) + coulomb%get_energy(q)
        let energy = {
            let dcache_mut = dcache.as_deref_mut();
            compute_scf_energy_fortran(
                iter + 1,
                &h0_matrix,
                &total_density,
                &wfn,
                hamiltonian,
                structure,
                basis,
                coulomb,
                shell_cache.as_mut(),
                cn_vec.as_deref(),
                settings.temperature,
                dispersion,
                dcache_mut,
            )?
        };

        let delta_e = (energy - energy_prev).abs();

        let label = format!("iter-{}-pre-mix", iter + 1);
        debug_print_atomic_multipoles_if_requested(
            &wfn,
            structure,
            &label,
            Some(iter + 1),
            "pre_mix",
        );

        // Mixed-variable SCC update (tblite-style): shell charges and, for GFN2,
        // atom-resolved dipole/quadrupole channels are mixed in one vector.
        let mixed_new = pack_mixed_state(&wfn, basis, nat, mix_multipoles);
        mixer.diff(&mixed_new);
        let delta_p = mixer.get_error();
        let label = format!("iter-{}-post-mix", iter + 1);
        debug_print_atomic_multipoles_if_requested(
            &wfn,
            structure,
            &label,
            Some(iter + 1),
            "post_mix",
        );

        let energy_converged = delta_e < settings.convergence.energy;
        let density_converged = delta_p < settings.convergence.density;
        let status = match (energy_converged, density_converged) {
            (true, true) => ConvergenceStatus::FullyConverged,
            (true, false) => ConvergenceStatus::EnergyConverged,
            (false, true) => ConvergenceStatus::DensityConverged,
            (false, false) => ConvergenceStatus::NotConverged,
        };

        // Compute orbital gradient for diagnostics
        let orbital_gradient = delta_p;

        let dipole = compute_density_dipole(&total_density, dipole_integrals);

        // Record iteration info including molecular dipole (Fortran SCF info parity)
        scf_info.record_iteration(
            iter + 1,
            energy,
            delta_e,
            delta_p,
            orbital_gradient,
            &wfn,
            Some(dipole),
        );

        // Update for next iteration
        energy_prev = energy;

        // Check if converged
        match status {
            ConvergenceStatus::FullyConverged => {
                debug_print_atomic_multipoles_if_requested(
                    &wfn,
                    structure,
                    "converged",
                    None,
                    "final",
                );
                // Finalize SCF info
                let final_density = spin_summed_density(&wfn);
                let final_dipole = compute_density_dipole(&final_density, dipole_integrals);
                scf_info.finalize(energy, &wfn, Some(final_dipole));

                // Compute energy-weighted density for gradient/stress calculations
                let mut wfn_final = wfn;
                wfn_final.update_energy_weighted_density();

                return Ok(ScfResult {
                    status,
                    iterations: iter + 1,
                    energy,
                    wavefunction: wfn_final,
                    final_potential: last_potential,
                    delta_e,
                    delta_p,
                    info: scf_info,
                });
            }
            ConvergenceStatus::MaxIterationsReached => {
                debug_print_atomic_multipoles_if_requested(
                    &wfn, structure, "max-iter", None, "final",
                );
                let final_density = spin_summed_density(&wfn);
                let final_dipole = compute_density_dipole(&final_density, dipole_integrals);
                scf_info.finalize(energy, &wfn, Some(final_dipole));

                // Compute energy-weighted density for gradient/stress calculations
                let mut wfn_final = wfn;
                wfn_final.update_energy_weighted_density();

                return Ok(ScfResult {
                    status,
                    iterations: iter + 1,
                    energy,
                    wavefunction: wfn_final,
                    final_potential: last_potential,
                    delta_e,
                    delta_p,
                    info: scf_info,
                });
            }
            _ => continue,
        }
    }

    // Max iterations reached
    debug_print_atomic_multipoles_if_requested(&wfn, structure, "max-iter", None, "final");
    let final_density = spin_summed_density(&wfn);
    let final_dipole = compute_density_dipole(&final_density, dipole_integrals);
    scf_info.finalize(energy_prev, &wfn, Some(final_dipole));

    // Compute energy-weighted density for gradient/stress calculations
    let mut wfn_final = wfn;
    wfn_final.update_energy_weighted_density();

    Ok(ScfResult {
        status: ConvergenceStatus::MaxIterationsReached,
        iterations: settings.convergence.max_iter,
        energy: energy_prev,
        wavefunction: wfn_final,
        final_potential: last_potential,
        delta_e: 0.0,
        delta_p: 0.0,
        info: scf_info,
    })
}

fn debug_print_projectors_if_requested(iter: usize, wfn: &Wavefunction) {
    if std::env::var("CTB_DEBUG_PROJECTOR").is_err() || wfn.nspin != 1 {
        return;
    }

    let Some((reduced_matrix, reduced_eigenvalues, reduced_vectors)) =
        crate::lapack::take_last_sygvr_reduced_solution()
    else {
        return;
    };
    let Some(coeffs) = wfn.coeff.first() else {
        return;
    };
    let Some(focc) = wfn.focc.first() else {
        return;
    };

    let mut reduced_vectors_dbg = reduced_vectors.clone();
    canonicalize_vector_signs_debug(&mut reduced_vectors_dbg);

    let (e1, e2, e3, e4, homo_idx, lumo_idx, ehomo, elumo) =
        reduced_eigenvalue_snapshot(&reduced_eigenvalues, focc);
    let (y11, y21, y31, y12, y22, y32, y1h, y2h, y3h, y1l, y2l, y3l) =
        reduced_vector_snapshot(&reduced_vectors_dbg, focc);
    let (hm_fro, hm_trace, hm11, hm12, hm22, hmhh, hmhl, hmll) =
        reduced_matrix_snapshot(&reduced_matrix, focc);
    let reduced_projector = build_projector_matrix(&reduced_vectors_dbg, focc);
    let ao_projector = build_projector_matrix(coeffs, focc);
    let (reduced_norm, reduced_trace, reduced_p11, reduced_p12, reduced_p22) =
        matrix_snapshot(&reduced_projector);
    let (ao_norm, ao_trace, ao_p11, ao_p12, ao_p22) = matrix_snapshot(&ao_projector);

    eprintln!(
        "DBG_SCF_REDUCED_MATRIX iter={} fro={:.16e} trace={:.16e} h11={:.16e} h12={:.16e} h22={:.16e} hhh={:.16e} hhl={:.16e} hll={:.16e}",
        iter, hm_fro, hm_trace, hm11, hm12, hm22, hmhh, hmhl, hmll
    );
    eprintln!(
        "DBG_SCF_REDUCED_EVAL iter={} e1={:.16e} e2={:.16e} e3={:.16e} e4={:.16e} homo_idx={:.1} lumo_idx={:.1} ehomo={:.16e} elumo={:.16e}",
        iter, e1, e2, e3, e4, homo_idx, lumo_idx, ehomo, elumo
    );
    eprintln!(
        "DBG_SCF_REDUCED_Y iter={} y11={:.16e} y21={:.16e} y31={:.16e} y12={:.16e} y22={:.16e} y32={:.16e} y1h={:.16e} y2h={:.16e} y3h={:.16e} y1l={:.16e} y2l={:.16e} y3l={:.16e}",
        iter, y11, y21, y31, y12, y22, y32, y1h, y2h, y3h, y1l, y2l, y3l
    );
    eprintln!(
        "DBG_SCF_REDUCED_PROJECTOR iter={} fro={:.16e} trace={:.16e} p11={:.16e} p12={:.16e} p22={:.16e}",
        iter, reduced_norm, reduced_trace, reduced_p11, reduced_p12, reduced_p22
    );
    eprintln!(
        "DBG_SCF_AO_PROJECTOR iter={} fro={:.16e} trace={:.16e} p11={:.16e} p12={:.16e} p22={:.16e}",
        iter, ao_norm, ao_trace, ao_p11, ao_p12, ao_p22
    );
}

fn debug_print_fock_if_requested(iter: usize, fock: &Array2<f64>) {
    if std::env::var("CTB_DEBUG_FOCK").is_err() {
        return;
    }

    let (fro, trace, h11, h12, h22) = matrix_snapshot(fock);
    eprintln!(
        "DBG_SCF_FOCK iter={} fro={:.16e} trace={:.16e} h11={:.16e} h12={:.16e} h22={:.16e}",
        iter, fro, trace, h11, h12, h22
    );
}

fn build_projector_matrix(coeffs: &Array2<f64>, focc: &Array1<f64>) -> Array2<f64> {
    let nocc = coeffs.ncols().min(focc.len());
    if coeffs.nrows() == 0 || nocc == 0 {
        return Array2::zeros((coeffs.nrows(), coeffs.nrows()));
    }

    let occ = focc.slice(ndarray::s![..nocc]).to_owned();
    let coeffs = coeffs.slice(ndarray::s![.., ..nocc]).to_owned();
    coeffs.dot(&Array2::from_diag(&occ)).dot(&coeffs.t())
}

fn reduced_eigenvalue_snapshot(
    eigenvalues: &Array1<f64>,
    focc: &Array1<f64>,
) -> (f64, f64, f64, f64, f64, f64, f64, f64) {
    let e1 = eigenvalues.get(0).copied().unwrap_or(0.0);
    let e2 = eigenvalues.get(1).copied().unwrap_or(0.0);
    let e3 = eigenvalues.get(2).copied().unwrap_or(0.0);
    let e4 = eigenvalues.get(3).copied().unwrap_or(0.0);
    let homo = last_occupied_index(focc, eigenvalues.len());
    let lumo = homo.and_then(|idx| (idx + 1 < eigenvalues.len()).then_some(idx + 1));
    let homo_idx = homo.map_or(0.0, |idx| (idx + 1) as f64);
    let lumo_idx = lumo.map_or(0.0, |idx| (idx + 1) as f64);
    let ehomo = homo
        .and_then(|idx| eigenvalues.get(idx))
        .copied()
        .unwrap_or(0.0);
    let elumo = lumo
        .and_then(|idx| eigenvalues.get(idx))
        .copied()
        .unwrap_or(0.0);
    (e1, e2, e3, e4, homo_idx, lumo_idx, ehomo, elumo)
}

fn reduced_vector_snapshot(
    vectors: &Array2<f64>,
    focc: &Array1<f64>,
) -> (f64, f64, f64, f64, f64, f64, f64, f64, f64, f64, f64, f64) {
    let homo = last_occupied_index(focc, vectors.ncols());
    let lumo = homo.and_then(|idx| (idx + 1 < vectors.ncols()).then_some(idx + 1));
    (
        vector_entry(vectors, 0, 0),
        vector_entry(vectors, 1, 0),
        vector_entry(vectors, 2, 0),
        vector_entry(vectors, 0, 1),
        vector_entry(vectors, 1, 1),
        vector_entry(vectors, 2, 1),
        homo.map_or(0.0, |col| vector_entry(vectors, 0, col)),
        homo.map_or(0.0, |col| vector_entry(vectors, 1, col)),
        homo.map_or(0.0, |col| vector_entry(vectors, 2, col)),
        lumo.map_or(0.0, |col| vector_entry(vectors, 0, col)),
        lumo.map_or(0.0, |col| vector_entry(vectors, 1, col)),
        lumo.map_or(0.0, |col| vector_entry(vectors, 2, col)),
    )
}

fn reduced_matrix_snapshot(
    matrix: &Array2<f64>,
    focc: &Array1<f64>,
) -> (f64, f64, f64, f64, f64, f64, f64, f64) {
    let homo = last_occupied_index(focc, matrix.ncols());
    let lumo = homo.and_then(|idx| (idx + 1 < matrix.ncols()).then_some(idx + 1));
    let trace = (0..matrix.nrows().min(matrix.ncols()))
        .map(|idx| matrix[[idx, idx]])
        .sum::<f64>();
    let fro = matrix.iter().map(|value| value * value).sum::<f64>().sqrt();
    (
        fro,
        trace,
        matrix.get((0, 0)).copied().unwrap_or(0.0),
        matrix.get((0, 1)).copied().unwrap_or(0.0),
        matrix.get((1, 1)).copied().unwrap_or(0.0),
        homo.and_then(|idx| matrix.get((idx, idx)).copied())
            .unwrap_or(0.0),
        homo.and_then(|h| lumo.and_then(|l| matrix.get((h, l)).copied()))
            .unwrap_or(0.0),
        lumo.and_then(|idx| matrix.get((idx, idx)).copied())
            .unwrap_or(0.0),
    )
}

fn canonicalize_vector_signs_debug(vectors: &mut Array2<f64>) {
    for col in 0..vectors.ncols() {
        let mut pivot_row = 0usize;
        let mut pivot_abs = 0.0_f64;
        for row in 0..vectors.nrows() {
            let value_abs = vectors[[row, col]].abs();
            if value_abs > pivot_abs {
                pivot_abs = value_abs;
                pivot_row = row;
            }
        }

        if pivot_abs > 0.0 && vectors[[pivot_row, col]] < 0.0 {
            for row in 0..vectors.nrows() {
                vectors[[row, col]] = -vectors[[row, col]];
            }
        }
    }
}

fn last_occupied_index(focc: &Array1<f64>, ncols: usize) -> Option<usize> {
    let n = focc.len().min(ncols);
    (0..n).rfind(|&idx| focc[idx].abs() > 1.0e-12)
}

fn vector_entry(vectors: &Array2<f64>, row: usize, col: usize) -> f64 {
    vectors.get((row, col)).copied().unwrap_or(0.0)
}

fn matrix_snapshot(matrix: &Array2<f64>) -> (f64, f64, f64, f64, f64) {
    let fro = matrix.iter().map(|value| value * value).sum::<f64>().sqrt();
    let trace = matrix.diag().sum();
    let p11 = matrix.get((0, 0)).copied().unwrap_or(0.0);
    let p12 = matrix.get((0, 1)).copied().unwrap_or(0.0);
    let p22 = matrix.get((1, 1)).copied().unwrap_or(0.0);
    (fro, trace, p11, p12, p22)
}

fn debug_print_atomic_multipoles_if_requested(
    wfn: &Wavefunction,
    structure: &Structure,
    label: &str,
    iter: Option<usize>,
    phase: &str,
) {
    let debug_full = std::env::var("CTB_DEBUG_MULTIPOLE").is_ok();
    let debug_iter = std::env::var("CTB_DEBUG_MULTIPOLE_ITER").is_ok();
    if !debug_full && !debug_iter {
        return;
    }

    let nat = structure
        .natoms
        .min(wfn.dpat.first().map(|d| d.ncols()).unwrap_or(0))
        .min(wfn.qpat.first().map(|q| q.ncols()).unwrap_or(0))
        .min(wfn.qat.first().map(|q| q.len()).unwrap_or(0));
    if nat == 0 {
        return;
    }

    // Match Fortran TBLITE_DEBUG_MPSTATE diagnostics for direct term parity checks.
    let mut qnorm2 = 0.0_f64;
    let mut dnorm2 = 0.0_f64;
    let mut qpnorm2 = 0.0_f64;
    for iat in 0..nat {
        let q = wfn
            .qat
            .get(0)
            .and_then(|v| v.get(iat))
            .copied()
            .unwrap_or(0.0);
        qnorm2 += q * q;

        let dx = wfn
            .dpat
            .get(0)
            .and_then(|d| d.get((0, iat)))
            .copied()
            .unwrap_or(0.0);
        let dy = wfn
            .dpat
            .get(0)
            .and_then(|d| d.get((1, iat)))
            .copied()
            .unwrap_or(0.0);
        let dz = wfn
            .dpat
            .get(0)
            .and_then(|d| d.get((2, iat)))
            .copied()
            .unwrap_or(0.0);
        dnorm2 += dx * dx + dy * dy + dz * dz;

        // Internal order (xx,xy,xz,yy,yz,zz) -> Fortran (xx,xy,yy,xz,yz,zz)
        let q_xx = wfn
            .qpat
            .get(0)
            .and_then(|m| m.get((0, iat)))
            .copied()
            .unwrap_or(0.0);
        let q_xy = wfn
            .qpat
            .get(0)
            .and_then(|m| m.get((1, iat)))
            .copied()
            .unwrap_or(0.0);
        let q_xz = wfn
            .qpat
            .get(0)
            .and_then(|m| m.get((2, iat)))
            .copied()
            .unwrap_or(0.0);
        let q_yy = wfn
            .qpat
            .get(0)
            .and_then(|m| m.get((3, iat)))
            .copied()
            .unwrap_or(0.0);
        let q_yz = wfn
            .qpat
            .get(0)
            .and_then(|m| m.get((4, iat)))
            .copied()
            .unwrap_or(0.0);
        let q_zz = wfn
            .qpat
            .get(0)
            .and_then(|m| m.get((5, iat)))
            .copied()
            .unwrap_or(0.0);
        qpnorm2 +=
            q_xx * q_xx + q_xy * q_xy + q_yy * q_yy + q_xz * q_xz + q_yz * q_yz + q_zz * q_zz;
    }
    eprintln!(
        "DBG_MPSTATE_NORMS {:.12} {:.12} {:.12}",
        qnorm2.sqrt(),
        dnorm2.sqrt(),
        qpnorm2.sqrt()
    );
    if nat > 0 {
        let q = wfn
            .qat
            .get(0)
            .and_then(|v| v.get(0))
            .copied()
            .unwrap_or(0.0);
        let dx = wfn
            .dpat
            .get(0)
            .and_then(|d| d.get((0, 0)))
            .copied()
            .unwrap_or(0.0);
        let dy = wfn
            .dpat
            .get(0)
            .and_then(|d| d.get((1, 0)))
            .copied()
            .unwrap_or(0.0);
        let dz = wfn
            .dpat
            .get(0)
            .and_then(|d| d.get((2, 0)))
            .copied()
            .unwrap_or(0.0);
        let q_xx = wfn
            .qpat
            .get(0)
            .and_then(|m| m.get((0, 0)))
            .copied()
            .unwrap_or(0.0);
        let q_xy = wfn
            .qpat
            .get(0)
            .and_then(|m| m.get((1, 0)))
            .copied()
            .unwrap_or(0.0);
        eprintln!(
            "DBG_MPSTATE_A1 {:.12} {:.12} {:.12} {:.12} {:.12} {:.12}",
            q, dx, dy, dz, q_xx, q_xy
        );
    }

    if let Some(iter) = iter {
        let (qsh_norm, qsh1, qsh2) = shell_charge_debug_summary(wfn, 0);
        let (qsh_mag_norm, qsh_mag1, qsh_mag2) = shell_charge_debug_summary(wfn, 1);
        let qat_norm = qnorm2.sqrt();
        let qat_mag_norm = wfn
            .qat
            .get(1)
            .map(|q| q.iter().map(|v| v * v).sum::<f64>().sqrt())
            .unwrap_or(0.0);
        let qat1 = wfn
            .qat
            .get(0)
            .and_then(|v| v.get(0))
            .copied()
            .unwrap_or(0.0);
        let qat2 = wfn
            .qat
            .get(0)
            .and_then(|v| v.get(1))
            .copied()
            .unwrap_or(0.0);
        let qat_mag1 = wfn
            .qat
            .get(1)
            .and_then(|v| v.get(0))
            .copied()
            .unwrap_or(0.0);
        let qat_mag2 = wfn
            .qat
            .get(1)
            .and_then(|v| v.get(1))
            .copied()
            .unwrap_or(0.0);
        let dpat_x = wfn
            .dpat
            .get(0)
            .and_then(|d| d.get((0, 0)))
            .copied()
            .unwrap_or(0.0);
        let dpat_y = wfn
            .dpat
            .get(0)
            .and_then(|d| d.get((1, 0)))
            .copied()
            .unwrap_or(0.0);
        let dpat_z = wfn
            .dpat
            .get(0)
            .and_then(|d| d.get((2, 0)))
            .copied()
            .unwrap_or(0.0);
        let qpat_xx = wfn
            .qpat
            .get(0)
            .and_then(|m| m.get((0, 0)))
            .copied()
            .unwrap_or(0.0);
        let qpat_xy = wfn
            .qpat
            .get(0)
            .and_then(|m| m.get((1, 0)))
            .copied()
            .unwrap_or(0.0);
        eprintln!(
            "DBG_SCF_STATE iter={} phase={} qsh_norm={:.16e} qsh1={:.16e} qsh2={:.16e} qsh_mag_norm={:.16e} qsh_mag1={:.16e} qsh_mag2={:.16e} qat_norm={:.16e} qat1={:.16e} qat2={:.16e} qat_mag_norm={:.16e} qat_mag1={:.16e} qat_mag2={:.16e} dpat_norm={:.16e} dpat_x={:.16e} dpat_y={:.16e} dpat_z={:.16e} qpat_norm={:.16e} qpat_xx={:.16e} qpat_xy={:.16e}",
            iter,
            phase,
            qsh_norm,
            qsh1,
            qsh2,
            qsh_mag_norm,
            qsh_mag1,
            qsh_mag2,
            qat_norm,
            qat1,
            qat2,
            qat_mag_norm,
            qat_mag1,
            qat_mag2,
            dnorm2.sqrt(),
            dpat_x,
            dpat_y,
            dpat_z,
            qpnorm2.sqrt(),
            qpat_xx,
            qpat_xy
        );
    }

    if !debug_full {
        return;
    }

    eprintln!("  [multipole:{label}] atomic channels (Fortran q-order xx,xy,yy,xz,yz,zz)");
    for iat in 0..nat {
        let z = structure.elements[iat].atomic_number();
        let q = wfn
            .qat
            .get(0)
            .and_then(|v| v.get(iat))
            .copied()
            .unwrap_or(0.0);
        let dx = wfn
            .dpat
            .get(0)
            .and_then(|d| d.get((0, iat)))
            .copied()
            .unwrap_or(0.0);
        let dy = wfn
            .dpat
            .get(0)
            .and_then(|d| d.get((1, iat)))
            .copied()
            .unwrap_or(0.0);
        let dz = wfn
            .dpat
            .get(0)
            .and_then(|d| d.get((2, iat)))
            .copied()
            .unwrap_or(0.0);

        // Internal order is (xx,xy,xz,yy,yz,zz); print in Fortran order.
        let q_xx = wfn
            .qpat
            .get(0)
            .and_then(|m| m.get((0, iat)))
            .copied()
            .unwrap_or(0.0);
        let q_xy = wfn
            .qpat
            .get(0)
            .and_then(|m| m.get((1, iat)))
            .copied()
            .unwrap_or(0.0);
        let q_xz = wfn
            .qpat
            .get(0)
            .and_then(|m| m.get((2, iat)))
            .copied()
            .unwrap_or(0.0);
        let q_yy = wfn
            .qpat
            .get(0)
            .and_then(|m| m.get((3, iat)))
            .copied()
            .unwrap_or(0.0);
        let q_yz = wfn
            .qpat
            .get(0)
            .and_then(|m| m.get((4, iat)))
            .copied()
            .unwrap_or(0.0);
        let q_zz = wfn
            .qpat
            .get(0)
            .and_then(|m| m.get((5, iat)))
            .copied()
            .unwrap_or(0.0);

        eprintln!(
            "    atom {:>3} Z={:>2} q={:+.8} d=({:+.8},{:+.8},{:+.8}) q=({:+.8},{:+.8},{:+.8},{:+.8},{:+.8},{:+.8})",
            iat + 1,
            z,
            q,
            dx,
            dy,
            dz,
            q_xx,
            q_xy,
            q_yy,
            q_xz,
            q_yz,
            q_zz
        );
    }
}

fn shell_charge_debug_summary(wfn: &Wavefunction, channel: usize) -> (f64, f64, f64) {
    let Some(qsh) = wfn.qsh.get(channel) else {
        return (0.0, 0.0, 0.0);
    };
    let norm = qsh.iter().map(|q| q * q).sum::<f64>().sqrt();
    let q1 = qsh.get(0).copied().unwrap_or(0.0);
    let q2 = qsh.get(1).copied().unwrap_or(0.0);
    (norm, q1, q2)
}

#[derive(Debug, Clone, Copy)]
struct SpinOccupation {
    nspin: usize,
    nuhf: usize,
    nalpha: usize,
    nbeta: usize,
}

fn validate_spin_occupation_model(
    structure: &Structure,
    total_electrons: usize,
) -> Result<SpinOccupation> {
    let requested_unpaired = structure.num_unpaired;

    if requested_unpaired > total_electrons {
        return Err(Error::InvalidInput(format!(
            "num_unpaired ({}) cannot exceed electron count ({})",
            requested_unpaired, total_electrons
        )));
    }

    let nuhf = if requested_unpaired % 2 == total_electrons % 2 {
        requested_unpaired
    } else if requested_unpaired != 0 {
        return Err(Error::InvalidInput(format!(
            "invalid spin request: nelectrons={} num_unpaired={} has incompatible parity for alpha/beta occupations",
            total_electrons, requested_unpaired
        )));
    } else {
        total_electrons % 2
    };

    let nalpha = (total_electrons + nuhf) / 2;
    let nbeta = (total_electrons - nuhf) / 2;
    let nspin = if nuhf > 0 { 2 } else { 1 };

    Ok(SpinOccupation {
        nspin,
        nuhf,
        nalpha,
        nbeta,
    })
}

fn apply_spin_occupation_to_wavefunction(
    wfn: &mut Wavefunction,
    spin: SpinOccupation,
    nocc: usize,
) {
    wfn.nuhf = spin.nuhf as f64;
    wfn.initialize_occupation(nocc, spin.nspin);

    for occ in &mut wfn.focc {
        occ.fill(0.0);
    }

    if spin.nspin == 1 {
        for i in 0..spin.nalpha.min(wfn.focc[0].len()) {
            wfn.focc[0][i] = 2.0;
        }
    } else {
        for i in 0..spin.nalpha.min(wfn.focc[0].len()) {
            wfn.focc[0][i] = 1.0;
        }
        for i in 0..spin.nbeta.min(wfn.focc[1].len()) {
            wfn.focc[1][i] = 1.0;
        }
    }
}

fn spin_summed_density(wfn: &Wavefunction) -> Array2<f64> {
    let mut total = wfn.density[0].clone();
    for density in wfn.density.iter().skip(1) {
        total += density;
    }
    total
}

fn refresh_total_charge_channels(wfn: &mut Wavefunction, overlap: &Array2<f64>, basis: &BasisSet) {
    if wfn.qsh.is_empty() {
        recompute_atomic_charges_from_shell(wfn, basis);
        return;
    }

    let nsh = wfn.n0sh.len();
    let nspin = wfn.nspin.min(wfn.density.len()).min(wfn.qsh.len());
    let nao = overlap.nrows().min(overlap.ncols());
    let mut qsh_channels = Array2::zeros((nsh, nspin.max(1)));

    for ispin in 0..nspin {
        let Some(density) = wfn.density.get(ispin) else {
            continue;
        };
        if density.nrows() != nao || density.ncols() != nao {
            continue;
        }
        let max_mu = nao.min(wfn.ao_to_shell.len());
        for mu in 0..max_mu {
            let ish = wfn.ao_to_shell[mu];
            if ish >= nsh {
                continue;
            }
            let mut pop = 0.0;
            for nu in 0..nao {
                pop += density[[nu, mu]] * overlap[[nu, mu]];
            }
            qsh_channels[[ish, ispin]] -= pop;
        }
    }

    if nspin == 2 {
        updown_to_magnet_2(&mut qsh_channels);
    }
    for ish in 0..nsh {
        qsh_channels[[ish, 0]] += wfn.n0sh[ish];
    }

    for ispin in 0..wfn.qsh.len() {
        if let Some(dst) = wfn.qsh.get_mut(ispin) {
            dst.fill(0.0);
            if ispin < qsh_channels.ncols() {
                let ncopy = dst.len().min(qsh_channels.nrows());
                for ish in 0..ncopy {
                    dst[ish] = qsh_channels[[ish, ispin]];
                }
            }
        }
    }

    recompute_atomic_charges_from_shell(wfn, basis);
}

fn refresh_atomic_multipole_channels(
    wfn: &mut Wavefunction,
    basis: &BasisSet,
    dipole_integrals: &[Array2<f64>; 3],
    quadrupole_integrals: &[Array2<f64>; 6],
) {
    let nat = wfn.n0at.len().max(wfn.atomic_numbers.len());
    if nat == 0 || basis.nao() == 0 {
        return;
    }

    let nspin = wfn
        .nspin
        .min(wfn.density.len())
        .min(wfn.dpat.len())
        .min(wfn.qpat.len());
    let mut dpat_channels = Array3::zeros((3, nat, nspin.max(1)));
    let mut qpat_channels = Array3::zeros((6, nat, nspin.max(1)));

    for ispin in 0..nspin {
        let Some(density) = wfn.density.get(ispin) else {
            continue;
        };
        let dpat =
            compute_mulliken_atomic_multipoles::<3>(density, dipole_integrals, &basis.ao2at, nat);
        let qpat = compute_mulliken_atomic_multipoles::<6>(
            density,
            quadrupole_integrals,
            &basis.ao2at,
            nat,
        );
        for ic in 0..3 {
            for iat in 0..nat {
                dpat_channels[[ic, iat, ispin]] = dpat[[ic, iat]];
            }
        }
        for ic in 0..6 {
            for iat in 0..nat {
                qpat_channels[[ic, iat, ispin]] = qpat[[ic, iat]];
            }
        }
    }

    if nspin == 2 {
        updown_to_magnet_3(&mut dpat_channels);
        updown_to_magnet_3(&mut qpat_channels);
    }

    for ispin in 0..wfn.dpat.len() {
        if let Some(dst) = wfn.dpat.get_mut(ispin) {
            dst.fill(0.0);
            if ispin < dpat_channels.shape()[2] {
                let ncomp = dst.nrows().min(dpat_channels.shape()[0]);
                let ncopy = dst.ncols().min(dpat_channels.shape()[1]);
                for ic in 0..ncomp {
                    for iat in 0..ncopy {
                        dst[[ic, iat]] = dpat_channels[[ic, iat, ispin]];
                    }
                }
            }
        }
        if let Some(dst) = wfn.qpat.get_mut(ispin) {
            dst.fill(0.0);
            if ispin < qpat_channels.shape()[2] {
                let ncomp = dst.nrows().min(qpat_channels.shape()[0]);
                let ncopy = dst.ncols().min(qpat_channels.shape()[1]);
                for ic in 0..ncomp {
                    for iat in 0..ncopy {
                        dst[[ic, iat]] = qpat_channels[[ic, iat, ispin]];
                    }
                }
            }
        }
    }
}

fn compute_mulliken_atomic_multipoles<const N: usize>(
    density: &Array2<f64>,
    multipole_integrals: &[Array2<f64>; N],
    ao_to_atom: &[usize],
    nat: usize,
) -> Array2<f64> {
    let mut mpat = Array2::zeros((N, nat));
    let nao = density.nrows();
    if nao == 0
        || density.ncols() != nao
        || multipole_integrals
            .iter()
            .any(|m| m.nrows() != nao || m.ncols() != nao)
    {
        return mpat;
    }

    let max_mu = nao.min(ao_to_atom.len());
    for mu in 0..max_mu {
        let iat = ao_to_atom[mu];
        if iat >= nat {
            continue;
        }
        for nu in 0..nao {
            let p = density[[nu, mu]];
            for ic in 0..N {
                mpat[[ic, iat]] -= p * multipole_integrals[ic][[nu, mu]];
            }
        }
    }

    mpat
}

fn flatten_atomic_tensor(channel: Option<&Array2<f64>>, ncomp: usize, nat: usize) -> Array1<f64> {
    let mut flat = Array1::zeros(ncomp * nat);
    let Some(src) = channel else {
        return flat;
    };
    let ncomp_eff = ncomp.min(src.nrows());
    let nat_eff = nat.min(src.ncols());
    for ic in 0..ncomp_eff {
        for iat in 0..nat_eff {
            flat[ic * nat + iat] = src[[ic, iat]];
        }
    }
    flat
}

fn unflatten_atomic_tensor(flat: &Array1<f64>, ncomp: usize, nat: usize, dst: &mut Array2<f64>) {
    let ncomp_eff = ncomp.min(dst.nrows());
    let nat_eff = nat.min(dst.ncols());
    let len = flat.len();
    for ic in 0..ncomp_eff {
        for iat in 0..nat_eff {
            let idx = ic * nat + iat;
            if idx < len {
                dst[[ic, iat]] = flat[idx];
            }
        }
    }
}

fn pack_mixed_state(
    wfn: &Wavefunction,
    basis: &BasisSet,
    nat: usize,
    include_multipoles: bool,
) -> Array1<f64> {
    let nsh = basis.nsh();
    let extra = if include_multipoles { 9 * nat } else { 0 };
    let per_spin = nsh + extra;
    let nspin = wfn.nspin.max(1);
    let mut mixed = Array1::zeros(nspin * per_spin);

    for ispin in 0..nspin {
        let base = ispin * per_spin;
        if let Some(qsh) = wfn.qsh.get(ispin) {
            let ncopy = nsh.min(qsh.len());
            for ish in 0..ncopy {
                mixed[base + ish] = qsh[ish];
            }
        }

        if include_multipoles {
            let dflat = flatten_atomic_tensor(wfn.dpat.get(ispin), 3, nat);
            let qflat = flatten_atomic_tensor(wfn.qpat.get(ispin), 6, nat);
            let mut off = base + nsh;
            for i in 0..dflat.len().min(3 * nat) {
                mixed[off + i] = dflat[i];
            }
            off += 3 * nat;
            for i in 0..qflat.len().min(6 * nat) {
                mixed[off + i] = qflat[i];
            }
        }
    }

    mixed
}

fn unpack_mixed_state(
    wfn: &mut Wavefunction,
    basis: &BasisSet,
    nat: usize,
    include_multipoles: bool,
    mixed: &Array1<f64>,
) {
    let nsh = basis.nsh();
    let extra = if include_multipoles { 9 * nat } else { 0 };
    let per_spin = nsh + extra;

    for ispin in 0..wfn.qsh.len() {
        if let Some(qsh) = wfn.qsh.get_mut(ispin) {
            qsh.fill(0.0);
            let base = ispin * per_spin;
            if base >= mixed.len() {
                continue;
            }
            let ncopy = nsh.min(qsh.len()).min(mixed.len() - base);
            for ish in 0..ncopy {
                qsh[ish] = mixed[base + ish];
            }
        }
    }
    recompute_atomic_charges_from_shell(wfn, basis);

    if !include_multipoles {
        return;
    }

    for ispin in 0..wfn.dpat.len() {
        let base = ispin * per_spin;
        let mut off = base + nsh;
        if let Some(d) = wfn.dpat.get_mut(ispin) {
            d.fill(0.0);
            let mut dflat = Array1::zeros(3 * nat);
            let ncopy = dflat.len().min(mixed.len().saturating_sub(off));
            for i in 0..ncopy {
                dflat[i] = mixed[off + i];
            }
            unflatten_atomic_tensor(&dflat, 3, nat, d);
        }
        off += 3 * nat;

        if let Some(q) = wfn.qpat.get_mut(ispin) {
            q.fill(0.0);
            let mut qflat = Array1::zeros(6 * nat);
            let ncopy = qflat.len().min(mixed.len().saturating_sub(off));
            for i in 0..ncopy {
                qflat[i] = mixed[off + i];
            }
            unflatten_atomic_tensor(&qflat, 6, nat, q);
        }
    }
}

fn recompute_atomic_charges_from_shell(wfn: &mut Wavefunction, basis: &BasisSet) {
    if wfn.qsh.is_empty() || wfn.qat.is_empty() {
        return;
    }

    let nspin = wfn.nspin.min(wfn.qat.len()).min(wfn.qsh.len());
    for ispin in 0..wfn.qat.len() {
        if let Some(qat) = wfn.qat.get_mut(ispin) {
            qat.fill(0.0);
            if ispin >= nspin {
                continue;
            }
            let Some(qsh) = wfn.qsh.get(ispin) else {
                continue;
            };
            let nsh = basis.sh2at.len().min(qsh.len());
            for ish in 0..nsh {
                let iat = basis.sh2at[ish];
                if iat < qat.len() {
                    qat[iat] += qsh[ish];
                }
            }
        }
    }
}

fn redistribute_spin_density_from_total(
    wfn: &mut Wavefunction,
    total_density: &Array2<f64>,
    spin: SpinOccupation,
) {
    if spin.nspin == 1 || wfn.nspin == 1 {
        wfn.density[0] = total_density.clone();
        return;
    }

    let nelec = spin.nalpha + spin.nbeta;
    if nelec == 0 {
        wfn.density[0].fill(0.0);
        wfn.density[1].fill(0.0);
        return;
    }

    let alpha_frac = spin.nalpha as f64 / nelec as f64;
    let beta_frac = spin.nbeta as f64 / nelec as f64;
    wfn.density[0] = total_density * alpha_frac;
    wfn.density[1] = total_density * beta_frac;
}

fn compute_density_dipole(
    density: &Array2<f64>,
    dipole_integrals: &[Array2<f64>; 3],
) -> Vector3<f64> {
    let dip = compute_dipoles(density, dipole_integrals);
    Vector3::new(dip[0], dip[1], dip[2])
}

/// Build integral bundle for structure (overlap, dipole, quadrupole)
///
/// Reference: tblite/src/tblite/scf/iterator.f90
pub fn build_integral_bundle_for_structure(
    basis: &BasisSet,
    structure: &Structure,
) -> Result<HamiltonianIntegrals> {
    // BasisSet already implements overlap::Basis, dipole::Basis, etc.
    Ok(HamiltonianIntegrals {
        overlap: compute_overlap(basis, structure, structure.lattice.as_ref())?,
        dipole: compute_dipole(basis, structure, structure.lattice.as_ref())?,
        quadrupole: compute_quadrupole(basis, structure, structure.lattice.as_ref())?,
    })
}

/// Initial guess from Fortran-style SAD populations.
fn initial_guess_sad(
    hamiltonian: &CoreHamiltonian,
    basis: &BasisSet,
    structure: &Structure,
    spin: SpinOccupation,
    target_electrons: usize,
) -> Result<Wavefunction> {
    let mut wfn = Wavefunction::new(basis, structure)?;
    initialize_reference_occupations(&mut wfn, hamiltonian, basis, structure);
    apply_spin_occupation_to_wavefunction(&mut wfn, spin, target_electrons);

    let qat = sad_guess_atomic_charges(structure.natoms, structure.total_charge);
    let qsh = shell_partition(&wfn.n0at, &wfn.n0sh, &basis.ish_at, &basis.nsh_at, &qat);
    wfn.qat[0] = qat;
    wfn.qsh[0] = qsh;

    Ok(wfn)
}

/// Initial guess from core Hamiltonian
fn initial_guess_core(
    hamiltonian: &CoreHamiltonian,
    basis: &BasisSet,
    structure: &Structure,
    spin: SpinOccupation,
    target_electrons: usize,
    cn: Option<&[f64]>,
) -> Result<Wavefunction> {
    // Compute overlap and core Hamiltonian matrix
    let integrals = build_integral_bundle_for_structure(basis, structure)?;
    let overlap = &integrals.overlap;
    let h0 = build_core_hamiltonian(hamiltonian, basis, structure, &integrals, cn)?;

    // Solve H0 * C = S * C * E
    let (energies, coeffs) = solve_generalized_eigenvalue(&h0, overlap)?;

    // Create wavefunction with these coefficients
    let mut wfn = Wavefunction::new(basis, structure)?;
    initialize_reference_occupations(&mut wfn, hamiltonian, basis, structure);
    apply_spin_occupation_to_wavefunction(&mut wfn, spin, target_electrons);
    for ispin in 0..wfn.nspin {
        wfn.coeff[ispin] = coeffs.clone();
        wfn.emo[ispin] = energies.clone();
    }

    // Compute initial density
    wfn.update_density();

    Ok(wfn)
}

/// Initial guess from an atomic density superposition.
///
/// Constructs an initial density matrix by superposing pre-computed atomic densities.
/// This provides a better initial guess than the core Hamiltonian for many systems.
fn initial_guess_atomic(
    hamiltonian: &CoreHamiltonian,
    basis: &BasisSet,
    structure: &Structure,
    spin: SpinOccupation,
    target_electrons: usize,
    cn: Option<&[f64]>,
) -> Result<Wavefunction> {
    // Start with a wavefunction initialized to zero density
    let mut wfn = Wavefunction::new(basis, structure)?;
    initialize_reference_occupations(&mut wfn, hamiltonian, basis, structure);
    apply_spin_occupation_to_wavefunction(&mut wfn, spin, target_electrons);

    let nao = basis.nao();
    let mut total_density = ndarray::Array2::zeros((nao, nao));

    // Collect unique elements in the system for atomic SCF cache
    let mut unique_elements: Vec<mctc::io::Element> = Vec::new();
    for element in structure.elements.iter() {
        if !unique_elements.contains(element) {
            unique_elements.push(*element);
        }
    }

    // Cache for atomic densities (computed on-demand)
    let mut atomic_densities: std::collections::HashMap<mctc::io::Element, ndarray::Array2<f64>> =
        std::collections::HashMap::new();

    // Build total density from superposition of atomic densities
    for (iat, element) in structure.elements.iter().enumerate() {
        // Get or compute atomic density for this element
        let atomic_density = if let Some(density) = atomic_densities.get(element) {
            density.clone()
        } else {
            let density = compute_atomic_density(*element, basis, structure)?;
            atomic_densities.insert(*element, density.clone());
            density
        };

        // Map atomic basis functions to molecular basis functions
        // Get basis function range for this atom
        let ishell_start = basis.ish_at[iat];
        let nshells = basis.nsh_at[iat];

        // Map from atomic basis function index to molecular basis function index
        let mut local_to_global: Vec<usize> = Vec::new();
        for ish in ishell_start..(ishell_start + nshells) {
            let iao = basis.iao_sh[ish];
            let nao = basis.nao_sh[ish];
            for local_idx in 0..nao {
                local_to_global.push(iao + local_idx);
            }
        }

        // Add atomic density contribution to total density
        let atomic_nao = local_to_global.len();
        for i in 0..atomic_nao {
            let gi = local_to_global[i];
            for j in 0..atomic_nao {
                let gj = local_to_global[j];
                total_density[[gi, gj]] += atomic_density[[i, j]];
            }
        }
    }

    // Set the wavefunction density
    wfn.density[0] = total_density;

    // Now diagonalize the density matrix to get MO coefficients and energies
    // This requires computing the Fock matrix from the initial density
    let integrals = build_integral_bundle_for_structure(basis, structure)?;
    let overlap = &integrals.overlap;
    refresh_total_charge_channels(&mut wfn, overlap, basis);
    let fock = build_fock_matrix(hamiltonian, &wfn, overlap, structure, basis, &integrals, cn)?;

    // Solve H * C = S * C * E to get orbital energies and coefficients
    let (energies, coeffs) = solve_generalized_eigenvalue(&fock, overlap)?;

    // Update wavefunction with computed MOs
    for ispin in 0..wfn.nspin {
        wfn.coeff[ispin] = coeffs.clone();
        wfn.emo[ispin] = energies.clone();
    }

    // Recompute density from MO coefficients and occupations
    wfn.update_density();

    Ok(wfn)
}

/// Initial guess from EEQ charges and shell partitioning.
///
/// This path initializes atomic/shell SCC channels from EEQ and performs one
/// diagonalization of the EEQ-shifted Fock matrix to build a consistent density.
fn initial_guess_eeq(
    hamiltonian: &CoreHamiltonian,
    basis: &BasisSet,
    structure: &Structure,
    spin: SpinOccupation,
    target_electrons: usize,
    cn: Option<&[f64]>,
) -> Result<Wavefunction> {
    let mut wfn = Wavefunction::new(basis, structure)?;
    initialize_reference_occupations(&mut wfn, hamiltonian, basis, structure);
    apply_spin_occupation_to_wavefunction(&mut wfn, spin, target_electrons);

    let (qat, qsh) = eeq_guess_shell_charges(
        structure,
        &wfn.n0at,
        &wfn.n0sh,
        &basis.ish_at,
        &basis.nsh_at,
    )?;
    wfn.qat[0] = qat;
    wfn.qsh[0] = qsh;

    let integrals = build_integral_bundle_for_structure(basis, structure)?;
    let overlap = &integrals.overlap;
    let fock = build_fock_matrix(hamiltonian, &wfn, overlap, structure, basis, &integrals, cn)?;
    let (energies, coeffs) = solve_generalized_eigenvalue(&fock, overlap)?;
    for ispin in 0..wfn.nspin {
        wfn.coeff[ispin] = coeffs.clone();
        wfn.emo[ispin] = energies.clone();
    }
    wfn.update_density();
    Ok(wfn)
}

/// Compute atomic density for a single element
///
/// This function solves the atomic SCF problem for a single atom
/// to obtain its electron density in the molecular basis.
fn compute_atomic_density(
    element: mctc::io::Element,
    basis: &BasisSet,
    _structure: &Structure,
) -> Result<ndarray::Array2<f64>> {
    use ndarray::Array2;

    // Get atomic number and electron count
    let atomic_number = element.atomic_number() as usize;
    let n_electrons = atomic_number;

    // Create a minimal structure with just this atom
    let atomic_structure =
        Structure::new(vec![element], vec![nalgebra::Point3::new(0.0, 0.0, 0.0)])?;

    // Build atomic Hamiltonian
    let atomic_hamiltonian = CoreHamiltonian::new_gfn2(&atomic_structure, basis)?;

    // Get atomic overlap
    let atomic_integrals = build_integral_bundle_for_structure(basis, &atomic_structure)?;
    let atomic_overlap = &atomic_integrals.overlap;

    // Get atomic core Hamiltonian
    let atomic_h0 = build_core_hamiltonian(
        &atomic_hamiltonian,
        basis,
        &atomic_structure,
        &atomic_integrals,
        None,
    )?;

    // Solve atomic SCF
    let (atomic_energies, atomic_coeffs) =
        solve_generalized_eigenvalue(&atomic_h0, atomic_overlap)?;

    // Determine occupied orbitals (neutral atom)
    // For RHF: 2 electrons per MO
    let n_occ = (n_electrons + 1) / 2; // Ceiling division for odd electrons

    // Build atomic density matrix
    let nao = atomic_coeffs.nrows();
    let mut density = Array2::zeros((nao, nao));

    // P = sum_i C_i * C_i^T * occupation
    for i in 0..n_occ.min(atomic_energies.len()) {
        let occ = if i * 2 < n_electrons { 2.0 } else { 1.0 };
        let c_i = atomic_coeffs.column(i);
        for mu in 0..nao {
            for nu in 0..nao {
                density[[mu, nu]] += occ * c_i[mu] * c_i[nu];
            }
        }
    }

    Ok(density)
}

fn initialize_reference_occupations(
    wfn: &mut Wavefunction,
    hamiltonian: &CoreHamiltonian,
    basis: &BasisSet,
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
        let type_i = hamiltonian
            .element_map
            .iter()
            .position(|&e| e == element)
            .unwrap_or(0);

        let is = basis.ish_at[iat];
        let nsh_local = basis
            .nsh_at
            .get(iat)
            .copied()
            .unwrap_or(0)
            .min(hamiltonian.mshell);

        let mut atom_ref = 0.0;
        for local_ish in 0..nsh_local {
            let ref_occ =
                if local_ish < hamiltonian.refocc.nrows() && type_i < hamiltonian.refocc.ncols() {
                    hamiltonian.refocc[[local_ish, type_i]]
                } else {
                    0.0
                };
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

fn reference_electron_count(
    hamiltonian: &CoreHamiltonian,
    basis: &BasisSet,
    structure: &Structure,
) -> usize {
    let mut nocc = -structure.total_charge;

    for iat in 0..structure.natoms {
        let element = structure.elements[iat];
        let type_i = hamiltonian
            .element_map
            .iter()
            .position(|&e| e == element)
            .unwrap_or(0);
        let nsh_local = basis
            .nsh_at
            .get(iat)
            .copied()
            .unwrap_or(0)
            .min(hamiltonian.mshell);

        for local_ish in 0..nsh_local {
            if local_ish < hamiltonian.refocc.nrows() && type_i < hamiltonian.refocc.ncols() {
                nocc += hamiltonian.refocc[[local_ish, type_i]];
            }
        }
    }

    nocc.round().max(0.0) as usize
}

/// Initial guess from restart file
///
/// Reads the wavefunction (MO coefficients, energies, and density)
/// from a previous calculation saved to disk.
fn initial_guess_restart(
    path: &str,
    hamiltonian: &CoreHamiltonian,
    basis: &BasisSet,
    structure: &Structure,
    spin: SpinOccupation,
    target_electrons: usize,
) -> Result<Wavefunction> {
    let restart_data = load_restart_data(path)?;
    validate_restart_compatibility(&restart_data, basis, structure)?;

    let mut wfn = Wavefunction::new(basis, structure)?;
    initialize_reference_occupations(&mut wfn, hamiltonian, basis, structure);
    apply_spin_occupation_to_wavefunction(&mut wfn, spin, target_electrons);

    let coeffs = restart_data.unflatten_coefficients();
    for ispin in 0..wfn.nspin {
        wfn.coeff[ispin] = coeffs.clone();
        wfn.emo[ispin] = ndarray::Array1::from(restart_data.orbital_energies.clone());
    }
    if !wfn.focc.is_empty() {
        wfn.focc[0] = ndarray::Array1::from(restart_data.occupation_numbers.clone());
    }
    wfn.update_density();
    Ok(wfn)
}

/// Validate that restart data is compatible with current system
fn validate_restart_compatibility(
    restart_data: &RestartData,
    basis: &BasisSet,
    structure: &Structure,
) -> Result<()> {
    // Check number of atoms
    if restart_data.nat != structure.natoms {
        return Err(Error::InvalidInput(format!(
            "Restart file atom count mismatch: expected {} atoms, found {}",
            structure.natoms, restart_data.nat
        )));
    }

    // Check element types
    for (i, (expected, actual)) in restart_data
        .elements
        .iter()
        .zip(structure.elements.iter())
        .enumerate()
    {
        let expected_z = *expected;
        let actual_z = actual.atomic_number() as u8;
        if expected_z != actual_z {
            return Err(Error::InvalidInput(format!(
                "Element mismatch at atom {}: restart file has Z={}, system has Z={}",
                i, expected_z, actual_z
            )));
        }
    }

    // Check basis size
    if restart_data.n_ao != basis.nao() {
        return Err(Error::InvalidInput(format!(
            "Basis size mismatch: restart file has {} AOs, system has {} AOs",
            restart_data.n_ao,
            basis.nao()
        )));
    }

    if restart_data.n_mo == 0 || restart_data.mo_coefficients.is_empty() {
        return Err(Error::InvalidInput(
            "Restart file is missing MO coefficient payload".to_string(),
        ));
    }

    if restart_data.orbital_energies.len() != restart_data.n_mo
        || restart_data.occupation_numbers.len() != restart_data.n_mo
    {
        return Err(Error::InvalidInput(format!(
            "Restart orbital dimensions are inconsistent: n_mo={} emo={} focc={}",
            restart_data.n_mo,
            restart_data.orbital_energies.len(),
            restart_data.occupation_numbers.len()
        )));
    }

    Ok(())
}

// Helper functions
fn compute_shell_selfenergy_from_cn(
    hamiltonian: &CoreHamiltonian,
    basis: &BasisSet,
    structure: &Structure,
    cn: &[f64],
) -> Result<Vec<f64>> {
    if cn.len() < structure.natoms {
        return Err(Error::InvalidInput(format!(
            "coordination-number vector too short: cn={} natoms={}",
            cn.len(),
            structure.natoms
        )));
    }

    let mut elements = Vec::with_capacity(basis.nsh);
    let mut shells = Vec::with_capacity(basis.nsh);
    let mut cn_shell = Vec::with_capacity(basis.nsh);
    let mut shell_indices = Vec::with_capacity(basis.nsh);

    for iat in 0..structure.natoms {
        let element = structure.elements[iat];
        let is = basis.ish_at[iat];
        let nsh = basis.nsh_at[iat];
        let cn_i = cn[iat];
        for local_shell in 0..nsh {
            let ish = is + local_shell;
            elements.push(element);
            shells.push(local_shell);
            cn_shell.push(cn_i);
            shell_indices.push(ish);
        }
    }

    let values = hamiltonian.get_selfenergy_batch(
        &elements,
        &shells,
        Some(&cn_shell),
        None,
        None,
        None,
        None,
    );
    let mut per_shell = vec![0.0; basis.nsh];
    for (idx, &ish) in shell_indices.iter().enumerate() {
        if ish < per_shell.len() && idx < values.len() {
            per_shell[ish] = values[idx];
        }
    }

    Ok(per_shell)
}

fn build_core_hamiltonian(
    hamiltonian: &CoreHamiltonian,
    basis: &BasisSet,
    structure: &Structure,
    integrals: &HamiltonianIntegrals,
    cn: Option<&[f64]>,
) -> Result<Array2<f64>> {
    // xTB Hamiltonian is built purely from overlap integrals scaled by self-energies
    // and shell coupling factors. No explicit kinetic or nuclear integrals.
    // Reference: tblite/src/tblite/xtb/h0.f90::get_hamiltonian
    let shell_selfenergy = if let Some(cn_vals) = cn {
        Some(compute_shell_selfenergy_from_cn(
            hamiltonian,
            basis,
            structure,
            cn_vals,
        )?)
    } else {
        None
    };
    if std::env::var("CTB_DEBUG_CNSE").is_ok() {
        if let Some(se) = shell_selfenergy.as_ref() {
            let norm = se.iter().map(|v| v * v).sum::<f64>().sqrt();
            let s1 = se.first().copied().unwrap_or(0.0);
            let s2 = se.get(1).copied().unwrap_or(0.0);
            eprintln!("DBG_SHELL_SE_NORM {:.12}", norm);
            eprintln!("DBG_SHELL_SE_12 {:.12} {:.12}", s1, s2);
        } else {
            eprintln!("DBG_SHELL_SE_NORM 0.000000000000");
            eprintln!("DBG_SHELL_SE_12 0.000000000000 0.000000000000");
        }
    }
    let assembled = hamiltonian.assemble_hamiltonian_with_shell_selfenergy(
        None,
        integrals.clone(),
        structure,
        basis,
        shell_selfenergy.as_deref(),
    )?;
    Ok(assembled.hamiltonian)
}

fn build_fock_matrix(
    hamiltonian: &CoreHamiltonian,
    wfn: &Wavefunction,
    overlap: &Array2<f64>,
    structure: &Structure,
    basis: &BasisSet,
    integrals: &HamiltonianIntegrals,
    cn: Option<&[f64]>,
) -> Result<Array2<f64>> {
    // 1. Start with assembled core Hamiltonian.
    let mut fock = build_core_hamiltonian(hamiltonian, basis, structure, integrals, cn)?;

    // 2. Compute Mulliken charges from density matrix
    let charges = if !wfn.qat.is_empty() && wfn.qat[0].len() >= structure.natoms {
        wfn.qat[0]
            .iter()
            .take(structure.natoms)
            .copied()
            .collect::<Vec<_>>()
    } else {
        compute_mulliken_charges(&wfn.density[0], overlap, basis, structure)
    };

    // 3. Add density-dependent potential shifts in Fortran add_pot_to_h1 form.
    //    Here we map atom-resolved Coulomb potential to AO potential and add
    //    -S(mu,nu) * 0.5 * (v(mu) + v(nu)).
    let mut local_wfn = wfn.clone();
    if !local_wfn.qat.is_empty() {
        for (dst, src) in local_wfn.qat[0].iter_mut().zip(charges.iter()) {
            *dst = *src;
        }
    }
    let potential = build_scc_potential(hamiltonian, &local_wfn, structure, basis, cn);
    apply_density_dependent_potential(
        &mut fock,
        overlap,
        &potential,
        basis,
        structure,
        Some(&integrals.dipole),
        Some(&integrals.quadrupole),
    );

    Ok(fock)
}

/// Build SCC potential for electronic gradient/stress calculations
///
/// Reference: tblite/src/tblite/scf/iterator.f90
pub fn build_scc_potential(
    hamiltonian: &CoreHamiltonian,
    wfn: &Wavefunction,
    structure: &Structure,
    basis: &BasisSet,
    cn: Option<&[f64]>,
) -> Potential {
    build_scc_potential_with_coulomb(hamiltonian, wfn, structure, basis, None, None, cn)
        .expect("legacy shell Coulomb path should not fail")
}

pub fn build_scc_potential_with_coulomb(
    hamiltonian: &CoreHamiltonian,
    wfn: &Wavefunction,
    structure: &Structure,
    basis: &BasisSet,
    coulomb: Option<&EffectiveCoulomb>,
    shell_cache: Option<&mut ShellCoulombCache>,
    cn: Option<&[f64]>,
) -> Result<Potential> {
    let mut potential = Potential::new(structure, basis, wfn.nspin.max(1), false);

    // Fortran parity path: shell-resolved effective Coulomb v = A*qsh.
    let vsh = match (coulomb, shell_cache) {
        (Some(_), Some(cache)) if hamiltonian.is_gfn2() => {
            model_shell_coulomb_potential(cache, wfn)?
        }
        _ => legacy_shell_coulomb_potential(structure, basis, wfn),
    };
    let ncopy = basis.nsh.min(vsh.len());
    for ish in 0..ncopy {
        potential.vsh[[ish, 0]] += vsh[ish];
    }

    // Build species/shell-resolved third-order term.
    if hamiltonian.is_gfn2() {
        if let Some((hubbard_derivs, nshell_by_z)) =
            gfn2_shell_hubbard_derivs(structure, basis, hamiltonian.mshell)
        {
            let nshell_opt = if nshell_by_z.iter().any(|&n| n > 0) {
                Some(nshell_by_z.as_slice())
            } else {
                None
            };
            let third_order = crate::coulomb::thirdorder::ThirdOrderInteraction::new(
                structure,
                hubbard_derivs,
                nshell_opt,
            );
            third_order.potential(wfn, structure, &mut potential);
        }
    } else {
        // Legacy path for non-GFN2 models.
        let max_z = structure
            .elements
            .iter()
            .map(|e| e.atomic_number() as usize)
            .max()
            .unwrap_or(0);
        if max_z > 0 {
            let mut hubbard_derivs = vec![vec![0.0_f64; hamiltonian.mshell]; max_z];
            let mut nshell_by_z = vec![0usize; max_z];

            for (iat, element) in structure.elements.iter().enumerate() {
                let z = element.atomic_number() as usize;
                if z == 0 || z > max_z {
                    continue;
                }
                let type_i = hamiltonian
                    .element_map
                    .iter()
                    .position(|&e| e == *element)
                    .unwrap_or(0);
                if type_i >= hamiltonian.kq2.ncols() {
                    continue;
                }

                let nsh_local = basis
                    .nsh_at
                    .get(iat)
                    .copied()
                    .unwrap_or(0)
                    .min(hamiltonian.mshell);
                if nsh_local > 0 {
                    nshell_by_z[z - 1] = nshell_by_z[z - 1].max(nsh_local);
                }
                for ish in 0..hamiltonian.mshell {
                    hubbard_derivs[z - 1][ish] = hamiltonian.kq2[[ish, type_i]];
                }
            }

            let nshell_opt = if nshell_by_z.iter().any(|&n| n > 0) {
                Some(nshell_by_z.as_slice())
            } else {
                None
            };
            let third_order = crate::coulomb::thirdorder::ThirdOrderInteraction::new(
                structure,
                hubbard_derivs,
                nshell_opt,
            );
            third_order.potential(wfn, structure, &mut potential);
        }
    }

    // GFN2 anisotropic multipole (AES/AXC) potential terms.
    if hamiltonian.is_gfn2() {
        add_gfn2_multipole_potential_terms(wfn, structure, cn, &mut potential);
    }

    Ok(potential)
}

fn gfn2_shell_hubbard_derivs(
    structure: &Structure,
    basis: &BasisSet,
    mshell: usize,
) -> Option<(Vec<Vec<f64>>, Vec<usize>)> {
    let max_z = structure
        .elements
        .iter()
        .map(|e| e.atomic_number() as usize)
        .max()
        .unwrap_or(0);
    if max_z == 0 || mshell == 0 {
        return None;
    }

    let mut hubbard_derivs = vec![vec![0.0_f64; mshell]; max_z];
    let mut nshell_by_z = vec![0usize; max_z];
    let ntypes = basis.nsh_id.len();

    for iat in 0..structure.natoms {
        let z = structure.elements[iat].atomic_number() as usize;
        if z == 0 || z > max_z {
            continue;
        }

        let base = GFN2_HUBBARD_DERIVS.get(z).copied().unwrap_or(0.0);
        let is = basis.ish_at.get(iat).copied().unwrap_or(0);
        let nsh_local = basis.nsh_at.get(iat).copied().unwrap_or(0).min(mshell);
        if nsh_local > 0 {
            nshell_by_z[z - 1] = nshell_by_z[z - 1].max(nsh_local);
        }

        for local_ish in 0..nsh_local {
            let ish = is + local_ish;
            let shell_type = basis.sh2type.get(ish).copied().unwrap_or(0);
            let idx = match local_ish
                .checked_mul(ntypes)
                .and_then(|v| v.checked_add(shell_type))
            {
                Some(v) => v,
                None => continue,
            };
            let l = basis
                .cgtos
                .get(idx)
                .and_then(|shells| shells.first())
                .map(|cgto| cgto.angular)
                .unwrap_or(0);
            let l_idx = l.min(GFN2_SHELL_HUBBARD_DERIVS.len().saturating_sub(1));
            let shell_factor = GFN2_SHELL_HUBBARD_DERIVS[l_idx];
            hubbard_derivs[z - 1][local_ish] = base * shell_factor;
        }
    }

    Some((hubbard_derivs, nshell_by_z))
}

/// Compute Mulliken charges from density matrix
fn compute_mulliken_charges(
    density: &Array2<f64>,
    overlap: &Array2<f64>,
    basis: &BasisSet,
    structure: &Structure,
) -> Vec<f64> {
    let mut charges = Vec::with_capacity(structure.natoms);
    let ps = density.dot(overlap);

    for (iat, element) in structure.elements.iter().enumerate() {
        let mut sum = 0.0;
        let z = element.atomic_number() as f64;

        // Get basis functions on this atom
        let is = basis.ish_at[iat];
        let nsh = basis.nsh_at[iat];

        for ish in is..(is + nsh) {
            let iao = basis.iao_sh[ish];
            let nao = basis.nao_sh[ish];
            for bf in iao..(iao + nao) {
                sum += ps[(bf, bf)];
            }
        }

        charges.push(z - sum);
    }

    charges
}

/// Apply CN/charge shell shifts to the AO diagonal using batch self-energy API.
fn apply_batch_shell_shifts(
    fock: &mut Array2<f64>,
    hamiltonian: &CoreHamiltonian,
    charges: &[f64],
    cn: &[f64],
    basis: &BasisSet,
    structure: &Structure,
) {
    let mut elements = Vec::new();
    let mut shells = Vec::new();
    let mut cn_shell = Vec::new();
    let mut q_shell = Vec::new();
    let mut ao_ranges = Vec::new();

    for iat in 0..structure.natoms {
        let element = structure.elements[iat];
        let is = basis.ish_at[iat];
        let nsh = basis.nsh_at[iat];
        let cn_i = *cn.get(iat).unwrap_or(&0.0);
        let q_i = *charges.get(iat).unwrap_or(&0.0);
        for local_shell in 0..nsh {
            let ish = is + local_shell;
            elements.push(element);
            shells.push(local_shell);
            cn_shell.push(cn_i);
            q_shell.push(q_i);
            let iao = basis.iao_sh[ish];
            ao_ranges.push((iao, basis.nao_sh[ish]));
        }
    }

    let shifts = hamiltonian.get_selfenergy_batch(
        &elements,
        &shells,
        Some(&cn_shell),
        None,
        Some(&q_shell),
        None,
        None,
    );
    let baseline =
        hamiltonian.get_selfenergy_batch(&elements, &shells, None, None, None, None, None);

    for (idx, (iao, nbf)) in ao_ranges.into_iter().enumerate() {
        let delta = shifts[idx] - baseline[idx];
        if delta == 0.0 {
            continue;
        }
        for mu in iao..(iao + nbf) {
            fock[[mu, mu]] += delta;
        }
    }
}

/// Apply shell-dependent scaling to off-diagonal elements.
///
/// Kept for isolated tests/backward-compatibility; runtime Fock assembly uses
/// `CoreHamiltonian::assemble_hamiltonian` instead.
#[allow(dead_code)]
fn apply_shell_scaling(
    fock: &mut Array2<f64>,
    hamiltonian: &CoreHamiltonian,
    basis: &BasisSet,
    structure: &Structure,
) {
    let nat = structure.natoms;

    for i in 0..nat {
        let element_i = structure.elements[i];
        let type_i = hamiltonian
            .element_map
            .iter()
            .position(|&e| e == element_i)
            .unwrap_or(0);
        let is = basis.ish_at[i];
        let nsh_i = basis.nsh_at[i];

        for j in (i + 1)..nat {
            let element_j = structure.elements[j];
            let type_j = hamiltonian
                .element_map
                .iter()
                .position(|&e| e == element_j)
                .unwrap_or(0);
            let js = basis.ish_at[j];
            let nsh_j = basis.nsh_at[j];

            for ish in 0..nsh_i {
                let shell_i = is + ish;
                let iao_i = basis.iao_sh[shell_i];
                let nao_i = basis.nao_sh[shell_i];

                for jsh in 0..nsh_j {
                    let shell_j = js + jsh;
                    let iao_j = basis.iao_sh[shell_j];
                    let nao_j = basis.nao_sh[shell_j];
                    let hscale = hamiltonian.get_hscale(type_i, type_j, ish, jsh);

                    for bf_i in 0..nao_i {
                        for bf_j in 0..nao_j {
                            let idx_i = iao_i + bf_i;
                            let idx_j = iao_j + bf_j;
                            fock[[idx_i, idx_j]] *= hscale;
                            fock[[idx_j, idx_i]] *= hscale;
                        }
                    }
                }
            }
        }
    }
}

/// Apply Coulomb potential from atomic charges
fn apply_density_dependent_potential(
    fock: &mut Array2<f64>,
    overlap: &Array2<f64>,
    potential: &Potential,
    basis: &BasisSet,
    structure: &Structure,
    dipole_integrals: Option<&[Array2<f64>; 3]>,
    quadrupole_integrals: Option<&[Array2<f64>; 6]>,
) {
    let mut prepared = potential.clone();
    prepare_potential_for_fock(&mut prepared, basis, structure);
    apply_prepared_density_dependent_potential(
        fock,
        overlap,
        &prepared,
        basis,
        dipole_integrals,
        quadrupole_integrals,
    );
}

fn prepare_potential_for_fock(potential: &mut Potential, basis: &BasisSet, structure: &Structure) {
    if potential.nspin == 0 {
        return;
    }
    let ispin = 0usize;

    for iat in 0..structure.natoms.min(potential.vat.nrows()) {
        let phi = potential.vat[[iat, ispin]];
        let is = basis.ish_at[iat];
        let nsh = basis.nsh_at[iat];
        for ish in is..(is + nsh) {
            potential.vsh[[ish, ispin]] += phi;
        }
    }

    for ish in 0..basis.nsh.min(potential.vsh.nrows()) {
        let v_shell = potential.vsh[[ish, ispin]];
        let iao = basis.iao_sh[ish];
        let nbf = basis.nao_sh[ish];
        for iao_local in 0..nbf {
            potential.vao[[iao + iao_local, ispin]] += v_shell;
        }
    }
}

fn apply_prepared_density_dependent_potential(
    fock: &mut Array2<f64>,
    overlap: &Array2<f64>,
    potential: &Potential,
    basis: &BasisSet,
    dipole_integrals: Option<&[Array2<f64>; 3]>,
    quadrupole_integrals: Option<&[Array2<f64>; 6]>,
) {
    let nao = basis.nao();
    let mut vdp_ao = vec![[0.0_f64; 3]; nao];
    let mut vqp_ao = vec![[0.0_f64; 6]; nao];
    let ispin = 0usize;

    for iao in 0..nao.min(basis.ao2at.len()) {
        let iat = basis.ao2at[iao];
        if iat < potential.vdp.shape()[1] {
            for ic in 0..3 {
                vdp_ao[iao][ic] = potential.vdp[[ic, iat, ispin]];
            }
        }
        if iat < potential.vqp.shape()[1] {
            for ic in 0..6 {
                vqp_ao[iao][ic] = potential.vqp[[ic, iat, ispin]];
            }
        }
    }

    for mu in 0..nao {
        for nu in 0..nao {
            fock[[mu, nu]] -=
                overlap[[mu, nu]] * 0.5 * (potential.vao[[mu, ispin]] + potential.vao[[nu, ispin]]);
        }
    }

    if let Some(dip) = dipole_integrals {
        for mu in 0..nao {
            for nu in 0..nao {
                let mut shift = 0.0;
                for ic in 0..3 {
                    shift += 0.5 * dip[ic][[mu, nu]] * vdp_ao[nu][ic]
                        + 0.5 * dip[ic][[nu, mu]] * vdp_ao[mu][ic];
                }
                fock[[mu, nu]] -= shift;
            }
        }
    }
    if let Some(quad) = quadrupole_integrals {
        for mu in 0..nao {
            for nu in 0..nao {
                let mut shift = 0.0;
                for ic in 0..6 {
                    shift += 0.5 * quad[ic][[mu, nu]] * vqp_ao[nu][ic]
                        + 0.5 * quad[ic][[nu, mu]] * vqp_ao[mu][ic];
                }
                fock[[mu, nu]] -= shift;
            }
        }
    }
}

fn apply_coulomb_potential(
    fock: &mut Array2<f64>,
    overlap: &Array2<f64>,
    potential: &[f64],
    basis: &BasisSet,
    structure: &Structure,
) {
    let mut pot = Potential::new(structure, basis, 1, false);
    for (iat, val) in potential.iter().enumerate().take(structure.natoms) {
        pot.vat[[iat, 0]] = *val;
    }
    apply_density_dependent_potential(fock, overlap, &pot, basis, structure, None, None);
}

fn compute_scf_energy(
    fock: &Array2<f64>,
    density: &Array2<f64>,
    hamiltonian: &CoreHamiltonian,
) -> Result<f64> {
    // Legacy formula kept for backward compatibility in isolated tests.
    let sum = density * fock;
    Ok(0.5 * sum.sum())
}

/// Compute SCF energy matching Fortran decomposition:
///   E = tr(H0 * D) + E_coulomb(charges) + E_3rd_order(charges)
/// Reference: tblite/src/tblite/scf/iterator.f90::get_electronic_energy + coulomb%get_energy
fn compute_scf_energy_fortran(
    iter: usize,
    h0: &Array2<f64>,
    density: &Array2<f64>,
    wfn: &Wavefunction,
    hamiltonian: &CoreHamiltonian,
    structure: &Structure,
    basis: &BasisSet,
    coulomb: Option<&EffectiveCoulomb>,
    shell_cache: Option<&mut ShellCoulombCache>,
    cn: Option<&[f64]>,
    kt: f64,
    dispersion: Option<&dyn DispersionType>,
    dcache: Option<&mut ContainerCache>,
) -> Result<f64> {
    // 1. Electronic energy: E_el = tr(H0 * D) = sum_mu sum_nu H0(nu,mu)*D(nu,mu)
    let e_electronic = (&*h0 * density).sum();

    // 2. Coulomb energy: 0.5 * qsh^T * A * qsh (shell-resolved effective Coulomb).
    let e_coulomb = match (coulomb, shell_cache) {
        (Some(_), Some(cache)) if hamiltonian.is_gfn2() => model_shell_coulomb_energy(cache, wfn)?,
        _ => legacy_shell_coulomb_energy(structure, basis, wfn),
    };

    // 3. Third-order energy from shell charges
    let e_3rd = compute_third_order_energy(hamiltonian, wfn, structure, basis);
    let e_disp = if let (Some(dispersion), Some(dcache)) = (dispersion, dcache) {
        let ctx = Context::default();
        dispersion.get_energy(&ctx, structure, dcache, wfn)?
    } else {
        0.0
    };
    let (e_aes, e_axc) = if hamiltonian.is_gfn2() {
        compute_gfn2_multipole_energies(wfn, structure, cn)
    } else {
        (0.0, 0.0)
    };
    let e_entropy = electronic_entropy_correction(wfn, kt);
    let total = e_electronic + e_coulomb + e_3rd + e_disp + e_aes + e_axc + e_entropy;

    if std::env::var("CTB_DEBUG_ENERGY").is_ok() {
        eprintln!(
            "DBG_SCF_ENERGY iter={} total={:.16e} e_el={:.16e} e_coul={:.16e} e_3rd={:.16e} e_disp={:.16e} e_aes={:.16e} e_axc={:.16e} e_ts={:.16e}",
            iter,
            total,
            e_electronic,
            e_coulomb,
            e_3rd,
            e_disp,
            e_aes,
            e_axc,
            e_entropy
        );
        eprintln!(
            "  [energy] iter={} nao={} total={:.8} e_el={:.8} e_coul={:.8} e_3rd={:.8} e_disp={:.8} e_aes={:.8} e_axc={:.8} e_ts={:.8}",
            iter,
            h0.nrows(),
            total,
            e_electronic,
            e_coulomb,
            e_3rd,
            e_disp,
            e_aes,
            e_axc,
            e_entropy
        );
        eprintln!(
            "  [energy] H0 diagonal: {:?}",
            (0..h0.nrows()).map(|i| h0[[i, i]]).collect::<Vec<_>>()
        );
        eprintln!(
            "  [energy] D  diagonal: {:?}",
            (0..density.nrows())
                .map(|i| density[[i, i]])
                .collect::<Vec<_>>()
        );
    }

    Ok(total)
}

fn electronic_entropy_correction(wfn: &Wavefunction, kt: f64) -> f64 {
    if kt <= 0.0 {
        return 0.0;
    }

    #[inline]
    fn occ_log_term(occ: f64) -> f64 {
        // Limit occ->0/1 is exactly zero and avoids log(0) instabilities.
        if occ <= 1.0e-14 || occ >= 1.0 - 1.0e-14 {
            0.0
        } else {
            occ * occ.ln() + (1.0 - occ) * (1.0 - occ).ln()
        }
    }

    let mut sum = 0.0;
    if wfn.nspin <= 1 {
        if let Some(focc) = wfn.focc.first() {
            for &f in focc.iter() {
                let occ = (0.5 * f).clamp(0.0, 1.0);
                // Restricted path corresponds to two identical spin channels.
                sum += 2.0 * occ_log_term(occ);
            }
        }
    } else {
        for spin in 0..wfn.nspin.min(wfn.focc.len()) {
            for &f in wfn.focc[spin].iter() {
                let occ = f.clamp(0.0, 1.0);
                sum += occ_log_term(occ);
            }
        }
    }

    sum * kt
}

fn add_gfn2_multipole_potential_terms(
    wfn: &Wavefunction,
    structure: &Structure,
    cn: Option<&[f64]>,
    potential: &mut Potential,
) {
    let ispin = 0usize;
    let nat = structure
        .natoms
        .min(potential.vat.nrows())
        .min(wfn.qat.get(ispin).map(|q| q.len()).unwrap_or(0));
    if nat == 0 {
        return;
    }

    let charges = gather_atomic_charges(wfn, nat, ispin);
    let dipoles = gather_atomic_dipoles_fortran(wfn, nat, ispin);
    let quadrupoles = gather_atomic_quadrupoles_fortran(wfn, nat, ispin);
    let model = match Multipole::from_gfn2(structure, cn) {
        Ok(model) => model,
        Err(err) => {
            if std::env::var("CTB_DEBUG_ENERGY").is_ok() {
                eprintln!("  [multipole] failed to build tblite matrices for potential: {err}");
            }
            return;
        }
    };

    let mut vat = vec![0.0_f64; nat];
    let mut vdp = Array2::zeros((3, nat));
    let mut vqp_fortran = Array2::zeros((6, nat));
    model.accumulate_potential(
        &charges,
        &dipoles,
        &quadrupoles,
        &mut vat,
        &mut vdp,
        &mut vqp_fortran,
    );

    for iat in 0..nat {
        potential.vat[[iat, ispin]] += vat[iat];
        for ic in 0..3 {
            potential.vdp[[ic, iat, ispin]] += vdp[[ic, iat]];
        }
        // Internal integral order is (xx, xy, xz, yy, yz, zz).
        // tblite multipole kernels/matrices use (xx, xy, yy, xz, yz, zz).
        potential.vqp[[0, iat, ispin]] += vqp_fortran[[0, iat]];
        potential.vqp[[1, iat, ispin]] += vqp_fortran[[1, iat]];
        potential.vqp[[2, iat, ispin]] += vqp_fortran[[3, iat]];
        potential.vqp[[3, iat, ispin]] += vqp_fortran[[2, iat]];
        potential.vqp[[4, iat, ispin]] += vqp_fortran[[4, iat]];
        potential.vqp[[5, iat, ispin]] += vqp_fortran[[5, iat]];
    }
}

fn compute_gfn2_multipole_energies(
    wfn: &Wavefunction,
    structure: &Structure,
    cn: Option<&[f64]>,
) -> (f64, f64) {
    let ispin = 0usize;
    let nat = structure
        .natoms
        .min(wfn.qat.get(ispin).map(|q| q.len()).unwrap_or(0));
    if nat == 0 {
        return (0.0, 0.0);
    }

    let charges = gather_atomic_charges(wfn, nat, ispin);
    let dipoles = gather_atomic_dipoles_fortran(wfn, nat, ispin);
    let quadrupoles = gather_atomic_quadrupoles_fortran(wfn, nat, ispin);
    let model = match Multipole::from_gfn2(structure, cn) {
        Ok(model) => model,
        Err(err) => {
            if std::env::var("CTB_DEBUG_ENERGY").is_ok() {
                eprintln!("  [multipole] failed to build tblite matrices for energy: {err}");
            }
            return (0.0, 0.0);
        }
    };

    model.energy_terms(&charges, &dipoles, &quadrupoles)
}

fn gather_atomic_charges(wfn: &Wavefunction, nat: usize, ispin: usize) -> Vec<f64> {
    (0..nat)
        .map(|iat| {
            wfn.qat
                .get(ispin)
                .and_then(|q| q.get(iat))
                .copied()
                .unwrap_or(0.0)
        })
        .collect()
}

fn gather_atomic_dipoles_fortran(wfn: &Wavefunction, nat: usize, ispin: usize) -> Array2<f64> {
    let mut dpat = Array2::zeros((3, nat));
    for iat in 0..nat {
        dpat[[0, iat]] = wfn
            .dpat
            .get(ispin)
            .and_then(|d| d.get((0, iat)))
            .copied()
            .unwrap_or(0.0);
        dpat[[1, iat]] = wfn
            .dpat
            .get(ispin)
            .and_then(|d| d.get((1, iat)))
            .copied()
            .unwrap_or(0.0);
        dpat[[2, iat]] = wfn
            .dpat
            .get(ispin)
            .and_then(|d| d.get((2, iat)))
            .copied()
            .unwrap_or(0.0);
    }
    dpat
}

fn gather_atomic_quadrupoles_fortran(wfn: &Wavefunction, nat: usize, ispin: usize) -> Array2<f64> {
    let mut qpat = Array2::zeros((6, nat));
    for iat in 0..nat {
        let q_xx = wfn
            .qpat
            .get(ispin)
            .and_then(|q| q.get((0, iat)))
            .copied()
            .unwrap_or(0.0);
        let q_xy = wfn
            .qpat
            .get(ispin)
            .and_then(|q| q.get((1, iat)))
            .copied()
            .unwrap_or(0.0);
        let q_xz = wfn
            .qpat
            .get(ispin)
            .and_then(|q| q.get((2, iat)))
            .copied()
            .unwrap_or(0.0);
        let q_yy = wfn
            .qpat
            .get(ispin)
            .and_then(|q| q.get((3, iat)))
            .copied()
            .unwrap_or(0.0);
        let q_yz = wfn
            .qpat
            .get(ispin)
            .and_then(|q| q.get((4, iat)))
            .copied()
            .unwrap_or(0.0);
        let q_zz = wfn
            .qpat
            .get(ispin)
            .and_then(|q| q.get((5, iat)))
            .copied()
            .unwrap_or(0.0);

        qpat[[0, iat]] = q_xx;
        qpat[[1, iat]] = q_xy;
        qpat[[2, iat]] = q_yy;
        qpat[[3, iat]] = q_xz;
        qpat[[4, iat]] = q_yz;
        qpat[[5, iat]] = q_zz;
    }
    qpat
}

/// Compute third-order Coulomb energy: E_3 = 1/3 * sum_A Gamma_A * q_A^3
fn compute_third_order_energy(
    hamiltonian: &CoreHamiltonian,
    wfn: &Wavefunction,
    structure: &Structure,
    basis: &BasisSet,
) -> f64 {
    if wfn.qat.is_empty() || wfn.qat[0].len() < structure.natoms {
        return 0.0;
    }

    if hamiltonian.is_gfn2() {
        let Some((hubbard_derivs, _)) =
            gfn2_shell_hubbard_derivs(structure, basis, hamiltonian.mshell)
        else {
            return 0.0;
        };

        let mut energy = 0.0;
        for iat in 0..structure.natoms {
            let z = structure.elements[iat].atomic_number() as usize;
            if z == 0 || z > hubbard_derivs.len() {
                continue;
            }

            let is = basis.ish_at[iat];
            let nsh = basis.nsh_at[iat].min(hamiltonian.mshell);
            for local_ish in 0..nsh {
                let ish = is + local_ish;
                let gamma = hubbard_derivs[z - 1][local_ish];
                if gamma.abs() < 1e-15 {
                    continue;
                }
                let qsh = if !wfn.qsh.is_empty() && wfn.qsh[0].len() > ish {
                    wfn.qsh[0][ish]
                } else {
                    0.0
                };
                energy += gamma * qsh.powi(3) / 3.0;
            }
        }
        return energy;
    }

    // Legacy path for non-GFN2 models.
    let max_z = structure
        .elements
        .iter()
        .map(|e| e.atomic_number() as usize)
        .max()
        .unwrap_or(0);
    if max_z == 0 {
        return 0.0;
    }

    let mut energy = 0.0;
    for iat in 0..structure.natoms {
        let element = structure.elements[iat];
        let type_i = hamiltonian
            .element_map
            .iter()
            .position(|&e| e == element)
            .unwrap_or(0);
        if type_i >= hamiltonian.kq2.ncols() {
            continue;
        }

        let is = basis.ish_at[iat];
        let nsh = basis.nsh_at[iat].min(hamiltonian.mshell);

        for local_ish in 0..nsh {
            let ish = is + local_ish;
            let gamma = hamiltonian.kq2[[local_ish, type_i]];
            if gamma.abs() < 1e-15 {
                continue;
            }
            let qsh = if !wfn.qsh.is_empty() && wfn.qsh[0].len() > ish {
                wfn.qsh[0][ish]
            } else {
                0.0
            };
            energy += gamma * qsh.powi(3) / 3.0;
        }
    }

    energy
}

/// Build Fock matrix from prebuilt H0 + density-dependent SCC potential.
/// This avoids rebuilding H0 every iteration (matching Fortran flow).
fn build_fock_from_h0(
    hamiltonian: &CoreHamiltonian,
    h0: &Array2<f64>,
    wfn: &Wavefunction,
    overlap: &Array2<f64>,
    structure: &Structure,
    basis: &BasisSet,
    integrals: &HamiltonianIntegrals,
    coulomb: Option<&EffectiveCoulomb>,
    shell_cache: Option<&mut ShellCoulombCache>,
    cn: Option<&[f64]>,
    dispersion: Option<&dyn DispersionType>,
    dcache: Option<&mut ContainerCache>,
) -> Result<(Array2<f64>, Potential)> {
    let mut fock = h0.clone();

    // Compute Mulliken charges from density matrix
    let charges = if !wfn.qat.is_empty() && wfn.qat[0].len() >= structure.natoms {
        wfn.qat[0]
            .iter()
            .take(structure.natoms)
            .copied()
            .collect::<Vec<_>>()
    } else {
        compute_mulliken_charges(&wfn.density[0], overlap, basis, structure)
    };

    // Build and apply density-dependent SCC potential
    let mut local_wfn = wfn.clone();
    if !local_wfn.qat.is_empty() {
        for (dst, src) in local_wfn.qat[0].iter_mut().zip(charges.iter()) {
            *dst = *src;
        }
    }
    let mut potential = build_scc_potential_with_coulomb(
        hamiltonian,
        &local_wfn,
        structure,
        basis,
        coulomb,
        shell_cache,
        cn,
    )?;
    if let (Some(dispersion), Some(dcache)) = (dispersion, dcache) {
        let ctx = Context::default();
        let disp_vat = dispersion.get_potential(&ctx, structure, dcache, &local_wfn)?;
        for (iat, v) in disp_vat.iter().copied().enumerate().take(structure.natoms) {
            potential.vat[[iat, 0]] += v;
        }
    }
    prepare_potential_for_fock(&mut potential, basis, structure);
    apply_prepared_density_dependent_potential(
        &mut fock,
        overlap,
        &potential,
        basis,
        Some(&integrals.dipole),
        Some(&integrals.quadrupole),
    );

    Ok((fock, potential))
}

#[cfg(test)]
mod tests {
    use super::*;
    use mctc::io::Element;
    use nalgebra::Point3;

    #[test]
    fn test_scf_iteration() {
        // Create a simple H2 molecule
        let elements = vec![Element::Hydrogen, Element::Hydrogen];
        let positions = vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.0, 0.0, 0.0)];
        let structure = Structure::new(elements, positions).unwrap();

        // Create basis set and Hamiltonian
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let h0 = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();

        // Create SCF settings
        let settings = ScfSettings::default();

        // Run SCF iterations
        let result = scf_iterate(&structure, &basis, &h0, &settings).unwrap();

        // Check that SCF converged
        assert_eq!(result.status, ConvergenceStatus::FullyConverged);
        assert!(result.iterations <= settings.convergence.max_iter);
    }

    #[test]
    fn test_scf_energy() {
        // Create a simple H2 molecule
        let elements = vec![Element::Hydrogen, Element::Hydrogen];
        let positions = vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.0, 0.0, 0.0)];
        let structure = Structure::new(elements, positions).unwrap();

        // Create basis set and Hamiltonian
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let h0 = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();

        // Create SCF settings
        let settings = ScfSettings::default();

        // Run SCF iterations
        let result = scf_iterate(&structure, &basis, &h0, &settings).unwrap();

        assert!(result.energy.is_finite());
    }

    #[test]
    fn test_scf_fails_on_missing_cgto_mapping() {
        let elements = vec![Element::Hydrogen, Element::Hydrogen];
        let positions = vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.0, 0.0, 0.0)];
        let structure = Structure::new(elements, positions).unwrap();

        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let h0 = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();

        let mut broken_basis = basis.clone();
        let ish = broken_basis.ish_at[0];
        let ityp = broken_basis.sh2type[ish];
        let idx = ityp;
        broken_basis.cgtos[idx].clear();

        let err = scf_iterate(&structure, &broken_basis, &h0, &ScfSettings::default())
            .expect_err("missing shell/type mapping must fail explicitly");
        match err {
            Error::Basis(msg) => assert!(msg.contains("missing CGTO mapping")),
            other => panic!("expected Basis error, got {:?}", other),
        }
    }

    #[test]
    fn test_scf_accepts_odd_electron_with_fortran_default_uhf() {
        let structure =
            Structure::new(vec![Element::Hydrogen], vec![Point3::new(0.0, 0.0, 0.0)]).unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let h0 = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();

        let result = scf_iterate(&structure, &basis, &h0, &ScfSettings::default())
            .expect("odd-electron default should map to UHF parity-compatible setup");
        assert_eq!(result.wavefunction.nspin, 2);
        assert_eq!(result.wavefunction.nel.len(), 2);
        assert!((result.wavefunction.nel[0] - 1.0).abs() < 1e-12);
        assert!((result.wavefunction.nel[1] - 0.0).abs() < 1e-12);
    }

    #[test]
    fn test_scf_accepts_uhf_request_with_valid_parity() {
        let mut structure =
            Structure::new(vec![Element::Hydrogen], vec![Point3::new(0.0, 0.0, 0.0)]).unwrap();
        structure.num_unpaired = 1;
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let h0 = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();

        let result = scf_iterate(&structure, &basis, &h0, &ScfSettings::default())
            .expect("parity-valid UHF request should proceed");
        assert_eq!(result.wavefunction.nspin, 2);
        assert_eq!(result.wavefunction.nel.len(), 2);
    }

    #[test]
    fn test_scf_rejects_invalid_spin_parity_request() {
        let mut structure = Structure::new(
            vec![Element::Hydrogen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.0, 0.0, 0.0)],
        )
        .unwrap();
        structure.num_unpaired = 1;
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let h0 = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();

        let err = scf_iterate(&structure, &basis, &h0, &ScfSettings::default())
            .expect_err("parity-incompatible spin request must error");
        match err {
            Error::InvalidInput(msg) => {
                assert!(msg.contains("invalid spin request"));
                assert!(msg.contains("parity"));
            }
            other => panic!("expected InvalidInput error, got {:?}", other),
        }
    }

    #[test]
    fn test_scf_default_initial_guess_is_fortran_sad() {
        assert!(matches!(
            ScfSettings::default().initial_guess,
            InitialGuess::Sad
        ));
    }

    #[test]
    fn test_sad_initial_guess_keeps_neutral_step0_state_zero() {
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

        let target_electrons = reference_electron_count(&h0, &basis, &structure);
        let spin = validate_spin_occupation_model(&structure, target_electrons).unwrap();
        let wfn = initial_guess_sad(&h0, &basis, &structure, spin, target_electrons).unwrap();

        assert!(wfn.density[0].iter().all(|x| x.abs() < 1e-12));
        assert!(wfn.qat[0].iter().all(|x| x.abs() < 1e-12));
        assert!(wfn.qsh[0].iter().all(|x| x.abs() < 1e-12));
        assert!(wfn.dpat[0].iter().all(|x| x.abs() < 1e-12));
        assert!(wfn.qpat[0].iter().all(|x| x.abs() < 1e-12));

        let mixed = pack_mixed_state(&wfn, &basis, structure.natoms, true);
        assert!(mixed.iter().all(|x| x.abs() < 1e-12));
    }

    #[test]
    fn test_sad_initial_guess_conserves_total_charge_and_shell_partition() {
        let mut structure = Structure::new(
            vec![Element::Hydrogen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.4, 0.0, 0.0)],
        )
        .unwrap();
        structure.total_charge = 1.0;
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let h0 = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();

        let target_electrons = reference_electron_count(&h0, &basis, &structure);
        let spin = validate_spin_occupation_model(&structure, target_electrons).unwrap();
        let wfn = initial_guess_sad(&h0, &basis, &structure, spin, target_electrons).unwrap();

        let total_q: f64 = wfn.qat[0].iter().sum();
        assert!((total_q - structure.total_charge).abs() < 1e-12);
        assert!((wfn.qat[0][0] - 0.5).abs() < 1e-12);
        assert!((wfn.qat[0][1] - 0.5).abs() < 1e-12);
        assert_eq!(wfn.qsh[0].len(), basis.nsh());
        assert!((wfn.qsh[0][basis.ish_at[0]] - 0.5).abs() < 1e-12);
        assert!((wfn.qsh[0][basis.ish_at[1]] - 0.5).abs() < 1e-12);
    }

    #[test]
    fn test_refresh_total_charge_channels_matches_tblite_uhf_charge_magnetization() {
        let structure = Structure::new(
            vec![Element::Hydrogen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.4, 0.0, 0.0)],
        )
        .unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        assert_eq!(
            basis.nsh(),
            2,
            "expected one shell per H atom for this test"
        );

        let mut wfn = Wavefunction::new(&basis, &structure).unwrap();
        wfn.initialize_occupation(2, 2);
        wfn.n0sh = vec![1.0; basis.nsh()];
        wfn.n0at = vec![1.0; structure.natoms];

        let overlap = Array2::eye(basis.nao());
        let ao0 = basis.iao_sh[basis.ish_at[0]];
        let ao1 = basis.iao_sh[basis.ish_at[1]];
        wfn.density[0][[ao0, ao0]] = 0.7;
        wfn.density[0][[ao1, ao1]] = 0.2;
        wfn.density[1][[ao0, ao0]] = 0.1;
        wfn.density[1][[ao1, ao1]] = 0.4;

        refresh_total_charge_channels(&mut wfn, &overlap, &basis);

        assert!((wfn.qsh[0][0] - 0.2).abs() < 1.0e-12);
        assert!((wfn.qsh[0][1] - 0.4).abs() < 1.0e-12);
        assert!((wfn.qsh[1][0] + 0.6).abs() < 1.0e-12);
        assert!((wfn.qsh[1][1] - 0.2).abs() < 1.0e-12);

        assert!((wfn.qat[0][0] - 0.2).abs() < 1.0e-12);
        assert!((wfn.qat[0][1] - 0.4).abs() < 1.0e-12);
        assert!((wfn.qat[1][0] + 0.6).abs() < 1.0e-12);
        assert!((wfn.qat[1][1] - 0.2).abs() < 1.0e-12);
    }

    #[test]
    fn test_pack_unpack_mixed_state_roundtrips_all_spin_channels() {
        let structure = Structure::new(
            vec![Element::Hydrogen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.4, 0.0, 0.0)],
        )
        .unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let nat = structure.natoms;

        let mut wfn = Wavefunction::new(&basis, &structure).unwrap();
        wfn.initialize_occupation(2, 2);
        wfn.qsh[0] = Array1::from_vec(vec![0.2, 0.4]);
        wfn.qsh[1] = Array1::from_vec(vec![-0.6, 0.2]);
        wfn.dpat[0][[0, 0]] = 0.1;
        wfn.dpat[0][[2, 1]] = 0.3;
        wfn.dpat[1][[0, 0]] = -0.4;
        wfn.dpat[1][[1, 1]] = 0.2;
        wfn.qpat[0][[0, 0]] = 0.5;
        wfn.qpat[0][[5, 1]] = -0.1;
        wfn.qpat[1][[1, 0]] = -0.7;
        wfn.qpat[1][[4, 1]] = 0.6;
        recompute_atomic_charges_from_shell(&mut wfn, &basis);

        let mixed = pack_mixed_state(&wfn, &basis, nat, true);
        assert_eq!(mixed.len(), wfn.nspin * (basis.nsh() + 9 * nat));

        let mut restored = Wavefunction::new(&basis, &structure).unwrap();
        restored.initialize_occupation(2, 2);
        unpack_mixed_state(&mut restored, &basis, nat, true, &mixed);

        assert_eq!(restored.qsh[0], wfn.qsh[0]);
        assert_eq!(restored.qsh[1], wfn.qsh[1]);
        assert_eq!(restored.qat[0], wfn.qat[0]);
        assert_eq!(restored.qat[1], wfn.qat[1]);
        assert_eq!(restored.dpat[0], wfn.dpat[0]);
        assert_eq!(restored.dpat[1], wfn.dpat[1]);
        assert_eq!(restored.qpat[0], wfn.qpat[0]);
        assert_eq!(restored.qpat[1], wfn.qpat[1]);
    }

    #[test]
    fn test_eeq_initial_guess_conserves_total_charge() {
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

        let target_electrons = reference_electron_count(&h0, &basis, &structure);
        let spin = validate_spin_occupation_model(&structure, target_electrons).unwrap();
        let wfn = initial_guess_eeq(&h0, &basis, &structure, spin, target_electrons, None).unwrap();
        let total_q: f64 = wfn.qat[0].iter().sum();
        assert!((total_q - structure.total_charge).abs() < 1e-8);
        assert_eq!(wfn.qsh[0].len(), basis.nsh());
        assert!(wfn.density[0].iter().all(|x| x.is_finite()));
    }

    #[test]
    fn test_scf_info_includes_dipole_history_and_final_dipole() {
        let elements = vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen];
        let positions = vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(0.758602, 0.0, 0.504284),
            Point3::new(-0.758602, 0.0, 0.504284),
        ];
        let structure = Structure::new(elements, positions).unwrap();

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
    fn test_apply_coulomb_potential_matches_overlap_weighted_form() {
        let elements = vec![Element::Hydrogen, Element::Hydrogen];
        let positions = vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.0, 0.0, 0.0)];
        let structure = Structure::new(elements, positions).unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();

        let nao = basis.nao();
        let mut fock = Array2::zeros((nao, nao));
        let mut overlap = Array2::zeros((nao, nao));

        let ao0 = basis
            .ao2at
            .iter()
            .position(|&at| at == 0)
            .expect("atom 0 AO not found");
        let ao1 = basis
            .ao2at
            .iter()
            .position(|&at| at == 1)
            .expect("atom 1 AO not found");

        overlap[[ao0, ao0]] = 1.0;
        overlap[[ao1, ao1]] = 1.0;
        overlap[[ao0, ao1]] = 0.2;
        overlap[[ao1, ao0]] = 0.2;

        let potential = vec![1.2, -0.3];
        apply_coulomb_potential(&mut fock, &overlap, &potential, &basis, &structure);

        let expected_00 = -1.2;
        let expected_11 = 0.3;
        let expected_01 = -0.5 * (1.2 - 0.3) * 0.2;

        assert!((fock[[ao0, ao0]] - expected_00).abs() < 1e-12);
        assert!((fock[[ao1, ao1]] - expected_11).abs() < 1e-12);
        assert!((fock[[ao0, ao1]] - expected_01).abs() < 1e-12);
        assert!((fock[[ao1, ao0]] - expected_01).abs() < 1e-12);
    }

    #[test]
    fn test_apply_density_dependent_potential_includes_shell_term() {
        let elements = vec![Element::Hydrogen, Element::Hydrogen];
        let positions = vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.0, 0.0, 0.0)];
        let structure = Structure::new(elements, positions).unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();

        let nao = basis.nao();
        let mut fock = Array2::zeros((nao, nao));
        let overlap = Array2::eye(nao);
        let mut pot = Potential::new(&structure, &basis, 1, false);

        let ish = basis.ish_at[0];
        pot.vsh[[ish, 0]] = 0.4;

        apply_density_dependent_potential(
            &mut fock, &overlap, &pot, &basis, &structure, None, None,
        );

        let iao = basis.iao_sh[ish];
        assert!((fock[[iao, iao]] + 0.4).abs() < 1e-12);
    }

    #[test]
    fn test_apply_density_dependent_potential_applies_all_channels() {
        let elements = vec![Element::Hydrogen, Element::Hydrogen];
        let positions = vec![Point3::new(0.0, 0.0, 0.0), Point3::new(2.0, 0.0, 0.0)];
        let structure = Structure::new(elements, positions).unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let nao = basis.nao();
        let mut fock = Array2::zeros((nao, nao));
        let mut overlap = Array2::zeros((nao, nao));
        let mut pot = Potential::new(&structure, &basis, 1, false);

        let ao0 = basis
            .ao2at
            .iter()
            .position(|&at| at == 0)
            .expect("atom 0 AO not found");
        let ao1 = basis
            .ao2at
            .iter()
            .position(|&at| at == 1)
            .expect("atom 1 AO not found");
        let ish0 = basis.ish_at[0];

        // vat + vsh + vao channels
        pot.vat[[0, 0]] = 1.0;
        pot.vat[[1, 0]] = -2.0;
        pot.vsh[[ish0, 0]] = 0.5;
        pot.vao[[ao0, 0]] = 0.25;

        // vdp + vqp channels (atom-resolved, mapped to AO via ao2at)
        pot.vdp[[0, 0, 0]] = 0.3; // x-component on atom 0
        pot.vqp[[0, 0, 0]] = 0.4; // xx-component on atom 0

        overlap[[ao0, ao0]] = 1.0;
        overlap[[ao1, ao1]] = 1.0;
        overlap[[ao0, ao1]] = 0.2;
        overlap[[ao1, ao0]] = 0.2;

        let mut dip = [
            Array2::zeros((nao, nao)),
            Array2::zeros((nao, nao)),
            Array2::zeros((nao, nao)),
        ];
        dip[0][[ao0, ao0]] = 1.0;
        dip[0][[ao1, ao1]] = 1.5;
        dip[0][[ao0, ao1]] = 0.2;
        dip[0][[ao1, ao0]] = 0.2;

        let mut quad = [
            Array2::zeros((nao, nao)),
            Array2::zeros((nao, nao)),
            Array2::zeros((nao, nao)),
            Array2::zeros((nao, nao)),
            Array2::zeros((nao, nao)),
            Array2::zeros((nao, nao)),
        ];
        quad[0][[ao0, ao0]] = 0.7;
        quad[0][[ao1, ao1]] = 0.9;
        quad[0][[ao0, ao1]] = 0.1;
        quad[0][[ao1, ao0]] = 0.1;

        apply_density_dependent_potential(
            &mut fock,
            &overlap,
            &pot,
            &basis,
            &structure,
            Some(&dip),
            Some(&quad),
        );

        let vao0 = 1.0 + 0.5 + 0.25;
        let vao1 = -2.0;
        let expected_00 = -1.0 * vao0 - 1.0 * 0.3 - 0.7 * 0.4;
        let expected_11 = -1.0 * vao1;
        let expected_01 = -0.2 * 0.5 * (vao0 + vao1) - 0.2 * 0.5 * 0.3 - 0.1 * 0.5 * 0.4;

        assert!((fock[[ao0, ao0]] - expected_00).abs() < 1e-12);
        assert!((fock[[ao1, ao1]] - expected_11).abs() < 1e-12);
        assert!((fock[[ao0, ao1]] - expected_01).abs() < 1e-12);
        assert!((fock[[ao1, ao0]] - expected_01).abs() < 1e-12);
    }

    #[test]
    fn test_build_core_hamiltonian_uses_assembled_shell_terms() {
        let elements = vec![Element::Hydrogen, Element::Hydrogen];
        let positions = vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.8, 0.0, 0.0)];
        let structure = Structure::new(elements, positions).unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let mut h0 = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();

        h0.selfenergy[[0, 0]] = 0.75;
        h0.hscale[[0, 0, 0, 0]] = 1.4;
        h0.shpoly[[0, 0]] = 0.25;

        let integrals = build_integral_bundle_for_structure(&basis, &structure).unwrap();
        let assembled = build_core_hamiltonian(&h0, &basis, &structure, &integrals, None).unwrap();

        let kinetic = compute_kinetic(
            &IntegralBasisAdapter::new(&basis),
            &structure,
            structure.lattice.as_ref(),
        )
        .unwrap();
        let nuclear = compute_nuclear(&basis, &structure).unwrap();
        let base = kinetic + nuclear;

        let ao0 = basis
            .ao2at
            .iter()
            .position(|&at| at == 0)
            .expect("atom 0 AO not found");
        let ao1 = basis
            .ao2at
            .iter()
            .position(|&at| at == 1)
            .expect("atom 1 AO not found");

        assert!((assembled[[ao0, ao0]] - base[[ao0, ao0]] - 0.75).abs() < 1e-8);
        assert!((assembled[[ao1, ao1]] - base[[ao1, ao1]] - 0.75).abs() < 1e-8);

        let r01 = (structure.positions[0] - structure.positions[1]).norm();
        let expected_offdiag = 1.4 * (1.0 + 0.25 * r01) * integrals.overlap[[ao0, ao1]];
        assert!((assembled[[ao0, ao1]] - expected_offdiag).abs() < 1e-8);
        assert!((assembled[[ao1, ao0]] - expected_offdiag).abs() < 1e-8);
    }

    #[test]
    fn test_build_fock_matrix_matches_core_when_dynamic_terms_disabled() {
        let elements = vec![Element::Hydrogen, Element::Hydrogen];
        let positions = vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.8, 0.0, 0.0)];
        let structure = Structure::new(elements, positions).unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let mut h0 = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();
        h0.kcn.fill(0.0);
        h0.kcn_en.fill(0.0);
        h0.kq1.fill(0.0);
        h0.kq2.fill(0.0);

        let integrals = build_integral_bundle_for_structure(&basis, &structure).unwrap();
        let mut wfn = Wavefunction::new(&basis, &structure).unwrap();
        wfn.density[0].fill(0.0);
        wfn.qat[0].fill(0.0);
        wfn.dpat[0].fill(0.0);
        wfn.qpat[0].fill(0.0);

        let core = build_core_hamiltonian(&h0, &basis, &structure, &integrals, None).unwrap();
        let fock = build_fock_matrix(
            &h0,
            &wfn,
            &integrals.overlap,
            &structure,
            &basis,
            &integrals,
            None,
        )
        .unwrap();

        for i in 0..basis.nao() {
            for j in 0..basis.nao() {
                assert!((fock[[i, j]] - core[[i, j]]).abs() < 1e-8);
            }
        }
    }

    #[test]
    fn test_build_scc_potential_couples_effective_and_thirdorder_terms() {
        let elements = vec![Element::Hydrogen, Element::Hydrogen];
        let positions = vec![Point3::new(0.0, 0.0, 0.0), Point3::new(2.0, 0.0, 0.0)];
        let structure = Structure::new(elements, positions).unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let h0 = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();
        let mut wfn = Wavefunction::new(&basis, &structure).unwrap();

        wfn.qat[0][0] = 0.3;
        wfn.qat[0][1] = -0.3;
        wfn.qsh[0][0] = 0.3;
        wfn.qsh[0][1] = -0.3;
        wfn.dpat[0][(0, 1)] = 0.2;

        let pot = build_scc_potential(&h0, &wfn, &structure, &basis, None);
        let charge_only = crate::coulomb::charge::ChargeCoulomb::from_gfn2()
            .potential(&[0.3, -0.3], &structure.positions);

        assert!((pot.vat[[0, 0]] - charge_only[0]).abs() > 1e-6);
        assert!(pot.vsh[[basis.ish_at[0], 0]].abs() > 0.0);
    }

    #[test]
    fn test_compute_third_order_energy_gfn2_uses_shell_angular_mapping() {
        // Mn shells are ordered (d, s, p), so this verifies shell->l mapping.
        let structure =
            Structure::new(vec![Element::Manganese], vec![Point3::new(0.0, 0.0, 0.0)]).unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let h0 = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();
        let mut wfn = Wavefunction::new(&basis, &structure).unwrap();

        wfn.qsh[0].fill(0.0);
        let is = basis.ish_at[0];
        let nsh = basis.nsh_at[0].min(h0.mshell);
        for local_ish in 0..nsh {
            wfn.qsh[0][is + local_ish] = 1.0 + local_ish as f64;
        }

        let computed = compute_third_order_energy(&h0, &wfn, &structure, &basis);
        let z = Element::Manganese.atomic_number() as usize;
        let base = crate::xtb::gfn2_coulomb_data::GFN2_HUBBARD_DERIVS[z];
        let ntypes = basis.nsh_id.len();

        let mut expected = 0.0;
        for local_ish in 0..nsh {
            let ish = is + local_ish;
            let shell_type = basis.sh2type[ish];
            let idx = local_ish * ntypes + shell_type;
            let l = basis.cgtos[idx][0].angular;
            let l_idx = l.min(
                crate::xtb::gfn2_coulomb_data::GFN2_SHELL_HUBBARD_DERIVS
                    .len()
                    .saturating_sub(1),
            );
            let shell_factor = crate::xtb::gfn2_coulomb_data::GFN2_SHELL_HUBBARD_DERIVS[l_idx];
            let gamma = base * shell_factor;
            let q = wfn.qsh[0][ish];
            expected += gamma * q.powi(3) / 3.0;
        }

        assert!((computed - expected).abs() < 1.0e-12);
    }
}
