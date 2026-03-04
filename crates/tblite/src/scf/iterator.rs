use crate::basis::r#type::Cgto;
use crate::basis::BasisSet;
use crate::error::{Error, Result};
use crate::integral::dipole::compute_dipole;
use crate::integral::kinetic::compute_kinetic;
use crate::integral::nuclear::compute_nuclear;
use crate::integral::overlap::compute_overlap;
use crate::integral::quadrupole::compute_quadrupole;
use crate::scf::convergence::{check_convergence, ConvergenceCriteria, ConvergenceStatus};
use crate::scf::info::ScfInfo;
use crate::scf::mixer::{LinearMixer, Mixer, PulayMixer};
use crate::scf::potential::Potential;
use crate::scf::shell_coulomb::{shell_coulomb_energy, shell_coulomb_potential};
use crate::scf::solver::solve_generalized_eigenvalue;
use crate::wavefunction::{
    compute_dipoles, eeq_guess_shell_charges, load_restart_data, RestartData, Wavefunction,
};
use crate::xtb::h0::{CoreHamiltonian, HamiltonianIntegrals};
use mctc::io::Structure;
use nalgebra::Vector3;
use ndarray::{Array1, Array2};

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
    /// Pulay/DIIS mixer
    Pulay { max_vectors: usize, damping: f64 },
}

#[derive(Debug, Clone)]
pub enum InitialGuess {
    /// Core Hamiltonian guess (H0 eigenvectors)
    Core,
    /// Atomic superposition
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
            mixer: MixerSettings::Pulay {
                max_vectors: 10,
                damping: 0.4,
            },
            initial_guess: InitialGuess::Core,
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
    let cn_vec = cn.map(|vals| vals.to_vec());
    let target_electrons = reference_electron_count(hamiltonian, basis, structure);
    let spin = validate_spin_occupation_model(structure, target_electrons)?;
    IntegralBasisAdapter::validate_for_structure(basis, structure)?;

    // Initialize SCF info tracking
    let mut scf_info = ScfInfo::new(settings.convergence.max_iter);

    // Initialize mixer
    let mut mixer: Box<dyn Mixer> = match &settings.mixer {
        MixerSettings::None => Box::new(LinearMixer::new(basis.nsh(), 1.0)),
        MixerSettings::Linear { alpha } => Box::new(LinearMixer::new(basis.nsh(), *alpha)),
        MixerSettings::Pulay {
            max_vectors,
            damping,
        } => Box::new(PulayMixer::new(basis.nsh(), *max_vectors, *damping)),
    };

    // Initial guess
    let mut wfn = match &settings.initial_guess {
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

    // Initialize SCC channels from current density if guess did not provide them.
    refresh_total_charge_channels(&mut wfn, overlap);

    // SCF loop
    let mut energy_prev = 0.0;
    let mut density_prev = spin_summed_density(&wfn);
    let mut qsh_prev: Array1<f64> = if wfn.qsh.is_empty() {
        Array1::zeros(basis.nsh())
    } else {
        wfn.qsh[0].clone()
    };

    for iter in 0..settings.convergence.max_iter {
        // Build Fock matrix: H0 + V_SCC (density-dependent potential)
        let fock = build_fock_from_h0(
            hamiltonian,
            &h0_matrix,
            &wfn,
            overlap,
            structure,
            basis,
            &integral_bundle,
        )?;

        // Solve eigenvalue problem
        let (energies, coeffs) = solve_generalized_eigenvalue(&fock, overlap)?;

        // Shared-orbital path: populate the same MO set for all spin channels.
        for ispin in 0..wfn.nspin {
            wfn.coeff[ispin] = coeffs.clone();
            wfn.emo[ispin] = energies.clone();
        }

        // Update occupation numbers (if using Fermi-Dirac)
        if settings.temperature > 0.0 {
            update_fermi_occupation(&mut wfn, settings.temperature);
        }

        // Compute new density
        wfn.update_density();
        let total_density = spin_summed_density(&wfn);
        refresh_total_charge_channels(&mut wfn, overlap);

        // Compute energy: E = tr(H0*D) + E_coulomb(charges) + E_3rd_order(charges)
        // This matches Fortran: get_electronic_energy(h0, density) + coulomb%get_energy(q)
        let energy = compute_scf_energy_fortran(
            &h0_matrix,
            &total_density,
            &wfn,
            hamiltonian,
            structure,
            basis,
        )?;

        let delta_e = (energy - energy_prev).abs();
        let density_delta = &total_density - &density_prev;
        let mut delta_p = (density_delta.mapv(|x| x * x).sum() / density_delta.len() as f64).sqrt();

        // Mix shell-resolved SCC charges for next iteration (Fortran-style SCC mixing)
        // and use mixer error as the primary density criterion, matching Fortran logic.
        if !wfn.qsh.is_empty() {
            let qsh_new = wfn.qsh[0].clone();
            let q_error = &qsh_new - &qsh_prev;
            mixer.add(&qsh_new, &q_error);
            delta_p = mixer.get_error();

            let mixed_qsh = mixer.get_mixed();
            if mixed_qsh.len() == wfn.qsh[0].len() {
                wfn.qsh[0] = mixed_qsh;
                recompute_atomic_charges_from_shell(&mut wfn, basis);
            }
            qsh_prev = wfn.qsh[0].clone();
        }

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
        density_prev = total_density;

        // Check if converged
        match status {
            ConvergenceStatus::FullyConverged => {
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
                    delta_e,
                    delta_p,
                    info: scf_info,
                });
            }
            ConvergenceStatus::MaxIterationsReached => {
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
                    delta_e,
                    delta_p,
                    info: scf_info,
                });
            }
            _ => continue,
        }
    }

    // Max iterations reached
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
        delta_e: 0.0,
        delta_p: 0.0,
        info: scf_info,
    })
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

fn refresh_total_charge_channels(wfn: &mut Wavefunction, overlap: &Array2<f64>) {
    let total_density = spin_summed_density(wfn);
    let mut shell_pop = vec![0.0; wfn.n0sh.len()];
    let ps = total_density.dot(overlap);

    let mut atom_pop = vec![0.0; wfn.atomic_numbers.len()];
    let max_ao = ps
        .nrows()
        .min(wfn.ao_to_atom.len())
        .min(wfn.ao_to_shell.len());
    for ao in 0..max_ao {
        let pop = ps[(ao, ao)];
        if let Some(iat) = wfn.ao_to_atom.get(ao) {
            if *iat < atom_pop.len() {
                atom_pop[*iat] += pop;
            }
        }
        if let Some(ish) = wfn.ao_to_shell.get(ao) {
            if *ish < shell_pop.len() {
                shell_pop[*ish] += pop;
            }
        }
    }

    if !wfn.qat.is_empty() {
        for iat in 0..wfn.qat[0].len().min(wfn.atomic_numbers.len()) {
            let ref_occ = if iat < wfn.n0at.len() && wfn.n0at[iat].is_finite() {
                wfn.n0at[iat]
            } else {
                wfn.atomic_numbers[iat]
            };
            wfn.qat[0][iat] = ref_occ - atom_pop.get(iat).copied().unwrap_or(0.0);
        }
    }
    if !wfn.qsh.is_empty() {
        for ish in 0..wfn.qsh[0].len().min(wfn.n0sh.len()) {
            wfn.qsh[0][ish] = wfn.n0sh[ish] - shell_pop.get(ish).copied().unwrap_or(0.0);
        }
    }

    let qat0 = wfn.qat.first().cloned();
    let qsh0 = wfn.qsh.first().cloned();
    for ispin in 1..wfn.nspin {
        if let (Some(dst), Some(src)) = (wfn.qat.get_mut(ispin), qat0.as_ref()) {
            dst.assign(src);
        }
        if let (Some(dst), Some(src)) = (wfn.qsh.get_mut(ispin), qsh0.as_ref()) {
            dst.assign(src);
        }
    }
}

fn recompute_atomic_charges_from_shell(wfn: &mut Wavefunction, basis: &BasisSet) {
    if wfn.qsh.is_empty() || wfn.qat.is_empty() {
        return;
    }

    if let Some(qat0) = wfn.qat.get_mut(0) {
        qat0.fill(0.0);
        let nsh = basis.sh2at.len().min(wfn.qsh[0].len());
        for ish in 0..nsh {
            let iat = basis.sh2at[ish];
            if iat < qat0.len() {
                qat0[iat] += wfn.qsh[0][ish];
            }
        }
    }

    let qat0 = wfn.qat.first().cloned();
    let qsh0 = wfn.qsh.first().cloned();
    for ispin in 1..wfn.nspin {
        if let (Some(dst), Some(src)) = (wfn.qat.get_mut(ispin), qat0.as_ref()) {
            dst.assign(src);
        }
        if let (Some(dst), Some(src)) = (wfn.qsh.get_mut(ispin), qsh0.as_ref()) {
            dst.assign(src);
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

/// Initial guess from atomic densities (Superposition of Atomic Densities - SAD)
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
    refresh_total_charge_channels(&mut wfn, overlap);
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
    let potential = build_scc_potential(hamiltonian, &local_wfn, structure, basis);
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
) -> Potential {
    let mut potential = Potential::new(structure, basis, 1, false);

    // Fortran parity path: shell-resolved effective Coulomb v = A*qsh.
    let vsh = shell_coulomb_potential(structure, basis, wfn);
    let ncopy = basis.nsh.min(vsh.len());
    for ish in 0..ncopy {
        potential.vsh[[ish, 0]] += vsh[ish];
    }

    // Build species/shell-resolved third-order term directly from Hamiltonian shell channels.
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

    potential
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
    let nao = basis.nao();
    let mut vsh = vec![0.0; basis.nsh];
    let mut vao = vec![0.0; nao];
    let mut vdp_ao = vec![[0.0_f64; 3]; nao];
    let mut vqp_ao = vec![[0.0_f64; 6]; nao];
    let ispin = 0;

    // add_vat_to_vsh: expand atom-resolved potential to shells
    for iat in 0..structure.natoms.min(potential.vat.nrows()) {
        let phi = potential.vat[[iat, ispin]];
        let is = basis.ish_at[iat];
        let nsh = basis.nsh_at[iat];
        for ish in is..(is + nsh) {
            vsh[ish] += phi;
        }
    }
    for ish in 0..basis.nsh.min(potential.vsh.nrows()) {
        vsh[ish] += potential.vsh[[ish, ispin]];
    }

    // add_vsh_to_vao: expand shell-resolved potential to orbitals
    for (ish, &v_shell) in vsh.iter().enumerate() {
        let iao = basis.iao_sh[ish];
        let nbf = basis.nao_sh[ish];
        for iao_local in 0..nbf {
            vao[iao + iao_local] += v_shell;
        }
    }
    for iao in 0..nao.min(potential.vao.nrows()) {
        vao[iao] += potential.vao[[iao, ispin]];
    }

    // Map atom-resolved multipole channels onto AOs using AO->atom ownership.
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

    // add_vao_to_h1: apply overlap-weighted AO potential shift
    for mu in 0..nao {
        for nu in 0..nao {
            fock[[mu, nu]] -= overlap[[mu, nu]] * 0.5 * (vao[mu] + vao[nu]);
        }
    }

    // add_vdp_to_h1 / add_vqp_to_h1: multipole AO-pair shifts.
    if let Some(dip) = dipole_integrals {
        for mu in 0..nao {
            for nu in 0..nao {
                let mut shift = 0.0;
                for ic in 0..3 {
                    // Fortran add_vmp_to_h1 mapping:
                    // h(mu,nu) -= 0.5 * mp(mu,nu) * v(atom_of_nu)
                    //          - 0.5 * mp(nu,mu) * v(atom_of_mu)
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
    h0: &Array2<f64>,
    density: &Array2<f64>,
    wfn: &Wavefunction,
    hamiltonian: &CoreHamiltonian,
    structure: &Structure,
    basis: &BasisSet,
) -> Result<f64> {
    // 1. Electronic energy: E_el = tr(H0 * D) = sum_mu sum_nu H0(nu,mu)*D(nu,mu)
    let e_electronic = (&*h0 * density).sum();

    // 2. Coulomb energy: 0.5 * qsh^T * A * qsh (shell-resolved effective Coulomb).
    let e_coulomb = shell_coulomb_energy(structure, basis, wfn);

    // 3. Third-order energy from shell charges
    let e_3rd = compute_third_order_energy(hamiltonian, wfn, structure, basis);

    if std::env::var("CTB_DEBUG_ENERGY").is_ok() {
        eprintln!(
            "  [energy] nao={} e_el={:.8} e_coul={:.8} e_3rd={:.8}",
            h0.nrows(),
            e_electronic,
            e_coulomb,
            e_3rd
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

    Ok(e_electronic + e_coulomb + e_3rd)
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
        let z = element.atomic_number() as usize;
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

        // Shell-resolved third-order: sum over shells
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
) -> Result<Array2<f64>> {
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
    let potential = build_scc_potential(hamiltonian, &local_wfn, structure, basis);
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

/// Update occupation numbers using Fermi-Dirac smearing
///
/// This function finds the Fermi level such that the sum of Fermi-Dirac
/// occupations equals the number of electrons, then updates the
/// occupation numbers in the wavefunction.
fn update_fermi_occupation(wfn: &mut Wavefunction, temperature: f64) {
    let kt = temperature;
    if kt <= 0.0 {
        // Zero temperature - use step function (already handled by initial guess)
        return;
    }

    // Update for each spin channel
    for ispin in 0..wfn.nspin {
        let n_electrons = wfn.nel[ispin];
        let energies = &wfn.emo[ispin];
        let nao = energies.len();

        if nao == 0 {
            continue;
        }

        // In restricted (nspin=1) mode, each MO can host two electrons.
        // For UHF (nspin=2), each spin-channel MO hosts one electron.
        let occ_factor = if wfn.nspin == 1 { 2.0 } else { 1.0 };
        let target = n_electrons / occ_factor;

        // Find Fermi level using bisection method.
        let fermi_level = find_fermi_level(energies, target, kt);

        // Update occupation numbers
        for i in 0..nao {
            wfn.focc[ispin][i] = occ_factor * fermi_dirac(energies[i], fermi_level, kt);
        }
    }
}

/// Fermi-Dirac distribution function with overflow protection
///
/// f(e) = 1 / (1 + exp((e - mu) / kT))
fn fermi_dirac(energy: f64, fermi_level: f64, kt: f64) -> f64 {
    if kt <= 0.0 {
        // Zero temperature - step function
        if energy < fermi_level {
            1.0
        } else if energy > fermi_level {
            0.0
        } else {
            0.5 // At the Fermi level
        }
    } else {
        let x = (energy - fermi_level) / kt;

        // Overflow protection for large positive x
        if x > 500.0 {
            0.0
        // Underflow protection for large negative x
        } else if x < -500.0 {
            1.0
        } else {
            1.0 / (1.0 + x.exp())
        }
    }
}

/// Find the Fermi level such that sum of Fermi-Dirac occupations equals n_electrons
///
/// Uses the bisection method for robustness.
fn find_fermi_level(energies: &ndarray::Array1<f64>, n_electrons: f64, kt: f64) -> f64 {
    let nao = energies.len();
    if nao == 0 || n_electrons <= 0.0 {
        return 0.0;
    }

    // Sort energies to get bounds
    let mut sorted_energies: Vec<f64> = energies.iter().cloned().collect();
    sorted_energies.sort_by(|a, b| a.partial_cmp(b).unwrap());

    let emin = sorted_energies[0] - 10.0 * kt - 1.0;
    let emax = sorted_energies[nao - 1] + 10.0 * kt + 1.0;

    let mut lower = emin;
    let mut upper = emax;
    let mut fermi = (lower + upper) / 2.0;

    const TOL: f64 = 1e-10;
    const MAX_ITER: usize = 1000;

    for _ in 0..MAX_ITER {
        let sum = sum_fd_occupations(energies, fermi, kt);
        let diff = sum - n_electrons;

        if diff.abs() < TOL {
            break;
        }

        // Bisection
        if diff > 0.0 {
            // Too many electrons, raise Fermi level
            upper = fermi;
        } else {
            // Too few electrons, lower Fermi level
            lower = fermi;
        }

        fermi = (lower + upper) / 2.0;
    }

    fermi
}

/// Sum of Fermi-Dirac occupations for all orbitals
fn sum_fd_occupations(energies: &ndarray::Array1<f64>, fermi: f64, kt: f64) -> f64 {
    energies.iter().map(|&e| fermi_dirac(e, fermi, kt)).sum()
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
        let mut h0 = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();
        let mut wfn = Wavefunction::new(&basis, &structure).unwrap();

        wfn.qat[0][0] = 0.3;
        wfn.qat[0][1] = -0.3;
        wfn.qsh[0][0] = 0.3;
        wfn.qsh[0][1] = -0.3;
        wfn.dpat[0][(0, 1)] = 0.2;

        // Force a non-zero third-order contribution for this focused coupling test.
        h0.kq2[[0, 0]] = 0.5;

        let pot = build_scc_potential(&h0, &wfn, &structure, &basis);
        let charge_only = crate::coulomb::charge::ChargeCoulomb::from_gfn2()
            .potential(&[0.3, -0.3], &structure.positions);

        assert!((pot.vat[[0, 0]] - charge_only[0]).abs() > 1e-6);
        assert!(pot.vdp[[0, 0, 0]].abs() > 0.0);
        assert!(pot.vsh[[basis.ish_at[0], 0]].abs() > 0.0);
    }

    // Fermi-Dirac occupation tests
    #[test]
    fn test_fermi_dirac_function() {
        // Test basic Fermi-Dirac distribution
        let kt = 0.01; // Small temperature

        // Well below Fermi level (should be ~1)
        let f1 = fermi_dirac(-0.1, 0.0, kt);
        assert!(
            f1 > 0.99,
            "Expected occupation ~1 for energy well below Fermi level, got {}",
            f1
        );

        // Well above Fermi level (should be ~0)
        let f2 = fermi_dirac(0.1, 0.0, kt);
        assert!(
            f2 < 0.01,
            "Expected occupation ~0 for energy well above Fermi level, got {}",
            f2
        );

        // At Fermi level (should be 0.5)
        let f3 = fermi_dirac(0.0, 0.0, kt);
        assert!(
            (f3 - 0.5).abs() < 1e-10,
            "Expected occupation 0.5 at Fermi level, got {}",
            f3
        );
    }

    #[test]
    fn test_fermi_dirac_overflow_protection() {
        // Test overflow protection for large positive x
        let f1 = fermi_dirac(1000.0, 0.0, 0.01);
        assert_eq!(f1, 0.0, "Expected 0 for large positive energy difference");

        // Test underflow protection for large negative x
        let f2 = fermi_dirac(-1000.0, 0.0, 0.01);
        assert_eq!(f2, 1.0, "Expected 1 for large negative energy difference");
    }

    #[test]
    fn test_find_fermi_level() {
        // Create a set of orbital energies
        let energies = ndarray::Array1::from(vec![-1.0, -0.5, -0.2, 0.1, 0.5, 1.0]);
        let kt = 0.01;

        // Test for 2 electrons (should be between -0.5 and -0.2)
        let n_electrons = 2.0;
        let fermi = find_fermi_level(&energies, n_electrons, kt);
        assert!(
            fermi > -0.5 && fermi < 0.1,
            "Fermi level should be between -0.5 and 0.1 for 2 electrons, got {}",
            fermi
        );

        // Verify sum of occupations
        let sum_occ: f64 = energies.iter().map(|&e| fermi_dirac(e, fermi, kt)).sum();
        assert!(
            (sum_occ - n_electrons).abs() < 1e-6,
            "Sum of occupations should equal n_electrons, got {} vs {}",
            sum_occ,
            n_electrons
        );
    }

    #[test]
    fn test_find_fermi_level_degenerate() {
        // Test with degenerate orbitals (same energy level)
        let energies = ndarray::Array1::from(vec![-1.0, -0.5, -0.5, -0.5, 0.0, 0.5]);
        let kt = 0.01;

        // Test for 4 electrons (should partially fill the degenerate level)
        let n_electrons = 4.0;
        let fermi = find_fermi_level(&energies, n_electrons, kt);

        // Sum of occupations should equal n_electrons
        let sum_occ: f64 = energies.iter().map(|&e| fermi_dirac(e, fermi, kt)).sum();
        assert!(
            (sum_occ - n_electrons).abs() < 1e-6,
            "Sum of occupations should equal n_electrons, got {} vs {}",
            sum_occ,
            n_electrons
        );
    }

    #[test]
    fn test_zero_temperature_limit() {
        // At zero temperature, Fermi-Dirac becomes a step function
        let energies = ndarray::Array1::from(vec![-1.0, -0.5, -0.2, 0.1, 0.5, 1.0]);
        let kt = 1e-10; // Very small temperature

        // For 4 electrons in this spinless occupation model, the first 4 orbitals are occupied.
        let n_electrons = 4.0;
        let fermi = find_fermi_level(&energies, n_electrons, kt);

        // Check occupations
        for (i, &e) in energies.iter().enumerate() {
            let occ = fermi_dirac(e, fermi, kt);
            if i < 4 {
                assert!(
                    occ > 0.999,
                    "Orbital {} should be occupied, got occ = {}",
                    i,
                    occ
                );
            } else {
                assert!(
                    occ < 0.001,
                    "Orbital {} should be unoccupied, got occ = {}",
                    i,
                    occ
                );
            }
        }
    }

    #[test]
    fn test_high_temperature_limit() {
        // At very high temperature, all orbitals become equally occupied
        let energies = ndarray::Array1::from(vec![-1.0, -0.5, 0.0, 0.5, 1.0]);
        let kt = 100.0; // Very high temperature

        let n_electrons = 4.0;
        let nao = energies.len() as f64;
        let expected_occ = n_electrons / nao; // Equal occupation

        let fermi = find_fermi_level(&energies, n_electrons, kt);

        // Check that all occupations are approximately equal
        for (i, &e) in energies.iter().enumerate() {
            let occ = fermi_dirac(e, fermi, kt);
            assert!(
                (occ - expected_occ).abs() < 0.05,
                "Orbital {} occupation {} should be close to expected {}",
                i,
                occ,
                expected_occ
            );
        }
    }

    #[test]
    fn test_fermi_occupation_integration() {
        // Integration test with a simple 4-orbital system
        let energies = ndarray::Array1::from(vec![-2.0, -1.0, 0.0, 1.0, 2.0]);
        let kt = 0.1;
        let n_electrons = 4.0;

        // Find Fermi level
        let fermi = find_fermi_level(&energies, n_electrons, kt);

        // Compute occupations
        let mut occupations = Vec::new();
        for &e in energies.iter() {
            occupations.push(fermi_dirac(e, fermi, kt));
        }

        // Sum of occupations should equal n_electrons
        let total: f64 = occupations.iter().sum();
        assert!(
            (total - n_electrons).abs() < 1e-10,
            "Total occupation {} should equal n_electrons {}",
            total,
            n_electrons
        );

        // Occupations should decrease monotonically with energy
        for i in 1..occupations.len() {
            assert!(
                occupations[i - 1] >= occupations[i],
                "Occupations should decrease monotonically"
            );
        }

        // Orbitals below Fermi level should be more than half occupied
        // Orbitals above Fermi level should be less than half occupied
        for (i, &e) in energies.iter().enumerate() {
            if e < fermi {
                assert!(
                    occupations[i] > 0.5,
                    "Orbital below Fermi level should be > 0.5 occupied"
                );
            } else if e > fermi {
                assert!(
                    occupations[i] < 0.5,
                    "Orbital above Fermi level should be < 0.5 occupied"
                );
            }
        }
    }
}
