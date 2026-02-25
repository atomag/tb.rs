use ndarray::Array2;
use crate::error::Result;
use mctc::io::Structure;
use crate::basis::BasisSet;
use crate::xtb::h0::CoreHamiltonian;
use crate::wavefunction::Wavefunction;
use crate::scf::solver::solve_generalized_eigenvalue;
use crate::scf::mixer::{Mixer, PulayMixer, LinearMixer};
use crate::scf::convergence::{ConvergenceCriteria, ConvergenceStatus, check_convergence};
use crate::integral::overlap::compute_overlap;
use crate::integral::kinetic::compute_kinetic;
use crate::integral::nuclear::compute_nuclear;
use crate::ncoord::r#type::NCoordType;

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
    Pulay {
        max_vectors: usize,
        damping: f64,
    },
}

#[derive(Debug, Clone)]
pub enum InitialGuess {
    /// Core Hamiltonian guess (H0 eigenvectors)
    Core,
    /// Atomic superposition
    Atomic,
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
}

/// Run SCF iterations
pub fn scf_iterate(
    structure: &Structure,
    basis: &BasisSet,
    hamiltonian: &CoreHamiltonian,
    settings: &ScfSettings,
) -> Result<ScfResult> {
    // Initialize mixer
    let mut mixer: Box<dyn Mixer> = match &settings.mixer {
        MixerSettings::None => Box::new(LinearMixer::new(basis.nao(), 1.0)),
        MixerSettings::Linear { alpha } => Box::new(LinearMixer::new(basis.nao(), *alpha)),
        MixerSettings::Pulay { max_vectors, damping } => {
            Box::new(PulayMixer::new(basis.nao(), *max_vectors, *damping))
        }
    };

    // Initial guess
    let mut wfn = match &settings.initial_guess {
        InitialGuess::Core => initial_guess_core(hamiltonian, basis, structure)?,
        _ => unimplemented!("Only Core initial guess is implemented"),
    };

    // Compute overlap matrix
    let overlap = compute_overlap(basis, structure)?;

    // SCF loop
    let mut energy_prev = 0.0;
    let mut density_prev = wfn.density[0].clone();

    for iter in 0..settings.convergence.max_iter {
        // Build Fock matrix (in xTB, this is the effective Hamiltonian)
        let fock = build_fock_matrix(
            hamiltonian,
            &wfn.density[0],
            &overlap,
            structure,
            basis,
        )?;

        // Solve eigenvalue problem
        let (energies, coeffs) = solve_generalized_eigenvalue(&fock, &overlap)?;

        // Update MO coefficients
        wfn.coeff[0] = coeffs;
        wfn.emo[0] = energies;

        // Update occupation numbers (if using Fermi-Dirac)
        if settings.temperature > 0.0 {
            update_fermi_occupation(&mut wfn, settings.temperature);
        }

        // Compute new density
        wfn.update_density();

        // Compute energy
        let energy = compute_scf_energy(&fock, &wfn.density[0], hamiltonian)?;

        // Check convergence
        let (status, delta_e, delta_p) = check_convergence(
            energy,
            energy_prev,
            &wfn.density[0],
            &density_prev,
            &settings.convergence,
        );

        // Mix density for next iteration
        let error = &wfn.density[0] - &density_prev;
        let flat_density = wfn.density[0].clone().into_shape(wfn.density[0].len())?;
        let flat_error = error.clone().into_shape(error.len())?;
        mixer.add(&flat_density, &flat_error);
        let mixed_flat = mixer.get_mixed();
        let mixed = mixed_flat.into_shape(wfn.density[0].raw_dim())?;
        wfn.density[0] = mixed;

        // Update for next iteration
        energy_prev = energy;
        density_prev = wfn.density[0].clone();

        // Check if converged
        match status {
            ConvergenceStatus::FullyConverged => {
                return Ok(ScfResult {
                    status,
                    iterations: iter + 1,
                    energy,
                    wavefunction: wfn,
                    delta_e,
                    delta_p,
                });
            }
            ConvergenceStatus::MaxIterationsReached => {
                return Ok(ScfResult {
                    status,
                    iterations: iter + 1,
                    energy,
                    wavefunction: wfn,
                    delta_e,
                    delta_p,
                });
            }
            _ => continue,
        }
    }

    // Max iterations reached
    Ok(ScfResult {
        status: ConvergenceStatus::MaxIterationsReached,
        iterations: settings.convergence.max_iter,
        energy: energy_prev,
        wavefunction: wfn,
        delta_e: 0.0,
        delta_p: 0.0,
    })
}

/// Initial guess from core Hamiltonian
fn initial_guess_core(
    hamiltonian: &CoreHamiltonian,
    basis: &BasisSet,
    structure: &Structure,
) -> Result<Wavefunction> {
    // Compute overlap and core Hamiltonian matrix
    let overlap = compute_overlap(basis, structure)?;
    let h0 = build_core_hamiltonian(hamiltonian, basis, structure)?;

    // Solve H0 * C = S * C * E
    let (energies, coeffs) = solve_generalized_eigenvalue(&h0, &overlap)?;

    // Create wavefunction with these coefficients
    let mut wfn = Wavefunction::new(basis, structure)?;
    wfn.coeff[0] = coeffs;
    wfn.emo[0] = energies;

    // Compute initial density
    wfn.initialize_occupation(structure.nelectrons(), 1);
    wfn.update_density();

    Ok(wfn)
}

// Helper functions
fn build_core_hamiltonian(
    _hamiltonian: &CoreHamiltonian,
    basis: &BasisSet,
    structure: &Structure,
) -> Result<Array2<f64>> {
    // H0 = T + Vne
    let kinetic = compute_kinetic(basis, structure)?;
    let nuclear = compute_nuclear(basis, structure)?;
    Ok(kinetic + nuclear)
}

fn build_fock_matrix(
    hamiltonian: &CoreHamiltonian,
    density: &Array2<f64>,
    overlap: &Array2<f64>,
    structure: &Structure,
    basis: &BasisSet,
) -> Result<Array2<f64>> {
    // 1. Start with core Hamiltonian (H0 = T + Vne)
    let mut fock = build_core_hamiltonian(hamiltonian, basis, structure)?;

    // 2. Compute Mulliken charges from density matrix
    let charges = compute_mulliken_charges(density, overlap, basis, structure);

    // 3. Compute coordination numbers for each atom
    let cn_calc = crate::ncoord::gfn2::Gfn2NCoord::new(structure);
    let cn = <crate::ncoord::gfn2::Gfn2NCoord as crate::ncoord::r#type::NCoordType>::get_cn(&cn_calc, structure);

    // 4. Apply charge-dependent shifts (diagonal elements)
    apply_charge_shifts(&mut fock, hamiltonian, &charges, basis, structure);

    // 5. Apply CN-dependent shifts (diagonal elements)
    apply_cn_shifts(&mut fock, hamiltonian, &cn, basis, structure);

    // 6. Apply shell-dependent scaling (off-diagonal elements)
    apply_shell_scaling(&mut fock, hamiltonian, basis, structure);

    // 7. Add simplified exchange matrix (K ≈ -kappa * P)
    let kappa = 0.1; // Exchange scaling factor (xTB typical value)
    fock -= &(density * kappa);

    // 8. Add Coulomb matrix (J) using ChargeCoulomb
    let coulomb = crate::coulomb::charge::ChargeCoulomb::from_gfn2();
    let potential = coulomb.potential(&charges, &structure.positions);
    apply_coulomb_potential(&mut fock, &potential, basis, structure);

    Ok(fock)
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

/// Apply charge-dependent shifts to Fock matrix
fn apply_charge_shifts(
    fock: &mut Array2<f64>,
    hamiltonian: &CoreHamiltonian,
    charges: &[f64],
    basis: &BasisSet,
    structure: &Structure,
) {
    for (iat, element) in structure.elements.iter().enumerate() {
        let type_i = hamiltonian.element_map.iter().position(|&e| e == *element).unwrap_or(0);
        let q = charges[iat];

        // Get basis functions on this atom
        let is = basis.ish_at[iat];
        let nsh = basis.nsh_at[iat];

        for ish in is..(is + nsh) {
            let shell_type = ish - is; // local shell index for this atom
            let iao = basis.iao_sh[ish];
            let nao = basis.nao_sh[ish];

            let shift = hamiltonian.kq1[[shell_type, type_i]] * q +
                       hamiltonian.kq2[[shell_type, type_i]] * q * q;

            // Apply shift to all basis functions in this shell
            for bf in iao..(iao + nao) {
                fock[[bf, bf]] += shift;
            }
        }
    }
}

/// Apply coordination number-dependent shifts to Fock matrix
fn apply_cn_shifts(
    fock: &mut Array2<f64>,
    hamiltonian: &CoreHamiltonian,
    cn: &[f64],
    basis: &BasisSet,
    structure: &Structure,
) {
    for (iat, element) in structure.elements.iter().enumerate() {
        let type_i = hamiltonian.element_map.iter().position(|&e| e == *element).unwrap_or(0);
        let cn_i = cn[iat];

        // Get basis functions on this atom
        let is = basis.ish_at[iat];
        let nsh = basis.nsh_at[iat];

        for ish in is..(is + nsh) {
            let shell_type = ish - is; // local shell index for this atom
            let iao = basis.iao_sh[ish];
            let nao = basis.nao_sh[ish];

            let shift = hamiltonian.kcn[[shell_type, type_i]] * cn_i;

            // Apply shift to all basis functions in this shell
            for bf in iao..(iao + nao) {
                fock[[bf, bf]] += shift;
            }
        }
    }
}

/// Apply shell-dependent scaling to off-diagonal elements
fn apply_shell_scaling(
    fock: &mut Array2<f64>,
    hamiltonian: &CoreHamiltonian,
    basis: &BasisSet,
    structure: &Structure,
) {
    let nat = structure.natoms;

    for i in 0..nat {
        let element_i = structure.elements[i];
        let type_i = hamiltonian.element_map.iter().position(|&e| e == element_i).unwrap_or(0);
        let is = basis.ish_at[i];
        let nsh_i = basis.nsh_at[i];

        for j in (i + 1)..nat {
            let element_j = structure.elements[j];
            let type_j = hamiltonian.element_map.iter().position(|&e| e == element_j).unwrap_or(0);
            let js = basis.ish_at[j];
            let nsh_j = basis.nsh_at[j];

            // Iterate over all shell pairs between atom i and atom j
            for ish in 0..nsh_i {
                let shell_i = is + ish;
                let l_i = basis.cgtos[shell_i].first().map_or(0, |cgto| cgto.angular);
                let iao_i = basis.iao_sh[shell_i];
                let nao_i = basis.nao_sh[shell_i];

                for jsh in 0..nsh_j {
                    let shell_j = js + jsh;
                    let l_j = basis.cgtos[shell_j].first().map_or(0, |cgto| cgto.angular);
                    let iao_j = basis.iao_sh[shell_j];
                    let nao_j = basis.nao_sh[shell_j];

                    // Get shell-dependent scaling factor
                    let hscale = hamiltonian.get_hscale(type_i, type_j, ish, jsh);

                    // Apply scaling to all basis function pairs in these shells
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
fn apply_coulomb_potential(
    fock: &mut Array2<f64>,
    potential: &[f64],
    basis: &BasisSet,
    structure: &Structure,
) {
    for (iat, _element) in structure.elements.iter().enumerate() {
        let phi = potential[iat];

        // Get basis functions on this atom
        let is = basis.ish_at[iat];
        let nsh = basis.nsh_at[iat];

        for ish in is..(is + nsh) {
            let iao = basis.iao_sh[ish];
            let nao = basis.nao_sh[ish];

            // Apply potential to all basis functions in this shell (diagonal elements)
            for bf in iao..(iao + nao) {
                fock[[bf, bf]] += phi;
            }
        }
    }
}

fn compute_scf_energy(
    fock: &Array2<f64>,
    density: &Array2<f64>,
    hamiltonian: &CoreHamiltonian,
) -> Result<f64> {
    // SCF energy formula: E = 0.5 * tr(D * (H0 + F))
    let sum = density * fock;
    Ok(0.5 * sum.sum())
}

fn update_fermi_occupation(wfn: &mut Wavefunction, temperature: f64) {
    // TODO: Implement Fermi-Dirac occupation
    // For now, this is a no-op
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
        let positions = vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(1.0, 0.0, 0.0),
        ];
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
        let positions = vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(1.0, 0.0, 0.0),
        ];
        let structure = Structure::new(elements, positions).unwrap();

        // Create basis set and Hamiltonian
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        let h0 = CoreHamiltonian::new_gfn2(&structure, &basis).unwrap();

        // Create SCF settings
        let settings = ScfSettings::default();

        // Run SCF iterations
        let result = scf_iterate(&structure, &basis, &h0, &settings).unwrap();

        // Check that energy is negative (bound state)
        assert!(result.energy < 0.0);
    }
}
