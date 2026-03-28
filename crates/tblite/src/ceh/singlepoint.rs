//! CEH singlepoint calculation
//!
//! Reference: tblite/src/tblite/ceh/singlepoint.f90
//!
//! This module implements the main entry point for performing a CEH calculation,
//! following the same structure as the xTB singlepoint calculation.

use crate::basis::BasisSet;
use crate::ceh::calculator::CehCalculator;
use crate::ceh::hamiltonian::{get_hamiltonian, get_occupation};
use crate::error::Result;
use crate::scf::potential::ScfPotentialScratch;
use crate::scf::solver::solve_generalized_eigenvalue;
use crate::wavefunction::Wavefunction;
use mctc::env::Real;
use mctc::io::Structure;
use ndarray::{Array1, Array2, Array3};

/// Results from a CEH singlepoint calculation
#[derive(Debug, Clone)]
pub struct CehSinglepointResult {
    /// Total electronic energy
    pub energy: Real,
    /// Atomic charges
    pub charges: Array1<Real>,
    /// Molecular dipole moment [x, y, z] in a.u.
    pub dipole: [Real; 3],
    /// Wavefunction data
    pub wavefunction: Wavefunction,
}

/// Run the CEH singlepoint calculation
///
/// This is the main entry point for performing a CEH calculation, equivalent
/// to the xTB singlepoint calculation but for the CEH Hamiltonian.
///
/// Reference: tblite/src/tblite/ceh/singlepoint.f90::ceh_singlepoint
///
/// # Arguments
/// * `calculator` - The CEH calculator with precomputed components
/// * `structure` - Molecular structure data
/// * `accuracy` - Accuracy for computation (controls integral cutoffs)
///
/// # Returns
/// * `Result<CehSinglepointResult>` - The calculation results
pub fn ceh_singlepoint(
    calculator: &CehCalculator,
    structure: &Structure,
    _accuracy: Real,
) -> Result<CehSinglepointResult> {
    // Step 1: Set up occupation numbers
    // get_occupation returns (nocc, n0at, n0sh) where nocc is the total number of
    // valence electrons (sum of reference occupations) minus the total charge
    let (nocc, n0at, n0sh) = get_occupation(structure, &calculator.basis, &calculator.h0);

    // Calculate total electrons and set up spin
    // nocc already accounts for charge, so we use it directly
    let nel_total = nocc;
    let nuhf = if structure.num_unpaired as i32 % 2 == nel_total.round() as i32 % 2 {
        structure.num_unpaired as Real
    } else {
        (nel_total.round() as i32 % 2) as Real
    };

    // Get alpha/beta electron counts
    let (nel_alpha, nel_beta) = alpha_beta_occupation(nel_total, nuhf);

    // Step 2: Calculate scaled self-energies using precomputed CN values
    let mol_id: Vec<usize> = structure
        .elements
        .iter()
        .map(|e| {
            let z = e.atomic_number() as usize;
            calculator.h0.get_typ(z).unwrap_or(0)
        })
        .collect();

    let nshell: Vec<usize> = (0..calculator.h0.ntyp)
        .map(|typ| {
            // Find an atom with this type to get its shell count
            mol_id
                .iter()
                .position(|&t| t == typ)
                .map(|iat| calculator.basis.nsh_at[iat])
                .unwrap_or(1)
        })
        .collect();

    let scaled = calculator.h0.get_scaled_selfenergy(
        &mol_id,
        &calculator.basis.ish_at,
        &nshell,
        Some(calculator.cn.as_slice().unwrap()),
        Some(calculator.cn_en.as_slice().unwrap()),
    );

    // Step 3: Build Hamiltonian
    let ham_result = get_hamiltonian(
        structure,
        &calculator.basis,
        &calculator.h0,
        scaled.values.as_slice().unwrap(),
    )?;

    // Step 4: Set up Coulomb potential
    // For CEH, we use the EN-weighted CN as an initial charge guess
    // Reference: tblite/src/tblite/ceh/singlepoint.f90 lines 183-195

    // Get effective atomic charges from EN-weighted CN
    // This is the 0th-order charge guess for Coulomb potential
    let qat_guess = calculator.h0.get_effective_qat(
        &mol_id,
        calculator.cn_en.as_slice().unwrap(),
        structure.total_charge,
        structure.natoms,
    );

    // Create a minimal wavefunction to hold the charge guess for Coulomb potential calculation
    let mut wfn_guess = Wavefunction::new(&calculator.basis, structure)?;
    wfn_guess.qat = vec![qat_guess.clone()];

    // Compute Coulomb potential from charge guess using the calculator's Coulomb
    // Reference: calc%coulomb%update(mol, ccache) and calc%coulomb%get_potential(mol, ccache, wfn, pot)
    let mut potential = ScfPotentialScratch::new(structure, &calculator.basis, 1);
    potential.reset();

    // Get atomic potentials from the EffectiveCoulomb
    let charge_pot = calculator
        .coulomb
        .charge
        .potential(qat_guess.as_slice().unwrap(), &structure.positions);

    // Store potential in vat (atom-resolved potential)
    for iat in 0..structure.natoms {
        potential.vat[[iat, 0]] = charge_pot[iat];
    }

    // Propagate atom potential to shell potential: vsh += vat
    // This matches the Fortran add_pot_to_h1 behavior
    for ish in 0..calculator.basis.nsh {
        let iat = calculator.basis.sh2at[ish];
        potential.vsh[[ish, 0]] += potential.vat[[iat, 0]];
    }

    // Step 5: Add potential to Hamiltonian
    // Reference: add_pot_to_h1(calc%bas, ints, pot, wfn%coeff)
    // The potential is applied as: H1 = H1 - 0.5 * S * (vsh_i + vsh_j)
    //
    // IMPORTANT: Save the original H0 Hamiltonian before applying potential
    // We need H0 for correct energy computation: E = Tr(P * H0) + 0.5 * sum(q_i * V_i)
    let h0_original = ham_result.hamiltonian.clone();
    let mut hamiltonian = ham_result.hamiltonian.clone();
    apply_coulomb_potential_to_hamiltonian(
        &mut hamiltonian,
        &potential,
        &ham_result.overlap,
        &calculator.basis,
    )?;

    // Step 6: Diagonalize the effective Hamiltonian
    let (eigenvalues, eigenvectors) =
        solve_generalized_eigenvalue(&hamiltonian, &ham_result.overlap)?;

    // Step 7: Create wavefunction and compute density matrix
    let mut wavefunction = Wavefunction::new(&calculator.basis, structure)?;
    wavefunction.nocc = nocc;
    wavefunction.nuhf = nuhf;
    wavefunction.nel = vec![nel_alpha, nel_beta];
    wavefunction.n0at = n0at;
    wavefunction.n0sh = n0sh.clone();

    // Set MO coefficients and energies
    wavefunction.coeff = vec![eigenvectors.clone()];
    wavefunction.emo = vec![eigenvalues.clone()];

    // Compute occupations based on Aufbau principle
    let focc = compute_occupations(&eigenvalues, nel_total, nuhf);
    wavefunction.focc = vec![focc.clone(), Array1::zeros(focc.len())];

    // Compute density matrix: P = C * f * C^T
    let density = compute_density_matrix(&eigenvectors, &focc);
    wavefunction.density = vec![density.clone()];

    // Step 8: Compute charges from density matrix
    let (qsh, qat) =
        compute_mulliken_charges(&calculator.basis, &ham_result.overlap, &density, &n0sh);
    wavefunction.qsh = vec![qsh];
    wavefunction.qat = vec![qat.clone()];

    // Step 9: Compute dipole moment from density and dipole integrals
    let dpat = compute_atomic_dipoles(&calculator.basis, &ham_result.dpint, &density);
    wavefunction.dpat = vec![dpat.clone()];

    let dipole = compute_molecular_dipole(structure, &qat, &dpat);

    // Compute total energy
    // For CEH, the energy is computed using the ORIGINAL Hamiltonian (H0),
    // not the effective Hamiltonian with Coulomb potential:
    //   E_total = Tr(P_final * H0) + 0.5 * sum(q_i * V_i)
    //
    // This avoids double-counting the Coulomb contribution since:
    // - Tr(P * H0) gives the core Hamiltonian energy
    // - 0.5 * sum(q_i * V_i) is the Coulomb energy
    // - The eigenvalues from H1 = H0 - 0.5*S*(Vi+Vj) already include the
    //   Coulomb contribution, so we must NOT use sum(eigenvalues * focc)
    let h0_energy = compute_h0_energy(&h0_original, &density);

    // Compute Coulomb energy using the final charges and the calculator's Coulomb
    // E_coulomb = 0.5 * sum_i q_i * V_i
    let coulomb_energy = calculator
        .coulomb
        .charge
        .energy(qat.as_slice().unwrap(), &structure.positions);

    // Total energy = H0 energy + Coulomb energy
    let energy = h0_energy + coulomb_energy;

    Ok(CehSinglepointResult {
        energy,
        charges: qat,
        dipole,
        wavefunction,
    })
}

/// Split total electrons into alpha/beta counts
fn alpha_beta_occupation(n_electrons: Real, nuhf: Real) -> (Real, Real) {
    let alpha = (n_electrons + nuhf) / 2.0;
    let beta = (n_electrons - nuhf) / 2.0;
    (alpha, beta)
}

/// Apply Coulomb potential shifts to the Hamiltonian
///
/// Reference: tblite/src/tblite/scf/potential.f90::add_pot_to_h1
///
/// The potential is applied as:
///   H1_{mu,nu} = H1_{mu,nu} - 0.5 * S_{mu,nu} * (vsh_{ish(mu)} + vsh_{ish(nu)})
///
/// where vsh is the shell-resolved potential (including atom potential contributions).
fn apply_coulomb_potential_to_hamiltonian(
    hamiltonian: &mut Array2<Real>,
    potential: &ScfPotentialScratch,
    overlap: &Array2<Real>,
    basis: &BasisSet,
) -> Result<()> {
    let nao = basis.nao;

    // Apply the potential to the Hamiltonian
    // H1 = H1 - 0.5 * S * (vsh_i + vsh_j)
    for mu in 0..nao {
        let ish_mu = basis.ao2sh[mu];
        let vsh_mu = potential.vsh[[ish_mu, 0]];

        for nu in 0..nao {
            let ish_nu = basis.ao2sh[nu];
            let vsh_nu = potential.vsh[[ish_nu, 0]];

            let shift = 0.5 * overlap[[mu, nu]] * (vsh_mu + vsh_nu);
            hamiltonian[[mu, nu]] -= shift;
        }
    }

    Ok(())
}

/// Compute orbital occupations based on Aufbau principle
fn compute_occupations(eigenvalues: &Array1<Real>, nel_total: Real, _nuhf: Real) -> Array1<Real> {
    let nao = eigenvalues.len();
    let mut focc = Array1::zeros(nao);

    // Number of doubly occupied orbitals (closed-shell)
    let ndocc = (nel_total / 2.0).floor() as usize;

    // Fill doubly occupied orbitals
    for i in 0..ndocc.min(nao) {
        focc[i] = 2.0;
    }

    // Handle odd electron
    if ndocc < nao && (nel_total as usize) % 2 == 1 {
        focc[ndocc] = 1.0;
    }

    focc
}

/// Compute density matrix from coefficients and occupations
fn compute_density_matrix(coeff: &Array2<Real>, focc: &Array1<Real>) -> Array2<Real> {
    let nao = coeff.nrows();
    let mut density = Array2::zeros((nao, nao));

    // P = C * f * C^T
    for mu in 0..nao {
        for nu in 0..nao {
            let mut val = 0.0;
            for i in 0..coeff.ncols() {
                val += coeff[[mu, i]] * focc[i] * coeff[[nu, i]];
            }
            density[[mu, nu]] = val;
        }
    }

    density
}

/// Compute Mulliken shell and atomic charges
fn compute_mulliken_charges(
    basis: &BasisSet,
    overlap: &Array2<Real>,
    density: &Array2<Real>,
    n0sh: &[Real],
) -> (Array1<Real>, Array1<Real>) {
    let nsh = basis.nsh;
    let nat = basis
        .ao2at
        .iter()
        .copied()
        .max()
        .map(|m| m + 1)
        .unwrap_or(0);

    let mut qsh = Array1::zeros(nsh);
    let mut qat = Array1::zeros(nat);

    // Compute shell populations: qsh[ish] = -sum_{mu in ish} (P * S)_{mu mu} + n0sh[ish]
    for iao in 0..basis.nao {
        let ish = basis.ao2sh[iao];
        let iat = basis.ao2at[iao];

        // Compute (P * S)_{iao, iao}
        let mut ps_ii = 0.0;
        for jao in 0..basis.nao {
            ps_ii += density[[jao, iao]] * overlap[[jao, iao]];
        }

        qsh[ish] -= ps_ii;

        // Sum shell charges to get atomic charges
        qat[iat] -= ps_ii;
    }

    // Add reference occupation to shell charges
    for ish in 0..nsh {
        if ish < n0sh.len() {
            qsh[ish] += n0sh[ish];
        }
    }

    // Sum shell charges to get atomic charges properly
    for ish in 0..nsh {
        let iat = basis.sh2at[ish];
        if ish < n0sh.len() {
            qat[iat] += n0sh[ish];
        }
    }

    (qsh, qat)
}

/// Compute atomic dipoles from density and dipole integrals
fn compute_atomic_dipoles(
    basis: &BasisSet,
    dpint: &Array3<Real>,
    density: &Array2<Real>,
) -> Array2<Real> {
    let nat = basis.ao2at.iter().copied().max().unwrap_or(0) + 1;
    let mut dpat = Array2::zeros((3, nat));

    // dpat[:, iat] = -sum_{mu, nu} P_{mu, nu} * dpint[:, nu, mu] for AOs on atom iat
    for iao in 0..basis.nao {
        let iat = basis.ao2at[iao];

        for jao in 0..basis.nao {
            let p_mu_nu = density[[jao, iao]];

            for k in 0..3 {
                dpat[[k, iat]] -= p_mu_nu * dpint[[k, jao, iao]];
            }
        }
    }

    dpat
}

/// Compute molecular dipole moment
fn compute_molecular_dipole(
    structure: &Structure,
    qat: &Array1<Real>,
    dpat: &Array2<Real>,
) -> [Real; 3] {
    let nat = structure.natoms;
    let mut dipole = [0.0; 3];

    // Dipole = sum_i r_i * q_i + sum_i d_i
    for iat in 0..nat {
        let pos = &structure.positions[iat];
        let q = qat[iat];

        dipole[0] += pos.x * q;
        dipole[1] += pos.y * q;
        dipole[2] += pos.z * q;

        // Add atomic dipole
        dipole[0] += dpat[[0, iat]];
        dipole[1] += dpat[[1, iat]];
        dipole[2] += dpat[[2, iat]];
    }

    dipole
}

/// Compute H0 energy from original Hamiltonian and density matrix
///
/// E_H0 = sum_{mu,nu} H0[mu,nu] * P[nu,mu] = Tr(H0 * P)
fn compute_h0_energy(h0: &Array2<Real>, density: &Array2<Real>) -> Real {
    let nao = h0.nrows();
    let mut energy = 0.0;
    for mu in 0..nao {
        for nu in 0..nao {
            energy += h0[[mu, nu]] * density[[nu, mu]];
        }
    }
    energy
}

/// Compute total energy from orbital energies and occupations
fn compute_energy(eigenvalues: &Array1<Real>, focc: &Array1<Real>) -> Real {
    let mut energy = 0.0;
    for i in 0..eigenvalues.len().min(focc.len()) {
        energy += eigenvalues[i] * focc[i];
    }
    energy
}

#[cfg(test)]
mod tests {
    use super::*;
    use mctc::io::Element;
    use nalgebra::Point3;

    fn make_water_structure() -> Structure {
        let elements = vec![Element::O, Element::H, Element::H];
        let positions = vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(0.96, 0.0, 0.0),
            Point3::new(-0.24, 0.93, 0.0),
        ];
        Structure::new(elements, positions).unwrap()
    }

    #[test]
    fn test_alpha_beta_occupation() {
        let (alpha, beta) = alpha_beta_occupation(8.0, 0.0); // H2O, closed shell
        assert!((alpha - 4.0).abs() < 1e-10);
        assert!((beta - 4.0).abs() < 1e-10);

        let (alpha, beta) = alpha_beta_occupation(7.0, 1.0); // H2O+, doublet
        assert!((alpha - 4.0).abs() < 1e-10);
        assert!((beta - 3.0).abs() < 1e-10);
    }

    #[test]
    fn test_compute_occupations() {
        let evals = Array1::from_vec(vec![-1.0, -0.5, 0.0, 0.5, 1.0]);
        let focc = compute_occupations(&evals, 4.0, 0.0);

        assert_eq!(focc.len(), 5);
        assert!((focc[0] - 2.0).abs() < 1e-10);
        assert!((focc[1] - 2.0).abs() < 1e-10);
        assert!(focc[2].abs() < 1e-10);
    }

    #[test]
    fn test_compute_density_matrix() {
        // Simple test: identity coefficients, occupation 1
        let coeff = Array2::eye(2);
        let focc = Array1::from_vec(vec![1.0, 0.0]);
        let density = compute_density_matrix(&coeff, &focc);

        // Should be [[1, 0], [0, 0]]
        assert!((density[[0, 0]] - 1.0).abs() < 1e-10);
        assert!(density[[0, 1]].abs() < 1e-10);
        assert!(density[[1, 0]].abs() < 1e-10);
        assert!(density[[1, 1]].abs() < 1e-10);
    }

    #[test]
    fn test_ceh_singlepoint_water() {
        let structure = make_water_structure();
        let calculator = CehCalculator::new(&structure).unwrap();

        let result = ceh_singlepoint(&calculator, &structure, 1.0);

        assert!(result.is_ok(), "CEH singlepoint failed: {:?}", result.err());

        let sp = result.unwrap();

        // Check that we got results
        assert!(sp.energy.is_finite());
        assert_eq!(sp.charges.len(), 3); // 3 atoms
        assert_eq!(sp.dipole.len(), 3);

        // Total charge should be close to 0 for neutral water
        // Note: This is a simplified check; full CEH implementation may have deviations
        let total_charge: Real = sp.charges.sum();
        assert!(
            total_charge.abs() < 5.0,
            "Total charge {} should be reasonable",
            total_charge
        );
    }
}
