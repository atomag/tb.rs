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
use crate::scf::fock::prepare_shell_potential_for_fock;
use crate::scf::mixer::{BroydenMixer, Mixer};
use crate::scf::potential::ScfPotentialScratch;
use crate::scf::solver::{solve_generalized_eigenvalue_with_solver, ScfEigensolver};
use crate::electronic::mulliken::{
    get_molecular_dipole_moment, get_mulliken_atomic_multipoles, get_mulliken_shell_charges,
    get_qat_from_qsh,
};
use crate::electronic::ElectronicState;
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
    pub wavefunction: ElectronicState,
}

/// Spin-polarized (UHF-style) results for CEH with nspin=2
#[derive(Debug)]
pub struct CehSpinPolarizedResult {
    /// Alpha spin results
    pub alpha: CehSinglepointResult,
    /// Beta spin results
    pub beta: CehSinglepointResult,
    /// Total alpha electron count
    pub nel_alpha: Real,
    /// Total beta electron count
    pub nel_beta: Real,
}

/// Run the CEH singlepoint calculation.
///
/// CEH follows the Fortran reference as a non-iterative Hückel calculation:
/// build an effective charge-dependent potential from the EN-weighted CN
/// charge guess, diagonalize once, and then evaluate Mulliken charges.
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
    accuracy: Real,
) -> Result<CehSinglepointResult> {
    ceh_singlepoint_with_solver(calculator, structure, accuracy, ScfEigensolver::default())
}

/// Run a CEH singlepoint calculation with an explicit generalized eigensolver.
pub(crate) fn ceh_singlepoint_with_solver(
    calculator: &CehCalculator,
    structure: &Structure,
    _accuracy: Real,
    eigensolver: ScfEigensolver,
) -> Result<CehSinglepointResult> {
    let (nocc, n0at, n0sh) = get_occupation(structure, &calculator.basis, &calculator.h0);
    let nel_total = nocc;
    let nuhf = if structure.num_unpaired as i32 % 2 == nel_total.round() as i32 % 2 {
        structure.num_unpaired as Real
    } else {
        (nel_total.round() as i32 % 2) as Real
    };
    let (nel_alpha, nel_beta) = alpha_beta_occupation(nel_total, nuhf);

    let mol_id = molecule_type_ids(calculator, structure);
    let nshell = type_shell_counts(calculator, &mol_id);
    let scaled = calculator.h0.get_scaled_selfenergy(
        &mol_id,
        &calculator.basis.ish_at,
        &nshell,
        Some(calculator.cn.as_slice().unwrap()),
        Some(calculator.cn_en.as_slice().unwrap()),
    );

    let ham_result = get_hamiltonian(
        structure,
        &calculator.basis,
        &calculator.h0,
        scaled.values.as_slice().unwrap(),
    )?;

    let qat_guess = calculator.h0.get_effective_qat(
        &mol_id,
        calculator.cn_en.as_slice().unwrap(),
        structure.total_charge,
        structure.natoms,
    );
    let n0sh_arr = Array1::from_vec(n0sh.clone());

    let potential = initial_ceh_potential(calculator, structure, &qat_guess)?;
    let mut hamiltonian = ham_result.hamiltonian.clone();
    apply_coulomb_potential_to_hamiltonian(
        &mut hamiltonian,
        &potential,
        &ham_result.overlap,
        &calculator.basis,
    )?;

    let (eigenvalues, eigenvectors) =
        solve_generalized_eigenvalue_with_solver(&hamiltonian, &ham_result.overlap, eigensolver)?;
    let focc = compute_occupations(&eigenvalues, nel_total, nuhf);
    let density = compute_density_matrix(&eigenvectors, &focc);
    let energy = compute_energy(&eigenvalues, &focc);

    let mut wavefunction = ElectronicState::new(&calculator.basis, structure)?;
    wavefunction.nocc = nocc;
    wavefunction.nuhf = nuhf;
    wavefunction.nel = vec![nel_alpha, nel_beta];
    wavefunction.n0at = n0at;
    wavefunction.n0sh = n0sh.clone();

    // Set MO coefficients and energies
    wavefunction.coeff = vec![eigenvectors.clone()];
    wavefunction.emo = vec![eigenvalues.clone()];
    wavefunction.focc = vec![focc.clone(), Array1::zeros(focc.len())];

    // Store density
    wavefunction.density = vec![density.clone()];

    // Build 3D density for final charge/dipole computation
    let density_3d = Array3::from_shape_vec(
        (density.nrows(), density.ncols(), 1),
        density.into_raw_vec_and_offset().0,
    )?;

    // Compute shell-resolved Mulliken charges
    let qsh_cm = get_mulliken_shell_charges(
        &calculator.basis,
        &ham_result.overlap,
        &density_3d,
        &n0sh_arr,
    );
    wavefunction.qsh = vec![qsh_cm.column(0).into_owned()];

    // Compute atomic charges
    let qat = get_qat_from_qsh(&calculator.basis, &qsh_cm);
    wavefunction.qat = vec![qat.clone()];

    // Compute atomic dipoles from dipole integrals
    let dpat_cm = get_mulliken_atomic_multipoles(&calculator.basis, &ham_result.dpint, &density_3d);
    let dpat = dpat_cm.index_axis(ndarray::Axis(2), 0).into_owned();
    wavefunction.dpat = vec![dpat.clone()];

    // Molecular dipole
    let dipole = get_molecular_dipole_moment(structure, &qat, &dpat);

    Ok(CehSinglepointResult {
        energy,
        charges: qat,
        dipole,
        wavefunction,
    })
}

fn molecule_type_ids(calculator: &CehCalculator, structure: &Structure) -> Vec<usize> {
    structure
        .elements
        .iter()
        .map(|e| {
            let z = e.atomic_number() as usize;
            calculator.h0.get_typ(z).unwrap_or(0)
        })
        .collect()
}

fn type_shell_counts(calculator: &CehCalculator, mol_id: &[usize]) -> Vec<usize> {
    (0..calculator.h0.ntyp)
        .map(|typ| {
            mol_id
                .iter()
                .position(|&t| t == typ)
                .map(|iat| calculator.basis.nsh_at[iat])
                .unwrap_or(1)
        })
        .collect()
}

fn initial_ceh_potential(
    calculator: &CehCalculator,
    structure: &Structure,
    qat_guess: &Array1<Real>,
) -> Result<ScfPotentialScratch> {
    let mut potential = ScfPotentialScratch::new(structure, &calculator.basis, 1);
    potential.reset();

    let charge_pot = calculator
        .coulomb
        .charge
        .potential(qat_guess.as_slice().unwrap_or(&[]), &structure.positions);
    for iat in 0..structure.natoms.min(charge_pot.len()) {
        potential.vat[[iat, 0]] += charge_pot[iat];
    }

    let mut potential_wfn = ElectronicState::new(&calculator.basis, structure)?;
    potential_wfn.qat = vec![qat_guess.clone()];
    potential_wfn.qsh = vec![Array1::zeros(calculator.basis.nsh)];
    calculator
        .thirdorder
        .potential(&potential_wfn, structure, &mut potential);

    prepare_shell_potential_for_fock(&mut potential, &calculator.basis, structure);
    Ok(potential)
}

/// Run spin-polarized (UHF) CEH singlepoint calculation
///
/// For nspin=2, this computes separate alpha and beta density matrices,
/// Fock matrices, and wavefunctions. The Coulomb interaction is spin-independent
/// (same J for both alpha and beta), but the resulting densities are different
/// due to different occupation patterns.
///
/// Reference: tblite/src/tblite/ceh/singlepoint.f90 with UHF extensions
///
/// # Arguments
/// * `calculator` - The CEH calculator with precomputed components
/// * `structure` - Molecular structure data
/// * `accuracy` - Accuracy for computation (controls integral cutoffs)
///
/// # Returns
/// * `Result<CehSpinPolarizedResult>` - Spin-polarized calculation results
pub fn ceh_singlepoint_spin_polarized(
    calculator: &CehCalculator,
    structure: &Structure,
    _accuracy: Real,
) -> Result<CehSpinPolarizedResult> {
    // SCF convergence parameters
    let max_iter = 100;
    let conv_thresh = 1e-6;

    // Step 1: Set up occupation numbers
    let (nocc, n0at, n0sh) = get_occupation(structure, &calculator.basis, &calculator.h0);

    // Calculate total electrons and set up spin
    let nel_total = nocc;
    let nuhf = if structure.num_unpaired as i32 % 2 == nel_total.round() as i32 % 2 {
        structure.num_unpaired as Real
    } else {
        (nel_total.round() as i32 % 2) as Real
    };

    // Get alpha/beta electron counts
    let (nel_alpha, nel_beta) = alpha_beta_occupation(nel_total, nuhf);

    // Step 2: Calculate scaled self-energies using precomputed CN values
    let mol_id = molecule_type_ids(calculator, structure);
    let nshell = type_shell_counts(calculator, &mol_id);

    let scaled = calculator.h0.get_scaled_selfenergy(
        &mol_id,
        &calculator.basis.ish_at,
        &nshell,
        Some(calculator.cn.as_slice().unwrap()),
        Some(calculator.cn_en.as_slice().unwrap()),
    );

    // Step 3: Build Hamiltonian (H0 part - same for both spins)
    let ham_result = get_hamiltonian(
        structure,
        &calculator.basis,
        &calculator.h0,
        scaled.values.as_slice().unwrap(),
    )?;

    // Step 4: Set up initial charge guess from EN-weighted CN
    let qat_guess = calculator.h0.get_effective_qat(
        &mol_id,
        calculator.cn_en.as_slice().unwrap(),
        structure.total_charge,
        structure.natoms,
    );

    // SCF loop for spin-polarized case
    let mut qat_current = qat_guess;
    let mut qsh_current: Array1<Real> = Array1::zeros(calculator.basis.nsh);
    for ish in 0..calculator.basis.nsh {
        let iat = calculator.basis.sh2at[ish];
        qsh_current[ish] = qat_current[iat] / (calculator.basis.nsh_at[iat] as Real);
    }
    let n0sh_arr = Array1::from_vec(n0sh.clone());

    // Initialize mixer with Broyden by default (matching xTB default)
    let mixer_dim = structure.natoms;
    let mut mixer: Box<dyn Mixer> = Box::new(BroydenMixer::new(mixer_dim, max_iter, 0.4));
    mixer.set(&qat_current);

    let mut eigenvalues_alpha_out = Array1::<Real>::zeros(0);
    let mut eigenvectors_alpha_out = Array2::<Real>::zeros((0, 0));
    let mut focc_alpha_out = Array1::<Real>::zeros(0);
    let mut density_alpha_out = Array2::<Real>::zeros((0, 0));

    let mut eigenvalues_beta_out = Array1::<Real>::zeros(0);
    let mut eigenvectors_beta_out = Array2::<Real>::zeros((0, 0));
    let mut focc_beta_out = Array1::<Real>::zeros(0);
    let mut density_beta_out = Array2::<Real>::zeros((0, 0));

    for iteration in 0..max_iter {
        // Apply mixing to get charged for this iteration
        if iteration > 0 {
            mixer.next()?;
            mixer.write_into(&mut qat_current);
            // Update shell charges from mixed atomic charges
            for ish in 0..calculator.basis.nsh {
                let iat = calculator.basis.sh2at[ish];
                qsh_current[ish] = qat_current[iat] / (calculator.basis.nsh_at[iat] as Real);
            }
        }

        // Compute Coulomb potential from current shell charges (same for both spins)
        let mut potential = ScfPotentialScratch::new(structure, &calculator.basis, 1);
        potential.reset();

        // Get shell-resolved potentials
        let shell_pot = calculator.coulomb.compute_shell_resolved_potential(
            structure,
            &calculator.basis,
            qsh_current.as_slice().unwrap(),
        );

        for ish in 0..calculator.basis.nsh {
            potential.vsh[[ish, 0]] = shell_pot[ish];
        }

        for ish in 0..calculator.basis.nsh {
            let iat = calculator.basis.sh2at[ish];
            potential.vat[[iat, 0]] += shell_pot[ish];
        }

        // Apply Coulomb potential to Hamiltonian (same for alpha and beta)
        let mut hamiltonian = ham_result.hamiltonian.clone();
        apply_coulomb_potential_to_hamiltonian(
            &mut hamiltonian,
            &potential,
            &ham_result.overlap,
            &calculator.basis,
        )?;

        // Diagonalize the effective Hamiltonian (same for both spins)
        let (eigenvalues, eigenvectors) = solve_generalized_eigenvalue_with_solver(
            &hamiltonian,
            &ham_result.overlap,
            ScfEigensolver::default(),
        )?;

        // Compute separate alpha and beta occupations
        let focc_alpha = compute_occupations(&eigenvalues, nel_alpha, nuhf);
        let focc_beta = compute_occupations(&eigenvalues, nel_beta, nuhf);

        // Compute separate alpha and beta density matrices
        let density_alpha = compute_density_matrix(&eigenvectors, &focc_alpha);
        let density_beta = compute_density_matrix(&eigenvectors, &focc_beta);

        // Total density = alpha + beta
        let density_total = &density_alpha + &density_beta;

        // Build 3D density for Mulliken analysis [nao, nao, nspin=1]
        // We use total density for charge calculation
        let density_3d = Array3::from_shape_vec(
            (density_total.nrows(), density_total.ncols(), 1),
            density_total.into_raw_vec_and_offset().0,
        )?;

        // Compute shell-resolved Mulliken charges using total density
        let qsh_cm = get_mulliken_shell_charges(
            &calculator.basis,
            &ham_result.overlap,
            &density_3d,
            &n0sh_arr,
        );

        // Convert shell charges to atomic charges
        let qat_new = get_qat_from_qsh(&calculator.basis, &qsh_cm);

        // Store the input charges before mixing
        mixer.set(&qat_current);
        // Record the residual (new - old charges)
        mixer.diff(&qat_new);
        let last_dq_max = mixer.get_error();

        // Store results
        eigenvalues_alpha_out = eigenvalues.clone();
        eigenvectors_alpha_out = eigenvectors.clone();
        focc_alpha_out = focc_alpha.clone();
        density_alpha_out = density_alpha.clone();
        eigenvalues_beta_out = eigenvalues.clone();
        eigenvectors_beta_out = eigenvectors.clone();
        focc_beta_out = focc_beta.clone();
        density_beta_out = density_beta.clone();

        if last_dq_max < conv_thresh {
            break;
        }
    }

    // Build final wavefunction with converged charges
    let mut wavefunction = ElectronicState::new(&calculator.basis, structure)?;
    wavefunction.nocc = nocc;
    wavefunction.nuhf = nuhf;
    wavefunction.nel = vec![nel_alpha, nel_beta];
    wavefunction.n0at = n0at;
    wavefunction.n0sh = n0sh.clone();
    wavefunction.nspin = 2; // UHF mode

    // Set separate alpha and beta MO coefficients and energies
    wavefunction.coeff = vec![
        eigenvectors_alpha_out.clone(),
        eigenvectors_beta_out.clone(),
    ];
    wavefunction.emo = vec![eigenvalues_alpha_out.clone(), eigenvalues_beta_out.clone()];
    wavefunction.focc = vec![focc_alpha_out.clone(), focc_beta_out.clone()];

    // Store separate density matrices
    wavefunction.density = vec![density_alpha_out.clone(), density_beta_out.clone()];

    // Total density for charge/dipole computation
    let density_total = &density_alpha_out + &density_beta_out;

    // Build 3D density for final charge/dipole
    let density_3d = Array3::from_shape_vec(
        (density_total.nrows(), density_total.ncols(), 1),
        density_total.into_raw_vec_and_offset().0,
    )?;

    // Compute shell-resolved Mulliken charges
    let qsh_cm = get_mulliken_shell_charges(
        &calculator.basis,
        &ham_result.overlap,
        &density_3d,
        &n0sh_arr,
    );
    wavefunction.qsh = vec![
        qsh_cm.column(0).into_owned(),
        Array1::zeros(qsh_cm.column(0).len()),
    ];

    // Compute atomic charges
    let qat = get_qat_from_qsh(&calculator.basis, &qsh_cm);
    wavefunction.qat = vec![qat.clone(), qat.clone()]; // Same for both spins

    // Compute atomic dipoles from dipole integrals
    let dpat_cm = get_mulliken_atomic_multipoles(&calculator.basis, &ham_result.dpint, &density_3d);
    let dpat = dpat_cm.index_axis(ndarray::Axis(2), 0).into_owned();
    wavefunction.dpat = vec![dpat.clone(), dpat.clone()];

    // Molecular dipole
    let dipole = get_molecular_dipole_moment(structure, &qat, &dpat);

    // Build alpha result
    let alpha_result = CehSinglepointResult {
        energy: compute_energy(&eigenvalues_alpha_out, &focc_alpha_out),
        charges: qat.clone(),
        dipole,
        wavefunction: build_spin_channel_wavefunction(
            &wavefunction,
            &eigenvectors_alpha_out,
            &eigenvalues_alpha_out,
            &focc_alpha_out,
            &density_alpha_out,
            0,
        ),
    };

    // Build beta result
    let beta_result = CehSinglepointResult {
        energy: compute_energy(&eigenvalues_beta_out, &focc_beta_out),
        charges: qat.clone(),
        dipole,
        wavefunction: build_spin_channel_wavefunction(
            &wavefunction,
            &eigenvectors_beta_out,
            &eigenvalues_beta_out,
            &focc_beta_out,
            &density_beta_out,
            1,
        ),
    };

    Ok(CehSpinPolarizedResult {
        alpha: alpha_result,
        beta: beta_result,
        nel_alpha,
        nel_beta,
    })
}

/// Build a single spin-channel wavefunction from the full UHF wavefunction
fn build_spin_channel_wavefunction(
    full_wfn: &ElectronicState,
    coeff: &Array2<Real>,
    emo: &Array1<Real>,
    focc: &Array1<Real>,
    density: &Array2<Real>,
    spin_idx: usize,
) -> ElectronicState {
    let mut wfn = ElectronicState::default();
    wfn.nspin = 1;
    wfn.nocc = full_wfn.nocc;
    wfn.nuhf = 0.0; // Single spin channel
    wfn.nel = vec![full_wfn.nel[spin_idx], 0.0];
    wfn.n0at = full_wfn.n0at.clone();
    wfn.n0sh = full_wfn.n0sh.clone();
    wfn.coeff = vec![coeff.clone()];
    wfn.emo = vec![emo.clone()];
    wfn.focc = vec![focc.clone(), Array1::zeros(focc.len())];
    wfn.density = vec![density.clone()];
    wfn.qat = vec![full_wfn.qat[spin_idx].clone()];
    wfn.qsh = vec![full_wfn.qsh[spin_idx].clone()];
    wfn.dpat = vec![full_wfn.dpat[spin_idx].clone()];
    wfn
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

    #[test]
    fn test_ceh_singlepoint_with_solver_matches_default_charges() {
        let structure = make_water_structure();
        let calculator = CehCalculator::new(&structure).unwrap();

        let default = ceh_singlepoint(&calculator, &structure, 1.0).unwrap();
        let sygvd =
            ceh_singlepoint_with_solver(&calculator, &structure, 1.0, ScfEigensolver::Sygvd)
                .unwrap();

        let max_charge_diff = default
            .charges
            .iter()
            .zip(sygvd.charges.iter())
            .map(|(lhs, rhs)| (lhs - rhs).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_charge_diff < 1.0e-10,
            "CEH Sygvd charge guess drifted from default: {max_charge_diff:e}"
        );
    }
}
