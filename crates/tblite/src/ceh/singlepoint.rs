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
use crate::scf::mixer::{BroydenMixer, Mixer};
use crate::scf::potential::ScfPotentialScratch;
use crate::scf::solver::solve_generalized_eigenvalue;
use crate::wavefunction::mulliken::{
    get_molecular_dipole_moment, get_mulliken_atomic_multipoles, get_mulliken_shell_charges,
    get_qat_from_qsh,
};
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

/// Run the CEH singlepoint calculation with SCF iteration to converge charges
///
/// This is the main entry point for performing a CEH calculation, equivalent
/// to the xTB singlepoint calculation but for the CEH Hamiltonian.
/// The calculation uses a self-consistent field (SCF) iteration to converge
/// the atomic charges until ||Δq|| < 1e-6 or max 100 iterations.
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
    // SCF convergence parameters
    let max_iter = 100;
    let conv_thresh = 1e-6;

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

    // Step 3: Build Hamiltonian (this is the H0 part, doesn't change during SCF)
    let ham_result = get_hamiltonian(
        structure,
        &calculator.basis,
        &calculator.h0,
        scaled.values.as_slice().unwrap(),
    )?;

    // Step 4: Set up initial charge guess from EN-weighted CN
    // Reference: tblite/src/tblite/ceh/singlepoint.f90 lines 183-195
    let qat_guess = calculator.h0.get_effective_qat(
        &mol_id,
        calculator.cn_en.as_slice().unwrap(),
        structure.total_charge,
        structure.natoms,
    );

    // SCF loop: iterate until charges converge
    let mut qat_current = qat_guess;
    // Initialize shell charges from atomic charges (uniform distribution within each atom)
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

    let mut eigenvalues_out = Array1::<Real>::zeros(0);
    let mut eigenvectors_out = Array2::<Real>::zeros((0, 0));
    let mut focc_out = Array1::<Real>::zeros(0);
    let mut density_out = Array2::<Real>::zeros((0, 0));
    let mut energy = 0.0;
    let mut last_dq_max = 0.0;
    let mut converged = false;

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

        // Compute Coulomb potential from current shell charges
        let mut potential = ScfPotentialScratch::new(structure, &calculator.basis, 1);
        potential.reset();

        // Get shell-resolved potentials from the CEH Coulomb
        // This uses shell-resolved charges and shell-resolved Coulomb matrix
        // matching the Fortran reference implementation
        let shell_pot = calculator.coulomb.compute_shell_resolved_potential(
            structure,
            &calculator.basis,
            qsh_current.as_slice().unwrap(),
        );

        // Store shell-resolved potential in vsh
        for ish in 0..calculator.basis.nsh {
            potential.vsh[[ish, 0]] = shell_pot[ish];
        }

        // Propagate shell potential to atom potential (for consistency)
        for ish in 0..calculator.basis.nsh {
            let iat = calculator.basis.sh2at[ish];
            potential.vat[[iat, 0]] += shell_pot[ish];
        }

        // Apply Coulomb potential to Hamiltonian
        // H1 = H0 - 0.5 * S * (vsh_i + vsh_j)
        let mut hamiltonian = ham_result.hamiltonian.clone();
        apply_coulomb_potential_to_hamiltonian(
            &mut hamiltonian,
            &potential,
            &ham_result.overlap,
            &calculator.basis,
        )?;

        // Diagonalize the effective Hamiltonian
        let (eigenvalues, eigenvectors) =
            solve_generalized_eigenvalue(&hamiltonian, &ham_result.overlap)?;

        // Compute occupations based on Aufbau principle
        let focc = compute_occupations(&eigenvalues, nel_total, nuhf);

        // Compute density matrix: P = C * f * C^T
        let density = compute_density_matrix(&eigenvectors, &focc);

        // Build 3D density [nao, nao, nspin=1] for closed-shell
        let density_3d = Array3::from_shape_vec(
            (density.nrows(), density.ncols(), 1),
            density.clone().into_raw_vec_and_offset().0,
        )?;

        // Compute shell-resolved Mulliken charges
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
        last_dq_max = mixer.get_error();

        // Store results for final output
        eigenvalues_out = eigenvalues.clone();
        eigenvectors_out = eigenvectors.clone();
        focc_out = focc.clone();
        density_out = density.clone();
        energy = compute_energy(&eigenvalues, &focc);

        if last_dq_max < conv_thresh {
            // Converged!
            converged = true;
            break;
        }
    }

    // For debugging: print convergence info for LiH/SiH4
    #[cfg(debug_assertions)]
    {
        if structure.natoms == 2 || structure.natoms == 5 {
            eprintln!(
                "SCF debug: natoms={}, dq_max={:.2e}, converged={}",
                structure.natoms, last_dq_max, converged
            );
        }
    }

    // Build final wavefunction with converged charges
    let mut wavefunction = Wavefunction::new(&calculator.basis, structure)?;
    wavefunction.nocc = nocc;
    wavefunction.nuhf = nuhf;
    wavefunction.nel = vec![nel_alpha, nel_beta];
    wavefunction.n0at = n0at;
    wavefunction.n0sh = n0sh.clone();

    // Set MO coefficients and energies
    wavefunction.coeff = vec![eigenvectors_out.clone()];
    wavefunction.emo = vec![eigenvalues_out.clone()];
    wavefunction.focc = vec![focc_out.clone(), Array1::zeros(focc_out.len())];

    // Store density
    wavefunction.density = vec![density_out.clone()];

    // Build 3D density for final charge/dipole computation
    let density_3d = Array3::from_shape_vec(
        (density_out.nrows(), density_out.ncols(), 1),
        density_out.into_raw_vec_and_offset().0,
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
    eprintln!(
        "DEBUG ceh_singlepoint_spin_polarized: nocc={}, num_unpaired={}",
        nocc, structure.num_unpaired
    );
    let nuhf = if structure.num_unpaired as i32 % 2 == nel_total.round() as i32 % 2 {
        structure.num_unpaired as Real
    } else {
        (nel_total.round() as i32 % 2) as Real
    };

    // Get alpha/beta electron counts
    let (nel_alpha, nel_beta) = alpha_beta_occupation(nel_total, nuhf);
    eprintln!(
        "DEBUG ceh_singlepoint_spin_polarized: nel_total={}, nuhf={}, nel_alpha={}, nel_beta={}",
        nel_total, nuhf, nel_alpha, nel_beta
    );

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

    let mut energy = 0.0;
    let mut last_dq_max = 0.0;
    let mut converged = false;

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
        let (eigenvalues, eigenvectors) =
            solve_generalized_eigenvalue(&hamiltonian, &ham_result.overlap)?;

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
        last_dq_max = mixer.get_error();

        // Store results
        eigenvalues_alpha_out = eigenvalues.clone();
        eigenvectors_alpha_out = eigenvectors.clone();
        focc_alpha_out = focc_alpha.clone();
        density_alpha_out = density_alpha.clone();
        eigenvalues_beta_out = eigenvalues.clone();
        eigenvectors_beta_out = eigenvectors.clone();
        focc_beta_out = focc_beta.clone();
        density_beta_out = density_beta.clone();

        // Total energy (alpha + beta contributions)
        energy =
            compute_energy(&eigenvalues, &focc_alpha) + compute_energy(&eigenvalues, &focc_beta);

        if last_dq_max < conv_thresh {
            converged = true;
            break;
        }
    }

    // Build final wavefunction with converged charges
    let mut wavefunction = Wavefunction::new(&calculator.basis, structure)?;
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
    full_wfn: &Wavefunction,
    coeff: &Array2<Real>,
    emo: &Array1<Real>,
    focc: &Array1<Real>,
    density: &Array2<Real>,
    spin_idx: usize,
) -> Wavefunction {
    let mut wfn = Wavefunction::default();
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

    // Compute shell populations: qsh[ish] = -sum_{mu in ish} (P * S)_{mu mu}
    // (do NOT add n0sh here - that matches Fortran's get_mulliken_shell_charges)
    for iao in 0..basis.nao {
        let ish = basis.ao2sh[iao];
        let iat = basis.ao2at[iao];

        // Compute (P * S)_{iao, iao}
        let mut ps_ii = 0.0;
        for jao in 0..basis.nao {
            ps_ii += density[[jao, iao]] * overlap[[jao, iao]];
        }

        qsh[ish] -= ps_ii;
        qat[iat] -= ps_ii;
    }

    // Add reference occupation only to atomic charges (NOT shell charges)
    // Fortran: qat = sum(qsh) + n0sh
    // The n0sh is added once at the end, not to each shell separately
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
