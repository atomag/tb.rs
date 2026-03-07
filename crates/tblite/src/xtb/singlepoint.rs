//! Single-point energy calculation
//!
//! Reference: tblite/src/tblite/xtb/singlepoint.f90

use crate::basis::BasisSet;
use crate::calculator::Calculator;
use crate::container::ContainerCache;
use crate::context::Context;
use crate::coulomb::{shell_coulomb_gradient_sigma, Multipole};
use crate::error::{Error, Result};
use crate::ncoord::{Gfn1NCoord, Gfn2NCoord};
use crate::repulsion::effective::EffectiveRepulsion;
use crate::repulsion::r#type::RepulsionType;
use crate::scf::iterator::{
    scf_iterate_with_coulomb_model, InitialGuess, MixerSettings,
};
use crate::scf::potential::Potential;
use crate::solvation::{Cm5Correction, SolvationModel, Solvent};
use crate::wavefunction::Wavefunction;
use crate::xtb::calculator::XtbCalculator;
use crate::xtb::h0::{
    build_hamiltonian_derivative_context, HamiltonianGradientResult,
};
use mctc::env::Real;
use mctc::io::Structure;
use ndarray::{Array1, Array2, Array3};

/// Perform a single-point energy calculation
///
/// # Arguments
/// * `mol` - Molecular structure
/// * `calc` - Calculator with method parameters
/// * `wfn` - Wavefunction (input/output, may be initialized)
/// * `accuracy` - Calculation accuracy settings
///
/// # Returns
/// * Total energy
/// * Optional gradient
/// * Optional sigma (stress tensor)
/// * Optional results container
///
/// Reference: tblite/src/tblite/xtb/singlepoint.f90
pub fn xtb_singlepoint(
    mol: &Structure,
    calc: &dyn Calculator,
    wfn: &mut Wavefunction,
    accuracy: AccuracySettings,
) -> Result<SinglepointResult> {
    let spin = validate_spin_occupation_runtime(mol)?;

    // 1. Initialize wavefunction if needed
    if !wfn.is_initialized() {
        wfn.initialize(mol)?;
    }
    configure_wavefunction_spin_occupation(wfn, mol.nelectrons(), spin);

    // 2. Evaluate pre-SCF classical terms (Fortran get_engrad stage).
    let mut dispersion_cache = ContainerCache::new();
    let classical_energy = compute_classical_energy_prescf(mol, calc, &mut dispersion_cache)?;

    // 3. Setup and run SCF (including SC-coupled D4 potential + energy).
    let scf_result = run_scf(mol, calc, wfn, &accuracy, Some(&mut dispersion_cache))?;

    // 4. Compute total energy
    // Follow Fortran tblite directly: no additional post-SCF atomic shift is applied.
    let scf_energy = scf_result.energy;
    let total_energy = classical_energy + scf_energy;

    // 5. Calculate solvation energy if enabled
    let (solvation_energy, solvation_model_name, solvation_elec, solvation_cds, solvation_cm5) =
        if let Some(xtb_calc) = calc.as_any().downcast_ref::<XtbCalculator>() {
            if let Some(solvation) = &xtb_calc.solvation {
                // Extract charges from wavefunction
                let charges = extract_charges_from_wavefunction(wfn, mol)?;

                // Calculate solvation state
                let mut solv_state = solvation.calculate(mol, &charges)?;

                // Apply CM5 correction if enabled
                if xtb_calc.include_cm5 {
                    let dummy_solvent = Solvent::water();
                    let mut cm5 = Cm5Correction::new(dummy_solvent, mol.natoms);
                    cm5.calculate(mol, &charges, &mut solv_state)?;
                }

                let solv_energy = solv_state.total_energy();
                let model_name = solvation.model_type().name().to_string();

                eprintln!(
                    "Solvation: {} = {:.6} Hartree (elec: {:.6}, cds: {:.6}, cm5: {:.6})",
                    model_name,
                    solv_energy,
                    solv_state.energy_elec,
                    solv_state.energy_cds,
                    solv_state.energy_cm5
                );

                (
                    Some(solv_energy),
                    Some(model_name),
                    Some(solv_state.energy_elec),
                    Some(solv_state.energy_cds),
                    Some(solv_state.energy_cm5),
                )
            } else {
                (None, None, None, None, None)
            }
        } else {
            (None, None, None, None, None)
        };

    // 6. Optionally compute gradient and stress.
    // Fortran path computes these together in post-SCF when both outputs are requested.
    let (gradient, stress) = if accuracy.compute_gradient {
        let derivs =
            compute_final_derivatives(mol, calc, wfn, &scf_result.final_potential, &accuracy)?;
        (Some(derivs.gradient), Some(derivs.sigma))
    } else {
        (None, None)
    };

    // 7. Add solvation energy to total
    let total_with_solvation = total_energy + solvation_energy.unwrap_or(0.0);

    Ok(SinglepointResult {
        energy: total_with_solvation,
        classical_energy,
        scf_energy,
        gradient,
        stress,
        converged: scf_result.converged,
        iterations: scf_result.iterations,
        solvation_energy,
        solvation_model: solvation_model_name,
        solvation_energy_elec: solvation_elec,
        solvation_energy_cds: solvation_cds,
        solvation_energy_cm5: solvation_cm5,
    })
}

fn compute_classical_energy_prescf(
    mol: &Structure,
    calc: &dyn Calculator,
    dcache: &mut ContainerCache,
) -> Result<Real> {
    if let Some(xtb_calc) = calc.as_any().downcast_ref::<XtbCalculator>() {
        let repulsion_energy = xtb_calc.repulsion.get_energy(mol);
        let ctx = Context::default();
        xtb_calc.dispersion.update(mol, dcache)?;
        let dispersion_energy = xtb_calc.dispersion.get_engrad_nonsc(&ctx, mol, dcache)?;
        let halogen_energy = xtb_calc
            .halogen
            .as_ref()
            .map_or(0.0, |halogen| halogen.get_energy(mol));
        if std::env::var("CTB_DEBUG_CLASSICAL").is_ok() {
            eprintln!(
                "DBG_CLASSICAL {:.12} {:.12} {:.12} {:.12} {:.12}",
                repulsion_energy,
                dispersion_energy,
                halogen_energy,
                repulsion_energy + dispersion_energy + halogen_energy,
                0.0
            );
        }
        Ok(repulsion_energy + dispersion_energy + halogen_energy)
    } else {
        calc.compute_classical_energy(mol)
    }
}

/// Extract atomic charges from wavefunction
///
/// Extracts Mulliken/GFN charges from the wavefunction
fn extract_charges_from_wavefunction(wfn: &Wavefunction, mol: &Structure) -> Result<Array1<Real>> {
    // Get charges from the first spin channel
    let charges = wfn
        .qat
        .first()
        .ok_or_else(|| Error::InvalidInput("wavefunction has no charge channel".to_string()))?;

    if charges.len() != mol.natoms {
        return Err(Error::InvalidInput(format!(
            "wavefunction charge dimension mismatch: charges={} natoms={}",
            charges.len(),
            mol.natoms
        )));
    }

    Ok(charges.clone())
}

/// SCF result structure
pub struct ScfResult {
    pub converged: bool,
    pub iterations: usize,
    pub energy: Real,
    pub final_potential: Potential,
}

/// Single-point result structure
pub struct SinglepointResult {
    pub energy: Real,
    pub classical_energy: Real,
    pub scf_energy: Real,
    pub gradient: Option<ndarray::Array2<Real>>,
    pub stress: Option<ndarray::Array2<Real>>,
    pub converged: bool,
    pub iterations: usize,
    /// Solvation energy contribution (Hartree)
    pub solvation_energy: Option<Real>,
    /// Solvation model name
    pub solvation_model: Option<String>,
    /// Solvation state (electrostatic contribution)
    pub solvation_energy_elec: Option<Real>,
    /// Solvation state (CDS contribution)
    pub solvation_energy_cds: Option<Real>,
    /// Solvation state (CM5 contribution)
    pub solvation_energy_cm5: Option<Real>,
}

/// Accuracy settings for single-point calculation
#[derive(Debug, Clone)]
pub struct AccuracySettings {
    /// SCF energy convergence threshold
    pub energy_threshold: Real,
    /// SCF density convergence threshold
    pub density_threshold: Real,
    /// Maximum SCF iterations
    pub max_iterations: usize,
    /// Compute gradient
    pub compute_gradient: bool,
    /// Integral cutoff
    pub integral_cutoff: Real,
    /// Optional explicit SCF initial guess override
    pub initial_guess: Option<InitialGuess>,
}

impl Default for AccuracySettings {
    fn default() -> Self {
        Self {
            energy_threshold: 1e-6,
            density_threshold: 2e-5,
            max_iterations: 250,
            compute_gradient: false,
            integral_cutoff: 1e-10,
            initial_guess: None,
        }
    }
}

/// Run SCF iterations
fn run_scf(
    mol: &Structure,
    calc: &dyn Calculator,
    wfn: &mut Wavefunction,
    accuracy: &AccuracySettings,
    dcache: Option<&mut ContainerCache>,
) -> Result<ScfResult> {
    use crate::ncoord::{Gfn1NCoord, Gfn2NCoord, NCoordType};
    use crate::scf::iterator::ScfSettings;

    // Create SCF settings from accuracy
    // For XtbCalculator, we need to downcast to access xTB-specific setup.
    let xtb_calc = calc
        .as_any()
        .downcast_ref::<crate::xtb::calculator::XtbCalculator>()
        .ok_or_else(|| Error::InvalidInput("Calculator is not an XtbCalculator".to_string()))?;

    let mut scf_settings = ScfSettings::default();
    scf_settings.convergence = crate::scf::convergence::ConvergenceCriteria {
        max_iter: accuracy.max_iterations,
        energy: accuracy.energy_threshold,
        density: accuracy.density_threshold,
        diis_error: 1e-3,
    };
    scf_settings.mixer = MixerSettings::Broyden {
        memory: accuracy.max_iterations,
        damping: xtb_calc.mixer_damping,
    };
    if let Some(initial_guess) = accuracy.initial_guess.as_ref() {
        scf_settings.initial_guess = initial_guess.clone();
    }
    scf_settings.temperature = 300.0 * 3.166_811_563e-6;

    let cn = match xtb_calc.method.as_str() {
        "GFN2-xTB" => Some(Gfn2NCoord::new(mol).get_cn(mol)),
        "GFN1-xTB" | "IPEA1-xTB" => Some(Gfn1NCoord::new(mol).get_cn(mol)),
        _ => None,
    };

    let scf_result = scf_iterate_with_coulomb_model(
        mol,
        &xtb_calc.basis,
        &xtb_calc.h0,
        Some(&xtb_calc.coulomb),
        &scf_settings,
        cn.as_deref(),
        Some(xtb_calc.dispersion.as_ref()),
        dcache,
    )?;

    // Update wavefunction
    *wfn = scf_result.wavefunction;

    Ok(ScfResult {
        converged: scf_result.status.is_fully_converged(),
        iterations: scf_result.iterations,
        energy: scf_result.energy,
        final_potential: scf_result.final_potential,
    })
}

#[derive(Debug, Clone, Copy)]
struct SpinOccupation {
    nspin: usize,
    nuhf: usize,
    nalpha: usize,
    nbeta: usize,
}

fn validate_spin_occupation_runtime(mol: &Structure) -> Result<SpinOccupation> {
    let total_electrons = mol.nelectrons();
    let requested_unpaired = mol.num_unpaired;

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
            "electron/spin parity mismatch: nelectrons={} num_unpaired={} (requires matching nelectrons/num_unpaired parity for alpha/beta split)",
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

fn configure_wavefunction_spin_occupation(
    wfn: &mut Wavefunction,
    total_electrons: usize,
    spin: SpinOccupation,
) {
    wfn.nuhf = spin.nuhf as f64;
    wfn.initialize_occupation(total_electrons, spin.nspin);

    wfn.focc[0].fill(0.0);
    for i in 0..spin.nalpha.min(wfn.focc[0].len()) {
        wfn.focc[0][i] = if spin.nspin == 1 { 2.0 } else { 1.0 };
    }

    if spin.nspin == 2 && wfn.focc.len() > 1 {
        wfn.focc[1].fill(0.0);
        for i in 0..spin.nbeta.min(wfn.focc[1].len()) {
            wfn.focc[1][i] = 1.0;
        }
    }
}

/// Compute gradient
fn compute_gradient(
    mol: &Structure,
    calc: &dyn Calculator,
    wfn: &Wavefunction,
) -> Result<ndarray::Array2<Real>> {
    let potential = zero_final_potential(mol, calc, wfn)?;
    Ok(compute_final_derivatives(
        mol,
        calc,
        wfn,
        &potential,
        &AccuracySettings::default(),
    )?
    .gradient)
}

#[derive(Debug)]
struct FinalDerivativeResult {
    gradient: Array2<Real>,
    sigma: Array2<Real>,
}

#[derive(Debug)]
struct CoordinationDerivatives {
    cn: Vec<Real>,
    dcndr: Array3<Real>,
    dcnd_l: Array3<Real>,
}

fn zero_final_potential(
    mol: &Structure,
    calc: &dyn Calculator,
    wfn: &Wavefunction,
) -> Result<Potential> {
    let xtb_calc = calc
        .as_any()
        .downcast_ref::<XtbCalculator>()
        .ok_or_else(|| Error::InvalidInput("Calculator is not an XtbCalculator".to_string()))?;
    Ok(Potential::new(
        mol,
        &xtb_calc.basis,
        wfn.nspin.max(1),
        false,
    ))
}

/// Compute the full post-SCF gradient and stress ladder in tblite order.
fn compute_final_derivatives(
    mol: &Structure,
    calc: &dyn Calculator,
    wfn: &Wavefunction,
    final_potential: &Potential,
    accuracy: &AccuracySettings,
) -> Result<FinalDerivativeResult> {
    let xtb_calc = calc
        .as_any()
        .downcast_ref::<XtbCalculator>()
        .ok_or_else(|| Error::InvalidInput("Calculator is not an XtbCalculator".to_string()))?;

    let mut gradient = ndarray::Array2::<Real>::zeros((mol.natoms, 3));
    let mut sigma = ndarray::Array2::<Real>::zeros((3, 3));
    let coord = compute_coordination_derivatives(mol, xtb_calc);
    let cn_slice = coord.as_ref().map(|data| data.cn.as_slice());
    let ctx = Context::default();
    let mut dcache = ContainerCache::new();
    xtb_calc.dispersion.update(mol, &mut dcache)?;

    let (_repulsion_energy, repulsion_grad, repulsion_sigma) =
        compute_repulsion_engrad_sigma(&xtb_calc.repulsion, mol);
    gradient += &repulsion_grad;
    sigma += &repulsion_sigma;
    debug_print_gradient_snapshot("repulsion", &gradient);
    debug_print_sigma_snapshot("repulsion", &sigma);

    if let Some(halogen) = &xtb_calc.halogen {
        let mut halogen_energies = vec![0.0; mol.natoms];
        let hal_grad = halogen.get_gradient(mol, &mut halogen_energies);
        gradient += &hal_grad;
        halogen.get_sigma(mol, &mut halogen_energies, &mut sigma);
        debug_print_gradient_snapshot("halogen", &gradient);
        debug_print_sigma_snapshot("halogen", &sigma);
    }

    let (classical_disp_grad, classical_disp_sigma) =
        xtb_calc
            .dispersion
            .get_engrad_nonsc_sigma(&ctx, mol, &mut dcache)?;
    gradient += &classical_disp_grad;
    sigma += &classical_disp_sigma;
    debug_print_gradient_snapshot("dispersion", &gradient);
    debug_print_sigma_snapshot("dispersion", &sigma);

    debug_print_gradient_snapshot("classical_total", &gradient);
    debug_print_sigma_snapshot("classical_total", &sigma);

    if xtb_calc.h0.is_gfn2() && !wfn.qsh.is_empty() {
        let (coulomb_grad, coulomb_sigma) =
            shell_coulomb_gradient_sigma(&xtb_calc.coulomb, mol, &xtb_calc.basis, wfn)?;
        gradient += &coulomb_grad;
        sigma += &coulomb_sigma;
        debug_print_gradient_snapshot("after_shell_coulomb", &gradient);
        debug_print_sigma_snapshot("after_shell_coulomb", &sigma);
        if let (Some(charges), Some(coord)) = (wfn.qat.first(), coord.as_ref()) {
            let nat = mol.natoms.min(charges.len());
            if nat > 0 {
                let dipoles = gather_atomic_dipoles_fortran(wfn, nat, 0);
                let quadrupoles = gather_atomic_quadrupoles_fortran(wfn, nat, 0);
                let model = Multipole::from_gfn2(mol, cn_slice)?;
                let (mp_grad, mp_sigma) = model.gradient_sigma(
                    mol,
                    charges.as_slice().unwrap_or(&[]),
                    &dipoles,
                    &quadrupoles,
                    Some(&coord.dcndr),
                    Some(&coord.dcnd_l),
                )?;
                gradient += &mp_grad;
                sigma += &mp_sigma;
                debug_print_gradient_snapshot("after_multipole_coulomb", &gradient);
                debug_print_sigma_snapshot("after_multipole_coulomb", &sigma);
            }
        }
    } else if let Some(charges) = wfn.qat.first() {
        if charges.len() == mol.natoms {
            let charges_vec = charges.to_vec();
            let coulomb_grad = xtb_calc.coulomb.gradient(&charges_vec, &mol.positions);
            for (iat, g) in coulomb_grad.iter().enumerate().take(mol.natoms) {
                gradient[[iat, 0]] += g[0];
                gradient[[iat, 1]] += g[1];
                gradient[[iat, 2]] += g[2];
            }
            sigma += &xtb_calc
                .coulomb
                .calculate_sigma(charges.as_slice().unwrap_or(&[]), &mol.positions);
        }
    }
    debug_print_gradient_snapshot("after_coulomb", &gradient);
    debug_print_sigma_snapshot("after_coulomb", &sigma);

    let (disp_grad, disp_sigma) =
        xtb_calc
            .dispersion
            .get_gradient_sigma(&ctx, mol, &mut dcache, wfn)?;
    gradient += &disp_grad;
    sigma += &disp_sigma;
    debug_print_gradient_snapshot("after_dispersion", &gradient);
    debug_print_sigma_snapshot("after_dispersion", &sigma);

    let has_proper_wfn = wfn
        .density
        .iter()
        .any(|d| d.iter().any(|&x| x.abs() > 1e-10))
        || wfn.xmat.iter().any(|x| x.iter().any(|&v| v.abs() > 1e-10));

    if has_proper_wfn {
        let (shell_selfenergy, dsedcn) =
            build_shell_cn_hamiltonian_terms(&xtb_calc.h0, mol, &xtb_calc.basis, cn_slice)?;
        let deriv_context =
            build_hamiltonian_derivative_context(mol, &xtb_calc.basis, accuracy.integral_cutoff)?;
        let (pmat_cm, xmat_cm, potential_cm) =
            build_h0_derivative_inputs(mol, &xtb_calc.basis, wfn, final_potential);
        debug_print_h0_density_inputs_if_requested(&pmat_cm, &xmat_cm, &potential_cm);

        let hamil_grad_result: HamiltonianGradientResult = xtb_calc.h0.get_hamiltonian_gradient(
            mol,
            &deriv_context,
            &xtb_calc.basis,
            &pmat_cm,
            &xmat_cm,
            &potential_cm,
            &shell_selfenergy,
            &dsedcn,
        )?;

        gradient += &hamil_grad_result.gradient;
        sigma += &hamil_grad_result.sigma;
        debug_print_gradient_snapshot("after_hamiltonian", &gradient);
        debug_print_sigma_snapshot("after_hamiltonian", &sigma);

        if let Some(coord_data) = coord.as_ref() {
            apply_cn_chain_rule(
                &mut gradient,
                &mut sigma,
                coord_data,
                &hamil_grad_result.d_edcn,
            );
            debug_print_gradient_snapshot("after_cn_chain", &gradient);
            debug_print_sigma_snapshot("after_cn_chain", &sigma);
        }
    }

    let solvation_grad = compute_solvation_gradient(mol, calc, wfn)?;
    gradient += &solvation_grad;
    debug_print_gradient_snapshot("final_total", &gradient);
    debug_print_sigma_snapshot("final_total", &sigma);

    Ok(FinalDerivativeResult { gradient, sigma })
}

/// Compute solvation gradient contribution
///
/// Calculates gradient of solvation energy with respect to atomic positions
fn compute_solvation_gradient(
    mol: &Structure,
    calc: &dyn Calculator,
    wfn: &Wavefunction,
) -> Result<ndarray::Array2<Real>> {
    let xtb_calc = calc
        .as_any()
        .downcast_ref::<XtbCalculator>()
        .ok_or_else(|| Error::InvalidInput("Calculator is not an XtbCalculator".to_string()))?;

    let mut gradient = ndarray::Array2::<Real>::zeros((mol.natoms, 3));

    if let Some(solvation) = &xtb_calc.solvation {
        // Extract charges from wavefunction
        let charges = extract_charges_from_wavefunction(wfn, mol)?;
        let charges_arr = Array1::from(charges.to_vec());

        // Calculate solvation gradient
        let solv_grad = solvation.gradient(mol, &charges_arr, None)?;

        // Add to total gradient
        gradient += &solv_grad;
    }

    Ok(gradient)
}

fn compute_stress(
    mol: &Structure,
    calc: &dyn Calculator,
    wfn: &Wavefunction,
) -> Result<ndarray::Array2<Real>> {
    let potential = zero_final_potential(mol, calc, wfn)?;
    Ok(compute_final_derivatives(
        mol,
        calc,
        wfn,
        &potential,
        &AccuracySettings::default(),
    )?
    .sigma)
}

fn compute_repulsion_engrad_sigma(
    repulsion: &EffectiveRepulsion,
    mol: &Structure,
) -> (Real, ndarray::Array2<Real>, ndarray::Array2<Real>) {
    repulsion.get_engrad_sigma(mol)
}

fn compute_coordination_derivatives(
    mol: &Structure,
    calc: &XtbCalculator,
) -> Option<CoordinationDerivatives> {
    match calc.method.as_str() {
        "GFN2-xTB" => {
            let ncoord = Gfn2NCoord::new(mol);
            let (cn, dcndr, dcnd_l) = ncoord.get_cn_with_derivatives(mol);
            Some(CoordinationDerivatives { cn, dcndr, dcnd_l })
        }
        "GFN1-xTB" | "IPEA1-xTB" => {
            let ncoord = Gfn1NCoord::new(mol);
            let (cn, dcndr, dcnd_l) = ncoord.get_cn_with_derivatives(mol);
            Some(CoordinationDerivatives { cn, dcndr, dcnd_l })
        }
        _ => None,
    }
}

fn compute_weighted_density_channels(wfn: &Wavefunction) -> Vec<Array2<Real>> {
    let mut xmat = Vec::with_capacity(wfn.coeff.len());
    for ((coeff, occ), emo) in wfn.coeff.iter().zip(&wfn.focc).zip(&wfn.emo) {
        let nao = coeff.nrows();
        let mut diag_fe = Array1::zeros(nao);
        for i in 0..nao {
            diag_fe[i] = occ[i] * emo[i];
        }
        let diag_fe_mat = Array2::from_diag(&diag_fe);
        xmat.push(coeff.dot(&diag_fe_mat).dot(&coeff.t()));
    }
    xmat
}

fn updown_channels_to_charge_magnet(channels: &mut [Array2<Real>]) {
    if channels.len() != 2 {
        return;
    }
    let up = channels[0].clone();
    let down = channels[1].clone();
    channels[0] = &up + &down;
    channels[1] = &up - &down;
}

fn resize_potential_channels(
    mol: &Structure,
    basis: &BasisSet,
    potential: &Potential,
    nspin: usize,
) -> Potential {
    if potential.nspin == nspin {
        return potential.clone();
    }

    let mut resized = Potential::new(mol, basis, nspin, potential.grad);
    let ncopy = potential.nspin.min(nspin);
    for spin in 0..ncopy {
        resized.vat.column_mut(spin).assign(&potential.vat.column(spin));
        resized.vsh.column_mut(spin).assign(&potential.vsh.column(spin));
        resized.vao.column_mut(spin).assign(&potential.vao.column(spin));
        resized
            .vdp
            .slice_mut(ndarray::s![.., .., spin])
            .assign(&potential.vdp.slice(ndarray::s![.., .., spin]));
        resized
            .vqp
            .slice_mut(ndarray::s![.., .., spin])
            .assign(&potential.vqp.slice(ndarray::s![.., .., spin]));
    }
    resized
}

fn build_h0_derivative_inputs(
    mol: &Structure,
    basis: &BasisSet,
    wfn: &Wavefunction,
    final_potential: &Potential,
) -> (Vec<Array2<Real>>, Vec<Array2<Real>>, Potential) {
    let mut pmat = wfn.density.clone();
    let mut xmat = compute_weighted_density_channels(wfn);
    if wfn.nspin == 2 {
        updown_channels_to_charge_magnet(&mut pmat);
        updown_channels_to_charge_magnet(&mut xmat);
    }
    let potential = resize_potential_channels(mol, basis, final_potential, wfn.nspin.max(1));
    (pmat, xmat, potential)
}

fn build_shell_cn_hamiltonian_terms(
    h0: &crate::xtb::h0::CoreHamiltonian,
    mol: &Structure,
    basis: &BasisSet,
    cn: Option<&[Real]>,
) -> Result<(Vec<Real>, Vec<Real>)> {
    let mut elements = Vec::with_capacity(basis.nsh);
    let mut shells = Vec::with_capacity(basis.nsh);
    let mut cn_shell = Vec::with_capacity(basis.nsh);

    for iat in 0..mol.natoms {
        let cn_i = cn.and_then(|vals| vals.get(iat)).copied().unwrap_or(0.0);
        let is = basis.ish_at[iat];
        let nsh = basis.nsh_at[iat];
        for local_ish in 0..nsh {
            let _ish = is + local_ish;
            elements.push(mol.elements[iat]);
            shells.push(local_ish);
            cn_shell.push(cn_i);
        }
    }

    let mut dsedcn = vec![0.0; basis.nsh];
    let selfenergy = h0.get_selfenergy_batch(
        &elements,
        &shells,
        cn.map(|_| cn_shell.as_slice()),
        None,
        None,
        Some(&mut dsedcn),
        None,
    );
    if selfenergy.len() != basis.nsh {
        return Err(Error::InvalidInput(format!(
            "shell selfenergy dimension mismatch: got {} expected {}",
            selfenergy.len(),
            basis.nsh
        )));
    }
    Ok((selfenergy, dsedcn))
}

fn apply_cn_chain_rule(
    gradient: &mut Array2<Real>,
    sigma: &mut Array2<Real>,
    coord: &CoordinationDerivatives,
    d_edcn: &Array1<Real>,
) {
    let nat = d_edcn.len().min(coord.cn.len());
    for iat in 0..gradient.nrows().min(coord.dcndr.dim().1) {
        for jat in 0..nat.min(coord.dcndr.dim().2) {
            for cart in 0..3 {
                gradient[[iat, cart]] += coord.dcndr[[cart, iat, jat]] * d_edcn[jat];
            }
        }
    }

    for iat in 0..nat.min(coord.dcnd_l.dim().2) {
        for row in 0..3 {
            for col in 0..3 {
                sigma[[row, col]] += coord.dcnd_l[[row, col, iat]] * d_edcn[iat];
            }
        }
    }
}

fn gather_atomic_dipoles_fortran(wfn: &Wavefunction, nat: usize, ispin: usize) -> Array2<Real> {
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

fn gather_atomic_quadrupoles_fortran(wfn: &Wavefunction, nat: usize, ispin: usize) -> Array2<Real> {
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

fn final_derivative_debug_enabled() -> bool {
    std::env::var("CTB_DEBUG_FINAL_DERIVS").is_ok()
}

fn final_derivative_full_debug_enabled() -> bool {
    std::env::var("CTB_DEBUG_FINAL_DERIVS_FULL").is_ok()
}

fn h0_density_debug_enabled() -> bool {
    std::env::var("CTB_DEBUG_H0_DENSITY").is_ok()
}

fn fro_norm(matrix: &Array2<Real>) -> Real {
    matrix.iter().map(|v| v * v).sum::<Real>().sqrt()
}

fn debug_print_gradient_snapshot(label: &str, gradient: &Array2<Real>) {
    if !final_derivative_debug_enabled() {
        return;
    }
    let g11 = gradient.get((0, 0)).copied().unwrap_or(0.0);
    let g12 = gradient.get((0, 1)).copied().unwrap_or(0.0);
    let g13 = gradient.get((0, 2)).copied().unwrap_or(0.0);
    eprintln!(
        "DBG_FINAL_GRAD label={} fro={:.16e} g11={:.16e} g12={:.16e} g13={:.16e}",
        label,
        fro_norm(gradient),
        g11,
        g12,
        g13
    );
    if final_derivative_full_debug_enabled() {
        for i in 0..gradient.nrows() {
            let mut line = format!(
                "DBG_FINAL_GRAD_ROW label={} i={} ncol={}",
                label,
                i,
                gradient.ncols()
            );
            for j in 0..gradient.ncols() {
                line.push_str(&format!(" g{}={:.16e}", j, gradient[[i, j]]));
            }
            eprintln!("{line}");
        }
    }
}

fn debug_print_sigma_snapshot(label: &str, sigma: &Array2<Real>) {
    if !final_derivative_debug_enabled() {
        return;
    }
    let s11 = sigma.get((0, 0)).copied().unwrap_or(0.0);
    let s12 = sigma.get((0, 1)).copied().unwrap_or(0.0);
    let s13 = sigma.get((0, 2)).copied().unwrap_or(0.0);
    eprintln!(
        "DBG_FINAL_SIGMA label={} fro={:.16e} s11={:.16e} s12={:.16e} s13={:.16e}",
        label,
        fro_norm(sigma),
        s11,
        s12,
        s13
    );
    if final_derivative_full_debug_enabled() {
        for i in 0..sigma.nrows() {
            let mut line = format!(
                "DBG_FINAL_SIGMA_ROW label={} i={} ncol={}",
                label,
                i,
                sigma.ncols()
            );
            for j in 0..sigma.ncols() {
                line.push_str(&format!(" s{}={:.16e}", j, sigma[[i, j]]));
            }
            eprintln!("{line}");
        }
    }
}

fn debug_print_h0_density_inputs_if_requested(
    density: &[Array2<Real>],
    xmat: &[Array2<Real>],
    potential: &crate::scf::potential::Potential,
) {
    if !h0_density_debug_enabled() {
        return;
    }

    let density = density.first();
    let xmat = xmat.first();
    let density_norm = density
        .map(|m| m.iter().map(|v| v * v).sum::<Real>().sqrt())
        .unwrap_or(0.0);
    let xmat_norm = xmat
        .map(|m| m.iter().map(|v| v * v).sum::<Real>().sqrt())
        .unwrap_or(0.0);
    let p11 = density.and_then(|m| m.get((0, 0))).copied().unwrap_or(0.0);
    let p21 = density.and_then(|m| m.get((1, 0))).copied().unwrap_or(0.0);
    let x11 = xmat.and_then(|m| m.get((0, 0))).copied().unwrap_or(0.0);
    let x21 = xmat.and_then(|m| m.get((1, 0))).copied().unwrap_or(0.0);
    let vao_norm = potential.vao.iter().map(|v| v * v).sum::<Real>().sqrt();
    let vdp_norm = potential.vdp.iter().map(|v| v * v).sum::<Real>().sqrt();
    let vqp_norm = potential.vqp.iter().map(|v| v * v).sum::<Real>().sqrt();
    let vao1 = potential.vao.get((0, 0)).copied().unwrap_or(0.0);
    let vao2 = potential.vao.get((1, 0)).copied().unwrap_or(0.0);
    let vdp1 = potential.vdp.get((0, 0, 0)).copied().unwrap_or(0.0);
    let vqp1 = potential.vqp.get((0, 0, 0)).copied().unwrap_or(0.0);

    eprintln!(
        "DBG_H0_DENSITY pmat_norm={:.16e} p11={:.16e} p21={:.16e} xmat_norm={:.16e} x11={:.16e} x21={:.16e} vao_norm={:.16e} vao1={:.16e} vao2={:.16e} vdp_norm={:.16e} vdp1={:.16e} vqp_norm={:.16e} vqp1={:.16e}",
        density_norm, p11, p21, xmat_norm, x11, x21, vao_norm, vao1, vao2, vdp_norm, vdp1, vqp_norm, vqp1
    );
}

#[cfg(test)]
mod runtime_guard_tests {
    use super::*;
    use mctc::io::Element;
    use nalgebra::Point3;

    #[test]
    fn test_final_derivatives_use_runtime_coulomb_hook() {
        let bohr = 1.8897259886;
        let structure = Structure::new(
            vec![
                Element::from_symbol("H").unwrap(),
                Element::from_symbol("H").unwrap(),
            ],
            vec![
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(0.74 * bohr, 0.0, 0.0),
            ],
        )
        .unwrap();
        let calc = XtbCalculator::new_gfn2(&structure).unwrap();
        let mut wfn = Wavefunction::new(&calc.basis, &structure).unwrap();
        wfn.qat[0] = ndarray::arr1(&[1.0, -1.0]);

        let potential = zero_final_potential(&structure, &calc, &wfn).unwrap();
        let derivs = compute_final_derivatives(
            &structure,
            &calc,
            &wfn,
            &potential,
            &AccuracySettings::default(),
        )
        .unwrap();
        assert_eq!(derivs.gradient.shape(), &[2, 3]);
        assert!(derivs.gradient.iter().any(|v| v.abs() > 1.0e-12));
    }

    #[test]
    fn test_stress_returns_tensor_from_runtime_hooks() {
        let bohr = 1.8897259886;
        let structure = Structure::new(
            vec![
                Element::from_symbol("H").unwrap(),
                Element::from_symbol("H").unwrap(),
            ],
            vec![
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(0.74 * bohr, 0.0, 0.0),
            ],
        )
        .unwrap();
        let calc = XtbCalculator::new_gfn2(&structure).unwrap();
        let mut wfn = Wavefunction::new(&calc.basis, &structure).unwrap();
        wfn.qat[0] = ndarray::arr1(&[1.0, -1.0]);

        let stress = compute_stress(&structure, &calc, &wfn).unwrap();
        assert_eq!(stress.shape(), &[3, 3]);
        assert!(stress.iter().all(|v| v.is_finite()));
        assert!(stress.iter().any(|v| v.abs() > 1.0e-12));
    }

    #[test]
    fn test_build_h0_derivative_inputs_converts_uhf_to_charge_magnet() {
        let structure = Structure::new(
            vec![
                Element::from_symbol("H").unwrap(),
                Element::from_symbol("H").unwrap(),
            ],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.0, 0.0, 0.0)],
        )
        .unwrap();
        let calc = XtbCalculator::new_gfn2(&structure).unwrap();
        let mut wfn = Wavefunction::new(&calc.basis, &structure).unwrap();
        wfn.nuhf = 0.0;
        wfn.initialize_occupation(structure.nelectrons(), 2);
        wfn.density[0][[0, 0]] = 1.5;
        wfn.density[1][[0, 0]] = 0.5;
        wfn.coeff[0][[0, 0]] = 1.0;
        wfn.coeff[1][[0, 0]] = 1.0;
        wfn.focc[0][0] = 3.0;
        wfn.focc[1][0] = 1.0;
        wfn.emo[0][0] = 1.0;
        wfn.emo[1][0] = 1.0;

        let potential = zero_final_potential(&structure, &calc, &wfn).unwrap();
        let (pmat, xmat, pot) =
            build_h0_derivative_inputs(&structure, &calc.basis, &wfn, &potential);

        assert_eq!(pmat.len(), 2);
        assert_eq!(xmat.len(), 2);
        assert!((pmat[0][[0, 0]] - 2.0).abs() < 1.0e-12);
        assert!((pmat[1][[0, 0]] - 1.0).abs() < 1.0e-12);
        assert!((xmat[0][[0, 0]] - 4.0).abs() < 1.0e-12);
        assert!((xmat[1][[0, 0]] - 2.0).abs() < 1.0e-12);
        assert_eq!(pot.nspin, 2);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::xtb::calculator::XtbCalculator;
    use mctc::io::Element;
    use nalgebra::Point3;

    #[test]
    fn test_xtb_runtime_accepts_odd_electron_with_valid_uhf_request() {
        let mut structure =
            Structure::new(vec![Element::Hydrogen], vec![Point3::new(0.0, 0.0, 0.0)]).unwrap();
        structure.num_unpaired = 1;
        let spin = validate_spin_occupation_runtime(&structure).unwrap();
        assert_eq!(spin.nspin, 2);
        assert_eq!(spin.nalpha, 1);
        assert_eq!(spin.nbeta, 0);
    }

    #[test]
    fn test_xtb_singlepoint_rejects_invalid_spin_parity_mismatch() {
        let mut structure = Structure::new(
            vec![Element::Hydrogen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(0.8, 0.0, 0.0)],
        )
        .unwrap();
        structure.num_unpaired = 1;
        let calc = XtbCalculator::new_gfn2(&structure).unwrap();
        let mut wfn = Wavefunction::new(&calc.basis, &structure).unwrap();

        let err = match xtb_singlepoint(&structure, &calc, &mut wfn, AccuracySettings::default()) {
            Ok(_) => panic!("invalid parity input must be rejected explicitly"),
            Err(err) => err,
        };

        match err {
            Error::InvalidInput(msg) => assert!(msg.contains("electron/spin parity mismatch")),
            other => panic!("expected InvalidInput, got {:?}", other),
        }
    }
}
