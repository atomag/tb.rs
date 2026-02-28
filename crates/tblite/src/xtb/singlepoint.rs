//! Single-point energy calculation
//!
//! Reference: tblite/src/tblite/xtb/singlepoint.f90

use crate::calculator::Calculator;
use crate::context::Context;
use crate::error::{Error, Result};
use crate::repulsion::effective::EffectiveRepulsion;
use crate::repulsion::r#type::RepulsionType;
use crate::scf::iterator::MixerSettings;
use crate::wavefunction::Wavefunction;
use crate::xtb::calculator::XtbCalculator;
use mctc::env::Real;
use mctc::io::Structure;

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

    // 2. Calculate classical interactions (pre-SCF)
    let classical_energy = calc.compute_classical_energy(mol)?;

    // 3. Setup and run SCF
    let scf_result = run_scf(mol, calc, wfn, &accuracy)?;

    // 4. Compute total energy
    let scf_energy = scf_result.energy;
    let total_energy = classical_energy + scf_energy;

    // 5. Optionally compute gradient and stress.
    // Fortran path computes these together in post-SCF when both outputs are requested.
    let (gradient, stress) = if accuracy.compute_gradient {
        let gradient = compute_gradient(mol, calc, wfn)?;
        let stress = compute_stress(mol, calc, wfn)?;
        (Some(gradient), Some(stress))
    } else {
        (None, None)
    };

    Ok(SinglepointResult {
        energy: total_energy,
        classical_energy,
        scf_energy,
        gradient,
        stress,
        converged: scf_result.converged,
        iterations: scf_result.iterations,
    })
}

/// SCF result structure
pub struct ScfResult {
    pub converged: bool,
    pub iterations: usize,
    pub energy: Real,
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
}

impl Default for AccuracySettings {
    fn default() -> Self {
        Self {
            energy_threshold: 1e-6,
            density_threshold: 2e-5,
            max_iterations: 250,
            compute_gradient: false,
            integral_cutoff: 1e-10,
        }
    }
}

/// Run SCF iterations
fn run_scf(
    mol: &Structure,
    calc: &dyn Calculator,
    wfn: &mut Wavefunction,
    accuracy: &AccuracySettings,
) -> Result<ScfResult> {
    use crate::scf::iterator::scf_iterate;
    use crate::scf::iterator::ScfSettings;

    // Create SCF settings from accuracy
    // For XtbCalculator, we need to downcast to access xTB-specific setup.
    let xtb_calc = calc
        .as_any()
        .downcast_ref::<crate::xtb::calculator::XtbCalculator>()
        .ok_or_else(|| Error::InvalidInput("Calculator is not an XtbCalculator".to_string()))?;

    let scf_settings = ScfSettings {
        convergence: crate::scf::convergence::ConvergenceCriteria {
            max_iter: accuracy.max_iterations,
            energy: accuracy.energy_threshold,
            density: accuracy.density_threshold,
            diis_error: 1e-3,
        },
        mixer: MixerSettings::Pulay {
            max_vectors: 10,
            damping: xtb_calc.mixer_damping,
        },
        ..ScfSettings::default()
    };

    let scf_result = scf_iterate(mol, &xtb_calc.basis, &xtb_calc.h0, &scf_settings)?;

    // Update wavefunction
    *wfn = scf_result.wavefunction;

    Ok(ScfResult {
        converged: scf_result.status.is_fully_converged(),
        iterations: scf_result.iterations,
        energy: scf_result.energy,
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
    let mut gradient = compute_classical_gradient(mol, calc, wfn)?;
    let electronic = compute_electronic_gradient(mol, calc, wfn)?;
    gradient += &electronic;
    Ok(gradient)
}

/// Compute currently implemented classical contributions to the nuclear gradient.
fn compute_classical_gradient(
    mol: &Structure,
    calc: &dyn Calculator,
    wfn: &Wavefunction,
) -> Result<ndarray::Array2<Real>> {
    let xtb_calc = calc
        .as_any()
        .downcast_ref::<XtbCalculator>()
        .ok_or_else(|| Error::InvalidInput("Calculator is not an XtbCalculator".to_string()))?;

    let mut gradient = ndarray::Array2::<Real>::zeros((mol.natoms, 3));

    let (_repulsion_energy, repulsion_grad) = xtb_calc.repulsion.get_engrad(mol);
    gradient += &repulsion_grad;

    let ctx = Context::default();
    let disp_grad = xtb_calc.dispersion.get_gradient(&ctx, mol, wfn)?;
    gradient += &disp_grad;

    if let Some(halogen) = &xtb_calc.halogen {
        let mut halogen_energies = vec![0.0; mol.natoms];
        let hal_grad = halogen.get_gradient(mol, &mut halogen_energies);
        gradient += &hal_grad;
    }

    Ok(gradient)
}

fn compute_electronic_gradient(
    mol: &Structure,
    calc: &dyn Calculator,
    wfn: &Wavefunction,
) -> Result<ndarray::Array2<Real>> {
    let xtb_calc = calc
        .as_any()
        .downcast_ref::<XtbCalculator>()
        .ok_or_else(|| Error::InvalidInput("Calculator is not an XtbCalculator".to_string()))?;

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

    let charges_vec = charges.to_vec();
    let coulomb_grad = xtb_calc.coulomb.gradient(&charges_vec, &mol.positions);
    let mut gradient = ndarray::Array2::<Real>::zeros((mol.natoms, 3));
    for (iat, g) in coulomb_grad.iter().enumerate().take(mol.natoms) {
        gradient[[iat, 0]] += g.x;
        gradient[[iat, 1]] += g.y;
        gradient[[iat, 2]] += g.z;
    }

    Ok(gradient)
}

fn compute_stress(
    mol: &Structure,
    calc: &dyn Calculator,
    wfn: &Wavefunction,
) -> Result<ndarray::Array2<Real>> {
    let xtb_calc = calc
        .as_any()
        .downcast_ref::<XtbCalculator>()
        .ok_or_else(|| Error::InvalidInput("Calculator is not an XtbCalculator".to_string()))?;

    let mut sigma = ndarray::Array2::<Real>::zeros((3, 3));

    let (_, _, rep_sigma) = compute_repulsion_engrad_sigma(&xtb_calc.repulsion, mol);
    sigma += &rep_sigma;

    if let Some(halogen) = &xtb_calc.halogen {
        let mut halogen_energies = vec![0.0; mol.natoms];
        halogen.get_sigma(mol, &mut halogen_energies, &mut sigma);
    }

    // Electronic stress contribution from Hamiltonian gradient
    let electronic_calc = crate::xtb::stress::ElectronicStressCalculator::new(
        xtb_calc.h0.clone(),
        xtb_calc.basis.clone(),
        1e-10, // Default accuracy
    );

    // Calculate coordination numbers and their derivatives (simplified for now)
    let cn = vec![1.0; mol.natoms];
    let dcndr = None;
    let dcndL = None;

    // Get potential from wavefunction (simplified)
    let pot = crate::scf::potential::PotentialType::default();

    // Calculate electronic stress
    let (_, electronic_stress) = electronic_calc.calculate(
        mol, wfn, &pot, &cn, dcndr, dcndL,
    )?;

    sigma += &electronic_stress.to_ndarray();

    Ok(sigma)
}

fn compute_repulsion_engrad_sigma(
    repulsion: &EffectiveRepulsion,
    mol: &Structure,
) -> (Real, ndarray::Array2<Real>, ndarray::Array2<Real>) {
    repulsion.get_engrad_sigma(mol)
}

#[cfg(test)]
mod runtime_guard_tests {
    use super::*;
    use mctc::io::Element;
    use nalgebra::Point3;

    #[test]
    fn test_electronic_gradient_uses_runtime_coulomb_hook() {
        let bohr = 1.8897259886;
        let structure = Structure::new(
            vec![
                Element::from_symbol("H").unwrap(),
                Element::from_symbol("H").unwrap(),
            ],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(0.74 * bohr, 0.0, 0.0)],
        )
        .unwrap();
        let calc = XtbCalculator::new_gfn2(&structure).unwrap();
        let mut wfn = Wavefunction::new(&calc.basis, &structure).unwrap();
        wfn.qat[0] = ndarray::arr1(&[1.0, -1.0]);

        let gradient = compute_electronic_gradient(&structure, &calc, &wfn).unwrap();
        assert_eq!(gradient.shape(), &[2, 3]);
        assert!(gradient.iter().any(|v| v.abs() > 1.0e-12));
    }

    #[test]
    fn test_stress_returns_tensor_from_runtime_hooks() {
        let bohr = 1.8897259886;
        let structure = Structure::new(
            vec![
                Element::from_symbol("H").unwrap(),
                Element::from_symbol("H").unwrap(),
            ],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(0.74 * bohr, 0.0, 0.0)],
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
