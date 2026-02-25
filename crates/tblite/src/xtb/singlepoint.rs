//! Single-point energy calculation
//!
//! Reference: tblite/src/tblite/xtb/singlepoint.f90

use crate::calculator::Calculator;
use mctc::env::Real;
use crate::error::{Error, Result};
use crate::results::Results;
use crate::wavefunction::Wavefunction;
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
    // 1. Initialize wavefunction if needed
    if !wfn.is_initialized() {
        wfn.initialize(mol)?;
    }

    // 2. Calculate classical interactions (pre-SCF)
    let classical_energy = calc.compute_classical_energy(mol)?;

    // 3. Setup and run SCF
    let scf_result = run_scf(mol, calc, wfn, &accuracy)?;

    // 4. Compute total energy
    let scf_energy = scf_result.energy;
    let total_energy = classical_energy + scf_energy;

    // 5. Optionally compute gradient
    let gradient = if accuracy.compute_gradient {
        Some(compute_gradient(mol, calc, wfn)?)
    } else {
        None
    };

    Ok(SinglepointResult {
        energy: total_energy,
        classical_energy,
        scf_energy,
        gradient,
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
    let scf_settings = ScfSettings {
        convergence: crate::scf::convergence::ConvergenceCriteria {
            max_iter: accuracy.max_iterations,
            energy: accuracy.energy_threshold,
            density: accuracy.density_threshold,
            diis_error: 1e-3,
        },
        ..ScfSettings::default()
    };

    // For XtbCalculator, we need to downcast to access the h0 and basis
    let xtb_calc = calc.as_any()
        .downcast_ref::<crate::xtb::calculator::XtbCalculator>()
        .ok_or_else(|| Error::InvalidInput("Calculator is not an XtbCalculator".to_string()))?;

    let scf_result = scf_iterate(
        mol,
        &xtb_calc.basis,
        &xtb_calc.h0,
        &scf_settings,
    )?;

    // Update wavefunction
    *wfn = scf_result.wavefunction;

    Ok(ScfResult {
        converged: scf_result.status.is_fully_converged(),
        iterations: scf_result.iterations,
        energy: scf_result.energy,
    })
}

/// Compute gradient
fn compute_gradient(
    _mol: &Structure,
    _calc: &dyn Calculator,
    _wfn: &Wavefunction,
) -> Result<ndarray::Array2<Real>> {
    // Placeholder for gradient computation
    // This will call the gradient module functions

    Err(Error::InvalidInput("Gradient not yet implemented".to_string()))
}
