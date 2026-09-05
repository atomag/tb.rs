//! Results returned by concrete calculation operations.

#![deny(missing_docs)]

use mctc::env::Real;
use ndarray::{Array1, Array2};

use crate::error::{Error, Result};

use crate::xtb::singlepoint::SinglepointOutput;

/// SCF convergence information shared by operation-specific results.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct ConvergenceReport {
    /// Whether the requested convergence criteria were satisfied.
    pub converged: bool,
    /// Number of completed SCF macro-iterations.
    pub iterations: usize,
    /// Number of recorded TRAH trial steps.
    pub trah_steps: usize,
    /// Number of accepted TRAH trial steps.
    pub trah_accepted_steps: usize,
}

/// Named solvation contributions in Hartree.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SolvationEnergy {
    /// Active model label.
    pub model: Option<String>,
    /// Total solvation contribution.
    pub total: Option<Real>,
    /// Electrostatic contribution.
    pub electrostatic: Option<Real>,
    /// Cavity-dispersion-solvent contribution.
    pub cds: Option<Real>,
    /// CM5 contribution.
    pub cm5: Option<Real>,
    /// Constant shift contribution.
    pub shift: Option<Real>,
}

/// Energy and convergence result for one completed operation.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct EnergyResult {
    /// Total energy in Hartree.
    pub total: Real,
    /// Geometry/pre-SCF contribution in Hartree.
    pub pre_scf: Real,
    /// Electronic SCF contribution in Hartree.
    pub electronic: Real,
    /// SCF convergence report.
    pub convergence: ConvergenceReport,
    /// Solvation contribution when a solvation model was active.
    pub solvation: Option<SolvationEnergy>,
}

/// Analytical nuclear-gradient result.
#[derive(Debug, PartialEq)]
pub struct GradientResult {
    /// Energy evaluated with the accepted electronic state.
    pub energy: EnergyResult,
    /// Cartesian gradient with shape `(natoms, 3)`.
    pub gradient: Array2<Real>,
    /// Cartesian stress/virial tensor with shape `(3, 3)` when available.
    pub stress: Option<Array2<Real>>,
}

/// Atom-resolved energy decomposition.
#[derive(Debug, PartialEq)]
pub struct AtomicEnergyResult {
    /// Scalar energy evaluated in the same operation.
    pub energy: EnergyResult,
    /// Per-atom energy decomposition in input atom order.
    pub per_atom: Array1<Real>,
}

fn solvation_from_raw(raw: &SinglepointOutput) -> Option<SolvationEnergy> {
    let present = raw.solvation_model.is_some()
        || raw.solvation_energy.is_some()
        || raw.solvation_energy_elec.is_some()
        || raw.solvation_energy_cds.is_some()
        || raw.solvation_energy_cm5.is_some()
        || raw.solvation_energy_shift.is_some();
    present.then(|| SolvationEnergy {
        model: raw.solvation_model.clone(),
        total: raw.solvation_energy,
        electrostatic: raw.solvation_energy_elec,
        cds: raw.solvation_energy_cds,
        cm5: raw.solvation_energy_cm5,
        shift: raw.solvation_energy_shift,
    })
}

pub(crate) fn energy_from_raw(raw: SinglepointOutput) -> EnergyResult {
    EnergyResult {
        total: raw.energy,
        pre_scf: raw.classical_energy,
        electronic: raw.scf_energy,
        convergence: ConvergenceReport {
            converged: raw.converged,
            iterations: raw.iterations,
            trah_steps: raw.scf_trah_steps,
            trah_accepted_steps: raw.scf_trah_accepted_steps,
        },
        solvation: solvation_from_raw(&raw),
    }
}

pub(crate) fn gradient_from_raw(mut raw: SinglepointOutput) -> Result<GradientResult> {
    let gradient = raw.gradient.take().ok_or_else(|| {
        Error::InvalidInput("gradient operation completed without a gradient".to_string())
    })?;
    let stress = raw.stress.take();
    Ok(GradientResult {
        energy: energy_from_raw(raw),
        gradient,
        stress,
    })
}

pub(crate) fn atomic_energies_from_raw(mut raw: SinglepointOutput) -> AtomicEnergyResult {
    let per_atom = std::mem::take(&mut raw.energies);
    AtomicEnergyResult {
        energy: energy_from_raw(raw),
        per_atom,
    }
}
