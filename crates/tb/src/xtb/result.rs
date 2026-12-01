//! Results returned by concrete calculation operations.

#![deny(missing_docs)]

use mctc::env::Real;
use mctc::io::Structure;
use ndarray::{Array1, Array2};

use crate::error::{Error, Result};

use crate::xtb::singlepoint::SinglepointOutput;

/// SCF convergence information shared by operation-specific results.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct ConvergenceReport {
    /// Whether the method-specific stopping criteria and applicable backend checks passed.
    /// This is not a bound on physical energy/force error. Resident g-xTB uses
    /// historical DIIS stopping flags plus separate fixed orbital checks where
    /// applicable; see GxtbCalculation::resident_scf_diagnostics for evaluated evidence.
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
///
/// Completion does not imply convergence. Check `convergence.converged` before
/// treating the electronic state as converged. This result contains no density,
/// orbital, integral or device buffers; those remain with the calculation.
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
    /// Cartesian energy gradient in Hartree/Bohr, row-major shape `(natoms, 3)`.
    ///
    /// Rows follow input atom order; columns are x, y, z. Nuclear forces are
    /// the negative of this derivative. The returned array owns its allocation.
    pub gradient: Array2<Real>,
    /// Stress tensor in Hartree/Bohr³, row-major shape `(3, 3)`.
    ///
    /// For a periodic cell of volume `V`, this is `(1 / V) dE/dε`, where `ε`
    /// is the affine strain. This matches the sign convention consumed by ASE
    /// cell filters, which form the cell virial as `-V * stress`.
    /// For finite systems, where stress is undefined, the legacy raw tensor is
    /// retained for compatibility.
    pub stress: Option<Array2<Real>>,
    /// Extensive affine deformation derivative `dE/dε` in Hartree.
    ///
    /// This is the raw tensor assembled by the analytic derivative pipeline and
    /// is the quantity required by internal lattice-coordinate optimizers.
    pub deformation_derivative: Option<Array2<Real>>,
}

/// Atom-resolved energy decomposition.
#[derive(Debug, PartialEq)]
pub struct AtomicEnergyResult {
    /// Scalar energy evaluated in the same operation.
    pub energy: EnergyResult,
    /// Contiguous per-atom Hartree energies, length `natoms`, in input atom order.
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

pub(crate) fn gradient_from_raw(
    mut raw: SinglepointOutput,
    structure: &Structure,
) -> Result<GradientResult> {
    let gradient = raw.gradient.take().ok_or_else(|| {
        Error::InvalidInput("gradient operation completed without a gradient".to_string())
    })?;
    let deformation_derivative = raw.stress.take();
    let stress = deformation_derivative.as_ref().map(|sigma| normalized_stress(sigma, structure)).transpose()?;
    Ok(GradientResult {
        energy: energy_from_raw(raw),
        gradient,
        stress,
        deformation_derivative,
    })
}

pub(crate) fn normalized_stress(sigma: &Array2<Real>, structure: &Structure) -> Result<Array2<Real>> {
    if let Some(lattice) = structure.lattice.as_ref() {
        let volume = lattice.vectors.determinant().abs();
        if !volume.is_finite() || volume <= Real::EPSILON {
            return Err(Error::InvalidInput(
                "periodic stress requires a finite nonzero cell volume".to_string(),
            ));
        }
        Ok(sigma / volume)
    } else {
        Ok(sigma.clone())
    }
}

pub(crate) fn atomic_energies_from_raw(mut raw: SinglepointOutput) -> AtomicEnergyResult {
    let per_atom = std::mem::take(&mut raw.energies);
    AtomicEnergyResult {
        energy: energy_from_raw(raw),
        per_atom,
    }
}
