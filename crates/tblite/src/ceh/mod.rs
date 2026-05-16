//! CEH (Charge Extended Hückel) method implementation
//!
//! Mirrors Fortran: tblite/src/tblite/ceh/
//!
//! CEH is a minimal basis Hückel-type method with charge-dependent parameters.
//! It serves as:
//! 1. A fast initial guess for SCF calculations (superior to SAD/EEQ guesses)
//! 2. A standalone semi-empirical method for approximate wavefunctions
//! 3. A starting point for self-consistent xTB methods
//!
//! Key characteristics:
//! - Minimal Slater-type basis (1s for H, 2s2p for main group, etc.)
//! - Hückel-style diagonal and off-diagonal matrix elements
//! - Charge-dependent self-energy corrections
//! - Much simpler than GFN methods but less accurate
//!
//! ## Module Structure
//!
//! - `ceh_data`: Raw parameter tables (auto-generated from Fortran)
//! - `parameters`: Parameter structures and accessors
//! - `basis`: Minimal basis set construction
//! - `hamiltonian`: Hückel Hamiltonian builder
//! - `calculator`: CEH calculator assembly (new_ceh_calculator)
//! - `workflows`: High-level workflow helpers (optimization, MD, etc.)

// CEH data and parameters
pub mod basis;
pub mod calculator;
pub mod ceh_data;
pub mod diat_trafo;
pub mod gradient;
pub mod hamiltonian;
pub mod parameters;
pub mod singlepoint;
pub mod stress;
pub mod workflows;

#[cfg(test)]
mod tests;

// Re-exports
pub use basis::{build_ceh_basis, count_electrons, get_reference_occupations, get_shell_info};
pub use calculator::CehCalculator;
pub use gradient::{ceh_gradient, ceh_gradient_with_stress};
pub use hamiltonian::{
    compute_selfenergy, get_hamiltonian, wolfsberg_helmholtz, CehHamiltonian, CehHamiltonianResult,
    ScaledSelfEnergy,
};
use mctc::io::Structure;
pub use parameters::{CehParameters, ElementParams, ShellParams, ShellType};
pub use singlepoint::{
    ceh_singlepoint, ceh_singlepoint_spin_polarized, CehSinglepointResult, CehSpinPolarizedResult,
};
pub use stress::{ceh_stress, CehGradientResult};
pub use workflows::{
    dynamics, frequencies, optimize, DynamicsResult, DynamicsSettings, FrequencyResult,
    FrequencySettings, OptimizationResult, OptimizationSettings,
};
/// This is a convenience wrapper around `CehCalculator::new` that matches
/// the Fortran API naming convention.
///
/// Reference: tblite/src/tblite/ceh/ceh.f90::new_ceh_calculator
///
/// # Arguments
/// * `structure` - Molecular structure data
///
/// # Returns
/// * `Result<CehCalculator>` - The assembled CEH calculator
///
/// # Example
/// ```
/// use mctc::io::{Structure, Element};
/// use nalgebra::Point3;
/// use tblite::ceh::new_ceh_calculator;
///
/// let elements = vec![Element::H, Element::O, Element::H];
/// let positions = vec![
///     Point3::new(0.0, 0.0, 0.0),
///     Point3::new(0.96, 0.0, 0.0),
///     Point3::new(-0.24, 0.93, 0.0),
/// ];
/// let structure = Structure::new(elements, positions).unwrap();
/// let calc = new_ceh_calculator(&structure).unwrap();
/// ```
pub fn new_ceh_calculator(structure: &Structure) -> crate::error::Result<CehCalculator> {
    CehCalculator::new(structure)
}
