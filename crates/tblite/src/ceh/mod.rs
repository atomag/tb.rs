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
//! - `workflows`: High-level workflow helpers (optimization, MD, etc.)

// CEH data and parameters
pub mod basis;
pub mod ceh_data;
pub mod hamiltonian;
pub mod parameters;
pub mod workflows;

// Re-exports
pub use basis::{build_ceh_basis, count_electrons, get_reference_occupations, get_shell_info};
pub use hamiltonian::{compute_selfenergy, wolfsberg_helmholtz, CehHamiltonian, ScaledSelfEnergy};
use mctc::env::{Error, Real, Result};
use mctc::io::Structure;
pub use parameters::{CehParameters, ElementParams, ShellParams, ShellType};
pub use workflows::{
    dynamics, frequencies, optimize, DynamicsResult, DynamicsSettings, FrequencyResult,
    FrequencySettings, OptimizationResult, OptimizationSettings,
};

/// CEH Calculator for single-point calculations
///
/// This is a simplified CEH calculator implementation that provides
/// the core functionality for building the Hückel Hamiltonian and
/// running single-point calculations.
#[derive(Debug, Clone)]
pub struct CehCalculator {
    /// CEH parameters
    pub params: CehParameters,
    /// Structure information
    pub natoms: usize,
    /// Atomic numbers
    pub atomic_numbers: Vec<usize>,
    /// Number of shells
    pub nsh: usize,
    /// Number of atomic orbitals
    pub nao: usize,
    /// Shell offset per atom
    pub ish_at: Vec<usize>,
    /// Number of shells per atom
    pub nsh_at: Vec<usize>,
}

impl CehCalculator {
    /// Create a new CEH calculator for a structure
    pub fn new(structure: &Structure) -> Result<Self> {
        let params = CehParameters::new();

        // Check element support
        for element in &structure.elements {
            if !params.is_supported(*element) {
                return Err(Error::InvalidInput(format!(
                    "Element {} not supported by CEH",
                    element.symbol()
                )));
            }
        }

        // Calculate shell information
        let (nsh, nao, nsh_at) = get_shell_info(structure)?;

        // Build shell offset array
        let mut ish_at = Vec::with_capacity(structure.natoms);
        let mut offset = 0;
        for &nsh in &nsh_at {
            ish_at.push(offset);
            offset += nsh;
        }

        let atomic_numbers: Vec<usize> = structure
            .elements
            .iter()
            .map(|e| e.atomic_number() as usize)
            .collect();

        Ok(Self {
            params,
            natoms: structure.natoms,
            atomic_numbers,
            nsh,
            nao,
            ish_at,
            nsh_at,
        })
    }

    /// Get number of atomic orbitals
    pub fn nao(&self) -> usize {
        self.nao
    }

    /// Get number of shells
    pub fn nsh(&self) -> usize {
        self.nsh
    }

    /// Get the shell parameters for an atom
    pub fn shell_params(&self, iat: usize) -> Option<&[ShellParams]> {
        let z = self.atomic_numbers.get(iat)?;
        self.params.shell_params_by_z(*z)
    }

    /// Build the CEH Hamiltonian for this structure
    pub fn build_hamiltonian(&self, structure: &Structure) -> Result<CehHamiltonian> {
        let basis = build_ceh_basis(structure)?;
        CehHamiltonian::new(structure, &basis)
    }

    /// Get total number of electrons
    pub fn count_electrons(&self, charge: Real) -> Real {
        let mut nel = -charge;
        for &z in &self.atomic_numbers {
            nel += z as Real;
        }
        nel
    }

    /// Get reference occupations for all shells
    pub fn get_reference_occupations(&self) -> Vec<Real> {
        let mut ref_occ = Vec::with_capacity(self.nsh);

        for iat in 0..self.natoms {
            let z = self.atomic_numbers[iat];
            if let Some(shells) = self.params.shell_params_by_z(z) {
                for shell in shells {
                    ref_occ.push(shell.reference_occ);
                }
            }
        }

        ref_occ
    }

    /// Get the maximum angular momentum in the basis
    pub fn max_angular(&self) -> usize {
        let mut maxl = 0;
        for iat in 0..self.natoms {
            let z = self.atomic_numbers[iat];
            if let Some(shells) = self.params.shell_params_by_z(z) {
                for shell in shells {
                    maxl = maxl.max(shell.shell_type.angular_momentum());
                }
            }
        }
        maxl
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mctc::io::Element;
    use nalgebra::Point3;

    #[test]
    fn test_ceh_calculator_creation() {
        let elements = vec![Element::H, Element::H, Element::O];
        let positions = vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(0.75, 0.0, 0.0),
            Point3::new(0.5, 0.5, 0.0),
        ];
        let structure = Structure::new(elements, positions).unwrap();

        let calc = CehCalculator::new(&structure).unwrap();
        assert_eq!(calc.nao(), 6); // H:1, H:1, O:4
        assert_eq!(calc.nsh(), 4); // H:1, H:1, O:2
    }

    #[test]
    fn test_ceh_calculator_methane() {
        let elements = vec![Element::C, Element::H, Element::H, Element::H, Element::H];
        let positions = vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(0.63, 0.63, 0.63),
            Point3::new(-0.63, -0.63, 0.63),
            Point3::new(-0.63, 0.63, -0.63),
            Point3::new(0.63, -0.63, -0.63),
        ];
        let structure = Structure::new(elements, positions).unwrap();

        let calc = CehCalculator::new(&structure).unwrap();
        assert_eq!(calc.nao(), 8); // C:4, 4xH:1
        assert_eq!(calc.nsh(), 6); // C:2, 4xH:1
    }

    #[test]
    fn test_electron_counting() {
        let elements = vec![Element::H, Element::H, Element::O];
        let positions = vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(0.75, 0.0, 0.0),
            Point3::new(0.5, 0.5, 0.0),
        ];
        let structure = Structure::new(elements, positions).unwrap();

        let calc = CehCalculator::new(&structure).unwrap();
        // H2O: 1 + 1 + 8 = 10 electrons
        assert!((calc.count_electrons(0.0) - 10.0).abs() < 1e-10);
        // H2O+: 9 electrons
        assert!((calc.count_electrons(1.0) - 9.0).abs() < 1e-10);
        // H2O-: 11 electrons
        assert!((calc.count_electrons(-1.0) - 11.0).abs() < 1e-10);
    }

    #[test]
    fn test_unsupported_element() {
        let elements = vec![Element::from_atomic_number(104).unwrap()]; // Rutherfordium
        let positions = vec![Point3::new(0.0, 0.0, 0.0)];
        let structure = Structure::new(elements, positions).unwrap();

        let result = CehCalculator::new(&structure);
        assert!(result.is_err());
    }

    #[test]
    fn test_max_angular() {
        // Test with elements that have d shells
        let elements = vec![Element::FE, Element::H];
        let positions = vec![Point3::new(0.0, 0.0, 0.0), Point3::new(2.0, 0.0, 0.0)];
        let structure = Structure::new(elements, positions).unwrap();

        let calc = CehCalculator::new(&structure).unwrap();
        // Fe has s, p, d shells (max l=2)
        // H has s shell (max l=0)
        assert_eq!(calc.max_angular(), 2);
    }
}
