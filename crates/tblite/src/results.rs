//! Results type for calculations
//!
//! Reference: tblite/src/tblite/results.f90

use mctc::env::Real;
use ndarray::Array2;

/// Results from a single-point calculation
#[derive(Debug, Clone, Default)]
pub struct Results {
    /// Total energy
    pub energy: Real,
    /// Per-atom energies
    pub energies: Vec<Real>,
    /// Overlap matrix [nao, nao]
    pub overlap: Option<Array2<Real>>,
    /// Hamiltonian matrix [nao, nao]
    pub hamiltonian: Option<Array2<Real>>,
    /// Density matrix [nao, nao]
    pub density: Option<Array2<Real>>,
    /// HOMO-LUMO gap
    pub homo_lumo_gap: Option<Real>,
    /// Dipole moment [3]
    pub dipole: Option<[Real; 3]>,
    /// Gradient [natoms, 3]
    pub gradient: Option<Array2<Real>>,
    /// Stress tensor [3, 3]
    pub stress: Option<Array2<Real>>,
    /// Potential [natoms]
    pub potential: Option<Vec<Real>>,
    /// Convergence info
    pub converged: bool,
    /// Number of SCF iterations
    pub scf_iterations: usize,
}

impl Results {
    /// Create a new results structure with basic info
    pub fn new(natoms: usize) -> Self {
        Self {
            energy: 0.0,
            energies: vec![0.0; natoms],
            overlap: None,
            hamiltonian: None,
            density: None,
            homo_lumo_gap: None,
            dipole: None,
            gradient: None,
            stress: None,
            potential: None,
            converged: false,
            scf_iterations: 0,
        }
    }

    /// Get energy in Hartree
    pub fn energy(&self) -> Real {
        self.energy
    }

    /// Get energy in eV
    pub fn energy_ev(&self) -> Real {
        self.energy * 27.211386245988 // Hartree to eV
    }

    /// Get energy in kcal/mol
    pub fn energy_kcal(&self) -> Real {
        self.energy * 627.5096080305927 // Hartree to kcal/mol
    }

    /// Get HOMO-LUMO gap in eV
    pub fn gap_ev(&self) -> Option<Real> {
        self.homo_lumo_gap.map(|g| g * 27.211386245988)
    }
}
