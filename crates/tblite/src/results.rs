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
    /// Dipole moment `[3]`.
    pub dipole: Option<[Real; 3]>,
    /// Gradient [natoms, 3]
    pub gradient: Option<Array2<Real>>,
    /// Stress tensor [3, 3]
    pub stress: Option<Array2<Real>>,
    /// Potential `[natoms]`.
    pub potential: Option<Vec<Real>>,
    /// Convergence info
    pub converged: bool,
    /// Number of SCF iterations
    pub scf_iterations: usize,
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
    /// Solvation state (shift contribution)
    pub solvation_energy_shift: Option<Real>,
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
            solvation_energy: None,
            solvation_model: None,
            solvation_energy_elec: None,
            solvation_energy_cds: None,
            solvation_energy_cm5: None,
            solvation_energy_shift: None,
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

    /// Update results with solvation information
    pub fn with_solvation(
        mut self,
        energy: Real,
        model_name: String,
        energy_elec: Option<Real>,
        energy_cds: Option<Real>,
        energy_cm5: Option<Real>,
        energy_shift: Option<Real>,
    ) -> Self {
        self.solvation_energy = Some(energy);
        self.solvation_model = Some(model_name);
        self.solvation_energy_elec = energy_elec;
        self.solvation_energy_cds = energy_cds;
        self.solvation_energy_cm5 = energy_cm5;
        self.solvation_energy_shift = energy_shift;
        self
    }
}
