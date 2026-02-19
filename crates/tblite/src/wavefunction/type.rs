use ndarray::{Array1, Array2, Array3};
use ndarray_linalg::trace::Trace;
use mctc::io::Structure;
use mctc::io::Element;
use crate::basis::BasisSet;
use std::result::Result;
use std::error::Error;

#[derive(Debug, Clone)]
pub struct Wavefunction {
    // Temperature and electron count
    pub kt: f64,              // Electronic temperature (Fermi-Dirac)
    pub nocc: f64,            // Number of occupied electrons
    pub nuhf: f64,            // Number of unpaired electrons
    pub nspin: usize,         // Number of spin channels (1=RHF, 2=UHF)

    // Occupation
    pub nel: Vec<f64>,        // Electrons per spin channel
    pub n0at: Vec<f64>,       // Reference atomic occupations
    pub n0sh: Vec<f64>,       // Reference shell occupations

    // Density and orbitals
    pub density: Vec<Array2<f64>>,  // Density matrix per spin [nao, nao]
    pub coeff: Vec<Array2<f64>>,    // MO coefficients per spin [nao, nao]
    pub emo: Vec<Array1<f64>>,     // MO energies per spin [nao]
    pub focc: Vec<Array1<f64>>,    // Occupation numbers per spin [nao]

    // Charges
    pub qat: Vec<Array1<f64>>,     // Atomic charges [nat] per spin
    pub qsh: Vec<Array1<f64>>,     // Shell charges [nsh] per spin

    // Charge derivatives
    pub dqatdr: Vec<Array3<f64>>,   // Derivative of atomic charge w.r. to positions [nspin, 3, nat, nat]
    pub dqatdL: Vec<Array3<f64>>,   // Derivative of atomic charge w.r. to cell vectors [nspin, 3, nat, nat]
    pub dqshdr: Vec<Array3<f64>>,   // Derivative of shell charge w.r. to positions [nspin, 3, nat, nsh]
    pub dqshdL: Vec<Array3<f64>>,   // Derivative of shell charge w.r. to cell vectors [nspin, 3, nat, nsh]

    // Multipole moments
    pub dpat: Vec<Array2<f64>>,     // Atomic dipoles [3, nat] per spin
    pub qpat: Vec<Array2<f64>>,    // Atomic quadrupoles [5, nat] per spin
}

impl Default for Wavefunction {
    fn default() -> Self {
        // Create a minimal wavefunction for testing
        Self {
            kt: 0.0,
            nocc: 0.0,
            nuhf: 0.0,
            nspin: 1,
            nel: vec![0.0],
            n0at: vec![0.0; 1],
            n0sh: vec![0.0; 1],
            density: vec![Array2::zeros((1, 1))],
            coeff: vec![Array2::eye(1)],
            emo: vec![Array1::zeros(1)],
            focc: vec![Array1::zeros(1)],
            qat: vec![Array1::zeros(1)],
            qsh: vec![Array1::zeros(1)],
            dqatdr: vec![Array3::zeros((3, 1, 1))],
            dqatdL: vec![Array3::zeros((3, 1, 1))],
            dqshdr: vec![Array3::zeros((3, 1, 1))],
            dqshdL: vec![Array3::zeros((3, 1, 1))],
            dpat: vec![Array2::zeros((3, 1))],
            qpat: vec![Array2::zeros((5, 1))],
        }
    }
}

impl Wavefunction {
    /// Create new wavefunction from basis and structure
    pub fn new(basis: &BasisSet, structure: &Structure) -> crate::error::Result<Self> {
        let nao = basis.size();
        let nat = structure.natoms;
        let nsh = basis.nsh();

        Ok(Self {
            kt: 0.0,
            nocc: 0.0,
            nuhf: 0.0,
            nspin: 1,

            nel: vec![0.0],
            n0at: vec![0.0; nat],
            n0sh: vec![0.0; nsh],

            density: vec![Array2::zeros((nao, nao))],
            coeff: vec![Array2::eye(nao)],
            emo: vec![Array1::zeros(nao)],
            focc: vec![Array1::zeros(nao)],

            qat: vec![Array1::zeros(nat)],
            qsh: vec![Array1::zeros(nsh)],

            dqatdr: vec![Array3::zeros((3, nat, nat))],
            dqatdL: vec![Array3::zeros((3, nat, nat))],
            dqshdr: vec![Array3::zeros((3, nat, nsh))],
            dqshdL: vec![Array3::zeros((3, nat, nsh))],

            dpat: vec![Array2::zeros((3, nat))],
            qpat: vec![Array2::zeros((5, nat))],
        })
    }

    /// Initialize wavefunction with structure
    pub fn initialize(&mut self, structure: &Structure) -> crate::error::Result<()> {
        self.initialize_occupation(structure.nelectrons(), 1);
        Ok(())
    }

    /// Initialize occupation numbers based on electron count
    pub fn initialize_occupation(&mut self, n_electrons: usize, nspin: usize) {
        self.nspin = nspin;
        self.nocc = n_electrons as f64;

        // Initialize spin channels
        if self.nspin == 1 {
            self.nel = vec![n_electrons as f64];
        } else {
            let alpha = (n_electrons as f64 + self.nuhf) / 2.0;
            let beta = (n_electrons as f64 - self.nuhf) / 2.0;
            self.nel = vec![alpha, beta];
        }

        // Initialize occupation arrays
        self.density = vec![Array2::zeros(self.density[0].dim()); self.nspin];
        self.coeff = vec![Array2::eye(self.coeff[0].nrows()); self.nspin];
        self.emo = vec![Array1::zeros(self.emo[0].dim()); self.nspin];
        self.focc = vec![Array1::zeros(self.focc[0].dim()); self.nspin];
        self.qat = vec![Array1::zeros(self.qat[0].dim()); self.nspin];
        self.qsh = vec![Array1::zeros(self.qsh[0].dim()); self.nspin];
        self.dqatdr = vec![Array3::zeros(self.dqatdr[0].dim()); self.nspin];
        self.dqatdL = vec![Array3::zeros(self.dqatdL[0].dim()); self.nspin];
        self.dqshdr = vec![Array3::zeros(self.dqshdr[0].dim()); self.nspin];
        self.dqshdL = vec![Array3::zeros(self.dqshdL[0].dim()); self.nspin];
        self.dpat = vec![Array2::zeros(self.dpat[0].dim()); self.nspin];
        self.qpat = vec![Array2::zeros(self.qpat[0].dim()); self.nspin];
    }

    /// Check if wavefunction is initialized
    pub fn is_initialized(&self) -> bool {
        self.nocc > 0.0 && !self.nel.is_empty() && self.nel.iter().sum::<f64>() > 0.0
    }

    /// Get number of electrons from density matrix
    pub fn electron_count(&self) -> f64 {
        self.density.iter().map(|p| p.diag().sum()).sum()
    }

    /// Compute density matrix from coefficients and occupation
    pub fn update_density(&mut self) {
        for (ispin, ((c, f), p)) in self.coeff.iter().zip(&self.focc).zip(&mut self.density).enumerate() {
            let nao = c.nrows();
            let diag_f = Array2::from_diag(&f);
            *p = c.dot(&diag_f).dot(&c.t());
        }
    }

    /// Compute Mulliken charges
    pub fn compute_charges(&mut self, overlap: &Array2<f64>) {
        let basis: crate::basis::BasisSet = todo!(); // Need to pass basis or store in wavefunction
        let structure: mctc::io::Structure = todo!(); // Need to pass structure or store in wavefunction

        for (ispin, (p, qat)) in self.density.iter().zip(&mut self.qat).enumerate() {
            let ps = p.dot(overlap);

            for (iat, element) in structure.elements.iter().enumerate() {
                let mut sum = 0.0;
                let z = element.atomic_number() as f64;

                // Get basis functions on this atom
                let shells = basis.get_atom_shells(iat);
                for sh in shells {
                    for bf in sh.functions() {
                        sum += ps[(bf.index, bf.index)];
                    }
                }

                qat[iat] = z - sum;
            }
        }
    }

    /// Update Fermi-Dirac occupation
    pub fn update_fermi_occupation(
        &mut self,
        energies: &Array1<f64>,
        n_electrons: f64,
        temperature: f64,
    ) {
        // Find Fermi level such that sum of FD occupations = n_electrons
        let mut fermi = self.find_fermi_level(energies, n_electrons, temperature);

        // Update occupation numbers
        for (ispin, focc) in self.focc.iter_mut().enumerate() {
            for (i, &e) in energies.iter().enumerate() {
                focc[i] = Self::fermi_dirac(e, fermi, temperature);
            }
        }
    }

    /// Find Fermi level for given electron count and temperature
    fn find_fermi_level(&self, energies: &Array1<f64>, n_electrons: f64, temperature: f64) -> f64 {
        // Simple bisection method
        let mut emin = *energies.iter().min_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal)).unwrap();
        let mut emax = *energies.iter().max_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal)).unwrap();

        let mut fermi = (emin + emax) / 2.0;
        let mut sum = self.sum_fd_occupations(energies, fermi, temperature);

        let tol = 1e-8;
        let max_iter = 100;

        for _ in 0..max_iter {
            if (sum - n_electrons).abs() < tol {
                return fermi;
            }

            if sum > n_electrons {
                emax = fermi;
            } else {
                emin = fermi;
            }

            fermi = (emin + emax) / 2.0;
            sum = self.sum_fd_occupations(energies, fermi, temperature);
        }

        fermi
    }

    /// Sum of Fermi-Dirac occupations
    fn sum_fd_occupations(&self, energies: &Array1<f64>, fermi: f64, temperature: f64) -> f64 {
        energies.iter().map(|&e| Self::fermi_dirac(e, fermi, temperature)).sum()
    }

    /// Fermi-Dirac distribution function
    fn fermi_dirac(energy: f64, fermi_level: f64, kt: f64) -> f64 {
        1.0 / (1.0 + ((energy - fermi_level) / kt).exp())
    }
}
