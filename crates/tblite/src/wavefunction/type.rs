use crate::basis::BasisSet;
use crate::wavefunction::charge::compute_charges as compute_atomic_charges;
use mctc::io::Structure;
use ndarray::{Array1, Array2, Array3};

#[derive(Debug, Clone)]
pub struct Wavefunction {
    // Temperature and electron count
    pub kt: f64,      // Electronic temperature (Fermi-Dirac)
    pub nocc: f64,    // Number of occupied electrons
    pub nuhf: f64,    // Number of unpaired electrons
    pub nspin: usize, // Number of spin channels (1=RHF, 2=UHF)

    // Occupation
    pub nel: Vec<f64>,  // Electrons per spin channel
    pub n0at: Vec<f64>, // Reference atomic occupations
    pub n0sh: Vec<f64>, // Reference shell occupations

    // Density and orbitals
    pub density: Vec<Array2<f64>>, // Density matrix per spin [nao, nao]
    pub coeff: Vec<Array2<f64>>,   // MO coefficients per spin [nao, nao]
    pub emo: Vec<Array1<f64>>,     // MO energies per spin [nao]
    pub focc: Vec<Array1<f64>>,    // Occupation numbers per spin [nao]

    // Charges
    pub qat: Vec<Array1<f64>>, // Atomic charges [nat] per spin
    pub qsh: Vec<Array1<f64>>, // Shell charges [nsh] per spin
    // Cached structure/basis mappings to avoid repeated construction.
    pub ao_to_atom: Vec<usize>,
    pub ao_to_shell: Vec<usize>,
    // Nuclear charges as element atomic numbers (Z) for each atom.
    pub atomic_numbers: Vec<f64>,

    // Charge derivatives
    pub dqatdr: Vec<Array3<f64>>, // Derivative of atomic charge w.r. to positions [nspin, 3, nat, nat]
    pub dqatdL: Vec<Array3<f64>>, // Derivative of atomic charge w.r. to cell vectors [nspin, 3, nat, nat]
    pub dqshdr: Vec<Array3<f64>>, // Derivative of shell charge w.r. to positions [nspin, 3, nat, nsh]
    pub dqshdL: Vec<Array3<f64>>, // Derivative of shell charge w.r. to cell vectors [nspin, 3, nat, nsh]

    // Multipole moments
    pub dpat: Vec<Array2<f64>>, // Atomic dipoles [3, nat] per spin
    pub qpat: Vec<Array2<f64>>, // Atomic quadrupoles [5, nat] per spin

    // Energy-weighted density (X-matrix) for gradients and stress
    // X_mu_nu = sum_i f_i * epsilon_i * C_mu_i * C_nu_i
    pub xmat: Vec<Array2<f64>>, // Energy-weighted density per spin [nao, nao]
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
            xmat: vec![Array2::zeros((1, 1))],
            ao_to_atom: Vec::new(),
            ao_to_shell: Vec::new(),
            atomic_numbers: vec![0.0],
        }
    }
}

impl Wavefunction {
    /// Create new wavefunction from basis and structure
    pub fn new(basis: &BasisSet, structure: &Structure) -> crate::error::Result<Self> {
        let nao = basis.size();
        let nat = structure.natoms;
        let nsh = basis.nsh();
        let atomic_numbers = structure
            .elements
            .iter()
            .map(|element| element.atomic_number() as f64)
            .collect::<Vec<_>>();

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
            xmat: vec![Array2::zeros((nao, nao))],
            ao_to_atom: basis.ao2at.clone(),
            ao_to_shell: basis.ao2sh.clone(),
            atomic_numbers,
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
        self.xmat = vec![Array2::zeros(self.xmat[0].dim()); self.nspin];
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
        for (ispin, ((c, f), p)) in self
            .coeff
            .iter()
            .zip(&self.focc)
            .zip(&mut self.density)
            .enumerate()
        {
            let nao = c.nrows();
            let diag_f = Array2::from_diag(&f);
            *p = c.dot(&diag_f).dot(&c.t());
        }
    }

    /// Compute energy-weighted density matrix (X-matrix)
    ///
    /// X_mu_nu = sum_i f_i * epsilon_i * C_mu_i * C_nu_i
    ///
    /// This is used for gradient and stress tensor calculations.
    pub fn update_energy_weighted_density(&mut self) {
        for (ispin, (((c, f), e), x)) in self
            .coeff
            .iter()
            .zip(&self.focc)
            .zip(&self.emo)
            .zip(&mut self.xmat)
            .enumerate()
        {
            let nao = c.nrows();
            // Create diagonal matrix of f_i * epsilon_i
            let mut diag_fe = Array1::zeros(nao);
            for i in 0..nao {
                diag_fe[i] = f[i] * e[i];
            }
            let diag_fe_mat = Array2::from_diag(&diag_fe);
            *x = c.dot(&diag_fe_mat).dot(&c.t());
        }
    }

    /// Compute Mulliken charges.
    ///
    /// This method is non-panicking and uses cached basis/structure mappings created
    /// in `Wavefunction::new`. If the cached metadata is unavailable or dimensions do
    /// not align, partial results are zeroed and no panic is triggered.
    pub fn compute_charges(&mut self, overlap: &Array2<f64>) {
        for ((p, qat), qsh) in self
            .density
            .iter()
            .zip(self.qat.iter_mut())
            .zip(self.qsh.iter_mut())
        {
            let mut shell_pop = vec![0.0; qsh.len()];

            if p.nrows() == 0 || p.ncols() == 0 || overlap.nrows() == 0 || overlap.ncols() == 0 {
                qat.fill(0.0);
                qsh.fill(0.0);
                continue;
            }

            if p.nrows() != p.ncols()
                || overlap.nrows() != overlap.ncols()
                || p.ncols() != overlap.nrows()
            {
                qat.fill(0.0);
                qsh.fill(0.0);
                continue;
            }

            let atomic_pop = compute_atomic_charges(p, overlap, &self.ao_to_atom);
            let n_atom = qat
                .len()
                .min(atomic_pop.len())
                .min(self.atomic_numbers.len());
            for iat in 0..n_atom {
                let ref_occ = if iat < self.n0at.len() && self.n0at[iat].is_finite() {
                    self.n0at[iat]
                } else {
                    self.atomic_numbers[iat]
                };
                qat[iat] = ref_occ - atomic_pop[iat];
            }
            if n_atom < qat.len() {
                for iat in n_atom..qat.len() {
                    qat[iat] = 0.0;
                }
            }

            let ps = p.dot(overlap);
            let max_ao = ps.nrows().min(self.ao_to_atom.len());
            for ao in 0..max_ao {
                let ao_pop = ps[(ao, ao)];
                if let Some(ish) = self.ao_to_shell.get(ao) {
                    if *ish < shell_pop.len() {
                        shell_pop[*ish] += ao_pop;
                    }
                }
            }

            let n_ref_shell = self.n0sh.len().min(shell_pop.len());
            for ish in 0..qsh.len() {
                let ref_charge = if ish < n_ref_shell {
                    self.n0sh[ish]
                } else {
                    0.0
                };
                qsh[ish] = ref_charge - shell_pop.get(ish).copied().unwrap_or(0.0);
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
        let mut emin = *energies
            .iter()
            .min_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
            .unwrap();
        let mut emax = *energies
            .iter()
            .max_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
            .unwrap();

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
        energies
            .iter()
            .map(|&e| Self::fermi_dirac(e, fermi, temperature))
            .sum()
    }

    /// Fermi-Dirac distribution function
    fn fermi_dirac(energy: f64, fermi_level: f64, kt: f64) -> f64 {
        1.0 / (1.0 + ((energy - fermi_level) / kt).exp())
    }
}
