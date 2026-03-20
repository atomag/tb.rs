use crate::basis::BasisSet;
use crate::wavefunction::fermi::get_fermi_filling;
use mctc::io::Structure;
use ndarray::{s, Array1, Array2, Array3};

#[derive(Debug, Clone)]
#[allow(non_snake_case)]
pub struct Wavefunction {
    // Temperature and electron count
    pub kt: f64,      // Electronic temperature (Fermi-Dirac)
    pub nocc: f64,    // Number of occupied electrons
    pub nuhf: f64,    // Number of unpaired electrons
    pub nspin: usize, // Number of spin channels (1=RHF, 2=UHF)

    // Occupation
    pub nel: Vec<f64>,  // Raw alpha/beta electron counts
    pub n0at: Vec<f64>, // Reference atomic occupations
    pub n0sh: Vec<f64>, // Reference shell occupations

    // Density and orbitals
    pub density: Vec<Array2<f64>>, // Logical density channels [nao, nao]
    pub coeff: Vec<Array2<f64>>,   // Logical MO coefficients [nao, nao]
    pub emo: Vec<Array1<f64>>,     // Logical MO energies [nao]
    pub focc: Vec<Array1<f64>>,    // Raw occupation channels [nao]

    // Charges
    pub qat: Vec<Array1<f64>>, // Atomic charges [nat] per spin
    pub qsh: Vec<Array1<f64>>, // Shell charges [nsh] per spin
    // Cached structure/basis mappings to avoid repeated construction.
    pub ao_to_atom: Vec<usize>,
    pub ao_to_shell: Vec<usize>,
    pub shell_to_atom: Vec<usize>,
    // Nuclear charges as element atomic numbers (Z) for each atom.
    pub atomic_numbers: Vec<f64>,

    // Charge derivatives
    pub dqatdr: Vec<Array3<f64>>, // Derivative of atomic charge w.r. to positions [nspin, 3, nat, nat]
    pub dqatdL: Vec<Array3<f64>>, // Derivative of atomic charge w.r. to cell vectors [nspin, 3, nat, nat]
    pub dqshdr: Vec<Array3<f64>>, // Derivative of shell charge w.r. to positions [nspin, 3, nat, nsh]
    pub dqshdL: Vec<Array3<f64>>, // Derivative of shell charge w.r. to cell vectors [nspin, 3, nat, nsh]
    derivative_natoms: usize,
    derivative_nshells: usize,

    // Multipole moments
    pub dpat: Vec<Array2<f64>>, // Atomic dipoles [3, nat] per spin
    pub qpat: Vec<Array2<f64>>, // Atomic quadrupoles [6, nat] per spin in Fortran order (xx,xy,yy,xz,yz,zz)

    // Energy-weighted density (X-matrix) for gradients and stress
    // X_mu_nu = sum_i f_i * epsilon_i * C_mu_i * C_nu_i
    pub xmat: Vec<Array2<f64>>, // Energy-weighted density per spin [nao, nao]
    // Reusable occupied-prefix workspace for density/X assembly.
    orbital_scratch: Vec<Array2<f64>>,
}

impl Default for Wavefunction {
    fn default() -> Self {
        // Create a minimal wavefunction for testing
        Self {
            kt: 0.0,
            nocc: 0.0,
            nuhf: 0.0,
            nspin: 1,
            nel: vec![0.0, 0.0],
            n0at: vec![0.0; 1],
            n0sh: vec![0.0; 1],
            density: vec![Array2::zeros((1, 1))],
            coeff: vec![Array2::eye(1)],
            emo: vec![Array1::zeros(1)],
            focc: vec![Array1::zeros(1), Array1::zeros(1)],
            qat: vec![Array1::zeros(1)],
            qsh: vec![Array1::zeros(1)],
            dqatdr: Vec::new(),
            dqatdL: Vec::new(),
            dqshdr: Vec::new(),
            dqshdL: Vec::new(),
            derivative_natoms: 1,
            derivative_nshells: 1,
            dpat: vec![Array2::zeros((3, 1))],
            qpat: vec![Array2::zeros((6, 1))],
            xmat: vec![Array2::zeros((1, 1))],
            orbital_scratch: vec![Array2::zeros((1, 0))],
            ao_to_atom: Vec::new(),
            ao_to_shell: Vec::new(),
            shell_to_atom: Vec::new(),
            atomic_numbers: vec![0.0],
        }
    }
}

impl Wavefunction {
    fn exact_zero_prefix_len(values: &Array1<f64>, ncols: usize) -> usize {
        let n = values.len().min(ncols);
        (0..n)
            .rfind(|&idx| values[idx] != 0.0)
            .map_or(0, |idx| idx + 1)
    }

    fn exact_zero_prefix_len_rhf(alpha: &Array1<f64>, beta: &Array1<f64>, ncols: usize) -> usize {
        let n = alpha.len().min(beta.len()).min(ncols);
        (0..n)
            .rfind(|&idx| alpha[idx] + beta[idx] != 0.0)
            .map_or(0, |idx| idx + 1)
    }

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

            nel: vec![0.0, 0.0],
            n0at: vec![0.0; nat],
            n0sh: vec![0.0; nsh],

            density: vec![Array2::zeros((nao, nao))],
            coeff: vec![Array2::eye(nao)],
            emo: vec![Array1::zeros(nao)],
            focc: vec![Array1::zeros(nao), Array1::zeros(nao)],

            qat: vec![Array1::zeros(nat)],
            qsh: vec![Array1::zeros(nsh)],

            dqatdr: Vec::new(),
            dqatdL: Vec::new(),
            dqshdr: Vec::new(),
            dqshdL: Vec::new(),
            derivative_natoms: nat,
            derivative_nshells: nsh,

            dpat: vec![Array2::zeros((3, nat))],
            qpat: vec![Array2::zeros((6, nat))],
            xmat: vec![Array2::zeros((nao, nao))],
            orbital_scratch: vec![Array2::zeros((nao, 0))],
            ao_to_atom: basis.ao2at.clone(),
            ao_to_shell: basis.ao2sh.clone(),
            shell_to_atom: basis.sh2at.clone(),
            atomic_numbers,
        })
    }

    /// Initialize wavefunction with structure
    pub fn initialize(&mut self, structure: &Structure) -> crate::error::Result<()> {
        self.initialize_occupation(structure.nelectrons(), 1);
        Ok(())
    }

    /// Number of raw occupation channels.
    pub fn raw_spin_channels(&self) -> usize {
        self.nspin.max(2)
    }

    /// Split total electrons into alpha/beta counts.
    pub fn alpha_beta_electrons(n_electrons: f64, nuhf: f64) -> [f64; 2] {
        [(n_electrons + nuhf) / 2.0, (n_electrons - nuhf) / 2.0]
    }

    /// Total electrons implied by the raw occupation counts.
    pub fn total_electrons(&self) -> f64 {
        self.nel.iter().sum()
    }

    /// Logical occupation vector for a density/eigenvalue channel.
    pub fn logical_occupation(&self, ispin: usize) -> Option<Array1<f64>> {
        if self.nspin == 1 {
            if ispin != 0 {
                return None;
            }
            return match (self.focc.first(), self.focc.get(1)) {
                (Some(alpha), Some(beta)) if alpha.len() == beta.len() => Some(alpha + beta),
                (Some(alpha), _) => Some(alpha.clone()),
                _ => None,
            };
        }

        self.focc.get(ispin).cloned()
    }

    /// Initialize occupation numbers based on electron count
    pub fn initialize_occupation(&mut self, n_electrons: usize, nspin: usize) {
        self.nspin = nspin;
        self.nocc = n_electrons as f64;
        let raw_spin_channels = self.raw_spin_channels();

        let [alpha, beta] = Self::alpha_beta_electrons(n_electrons as f64, self.nuhf);
        self.nel = vec![alpha, beta];

        // Logical channels track the solved spin problem. Raw occupations keep alpha/beta.
        self.density = vec![Array2::zeros(self.density[0].dim()); self.nspin];
        self.coeff = vec![Array2::eye(self.coeff[0].nrows()); self.nspin];
        self.emo = vec![Array1::zeros(self.emo[0].dim()); self.nspin];
        self.focc = vec![Array1::zeros(self.focc[0].dim()); raw_spin_channels];
        self.qat = vec![Array1::zeros(self.qat[0].dim()); self.nspin];
        self.qsh = vec![Array1::zeros(self.qsh[0].dim()); self.nspin];
        self.clear_derivative_buffers();
        self.dpat = vec![Array2::zeros(self.dpat[0].dim()); self.nspin];
        self.qpat = vec![Array2::zeros(self.qpat[0].dim()); self.nspin];
        self.xmat = vec![Array2::zeros(self.xmat[0].dim()); self.nspin];
        self.orbital_scratch = vec![Array2::zeros((self.coeff[0].nrows(), 0)); self.nspin];
    }

    fn ensure_orbital_scratch(
        orbital_scratch: &mut Vec<Array2<f64>>,
        ispin: usize,
        nrows: usize,
        ncols: usize,
    ) -> &mut Array2<f64> {
        if orbital_scratch.len() <= ispin {
            orbital_scratch.resize_with(ispin + 1, || Array2::zeros((nrows, 0)));
        }
        let scratch = &mut orbital_scratch[ispin];
        if scratch.dim() != (nrows, ncols) {
            *scratch = Array2::zeros((nrows, ncols));
        }
        scratch
    }

    fn fill_scaled_prefix<F>(
        scratch: &mut Array2<f64>,
        coeff: &Array2<f64>,
        k: usize,
        mut scale_for_column: F,
    ) where
        F: FnMut(usize) -> f64,
    {
        for col in 0..k {
            let scale = scale_for_column(col);
            for row in 0..coeff.nrows() {
                scratch[[row, col]] = coeff[[row, col]] * scale;
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn orbital_scratch_dim(&self, ispin: usize) -> Option<(usize, usize)> {
        self.orbital_scratch.get(ispin).map(|scratch| scratch.dim())
    }

    #[cfg(test)]
    pub(crate) fn orbital_scratch_ptr(&self, ispin: usize) -> Option<*const f64> {
        self.orbital_scratch
            .get(ispin)
            .map(|scratch| scratch.as_ptr())
    }

    fn atom_derivative_shape(&self) -> (usize, usize, usize) {
        (3, self.derivative_natoms, self.derivative_natoms)
    }

    fn shell_derivative_shape(&self) -> (usize, usize, usize) {
        (3, self.derivative_natoms, self.derivative_nshells)
    }

    fn clear_derivative_buffers(&mut self) {
        self.dqatdr.clear();
        self.dqatdL.clear();
        self.dqshdr.clear();
        self.dqshdL.clear();
    }

    /// Whether derivative-only channels are allocated for the current spin state.
    pub fn derivative_buffers_initialized(&self) -> bool {
        let atom_shape = self.atom_derivative_shape();
        let shell_shape = self.shell_derivative_shape();
        self.dqatdr.len() == self.nspin
            && self.dqatdL.len() == self.nspin
            && self.dqshdr.len() == self.nspin
            && self.dqshdL.len() == self.nspin
            && self.dqatdr.iter().all(|buf| buf.dim() == atom_shape)
            && self.dqatdL.iter().all(|buf| buf.dim() == atom_shape)
            && self.dqshdr.iter().all(|buf| buf.dim() == shell_shape)
            && self.dqshdL.iter().all(|buf| buf.dim() == shell_shape)
    }

    /// Allocate and zero derivative-only channels for post-SCF derivative work.
    pub fn ensure_derivative_buffers(&mut self) {
        let atom_shape = self.atom_derivative_shape();
        let shell_shape = self.shell_derivative_shape();

        if self.dqatdr.len() != self.nspin || self.dqatdr.iter().any(|buf| buf.dim() != atom_shape)
        {
            self.dqatdr = vec![Array3::zeros(atom_shape); self.nspin];
        } else {
            for buf in &mut self.dqatdr {
                buf.fill(0.0);
            }
        }

        if self.dqatdL.len() != self.nspin || self.dqatdL.iter().any(|buf| buf.dim() != atom_shape)
        {
            self.dqatdL = vec![Array3::zeros(atom_shape); self.nspin];
        } else {
            for buf in &mut self.dqatdL {
                buf.fill(0.0);
            }
        }

        if self.dqshdr.len() != self.nspin || self.dqshdr.iter().any(|buf| buf.dim() != shell_shape)
        {
            self.dqshdr = vec![Array3::zeros(shell_shape); self.nspin];
        } else {
            for buf in &mut self.dqshdr {
                buf.fill(0.0);
            }
        }

        if self.dqshdL.len() != self.nspin || self.dqshdL.iter().any(|buf| buf.dim() != shell_shape)
        {
            self.dqshdL = vec![Array3::zeros(shell_shape); self.nspin];
        } else {
            for buf in &mut self.dqshdL {
                buf.fill(0.0);
            }
        }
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
        let Wavefunction {
            nspin,
            coeff,
            density,
            focc,
            orbital_scratch,
            ..
        } = self;
        let nchannels = (*nspin).min(coeff.len()).min(density.len());
        for ispin in 0..nchannels {
            let coeff_channel = &coeff[ispin];
            if *nspin == 1 {
                let Some(alpha) = focc.first() else {
                    density[ispin].fill(0.0);
                    continue;
                };
                let Some(beta) = focc.get(1) else {
                    density[ispin].fill(0.0);
                    continue;
                };
                let k = Self::exact_zero_prefix_len_rhf(alpha, beta, coeff_channel.ncols());
                if k == 0 {
                    density[ispin].fill(0.0);
                    continue;
                }
                let scratch =
                    Self::ensure_orbital_scratch(orbital_scratch, ispin, coeff_channel.nrows(), k);
                Self::fill_scaled_prefix(scratch, coeff_channel, k, |col| alpha[col] + beta[col]);
                let coeff_active = coeff_channel.slice(s![.., ..k]);
                let scaled_active = scratch.slice(s![.., ..k]);
                density[ispin] = scaled_active.dot(&coeff_active.t());
            } else {
                let Some(focc_channel) = focc.get(ispin) else {
                    density[ispin].fill(0.0);
                    continue;
                };
                let k = Self::exact_zero_prefix_len(focc_channel, coeff_channel.ncols());
                if k == 0 {
                    density[ispin].fill(0.0);
                    continue;
                }
                let scratch =
                    Self::ensure_orbital_scratch(orbital_scratch, ispin, coeff_channel.nrows(), k);
                Self::fill_scaled_prefix(scratch, coeff_channel, k, |col| focc_channel[col]);
                let coeff_active = coeff_channel.slice(s![.., ..k]);
                let scaled_active = scratch.slice(s![.., ..k]);
                density[ispin] = scaled_active.dot(&coeff_active.t());
            }
        }
    }

    /// Compute energy-weighted density matrix (X-matrix)
    ///
    /// X_mu_nu = sum_i f_i * epsilon_i * C_mu_i * C_nu_i
    ///
    /// This is used for gradient and stress tensor calculations.
    pub fn update_energy_weighted_density(&mut self) {
        let Wavefunction {
            nspin,
            coeff,
            emo,
            focc,
            xmat,
            orbital_scratch,
            ..
        } = self;
        let nchannels = (*nspin).min(coeff.len()).min(emo.len()).min(xmat.len());
        for ispin in 0..nchannels {
            let coeff_channel = &coeff[ispin];
            let emo_channel = &emo[ispin];
            if *nspin == 1 {
                let Some(alpha) = focc.first() else {
                    xmat[ispin].fill(0.0);
                    continue;
                };
                let Some(beta) = focc.get(1) else {
                    xmat[ispin].fill(0.0);
                    continue;
                };
                let k = Self::exact_zero_prefix_len_rhf(alpha, beta, coeff_channel.ncols());
                if k == 0 {
                    xmat[ispin].fill(0.0);
                    continue;
                }
                let scratch =
                    Self::ensure_orbital_scratch(orbital_scratch, ispin, coeff_channel.nrows(), k);
                Self::fill_scaled_prefix(scratch, coeff_channel, k, |col| {
                    (alpha[col] + beta[col]) * emo_channel[col]
                });
                let coeff_active = coeff_channel.slice(s![.., ..k]);
                let scaled_active = scratch.slice(s![.., ..k]);
                xmat[ispin] = scaled_active.dot(&coeff_active.t());
            } else {
                let Some(focc_channel) = focc.get(ispin) else {
                    xmat[ispin].fill(0.0);
                    continue;
                };
                let k = Self::exact_zero_prefix_len(focc_channel, coeff_channel.ncols());
                if k == 0 {
                    xmat[ispin].fill(0.0);
                    continue;
                }
                let scratch =
                    Self::ensure_orbital_scratch(orbital_scratch, ispin, coeff_channel.nrows(), k);
                Self::fill_scaled_prefix(scratch, coeff_channel, k, |col| {
                    focc_channel[col] * emo_channel[col]
                });
                let coeff_active = coeff_channel.slice(s![.., ..k]);
                let scaled_active = scratch.slice(s![.., ..k]);
                xmat[ispin] = scaled_active.dot(&coeff_active.t());
            }
        }
    }

    /// Reset the energy-weighted density matrix to zero for all logical spin channels.
    pub fn clear_energy_weighted_density(&mut self) {
        for xmat in &mut self.xmat {
            xmat.fill(0.0);
        }
    }

    /// Compute Mulliken charges.
    ///
    /// This method is non-panicking and uses cached basis/structure mappings created
    /// in `Wavefunction::new`. If the cached metadata is unavailable or dimensions do
    /// not align, partial results are zeroed and no panic is triggered.
    pub fn compute_charges(&mut self, overlap: &Array2<f64>) {
        for q in &mut self.qsh {
            q.fill(0.0);
        }
        for q in &mut self.qat {
            q.fill(0.0);
        }

        let nspin = self.density.len().min(self.qsh.len());

        for ispin in 0..nspin {
            let p = &self.density[ispin];
            if p.nrows() == 0 || p.ncols() == 0 || overlap.nrows() == 0 || overlap.ncols() == 0 {
                continue;
            }
            if p.nrows() != p.ncols()
                || overlap.nrows() != overlap.ncols()
                || p.ncols() != overlap.nrows()
            {
                continue;
            }

            let max_ao = p.nrows().min(self.ao_to_shell.len());
            for ao in 0..max_ao {
                let mut ao_pop = 0.0;
                for nu in 0..p.ncols() {
                    ao_pop += p[[ao, nu]] * overlap[[nu, ao]];
                }
                let ish = self.ao_to_shell[ao];
                if ish < self.qsh[ispin].len() {
                    self.qsh[ispin][ish] -= ao_pop;
                }
            }
        }

        if nspin == 2 && self.qsh.len() >= 2 {
            let len = self.qsh[0].len().min(self.qsh[1].len());
            for ish in 0..len {
                let a = self.qsh[0][ish];
                let b = self.qsh[1][ish];
                self.qsh[0][ish] = a + b;
                self.qsh[1][ish] = a - b; // a+b - 2b = a - b
            }
        }

        if let Some(qsh_total) = self.qsh.first_mut() {
            let n_ref_shell = self.n0sh.len().min(qsh_total.len());
            for ish in 0..n_ref_shell {
                qsh_total[ish] += self.n0sh[ish];
            }
        }

        let nqat = self.qat.len().min(nspin);
        for ispin in 0..nqat {
            let qsh = &self.qsh[ispin];
            let qat = &mut self.qat[ispin];
            let len = qsh.len().min(self.shell_to_atom.len());
            for ish in 0..len {
                let iat = self.shell_to_atom[ish];
                if iat < qat.len() {
                    qat[iat] += qsh[ish];
                }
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
        let targets = if self.nspin == 1 {
            let [alpha, beta] = Self::alpha_beta_electrons(n_electrons, self.nuhf);
            vec![alpha, beta]
        } else {
            self.nel.clone()
        };

        for (target, focc) in targets.into_iter().zip(self.focc.iter_mut()) {
            let (_, occ, _) = get_fermi_filling(target, temperature, energies);
            focc.fill(0.0);
            let ncopy = focc.len().min(occ.len());
            for i in 0..ncopy {
                focc[i] = occ[i];
            }
        }
    }
}
