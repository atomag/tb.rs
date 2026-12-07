use crate::basis::BasisSet;
use crate::electronic::fermi::{get_aufbau_filling, get_fermi_filling};
use crate::electronic::integrals::{
    HamiltonianIntegrals, MullikenProjectionCache, SparseIntegralKernelCache,
};
use mctc::io::Structure;
use ndarray::{s, Array1, Array2, Array3};
#[cfg(test)]
use std::cell::Cell;

// Keep density/X assembly on the same effective support as range-I acceptance.
pub(crate) const OCC_TAIL_CUTOFF: f64 = 1.0e-12;

#[cfg(test)]
thread_local! {
    static DENSE_PROJECTOR_ALGEBRA_GEMM_CALLS: Cell<usize> = const { Cell::new(0) };
}

#[cfg(test)]
pub(crate) fn reset_dense_projector_algebra_gemm_call_count_for_tests() {
    DENSE_PROJECTOR_ALGEBRA_GEMM_CALLS.with(|calls| calls.set(0));
}

#[cfg(test)]
pub(crate) fn dense_projector_algebra_gemm_call_count_for_tests() -> usize {
    DENSE_PROJECTOR_ALGEBRA_GEMM_CALLS.with(Cell::get)
}

#[derive(Debug, Clone)]
#[allow(non_snake_case)]
pub struct ElectronicState {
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
    // Reusable projector workspace for density/X assembly.
    orbital_scratch: Vec<Array2<f64>>,
}

impl Default for ElectronicState {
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
            xmat: vec![Array2::zeros((0, 0))],
            orbital_scratch: vec![Array2::zeros((1, 0))],
            ao_to_atom: Vec::new(),
            ao_to_shell: Vec::new(),
            shell_to_atom: Vec::new(),
            atomic_numbers: vec![0.0],
        }
    }
}

/// Copy the strict lower triangle of a square row-major matrix into the upper
/// triangle.
pub(crate) fn mirror_lower_to_upper(matrix: &mut Array2<f64>) {
    crate::scf::fock::mirror_lower_to_upper_from(matrix, |row| row + 1);
}

impl ElectronicState {
    fn copy_array1_vec(dst: &mut Vec<Array1<f64>>, src: &[Array1<f64>]) {
        if dst.len() != src.len() {
            *dst = src.to_vec();
            return;
        }
        for (dst_item, src_item) in dst.iter_mut().zip(src.iter()) {
            if dst_item.len() != src_item.len() {
                *dst = src.to_vec();
                return;
            }
            dst_item.assign(src_item);
        }
    }

    fn copy_array2_vec(dst: &mut Vec<Array2<f64>>, src: &[Array2<f64>]) {
        if dst.len() != src.len() {
            *dst = src.to_vec();
            return;
        }
        for (dst_item, src_item) in dst.iter_mut().zip(src.iter()) {
            if dst_item.dim() != src_item.dim() {
                *dst = src.to_vec();
                return;
            }
            dst_item.assign(src_item);
        }
    }

    fn copy_array3_vec(dst: &mut Vec<Array3<f64>>, src: &[Array3<f64>]) {
        if dst.len() != src.len() {
            *dst = src.to_vec();
            return;
        }
        for (dst_item, src_item) in dst.iter_mut().zip(src.iter()) {
            if dst_item.dim() != src_item.dim() {
                *dst = src.to_vec();
                return;
            }
            dst_item.assign(src_item);
        }
    }

    fn reset_array1_channels(channels: &mut Vec<Array1<f64>>, count: usize, len: usize) {
        if channels.len() > count {
            channels.truncate(count);
        }
        for channel in channels.iter_mut() {
            if channel.len() != len {
                *channel = Array1::zeros(len);
            } else {
                channel.fill(0.0);
            }
        }
        while channels.len() < count {
            channels.push(Array1::zeros(len));
        }
    }

    fn reset_array2_channels<F, G>(
        channels: &mut Vec<Array2<f64>>,
        count: usize,
        dim: (usize, usize),
        mut reset: F,
        mut make: G,
    ) where
        F: FnMut(&mut Array2<f64>),
        G: FnMut() -> Array2<f64>,
    {
        if channels.len() > count {
            channels.truncate(count);
        }
        for channel in channels.iter_mut() {
            if channel.dim() != dim {
                *channel = make();
            } else {
                reset(channel);
            }
        }
        while channels.len() < count {
            channels.push(make());
        }
    }

    fn fill_identity(matrix: &mut Array2<f64>) {
        matrix.fill(0.0);
        let n = matrix.nrows().min(matrix.ncols());
        for idx in 0..n {
            matrix[[idx, idx]] = 1.0;
        }
    }

    pub fn copy_from_compatible(&mut self, src: &Self) {
        if self.ao_to_atom != src.ao_to_atom
            || self.ao_to_shell != src.ao_to_shell
            || self.shell_to_atom != src.shell_to_atom
            || self.atomic_numbers != src.atomic_numbers
        {
            self.clone_from(src);
            return;
        }

        self.kt = src.kt;
        self.nocc = src.nocc;
        self.nuhf = src.nuhf;
        self.nspin = src.nspin;
        self.nel.clone_from(&src.nel);
        self.n0at.clone_from(&src.n0at);
        self.n0sh.clone_from(&src.n0sh);
        self.derivative_natoms = src.derivative_natoms;
        self.derivative_nshells = src.derivative_nshells;
        Self::copy_array2_vec(&mut self.density, &src.density);
        Self::copy_array2_vec(&mut self.coeff, &src.coeff);
        Self::copy_array1_vec(&mut self.emo, &src.emo);
        Self::copy_array1_vec(&mut self.focc, &src.focc);
        Self::copy_array1_vec(&mut self.qat, &src.qat);
        Self::copy_array1_vec(&mut self.qsh, &src.qsh);
        Self::copy_array3_vec(&mut self.dqatdr, &src.dqatdr);
        Self::copy_array3_vec(&mut self.dqatdL, &src.dqatdL);
        Self::copy_array3_vec(&mut self.dqshdr, &src.dqshdr);
        Self::copy_array3_vec(&mut self.dqshdL, &src.dqshdL);
        Self::copy_array2_vec(&mut self.dpat, &src.dpat);
        Self::copy_array2_vec(&mut self.qpat, &src.qpat);
        Self::copy_array2_vec(&mut self.xmat, &src.xmat);
        Self::copy_array2_vec(&mut self.orbital_scratch, &src.orbital_scratch);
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
            xmat: vec![Array2::zeros((0, 0))],
            orbital_scratch: vec![Array2::zeros((nao, 0))],
            ao_to_atom: basis.ao2at.clone(),
            ao_to_shell: basis.ao2sh.clone(),
            shell_to_atom: basis.sh2at.clone(),
            atomic_numbers,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_loaded_channels(
        basis: &BasisSet,
        structure: &Structure,
        kt: f64,
        nocc: f64,
        nuhf: f64,
        nspin: usize,
        nel: Vec<f64>,
        n0at: Vec<f64>,
        n0sh: Vec<f64>,
        density: Vec<Array2<f64>>,
        coeff: Vec<Array2<f64>>,
        emo: Vec<Array1<f64>>,
        focc: Vec<Array1<f64>>,
        qat: Vec<Array1<f64>>,
        qsh: Vec<Array1<f64>>,
        dpat: Vec<Array2<f64>>,
        qpat: Vec<Array2<f64>>,
    ) -> Self {
        let nao = basis.size();
        let nat = structure.natoms;
        let nsh = basis.nsh();
        let channels = nspin.max(1);
        let atomic_numbers = structure
            .elements
            .iter()
            .map(|element| element.atomic_number() as f64)
            .collect::<Vec<_>>();
        Self {
            kt,
            nocc,
            nuhf,
            nspin,
            nel,
            n0at,
            n0sh,
            density,
            coeff,
            emo,
            focc,
            qat,
            qsh,
            dqatdr: Vec::new(),
            dqatdL: Vec::new(),
            dqshdr: Vec::new(),
            dqshdL: Vec::new(),
            derivative_natoms: nat,
            derivative_nshells: nsh,
            dpat,
            qpat,
            xmat: vec![Array2::zeros((0, 0)); channels],
            orbital_scratch: vec![Array2::zeros((nao, 0)); channels],
            ao_to_atom: basis.ao2at.clone(),
            ao_to_shell: basis.ao2sh.clone(),
            shell_to_atom: basis.sh2at.clone(),
            atomic_numbers,
        }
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
                _ => None,
            };
        }

        self.focc.get(ispin).cloned()
    }

    pub(crate) fn trim_occ_tail_from(&mut self, ispin: usize, first_omitted: usize) {
        if self.nspin == 1 {
            for occ in self.focc.iter_mut().take(2) {
                let start = first_omitted.min(occ.len());
                for value in occ.iter_mut().skip(start) {
                    *value = 0.0;
                }
            }
        } else if let Some(occ) = self.focc.get_mut(ispin) {
            let start = first_omitted.min(occ.len());
            for value in occ.iter_mut().skip(start) {
                *value = 0.0;
            }
        }
    }

    /// Initialize occupation numbers based on electron count
    pub fn initialize_occupation(&mut self, n_electrons: usize, nspin: usize) {
        self.nspin = nspin;
        self.nocc = n_electrons as f64;
        let raw_spin_channels = self.raw_spin_channels();

        let [alpha, beta] = Self::alpha_beta_electrons(n_electrons as f64, self.nuhf);
        self.nel = vec![alpha, beta];

        // Logical channels track the solved spin problem. Raw occupations keep alpha/beta.
        let density_dim = self.density[0].dim();
        Self::reset_array2_channels(
            &mut self.density,
            self.nspin,
            density_dim,
            |density| density.fill(0.0),
            || Array2::zeros(density_dim),
        );
        let coeff_dim = self.coeff[0].dim();
        Self::reset_array2_channels(
            &mut self.coeff,
            self.nspin,
            coeff_dim,
            Self::fill_identity,
            || Array2::eye(coeff_dim.0),
        );
        let emo_len = self.emo[0].len();
        let focc_len = self.focc[0].len();
        let qat_len = self.qat[0].len();
        let qsh_len = self.qsh[0].len();
        Self::reset_array1_channels(&mut self.emo, self.nspin, emo_len);
        Self::reset_array1_channels(&mut self.focc, raw_spin_channels, focc_len);
        Self::reset_array1_channels(&mut self.qat, self.nspin, qat_len);
        Self::reset_array1_channels(&mut self.qsh, self.nspin, qsh_len);
        self.clear_derivative_buffers();
        let dpat_dim = self.dpat[0].dim();
        Self::reset_array2_channels(
            &mut self.dpat,
            self.nspin,
            dpat_dim,
            |dpat| dpat.fill(0.0),
            || Array2::zeros(dpat_dim),
        );
        let qpat_dim = self.qpat[0].dim();
        Self::reset_array2_channels(
            &mut self.qpat,
            self.nspin,
            qpat_dim,
            |qpat| qpat.fill(0.0),
            || Array2::zeros(qpat_dim),
        );
        Self::reset_array2_channels(
            &mut self.xmat,
            self.nspin,
            (0, 0),
            |xmat| xmat.fill(0.0),
            || Array2::zeros((0, 0)),
        );
        let scratch_dim = (self.coeff[0].nrows(), 0);
        Self::reset_array2_channels(
            &mut self.orbital_scratch,
            self.nspin,
            scratch_dim,
            |scratch| scratch.fill(0.0),
            || Array2::zeros(scratch_dim),
        );
    }

    /// Install tblite's exact real-valued electron target without resetting
    /// the current density or orbital state.
    pub fn set_fractional_electron_occupation(&mut self, n_electrons: f64) {
        self.nocc = n_electrons;
        let targets = Self::alpha_beta_electrons(n_electrons, self.nuhf);
        self.nel = targets.to_vec();
        for (occupation, target) in self.focc.iter_mut().take(2).zip(targets) {
            let (_, filling) = get_aufbau_filling(target, occupation.len());
            occupation.assign(&filling);
        }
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

    fn ensure_xmat_shape(xmat: &mut Vec<Array2<f64>>, ispin: usize, nrows: usize, ncols: usize) {
        if xmat.len() <= ispin {
            xmat.resize_with(ispin + 1, || Array2::zeros((0, 0)));
        }
        if xmat[ispin].dim() != (nrows, ncols) {
            xmat[ispin] = Array2::zeros((nrows, ncols));
        }
    }

    fn ensure_square_projector_output(target: &mut Array2<f64>, nrows: usize) {
        // The rank-k backend writes row-major output; restart storage may hold
        // the density column-major.
        if target.dim() != (nrows, nrows) || !target.is_standard_layout() {
            *target = Array2::zeros((nrows, nrows));
        }
    }

    fn occ_is_active(occupation: f64) -> bool {
        occupation.is_finite() && occupation.abs() > OCC_TAIL_CUTOFF
    }

    fn material_occ(occupation: f64) -> f64 {
        if Self::occ_is_active(occupation) {
            occupation
        } else {
            0.0
        }
    }

    /// `target = C[:, :norb] diag(weights) C[:, :norb]^T` with `norb =
    /// weights.len()`: one symmetric rank-k update of the lower triangle
    /// (half the GEMM flops; zero weights are skipped), then a parallel
    /// mirror to the upper triangle. `scratch` is `(nrows, norb)`.
    fn fill_projector_from_weighted_gram(
        target: &mut Array2<f64>,
        scratch: &mut Array2<f64>,
        coeff: &Array2<f64>,
        weights: &[f64],
    ) {
        Self::ensure_square_projector_output(target, coeff.nrows());
        let norb = weights.len();
        if norb == 0 {
            target.fill(0.0);
            return;
        }
        if !scratch.is_standard_layout() {
            *scratch = Array2::zeros(scratch.dim());
        }
        let mut packed_columns = vec![0; norb];
        let mut packed_scales = vec![0.0; norb];
        #[cfg(test)]
        DENSE_PROJECTOR_ALGEBRA_GEMM_CALLS.with(|calls| calls.set(calls.get() + 1));
        algebra::blas::weighted_gram_lower_view(
            coeff.slice(s![.., ..norb]),
            weights,
            &mut packed_columns,
            &mut packed_scales,
            scratch.view_mut(),
            target.view_mut(),
        )
        .expect("dense projector dimensions must be internally consistent");
        mirror_lower_to_upper(target);
    }

    fn active_prefix_column_count<F>(ncols: usize, mut scale_for_column: F) -> usize
    where
        F: FnMut(usize) -> f64,
    {
        for col in (0..ncols).rev() {
            if Self::occ_is_active(scale_for_column(col)) {
                return col + 1;
            }
        }
        0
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

    /// Number of leading MO columns solved for `spin`.
    ///
    /// Range-I g-xTB SCF stops after the occupied prefix and leaves the later
    /// coefficient columns and orbital energies zero. A complete orbital set is
    /// nonsingular, so it has no zero column.
    pub fn solved_orbital_count(&self, spin: usize) -> usize {
        let Some(coeff) = self.coeff.get(spin) else {
            return 0;
        };
        let mut count = coeff.ncols();
        while count > 0 && coeff.column(count - 1).iter().all(|&value| value == 0.0) {
            count -= 1;
        }
        count
    }

    /// Whether a spin channel lacks virtual orbitals; see [`Self::complete_orbitals`].
    pub fn has_unsolved_orbitals(&self) -> bool {
        (0..self.nspin.max(1)).any(|spin| self.channel_has_unsolved_orbitals(spin))
    }

    fn channel_has_unsolved_orbitals(&self, spin: usize) -> bool {
        self.coeff.get(spin).is_some_and(|coeff| {
            coeff.ncols() > 0
                && coeff
                    .column(coeff.ncols() - 1)
                    .iter()
                    .all(|&value| value == 0.0)
        })
    }

    /// Solve the virtual orbitals of every partially solved spin channel.
    ///
    /// `focks` holds the physical Fock `F` of this state's density per logical
    /// spin channel. The occupied prefix `C_o` built the density and is kept as
    /// a space. When every occupied column has the same occupation (a pure
    /// zero-temperature determinant), it is rotated to the Ritz vectors of `F`,
    /// which leaves the density unchanged. The virtual orbitals are the Ritz
    /// vectors of `F` in the S-orthogonal complement: one generalized solve of
    /// `Q^T F Q + s S C_o C_o^T S`, with `Q = I - C_o C_o^T S` and the shift `s`
    /// below the spectrum of `F`, puts `C_o` at `s` and the complement above it.
    /// The result is metric-orthonormal, still represents the density, and its
    /// energies differ from a full solve of `F` only at second order in the
    /// residual orbital gradient. Density, occupations and charges are
    /// unchanged; complete channels are not touched.
    pub fn complete_orbitals(
        &mut self,
        focks: &[Array2<f64>],
        overlap: &Array2<f64>,
    ) -> crate::error::Result<()> {
        use crate::error::Error;
        use crate::scf::solver::solve_generalized_eigenvalue;
        let n = overlap.nrows();
        for spin in 0..self.nspin.max(1) {
            if !self.channel_has_unsolved_orbitals(spin) {
                continue;
            }
            let fock = focks
                .get(spin)
                .ok_or_else(|| Error::InvalidInput("orbital completion is missing a Fock channel".into()))?;
            if overlap.ncols() != n
                || fock.dim() != (n, n)
                || self.coeff[spin].dim() != (n, n)
                || self.emo.get(spin).is_none_or(|emo| emo.len() != n)
            {
                return Err(Error::InvalidInput(
                    "orbital completion matrix extents differ from the state".into(),
                ));
            }
            let solved = self.solved_orbital_count(spin);
            let occupation = self.logical_occupation(spin).filter(|occ| occ.len() == n);
            let occupied = occupation
                .as_ref()
                .map_or(0, |occ| occ.iter().take(solved).take_while(|&&f| f > 0.0).count());
            let uniform = occupation.as_ref().is_some_and(|occ| {
                occupied > 0
                    && occ.iter().take(occupied).all(|&f| f == occ[0])
                    && occ.iter().skip(occupied).all(|&f| f == 0.0)
            });
            let kept = if uniform { occupied } else { solved };
            let mut kept_orbitals = self.coeff[spin].slice(s![.., ..kept]).to_owned();
            if uniform {
                let block = kept_orbitals.t().dot(fock).dot(&kept_orbitals);
                let block = 0.5 * (&block + &block.t());
                let (values, rotation) = solve_generalized_eigenvalue(&block, &Array2::eye(kept))?;
                kept_orbitals = kept_orbitals.dot(&rotation);
                self.emo[spin].slice_mut(s![..kept]).assign(&values);
            }
            let metric_orbitals = overlap.dot(&kept_orbitals);
            let lowest = self.emo[spin]
                .slice(s![..kept])
                .iter()
                .copied()
                .fold(0.0_f64, f64::min);
            let shift = 2.0 * lowest - 1.0;
            // F Q, then Q^T (F Q), then the shifted kept block.
            let mut projected = fock - &fock.dot(&kept_orbitals).dot(&metric_orbitals.t());
            let kept_rows = kept_orbitals.t().dot(&projected);
            projected -= &metric_orbitals.dot(&kept_rows);
            projected.scaled_add(shift, &metric_orbitals.dot(&metric_orbitals.t()));
            let symmetric = 0.5 * (&projected + &projected.t());
            let (energies, coefficients) = solve_generalized_eigenvalue(&symmetric, overlap)?;
            let virtuals = coefficients.slice(s![.., kept..]);
            let separated = kept == 0
                || ((energies[kept - 1] - shift).abs() <= 1.0e-6 * (1.0 + shift.abs())
                    && energies.get(kept).is_none_or(|&e| e - shift > 0.5));
            let coupling = metric_orbitals
                .t()
                .dot(&virtuals)
                .iter()
                .fold(0.0_f64, |max, value| max.max(value.abs()));
            if !separated || !(coupling <= 1.0e-8) {
                return Err(Error::Numerical(format!(
                    "orbital completion did not separate the occupied orbitals (spin {spin}, coupling {coupling:e})"
                )));
            }
            self.coeff[spin].slice_mut(s![.., ..kept]).assign(&kept_orbitals);
            self.coeff[spin].slice_mut(s![.., kept..]).assign(&virtuals);
            self.emo[spin]
                .slice_mut(s![kept..])
                .assign(&energies.slice(s![kept..]));
        }
        Ok(())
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
        let ElectronicState {
            nspin,
            coeff,
            density,
            focc,
            orbital_scratch,
            ..
        } = self;
        assert!(
            matches!(*nspin, 1 | 2),
            "density construction requires one or two spin channels, got {nspin}"
        );
        assert_eq!(
            coeff.len(),
            *nspin,
            "density construction coefficient-channel count mismatch"
        );
        assert_eq!(
            density.len(),
            *nspin,
            "density construction output-channel count mismatch"
        );
        assert_eq!(
            focc.len(),
            (*nspin).max(2),
            "density construction occupation-channel count mismatch"
        );
        for ispin in 0..*nspin {
            let coeff_channel = &coeff[ispin];
            if *nspin == 1 {
                let alpha = &focc[0];
                let beta = &focc[1];
                assert_eq!(
                    alpha.len(),
                    coeff_channel.ncols(),
                    "restricted alpha occupation length does not match coefficient columns"
                );
                assert_eq!(
                    beta.len(),
                    coeff_channel.ncols(),
                    "restricted beta occupation length does not match coefficient columns"
                );
                let ncols = coeff_channel.ncols();
                let norb = Self::active_prefix_column_count(ncols, |col| alpha[col] + beta[col]);
                if norb == 0 {
                    Self::ensure_square_projector_output(
                        &mut density[ispin],
                        coeff_channel.nrows(),
                    );
                    density[ispin].fill(0.0);
                    continue;
                }
                let scratch = Self::ensure_orbital_scratch(
                    orbital_scratch,
                    ispin,
                    coeff_channel.nrows(),
                    norb,
                );
                let weights: Vec<f64> = (0..norb)
                    .map(|col| Self::material_occ(alpha[col] + beta[col]))
                    .collect();
                Self::fill_projector_from_weighted_gram(
                    &mut density[ispin],
                    scratch,
                    coeff_channel,
                    &weights,
                );
            } else {
                let focc_channel = &focc[ispin];
                assert_eq!(
                    focc_channel.len(),
                    coeff_channel.ncols(),
                    "unrestricted occupation length does not match coefficient columns"
                );
                let ncols = coeff_channel.ncols();
                let norb = Self::active_prefix_column_count(ncols, |col| focc_channel[col]);
                if norb == 0 {
                    Self::ensure_square_projector_output(
                        &mut density[ispin],
                        coeff_channel.nrows(),
                    );
                    density[ispin].fill(0.0);
                    continue;
                }
                let scratch = Self::ensure_orbital_scratch(
                    orbital_scratch,
                    ispin,
                    coeff_channel.nrows(),
                    norb,
                );
                let weights: Vec<f64> = (0..norb)
                    .map(|col| Self::material_occ(focc_channel[col]))
                    .collect();
                Self::fill_projector_from_weighted_gram(
                    &mut density[ispin],
                    scratch,
                    coeff_channel,
                    &weights,
                );
            }
        }
    }

    /// Compute energy-weighted density matrix (X-matrix)
    ///
    /// X_mu_nu = sum_i f_i * epsilon_i * C_mu_i * C_nu_i
    ///
    /// This is used for gradient and stress tensor calculations.
    pub fn update_energy_weighted_density(&mut self) {
        let ElectronicState {
            nspin,
            coeff,
            emo,
            focc,
            xmat,
            orbital_scratch,
            ..
        } = self;
        assert!(
            matches!(*nspin, 1 | 2),
            "energy-weighted density construction requires one or two spin channels, got {nspin}"
        );
        assert_eq!(
            coeff.len(),
            *nspin,
            "energy-weighted density coefficient-channel count mismatch"
        );
        assert_eq!(
            emo.len(),
            *nspin,
            "energy-weighted density energy-channel count mismatch"
        );
        assert_eq!(
            xmat.len(),
            *nspin,
            "energy-weighted density output-channel count mismatch"
        );
        assert_eq!(
            focc.len(),
            (*nspin).max(2),
            "energy-weighted density occupation-channel count mismatch"
        );
        for ispin in 0..*nspin {
            let coeff_channel = &coeff[ispin];
            let emo_channel = &emo[ispin];
            assert_eq!(
                emo_channel.len(),
                coeff_channel.ncols(),
                "orbital-energy length does not match coefficient columns"
            );
            Self::ensure_xmat_shape(xmat, ispin, coeff_channel.nrows(), coeff_channel.nrows());
            if *nspin == 1 {
                let alpha = &focc[0];
                let beta = &focc[1];
                assert_eq!(
                    alpha.len(),
                    coeff_channel.ncols(),
                    "restricted alpha occupation length does not match coefficient columns"
                );
                assert_eq!(
                    beta.len(),
                    coeff_channel.ncols(),
                    "restricted beta occupation length does not match coefficient columns"
                );
                let ncols = coeff_channel.ncols();
                let norb = Self::active_prefix_column_count(ncols, |col| {
                    let occ = Self::material_occ(alpha[col] + beta[col]);
                    if occ == 0.0 {
                        0.0
                    } else {
                        occ * emo_channel[col]
                    }
                });
                if norb == 0 {
                    xmat[ispin].fill(0.0);
                    continue;
                }
                let scratch = Self::ensure_orbital_scratch(
                    orbital_scratch,
                    ispin,
                    coeff_channel.nrows(),
                    norb,
                );
                let weights: Vec<f64> = (0..norb)
                    .map(|col| {
                        let occ = Self::material_occ(alpha[col] + beta[col]);
                        if occ == 0.0 {
                            0.0
                        } else {
                            occ * emo_channel[col]
                        }
                    })
                    .collect();
                Self::fill_projector_from_weighted_gram(
                    &mut xmat[ispin],
                    scratch,
                    coeff_channel,
                    &weights,
                );
            } else {
                let focc_channel = &focc[ispin];
                assert_eq!(
                    focc_channel.len(),
                    coeff_channel.ncols(),
                    "unrestricted occupation length does not match coefficient columns"
                );
                let ncols = coeff_channel.ncols();
                let norb = Self::active_prefix_column_count(ncols, |col| {
                    let occ = Self::material_occ(focc_channel[col]);
                    if occ == 0.0 {
                        0.0
                    } else {
                        occ * emo_channel[col]
                    }
                });
                if norb == 0 {
                    xmat[ispin].fill(0.0);
                    continue;
                }
                let scratch = Self::ensure_orbital_scratch(
                    orbital_scratch,
                    ispin,
                    coeff_channel.nrows(),
                    norb,
                );
                let weights: Vec<f64> = (0..norb)
                    .map(|col| {
                        let occ = Self::material_occ(focc_channel[col]);
                        if occ == 0.0 {
                            0.0
                        } else {
                            occ * emo_channel[col]
                        }
                    })
                    .collect();
                Self::fill_projector_from_weighted_gram(
                    &mut xmat[ispin],
                    scratch,
                    coeff_channel,
                    &weights,
                );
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

    #[cfg(test)]
    pub(crate) fn refresh_mulliken_channels(
        &mut self,
        overlap: &Array2<f64>,
        dipole_integrals: &[Array2<f64>; 3],
        quadrupole_integrals: &[Array2<f64>; 6],
    ) {
        for q in &mut self.qsh {
            q.fill(0.0);
        }
        for q in &mut self.qat {
            q.fill(0.0);
        }

        let nat = self.n0at.len().max(self.atomic_numbers.len());
        let max_nao = self
            .density
            .iter()
            .map(|density| density.nrows())
            .max()
            .unwrap_or(0);
        if nat == 0 || max_nao == 0 {
            return;
        }

        for tensor in &mut self.dpat {
            tensor.fill(0.0);
        }
        for tensor in &mut self.qpat {
            tensor.fill(0.0);
        }

        let charge_nspin = self.nspin.min(self.density.len()).min(self.qsh.len());
        let multipole_nspin = self
            .nspin
            .min(self.density.len())
            .min(self.dpat.len())
            .min(self.qpat.len());
        const INTERNAL_TO_FORTRAN: [usize; 6] = [0, 1, 3, 2, 4, 5];

        for ispin in 0..charge_nspin.max(multipole_nspin) {
            let density = &self.density[ispin];
            let nao = density.nrows();
            if nao == 0 || density.ncols() != nao {
                continue;
            }

            let charge_valid =
                ispin < charge_nspin && overlap.nrows() == nao && overlap.ncols() == nao;
            let dipole_valid = ispin < multipole_nspin
                && dipole_integrals
                    .iter()
                    .all(|m| m.nrows() == nao && m.ncols() == nao);
            let quadrupole_valid = ispin < multipole_nspin
                && quadrupole_integrals
                    .iter()
                    .all(|m| m.nrows() == nao && m.ncols() == nao);

            if !charge_valid && !dipole_valid && !quadrupole_valid {
                continue;
            }

            let charge_limit = if charge_valid {
                nao.min(self.ao_to_shell.len())
            } else {
                0
            };
            let dipole_limit = if dipole_valid {
                nao.min(self.ao_to_atom.len())
            } else {
                0
            };
            let quadrupole_limit = if quadrupole_valid {
                nao.min(self.ao_to_atom.len())
            } else {
                0
            };
            let atom_limit = dipole_limit.max(quadrupole_limit);

            let charge_qsh_len = self.qsh[ispin].len();
            let dipole_nat = self.dpat[ispin].ncols();
            let quadrupole_nat = self.qpat[ispin].ncols();
            let atom_only_limit = atom_limit.min(self.ao_to_atom.len());
            let common_limit = charge_limit.min(atom_only_limit);

            for mu in 0..common_limit {
                let ish = self.ao_to_shell[mu];
                let iat = self.ao_to_atom[mu];
                let charge_shell = (ish < charge_qsh_len).then_some(ish);
                let dipole_atom = (mu < dipole_limit && iat < dipole_nat).then_some(iat);
                let quadrupole_atom =
                    (mu < quadrupole_limit && iat < quadrupole_nat).then_some(iat);
                if charge_shell.is_none() && dipole_atom.is_none() && quadrupole_atom.is_none() {
                    continue;
                }

                let mut charge_acc = 0.0;
                let mut dipole_acc = [0.0; 3];
                let mut quadrupole_acc = [0.0; 6];
                for nu in 0..nao {
                    if charge_shell.is_some() {
                        charge_acc += density[[mu, nu]] * overlap[[nu, mu]];
                    }
                    let density_mp = density[[nu, mu]];
                    if dipole_atom.is_some() {
                        for ic in 0..3 {
                            dipole_acc[ic] += density_mp * dipole_integrals[ic][[nu, mu]];
                        }
                    }
                    if quadrupole_atom.is_some() {
                        for ic_internal in 0..6 {
                            quadrupole_acc[ic_internal] +=
                                density_mp * quadrupole_integrals[ic_internal][[nu, mu]];
                        }
                    }
                }
                if let Some(ish) = charge_shell {
                    self.qsh[ispin][ish] -= charge_acc;
                }
                if let Some(iat) = dipole_atom {
                    for ic in 0..3 {
                        self.dpat[ispin][[ic, iat]] -= dipole_acc[ic];
                    }
                }
                if let Some(iat) = quadrupole_atom {
                    for ic_internal in 0..6 {
                        let ic_fortran = INTERNAL_TO_FORTRAN[ic_internal];
                        self.qpat[ispin][[ic_fortran, iat]] -= quadrupole_acc[ic_internal];
                    }
                }
            }

            for mu in common_limit..charge_limit {
                let ish = self.ao_to_shell[mu];
                if ish >= charge_qsh_len {
                    continue;
                }
                let mut charge_acc = 0.0;
                for nu in 0..nao {
                    charge_acc += density[[mu, nu]] * overlap[[nu, mu]];
                }
                self.qsh[ispin][ish] -= charge_acc;
            }

            for mu in common_limit..atom_only_limit {
                let iat = self.ao_to_atom[mu];
                let dipole_atom = (mu < dipole_limit && iat < dipole_nat).then_some(iat);
                let quadrupole_atom =
                    (mu < quadrupole_limit && iat < quadrupole_nat).then_some(iat);
                if dipole_atom.is_none() && quadrupole_atom.is_none() {
                    continue;
                }
                let mut dipole_acc = [0.0; 3];
                let mut quadrupole_acc = [0.0; 6];
                for nu in 0..nao {
                    let density_mp = density[[nu, mu]];
                    if dipole_atom.is_some() {
                        for ic in 0..3 {
                            dipole_acc[ic] += density_mp * dipole_integrals[ic][[nu, mu]];
                        }
                    }
                    if quadrupole_atom.is_some() {
                        for ic_internal in 0..6 {
                            quadrupole_acc[ic_internal] +=
                                density_mp * quadrupole_integrals[ic_internal][[nu, mu]];
                        }
                    }
                }
                if let Some(iat) = dipole_atom {
                    for ic in 0..3 {
                        self.dpat[ispin][[ic, iat]] -= dipole_acc[ic];
                    }
                }
                if let Some(iat) = quadrupole_atom {
                    for ic_internal in 0..6 {
                        let ic_fortran = INTERNAL_TO_FORTRAN[ic_internal];
                        self.qpat[ispin][[ic_fortran, iat]] -= quadrupole_acc[ic_internal];
                    }
                }
            }
        }

        if charge_nspin == 2 && self.qsh.len() >= 2 {
            let len = self.qsh[0].len().min(self.qsh[1].len());
            for ish in 0..len {
                let a = self.qsh[0][ish];
                let b = self.qsh[1][ish];
                self.qsh[0][ish] = a + b;
                self.qsh[1][ish] = a - b;
            }
        }

        if let Some(qsh_total) = self.qsh.first_mut() {
            let n_ref_shell = self.n0sh.len().min(qsh_total.len());
            for ish in 0..n_ref_shell {
                qsh_total[ish] += self.n0sh[ish];
            }
        }

        let nqat = self.qat.len().min(charge_nspin);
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

        if multipole_nspin == 2 {
            if self.dpat.len() >= 2 {
                let (first, rest) = self.dpat.split_at_mut(1);
                Self::collapse_updown_atomic_tensor_pair(&mut first[0], &mut rest[0]);
            }
            if self.qpat.len() >= 2 {
                let (first, rest) = self.qpat.split_at_mut(1);
                Self::collapse_updown_atomic_tensor_pair(&mut first[0], &mut rest[0]);
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn refresh_mulliken_channels_from_integrals(
        &mut self,
        integrals: &HamiltonianIntegrals,
    ) {
        let sparse_cache = SparseIntegralKernelCache::from_integrals(integrals);
        let projection_cache = self.build_mulliken_projection_cache();
        self.refresh_mulliken_channels_from_integrals_precomputed(
            integrals,
            &sparse_cache,
            &projection_cache,
        );
    }

    #[cfg(test)]
    pub(crate) fn refresh_mulliken_channels_from_integrals_cached(
        &mut self,
        integrals: &HamiltonianIntegrals,
        sparse_cache: &SparseIntegralKernelCache,
    ) {
        let projection_cache = self.build_mulliken_projection_cache();
        self.refresh_mulliken_channels_from_integrals_precomputed(
            integrals,
            sparse_cache,
            &projection_cache,
        );
    }

    /// Refresh only the atomic dipole/quadrupole Mulliken channels from the
    /// density and multipole integral bundle.
    ///
    /// This is the `get_mulliken_atomic_multipoles` producer used by the
    /// multipole-expanded electrostatic energy terms, without touching the
    /// shell/atom charge channels. Fixed-density g-xTB replay uses this after
    /// restoring live shell charges from the xTB restart record.
    pub fn refresh_mulliken_atomic_multipoles_from_integrals(
        &mut self,
        integrals: &HamiltonianIntegrals,
    ) {
        let sparse_cache = SparseIntegralKernelCache::from_integrals(integrals);
        let projection_cache = self.build_mulliken_projection_cache();
        self.refresh_mulliken_atomic_multipoles_from_integrals_precomputed(
            integrals,
            &sparse_cache,
            &projection_cache,
        );
    }

    pub(crate) fn refresh_mulliken_atomic_multipoles_from_integrals_precomputed(
        &mut self,
        integrals: &HamiltonianIntegrals,
        sparse_cache: &SparseIntegralKernelCache,
        projection_cache: &MullikenProjectionCache,
    ) {
        let nat = self.n0at.len().max(self.atomic_numbers.len());
        let max_nao = self
            .density
            .iter()
            .map(|density| density.nrows())
            .max()
            .unwrap_or(0);
        if nat == 0 || max_nao == 0 {
            return;
        }

        for tensor in &mut self.dpat {
            tensor.fill(0.0);
        }
        for tensor in &mut self.qpat {
            tensor.fill(0.0);
        }

        let multipole_nspin = self
            .nspin
            .min(self.density.len())
            .min(self.dpat.len())
            .min(self.qpat.len());
        const INTERNAL_TO_FORTRAN: [usize; 6] = [0, 1, 3, 2, 4, 5];

        for ispin in 0..multipole_nspin {
            let density = &self.density[ispin];
            let nao = density.nrows();
            if nao == 0 || density.ncols() != nao {
                continue;
            }

            let multipole_valid =
                integrals.overlap.nrows() == nao && integrals.overlap.ncols() == nao;
            if !multipole_valid {
                continue;
            }

            for mu in 0..nao {
                let dipole_atom = projection_cache.dipole_atom_of_ao(mu);
                let quadrupole_atom = projection_cache.quadrupole_atom_of_ao(mu);
                if dipole_atom.is_none() && quadrupole_atom.is_none() {
                    continue;
                }

                let mut dipole_acc = [0.0; 3];
                let mut quadrupole_acc = [0.0; 6];
                if let Some(shell) = projection_cache
                    .shell_of_ao(mu)
                    .filter(|shell| *shell < integrals.multipole_shells.len())
                {
                    if let Some(col_desc) = sparse_cache.multipole_column(shell) {
                        if mu >= col_desc.col_start && mu < col_desc.col_start + col_desc.ncols {
                            let local_col = mu - col_desc.col_start;
                            for block_idx in integrals.multipole_block_ids(shell) {
                                let block = &integrals.multipole_blocks[*block_idx];
                                for row_offset in 0..block.span.nrows {
                                    let nu = block.span.row_start + row_offset;
                                    let density_mp = density[[nu, mu]];
                                    if dipole_atom.is_some() {
                                        for (ic, acc) in dipole_acc.iter_mut().enumerate() {
                                            *acc += density_mp
                                                * integrals
                                                    .dipole_value(block, ic, row_offset, local_col);
                                        }
                                    }
                                    if quadrupole_atom.is_some() {
                                        for (ic, acc) in quadrupole_acc.iter_mut().enumerate() {
                                            *acc += density_mp
                                                * integrals.quadrupole_value(
                                                    block, ic, row_offset, local_col,
                                                );
                                        }
                                    }
                                }
                            }
                        } else {
                            for block_idx in integrals.multipole_block_ids(shell) {
                                let block = &integrals.multipole_blocks[*block_idx];
                                let local_col = mu.saturating_sub(block.span.col_start);
                                if local_col >= block.span.ncols {
                                    continue;
                                }
                                for row_offset in 0..block.span.nrows {
                                    let nu = block.span.row_start + row_offset;
                                    let density_mp = density[[nu, mu]];
                                    if dipole_atom.is_some() {
                                        for (ic, acc) in dipole_acc.iter_mut().enumerate() {
                                            *acc += density_mp
                                                * integrals
                                                    .dipole_value(block, ic, row_offset, local_col);
                                        }
                                    }
                                    if quadrupole_atom.is_some() {
                                        for (ic, acc) in quadrupole_acc.iter_mut().enumerate() {
                                            *acc += density_mp
                                                * integrals.quadrupole_value(
                                                    block, ic, row_offset, local_col,
                                                );
                                        }
                                    }
                                }
                            }
                        }
                    }
                } else {
                    for block in &integrals.multipole_blocks {
                        let local_col = mu.saturating_sub(block.span.col_start);
                        if local_col >= block.span.ncols {
                            continue;
                        }
                        for row_offset in 0..block.span.nrows {
                            let nu = block.span.row_start + row_offset;
                            let density_mp = density[[nu, mu]];
                            if dipole_atom.is_some() {
                                for (ic, acc) in dipole_acc.iter_mut().enumerate() {
                                    *acc += density_mp
                                        * integrals.dipole_value(block, ic, row_offset, local_col);
                                }
                            }
                            if quadrupole_atom.is_some() {
                                for (ic, acc) in quadrupole_acc.iter_mut().enumerate() {
                                    *acc += density_mp
                                        * integrals
                                            .quadrupole_value(block, ic, row_offset, local_col);
                                }
                            }
                        }
                    }
                }

                if let Some(iat) = dipole_atom {
                    for (ic, acc) in dipole_acc.iter().enumerate() {
                        self.dpat[ispin][[ic, iat]] -= *acc;
                    }
                }
                if let Some(iat) = quadrupole_atom {
                    for (ic_internal, acc) in quadrupole_acc.iter().enumerate() {
                        let ic_fortran = INTERNAL_TO_FORTRAN[ic_internal];
                        self.qpat[ispin][[ic_fortran, iat]] -= *acc;
                    }
                }
            }
        }

        if multipole_nspin == 2 {
            if self.dpat.len() >= 2 {
                let (first, rest) = self.dpat.split_at_mut(1);
                Self::collapse_updown_atomic_tensor_pair(&mut first[0], &mut rest[0]);
            }
            if self.qpat.len() >= 2 {
                let (first, rest) = self.qpat.split_at_mut(1);
                Self::collapse_updown_atomic_tensor_pair(&mut first[0], &mut rest[0]);
            }
        }
    }

    pub(crate) fn refresh_mulliken_channels_from_integrals_precomputed(
        &mut self,
        integrals: &HamiltonianIntegrals,
        sparse_cache: &SparseIntegralKernelCache,
        projection_cache: &MullikenProjectionCache,
    ) {
        self.project_mulliken_channels(integrals, sparse_cache, projection_cache, None);
    }

    /// Project borrowed density channels into the existing population buffers.
    pub(crate) fn refresh_mulliken_channels_for_density(
        &mut self,
        integrals: &HamiltonianIntegrals,
        sparse_cache: &SparseIntegralKernelCache,
        projection_cache: &MullikenProjectionCache,
        density: &[Array2<f64>],
    ) {
        self.project_mulliken_channels(integrals, sparse_cache, projection_cache, Some(density));
    }

    fn project_mulliken_channels(
        &mut self,
        integrals: &HamiltonianIntegrals,
        sparse_cache: &SparseIntegralKernelCache,
        projection_cache: &MullikenProjectionCache,
        density: Option<&[Array2<f64>]>,
    ) {
        for q in &mut self.qsh {
            q.fill(0.0);
        }
        for q in &mut self.qat {
            q.fill(0.0);
        }

        let nat = self.n0at.len().max(self.atomic_numbers.len());
        let density = density.unwrap_or(&self.density);
        let max_nao = density
            .iter()
            .map(|density| density.nrows())
            .max()
            .unwrap_or(0);
        if nat == 0 || max_nao == 0 {
            return;
        }

        for tensor in &mut self.dpat {
            tensor.fill(0.0);
        }
        for tensor in &mut self.qpat {
            tensor.fill(0.0);
        }

        let charge_nspin = self.nspin.min(density.len()).min(self.qsh.len());
        let multipole_nspin = self
            .nspin
            .min(density.len())
            .min(self.dpat.len())
            .min(self.qpat.len());
        const INTERNAL_TO_FORTRAN: [usize; 6] = [0, 1, 3, 2, 4, 5];

        for ispin in 0..charge_nspin.max(multipole_nspin) {
            let density = &density[ispin];
            let nao = density.nrows();
            if nao == 0 || density.ncols() != nao {
                continue;
            }

            let charge_valid = ispin < charge_nspin
                && integrals.overlap.nrows() == nao
                && integrals.overlap.ncols() == nao;
            let multipole_valid = ispin < multipole_nspin
                && integrals.overlap.nrows() == nao
                && integrals.overlap.ncols() == nao;
            if !charge_valid && !multipole_valid {
                continue;
            }

            // Per-AO projections are independent; compute them on fixed AO
            // chunks, then reduce into shells and atoms in AO order so the
            // bits match the serial loop for every TB_THREADS.
            let project = |mu: usize| -> (f64, [f64; 3], [f64; 6]) {
                let charge_shell = if charge_valid {
                    projection_cache.charge_shell_of_ao(mu)
                } else {
                    None
                };
                let dipole_atom = if multipole_valid {
                    projection_cache.dipole_atom_of_ao(mu)
                } else {
                    None
                };
                let quadrupole_atom = if multipole_valid {
                    projection_cache.quadrupole_atom_of_ao(mu)
                } else {
                    None
                };
                if charge_shell.is_none() && dipole_atom.is_none() && quadrupole_atom.is_none() {
                    return (0.0, [0.0; 3], [0.0; 6]);
                }

                let shell = projection_cache.shell_of_ao(mu);
                let mut charge_acc = 0.0;
                if let Some(shell) = shell.filter(|shell| *shell < integrals.overlap_shells.len()) {
                    if charge_shell.is_some() {
                        if let Some(col_desc) = sparse_cache.overlap_column(shell) {
                            if mu >= col_desc.col_start && mu < col_desc.col_start + col_desc.ncols
                            {
                                for span in integrals.overlap_blocks(shell) {
                                    for row_offset in 0..span.nrows {
                                        let nu = span.row_start + row_offset;
                                        charge_acc +=
                                            density[[mu, nu]] * integrals.overlap[[nu, mu]];
                                    }
                                }
                            } else {
                                for span in integrals.overlap_blocks(shell) {
                                    let local_col = mu.saturating_sub(span.col_start);
                                    if local_col >= span.ncols {
                                        continue;
                                    }
                                    for row_offset in 0..span.nrows {
                                        let nu = span.row_start + row_offset;
                                        charge_acc +=
                                            density[[mu, nu]] * integrals.overlap[[nu, mu]];
                                    }
                                }
                            }
                        } else {
                            for span in integrals.overlap_blocks(shell) {
                                let local_col = mu.saturating_sub(span.col_start);
                                if local_col >= span.ncols {
                                    continue;
                                }
                                for row_offset in 0..span.nrows {
                                    let nu = span.row_start + row_offset;
                                    charge_acc += density[[mu, nu]] * integrals.overlap[[nu, mu]];
                                }
                            }
                        }
                    }
                }

                let mut dipole_acc = [0.0; 3];
                let mut quadrupole_acc = [0.0; 6];
                if dipole_atom.is_some() || quadrupole_atom.is_some() {
                    if let Some(shell) =
                        shell.filter(|shell| *shell < integrals.multipole_shells.len())
                    {
                        if let Some(col_desc) = sparse_cache.multipole_column(shell) {
                            if mu >= col_desc.col_start && mu < col_desc.col_start + col_desc.ncols
                            {
                                let local_col = mu - col_desc.col_start;
                                for block_idx in integrals.multipole_block_ids(shell) {
                                    let block = &integrals.multipole_blocks[*block_idx];
                                    for row_offset in 0..block.span.nrows {
                                        let nu = block.span.row_start + row_offset;
                                        let density_mp = density[[nu, mu]];
                                        if dipole_atom.is_some() {
                                            for (ic, acc) in dipole_acc.iter_mut().enumerate() {
                                                *acc += density_mp
                                                    * integrals.dipole_value(
                                                        block, ic, row_offset, local_col,
                                                    );
                                            }
                                        }
                                        if quadrupole_atom.is_some() {
                                            for (ic, acc) in quadrupole_acc.iter_mut().enumerate() {
                                                *acc += density_mp
                                                    * integrals.quadrupole_value(
                                                        block, ic, row_offset, local_col,
                                                    );
                                            }
                                        }
                                    }
                                }
                            } else {
                                for block_idx in integrals.multipole_block_ids(shell) {
                                    let block = &integrals.multipole_blocks[*block_idx];
                                    let local_col = mu.saturating_sub(block.span.col_start);
                                    if local_col >= block.span.ncols {
                                        continue;
                                    }
                                    for row_offset in 0..block.span.nrows {
                                        let nu = block.span.row_start + row_offset;
                                        let density_mp = density[[nu, mu]];
                                        if dipole_atom.is_some() {
                                            for (ic, acc) in dipole_acc.iter_mut().enumerate() {
                                                *acc += density_mp
                                                    * integrals.dipole_value(
                                                        block, ic, row_offset, local_col,
                                                    );
                                            }
                                        }
                                        if quadrupole_atom.is_some() {
                                            for (ic, acc) in quadrupole_acc.iter_mut().enumerate() {
                                                *acc += density_mp
                                                    * integrals.quadrupole_value(
                                                        block, ic, row_offset, local_col,
                                                    );
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    } else {
                        for block in &integrals.multipole_blocks {
                            let local_col = mu.saturating_sub(block.span.col_start);
                            if local_col >= block.span.ncols {
                                continue;
                            }
                            for row_offset in 0..block.span.nrows {
                                let nu = block.span.row_start + row_offset;
                                let density_mp = density[[nu, mu]];
                                if dipole_atom.is_some() {
                                    for (ic, acc) in dipole_acc.iter_mut().enumerate() {
                                        *acc += density_mp
                                            * integrals
                                                .dipole_value(block, ic, row_offset, local_col);
                                    }
                                }
                                if quadrupole_atom.is_some() {
                                    for (ic, acc) in quadrupole_acc.iter_mut().enumerate() {
                                        *acc += density_mp
                                            * integrals
                                                .quadrupole_value(block, ic, row_offset, local_col);
                                    }
                                }
                            }
                        }
                    }
                }
                (charge_acc, dipole_acc, quadrupole_acc)
            };
            const AO_CHUNKS: usize = 64;
            let chunks = AO_CHUNKS.min(nao);
            let workers = crate::parallel::thread_count(chunks, nao * nao, 1 << 13);
            let projections = crate::parallel::map_chunks(chunks, workers, |chunk| {
                crate::parallel::chunk_range(nao, chunks, chunk)
                    .map(&project)
                    .collect::<Vec<_>>()
            })
            .concat();
            for (mu, (charge_acc, dipole_acc, quadrupole_acc)) in
                projections.into_iter().enumerate()
            {
                let charge_shell = if charge_valid {
                    projection_cache.charge_shell_of_ao(mu)
                } else {
                    None
                };
                let dipole_atom = if multipole_valid {
                    projection_cache.dipole_atom_of_ao(mu)
                } else {
                    None
                };
                let quadrupole_atom = if multipole_valid {
                    projection_cache.quadrupole_atom_of_ao(mu)
                } else {
                    None
                };
                if let Some(ish) = charge_shell {
                    self.qsh[ispin][ish] -= charge_acc;
                }
                if let Some(iat) = dipole_atom {
                    for (ic, acc) in dipole_acc.iter().enumerate() {
                        self.dpat[ispin][[ic, iat]] -= *acc;
                    }
                }
                if let Some(iat) = quadrupole_atom {
                    for (ic_internal, acc) in quadrupole_acc.iter().enumerate() {
                        let ic_fortran = INTERNAL_TO_FORTRAN[ic_internal];
                        self.qpat[ispin][[ic_fortran, iat]] -= *acc;
                    }
                }
            }
        }

        self.finish_refresh_mulliken_channels(charge_nspin, multipole_nspin);
    }

    fn build_mulliken_projection_cache(&self) -> MullikenProjectionCache {
        let nao = self
            .density
            .iter()
            .map(|density| density.nrows())
            .max()
            .unwrap_or(0);
        let qsh_len = self.qsh.iter().map(|q| q.len()).max().unwrap_or(0);
        let dipole_nat = self.dpat.iter().map(|d| d.ncols()).max().unwrap_or(0);
        let quadrupole_nat = self.qpat.iter().map(|q| q.ncols()).max().unwrap_or(0);
        MullikenProjectionCache::from_layout(
            &self.ao_to_shell,
            &self.ao_to_atom,
            qsh_len,
            dipole_nat,
            quadrupole_nat,
            nao,
        )
    }

    fn finish_refresh_mulliken_channels(&mut self, charge_nspin: usize, multipole_nspin: usize) {
        if charge_nspin == 2 && self.qsh.len() >= 2 {
            let len = self.qsh[0].len().min(self.qsh[1].len());
            for ish in 0..len {
                let a = self.qsh[0][ish];
                let b = self.qsh[1][ish];
                self.qsh[0][ish] = a + b;
                self.qsh[1][ish] = a - b;
            }
        }

        if let Some(qsh_total) = self.qsh.first_mut() {
            let n_ref_shell = self.n0sh.len().min(qsh_total.len());
            for ish in 0..n_ref_shell {
                qsh_total[ish] += self.n0sh[ish];
            }
        }

        let nqat = self.qat.len().min(charge_nspin);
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

        if multipole_nspin == 2 {
            if self.dpat.len() >= 2 {
                let (first, rest) = self.dpat.split_at_mut(1);
                Self::collapse_updown_atomic_tensor_pair(&mut first[0], &mut rest[0]);
            }
            if self.qpat.len() >= 2 {
                let (first, rest) = self.qpat.split_at_mut(1);
                Self::collapse_updown_atomic_tensor_pair(&mut first[0], &mut rest[0]);
            }
        }
    }

    fn collapse_updown_atomic_tensor_pair(charge: &mut Array2<f64>, magnet: &mut Array2<f64>) {
        let ncomp = charge.nrows().min(magnet.nrows());
        let nat = charge.ncols().min(magnet.ncols());
        for ic in 0..ncomp {
            for iat in 0..nat {
                let up = charge[[ic, iat]];
                let down = magnet[[ic, iat]];
                charge[[ic, iat]] = up + down;
                magnet[[ic, iat]] = up - down;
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

    /// Reconstruct the effective Hamiltonian / Fock matrix $F^\sigma = S C^\sigma \operatorname{diag}(\epsilon^\sigma) (S C^\sigma)^T$
    /// in the AO basis for each spin channel `0..nspin`.
    pub fn reconstruct_hamiltonian(
        &self,
        overlap: &Array2<f64>,
    ) -> crate::error::Result<Vec<Array2<f64>>> {
        let nao = overlap.nrows();
        if overlap.ncols() != nao {
            return Err(crate::error::Error::InvalidInput(
                "overlap matrix must be square".into(),
            ));
        }
        if self.coeff.len() < self.nspin || self.emo.len() < self.nspin {
            return Err(crate::error::Error::InvalidInput(
                "electronic state is missing orbital coefficients or eigenvalues".into(),
            ));
        }
        let mut hamiltonians = Vec::with_capacity(self.nspin);
        for spin in 0..self.nspin {
            let coeff = &self.coeff[spin];
            let emo = &self.emo[spin];
            if coeff.nrows() != nao || coeff.ncols() != emo.len() {
                return Err(crate::error::Error::InvalidInput(
                    "orbital coefficient dimensions do not match overlap or eigenvalues".into(),
                ));
            }
            let sc = overlap.dot(coeff);
            let mut sc_scaled = sc.clone();
            for (band, &eps) in emo.iter().enumerate() {
                for mu in 0..nao {
                    sc_scaled[[mu, band]] *= eps;
                }
            }
            let mut h = sc_scaled.dot(&sc.t());
            for i in 0..nao {
                for j in (i + 1)..nao {
                    let sym = 0.5 * (h[[i, j]] + h[[j, i]]);
                    h[[i, j]] = sym;
                    h[[j, i]] = sym;
                }
            }
            hamiltonians.push(h);
        }
        Ok(hamiltonians)
    }

    /// Compute Mulliken AO orbital populations $w_{\sigma, i, \mu} = C^\sigma_{\mu i} (S C^\sigma)_{\mu i}$
    /// of shape `(nbands, nao)` for each spin channel `0..nspin`.
    pub fn orbital_ao_populations(
        &self,
        overlap: &Array2<f64>,
    ) -> crate::error::Result<Vec<Array2<f64>>> {
        let nao = overlap.nrows();
        if overlap.ncols() != nao {
            return Err(crate::error::Error::InvalidInput(
                "overlap matrix must be square".into(),
            ));
        }
        if self.coeff.len() < self.nspin {
            return Err(crate::error::Error::InvalidInput(
                "electronic state is missing orbital coefficients".into(),
            ));
        }
        let mut out = Vec::with_capacity(self.nspin);
        for spin in 0..self.nspin {
            let coeff = &self.coeff[spin];
            if coeff.nrows() != nao {
                return Err(crate::error::Error::InvalidInput(
                    "orbital coefficient row count does not match overlap".into(),
                ));
            }
            let nbands = coeff.ncols();
            let sc = overlap.dot(coeff);
            let mut pops = Array2::zeros((nbands, nao));
            for band in 0..nbands {
                for mu in 0..nao {
                    pops[[band, mu]] = coeff[[mu, band]] * sc[[mu, band]];
                }
            }
            out.push(pops);
        }
        Ok(out)
    }

    /// Compute Mulliken shell orbital populations of shape `(nbands, nshells)` for each spin channel.
    pub fn orbital_shell_populations(
        &self,
        overlap: &Array2<f64>,
    ) -> crate::error::Result<Vec<Array2<f64>>> {
        let ao_pops = self.orbital_ao_populations(overlap)?;
        let nsh = self.n0sh.len();
        if self.ao_to_shell.len() != overlap.nrows()
            || self.ao_to_shell.iter().any(|&sh| sh >= nsh)
        {
            return Err(crate::error::Error::InvalidInput(
                "ao_to_shell mapping is inconsistent with basis shells".into(),
            ));
        }
        let mut out = Vec::with_capacity(ao_pops.len());
        for ch in ao_pops {
            let nbands = ch.nrows();
            let mut sh_pops = Array2::zeros((nbands, nsh));
            for band in 0..nbands {
                for (mu, &sh) in self.ao_to_shell.iter().enumerate() {
                    sh_pops[[band, sh]] += ch[[band, mu]];
                }
            }
            out.push(sh_pops);
        }
        Ok(out)
    }

    /// Compute Mulliken atom orbital populations of shape `(nbands, natoms)` for each spin channel.
    pub fn orbital_atom_populations(
        &self,
        overlap: &Array2<f64>,
    ) -> crate::error::Result<Vec<Array2<f64>>> {
        let ao_pops = self.orbital_ao_populations(overlap)?;
        let nat = self.n0at.len().max(self.atomic_numbers.len());
        if self.ao_to_atom.len() != overlap.nrows()
            || self.ao_to_atom.iter().any(|&at| at >= nat)
        {
            return Err(crate::error::Error::InvalidInput(
                "ao_to_atom mapping is inconsistent with structure atoms".into(),
            ));
        }
        let mut out = Vec::with_capacity(ao_pops.len());
        for ch in ao_pops {
            let nbands = ch.nrows();
            let mut at_pops = Array2::zeros((nbands, nat));
            for band in 0..nbands {
                for (mu, &at) in self.ao_to_atom.iter().enumerate() {
                    at_pops[[band, at]] += ch[[band, mu]];
                }
            }
            out.push(at_pops);
        }
        Ok(out)
    }

    /// Compute spin-expectation diagnostics ($\langle S^2 \rangle$, ideal $S(S+1)$, and spin contamination
    /// $\Delta\langle S^2 \rangle = \langle S^2 \rangle - S(S+1)$) from the AO density and overlap matrices.
    ///
    /// For restricted states (`nspin == 1`), returns $\langle S^2 \rangle = S(S+1) = 0$ and zero contamination.
    /// For unrestricted states (`nspin == 2`), evaluates
    /// $$\langle S^2 \rangle = S_z(S_z + 1) + N_\beta - \operatorname{Tr}(P^\alpha S P^\beta S)$$
    /// where $N_\sigma = \operatorname{Tr}(P^\sigma S)$ and $S_z = (N_\alpha - N_\beta) / 2$.
    pub fn spin_contamination(
        &self,
        overlap: &Array2<f64>,
    ) -> crate::error::Result<crate::electronic::spin::SpinContamination> {
        let nao = overlap.nrows();
        if overlap.ncols() != nao {
            return Err(crate::error::Error::InvalidInput(
                "overlap matrix must be square".into(),
            ));
        }
        if self.nspin == 1 {
            let p_tot = self.density.first().ok_or_else(|| {
                crate::error::Error::InvalidInput("restricted state is missing density matrix".into())
            })?;
            let n_tot = algebra::spin::restricted_electron_count(p_tot.view(), overlap.view())
                .map_err(|e| crate::error::Error::InvalidInput(e.to_string()))?;
            return atomio::spin::SpinContamination::restricted(n_tot).ok_or_else(|| {
                crate::error::Error::Numerical("non-finite restricted electron count".into())
            });
        }
        if self.nspin != 2 || self.density.len() < 2 {
            return Err(crate::error::Error::InvalidInput(
                "unrestricted spin contamination requires two density channels".into(),
            ));
        }
        let (nalpha, nbeta, _, s_squared) = algebra::spin::unrestricted_spin_expectation(
            self.density[0].view(),
            self.density[1].view(),
            overlap.view(),
        )
        .map_err(|e| crate::error::Error::InvalidInput(e.to_string()))?;
        atomio::spin::SpinContamination::from_populations_and_s2(nalpha, nbeta, s_squared)
            .ok_or_else(|| crate::error::Error::Numerical("non-finite spin expectation".into()))
    }

    /// Flip the local spin polarization on `atoms` in-place to construct a broken-symmetry (BS)
    /// guess from an unrestricted state (such as a converged high-spin state).
    ///
    /// Negates atomic/shell magnetization charges and multipoles (`qat[1]`, `qsh[1]`, `dpat[1]`, `qpat[1]`)
    /// on the selected atoms, swaps their $\alpha$ and $\beta$ diagonal AO density blocks, and updates
    /// `nuhf` and `nel` to match the flipped net spin population.
    pub fn flip_atom_spins(&mut self, atoms: &[usize]) -> crate::error::Result<()> {
        let flip_mask = self.flip_atom_spin_populations(atoms)?;
        let (first, rest) = self.density.split_at_mut(1);
        algebra::spin::swap_flipped_ao_density_blocks(
            &mut first[0],
            &mut rest[0],
            &self.ao_to_atom,
            &flip_mask,
        )
        .map_err(|e| crate::error::Error::InvalidInput(e.to_string()))?;
        Ok(())
    }

    /// Flip only the host-resident atomic/shell magnetization populations (`qat[1]`, `qsh[1]`,
    /// `dpat[1]`, `qpat[1]`, `nuhf`, `nel`) for `atoms`, returning the atom flip mask.
    pub(crate) fn flip_atom_spin_populations(
        &mut self,
        atoms: &[usize],
    ) -> crate::error::Result<Vec<bool>> {
        if self.nspin != 2
            || self.density.len() < 2
            || self.qat.len() < 2
            || self.qsh.len() < 2
        {
            return Err(crate::error::Error::InvalidInput(
                "flip_atom_spins requires an unrestricted (nspin == 2) electronic state".into(),
            ));
        }
        let nat = self.qat[0].len();
        let nao = self.density[0].nrows();
        if self.ao_to_atom.len() != nao || self.shell_to_atom.len() != self.qsh[0].len() {
            return Err(crate::error::Error::InvalidInput(
                "electronic state atom/shell mappings do not match channel dimensions".into(),
            ));
        }
        let flip_mask = algebra::spin::build_atom_flip_mask(nat, atoms)
            .map_err(|e| crate::error::Error::InvalidInput(e.to_string()))?;
        for (atom, &flip) in flip_mask.iter().enumerate() {
            if !flip {
                continue;
            }
            self.qat[1][atom] = -self.qat[1][atom];
            if self.dpat.len() >= 2 && atom < self.dpat[1].ncols() {
                for comp in 0..self.dpat[1].nrows() {
                    self.dpat[1][[comp, atom]] = -self.dpat[1][[comp, atom]];
                }
            }
            if self.qpat.len() >= 2 && atom < self.qpat[1].ncols() {
                for comp in 0..self.qpat[1].nrows() {
                    self.qpat[1][[comp, atom]] = -self.qpat[1][[comp, atom]];
                }
            }
        }
        for (sh, &atom) in self.shell_to_atom.iter().enumerate() {
            if flip_mask.get(atom).copied().unwrap_or(false) {
                self.qsh[1][sh] = -self.qsh[1][sh];
            }
        }
        // Physical net unpaired electrons = sum_A (n_alpha,A - n_beta,A) = -sum_A qat[1][A]
        let net_spin: f64 = -self.qat[1].sum();
        self.nuhf = net_spin.round();
        let [alpha, beta] = Self::alpha_beta_electrons(self.nocc, self.nuhf);
        self.nel = vec![alpha, beta];
        self.clear_derivative_buffers();
        Ok(flip_mask)
    }
}

#[cfg(test)]
mod tests {
    use super::ElectronicState;
    use crate::basis::BasisSet;
    use crate::electronic::integrals::{
        HamiltonianIntegrals, MullikenProjectionCache, SparseIntegralKernelCache,
    };
    use mctc::io::{Element, Structure};
    use nalgebra::Point3;
    use ndarray::{s, Array1, Array2};

    #[test]
    fn complete_orbitals_keeps_occupied_space_and_solves_its_complement() {
        let n = 7;
        let solved = 3;
        let overlap = Array2::from_shape_fn((n, n), |(i, j)| {
            if i == j { 1.0 } else { 0.08 / (1.0 + (i + j) as f64) }
        });
        let fock = Array2::from_shape_fn((n, n), |(i, j)| {
            if i == j { -1.5 + 0.4 * i as f64 } else { 0.05 * ((i * j) as f64).cos() }
        });
        let (exact_energies, exact) =
            crate::scf::solver::solve_generalized_eigenvalue(&fock, &overlap).unwrap();
        // A rotated (non-canonical) occupied block still spans the exact one.
        let (c, s_) = (0.6_f64.cos(), 0.6_f64.sin());
        let mut coeff = Array2::zeros((n, n));
        for row in 0..n {
            coeff[[row, 0]] = c * exact[[row, 0]] + s_ * exact[[row, 1]];
            coeff[[row, 1]] = -s_ * exact[[row, 0]] + c * exact[[row, 1]];
            coeff[[row, 2]] = exact[[row, 2]];
        }
        let mut emo = Array1::zeros(n);
        emo.slice_mut(s![..solved]).assign(&exact_energies.slice(s![..solved]));
        let mut alpha = Array1::zeros(n);
        alpha.slice_mut(s![..solved]).fill(1.0);
        let mut state = ElectronicState {
            nspin: 1,
            coeff: vec![coeff.clone()],
            emo: vec![emo],
            focc: vec![alpha.clone(), alpha],
            ..ElectronicState::default()
        };
        assert!(state.has_unsolved_orbitals());
        assert_eq!(state.solved_orbital_count(0), solved);

        state.complete_orbitals(&[fock.clone()], &overlap).unwrap();

        assert!(!state.has_unsolved_orbitals());
        let completed = &state.coeff[0];
        // The occupied space, and so the density, is unchanged.
        let before = coeff.slice(s![.., ..solved]);
        let after = completed.slice(s![.., ..solved]);
        let projector_change = &before.dot(&before.t()) - &after.dot(&after.t());
        assert!(projector_change.iter().all(|value| value.abs() < 1e-12));
        let metric = completed.t().dot(&overlap).dot(completed);
        let mo_fock = completed.t().dot(&fock).dot(completed);
        for i in 0..n {
            for j in 0..n {
                let identity = if i == j { 1.0 } else { 0.0 };
                assert!((metric[[i, j]] - identity).abs() < 1e-10, "metric {i} {j}");
                let expected = if i == j { state.emo[0][i] } else { 0.0 };
                assert!((mo_fock[[i, j]] - expected).abs() < 1e-10, "MO Fock {i} {j}");
            }
            assert!((state.emo[0][i] - exact_energies[i]).abs() < 1e-10, "energy {i}");
        }
    }

    #[test]
    fn test_wavefunction_new_keeps_xmat_lazy_until_requested() {
        let structure = Structure::new(
            vec![Element::Hydrogen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.4, 0.0, 0.0)],
        )
        .unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();

        let wfn = ElectronicState::new(&basis, &structure).unwrap();

        assert_eq!(wfn.xmat.len(), 1);
        assert_eq!(wfn.xmat[0].dim(), (0, 0));
    }

    #[test]
    fn test_update_energy_weighted_density_materializes_xmat_shape() {
        let structure = Structure::new(
            vec![Element::Hydrogen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.4, 0.0, 0.0)],
        )
        .unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();

        let mut wfn = ElectronicState::new(&basis, &structure).unwrap();
        wfn.initialize_occupation(2, 1);
        assert_eq!(wfn.xmat[0].dim(), (0, 0));

        wfn.update_energy_weighted_density();

        assert_eq!(wfn.xmat[0].dim(), (basis.nao(), basis.nao()));
    }

    #[test]
    fn test_initialize_occupation_reuses_first_channel_storage() {
        let structure = Structure::new(
            vec![Element::Carbon, Element::Oxygen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.2, 0.0, 0.0)],
        )
        .unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();

        let mut wfn = ElectronicState::new(&basis, &structure).unwrap();
        let density_ptr_before = wfn.density[0].as_ptr();
        let coeff_ptr_before = wfn.coeff[0].as_ptr();

        wfn.initialize_occupation(structure.nelectrons(), 2);

        assert_eq!(wfn.density[0].as_ptr(), density_ptr_before);
        assert_eq!(wfn.coeff[0].as_ptr(), coeff_ptr_before);
        assert_eq!(wfn.density.len(), 2);
        assert_eq!(wfn.coeff.len(), 2);
    }

    #[test]
    fn test_copy_from_compatible_preserves_values_without_replacing_shapes() {
        let structure = Structure::new(
            vec![Element::Carbon, Element::Oxygen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.2, 0.0, 0.0)],
        )
        .unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();

        let mut src = ElectronicState::new(&basis, &structure).unwrap();
        src.initialize_occupation(structure.nelectrons(), 2);
        src.kt = 0.02;
        src.nuhf = 2.0;
        src.coeff[0].fill(0.25);
        src.coeff[1].fill(-0.5);
        src.emo[0].fill(-0.3);
        src.emo[1].fill(0.7);
        src.focc[0].fill(0.8);
        src.focc[1].fill(0.2);
        src.qat[0].fill(-0.1);
        src.qat[1].fill(0.1);
        src.qsh[0].fill(0.05);
        src.qsh[1].fill(-0.04);
        src.dpat[0].fill(0.3);
        src.dpat[1].fill(-0.2);
        src.qpat[0].fill(0.7);
        src.qpat[1].fill(-0.6);
        src.ensure_derivative_buffers();
        src.dqatdr[0].fill(0.11);
        src.dqatdL[1].fill(-0.12);
        src.dqshdr[0].fill(0.13);
        src.dqshdL[1].fill(-0.14);
        src.update_density();
        src.update_energy_weighted_density();

        let mut dst = ElectronicState::new(&basis, &structure).unwrap();
        dst.initialize_occupation(structure.nelectrons(), 2);
        let coeff_ptr_before = dst.coeff[0].as_ptr();
        let density_ptr_before = dst.density[0].as_ptr();

        dst.copy_from_compatible(&src);

        assert_eq!(dst.kt, src.kt);
        assert_eq!(dst.nspin, src.nspin);
        assert_eq!(dst.nel, src.nel);
        assert_eq!(dst.coeff, src.coeff);
        assert_eq!(dst.emo, src.emo);
        assert_eq!(dst.focc, src.focc);
        assert_eq!(dst.qat, src.qat);
        assert_eq!(dst.qsh, src.qsh);
        assert_eq!(dst.dpat, src.dpat);
        assert_eq!(dst.qpat, src.qpat);
        assert_eq!(dst.density, src.density);
        assert_eq!(dst.xmat, src.xmat);
        assert_eq!(dst.coeff[0].as_ptr(), coeff_ptr_before);
        assert_eq!(dst.density[0].as_ptr(), density_ptr_before);
    }

    #[test]
    fn test_compute_charges_matches_tblite_uhf_charge_magnetization() {
        let structure = Structure::new(
            vec![Element::Hydrogen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.4, 0.0, 0.0)],
        )
        .unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();
        assert_eq!(
            basis.nsh(),
            2,
            "expected one shell per H atom for this test"
        );

        let mut wfn = ElectronicState::new(&basis, &structure).unwrap();
        wfn.initialize_occupation(2, 2);
        wfn.n0sh = vec![1.0; basis.nsh()];
        wfn.n0at = vec![1.0; structure.natoms];

        let overlap = Array2::eye(basis.nao());
        let ao0 = basis.iao_sh[basis.ish_at[0]];
        let ao1 = basis.iao_sh[basis.ish_at[1]];
        wfn.density[0][[ao0, ao0]] = 0.7;
        wfn.density[0][[ao1, ao1]] = 0.2;
        wfn.density[1][[ao0, ao0]] = 0.1;
        wfn.density[1][[ao1, ao1]] = 0.4;

        wfn.compute_charges(&overlap);

        assert!((wfn.qsh[0][0] - 0.2).abs() < 1.0e-12);
        assert!((wfn.qsh[0][1] - 0.4).abs() < 1.0e-12);
        assert!((wfn.qsh[1][0] + 0.6).abs() < 1.0e-12);
        assert!((wfn.qsh[1][1] - 0.2).abs() < 1.0e-12);

        assert!((wfn.qat[0][0] - 0.2).abs() < 1.0e-12);
        assert!((wfn.qat[0][1] - 0.4).abs() < 1.0e-12);
        assert!((wfn.qat[1][0] + 0.6).abs() < 1.0e-12);
        assert!((wfn.qat[1][1] - 0.2).abs() < 1.0e-12);
    }

    #[test]
    fn test_refresh_mulliken_channels_preserves_rhf_uhf_total_channel_parity() {
        let structure = Structure::new(
            vec![Element::Hydrogen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.4, 0.0, 0.0)],
        )
        .unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();

        let overlap = Array2::from_shape_vec((2, 2), vec![1.0, 10.0, 20.0, 2.0]).unwrap();
        let dipole_integrals = [
            Array2::from_shape_vec((2, 2), vec![1.0, 2.0, 3.0, 4.0]).unwrap(),
            Array2::from_shape_vec((2, 2), vec![5.0, 6.0, 7.0, 8.0]).unwrap(),
            Array2::from_shape_vec((2, 2), vec![9.0, 10.0, 11.0, 12.0]).unwrap(),
        ];
        let quadrupole_integrals = [
            Array2::from_shape_vec((2, 2), vec![1.0, 2.0, 3.0, 4.0]).unwrap(),
            Array2::from_shape_vec((2, 2), vec![5.0, 6.0, 7.0, 8.0]).unwrap(),
            Array2::from_shape_vec((2, 2), vec![9.0, 10.0, 11.0, 12.0]).unwrap(),
            Array2::from_shape_vec((2, 2), vec![13.0, 14.0, 15.0, 16.0]).unwrap(),
            Array2::from_shape_vec((2, 2), vec![17.0, 18.0, 19.0, 20.0]).unwrap(),
            Array2::from_shape_vec((2, 2), vec![21.0, 22.0, 23.0, 24.0]).unwrap(),
        ];

        let mut rhf = ElectronicState::new(&basis, &structure).unwrap();
        rhf.initialize_occupation(2, 1);
        rhf.n0sh = vec![1.0, 2.0];
        rhf.n0at = vec![1.0, 1.0];
        rhf.density[0] = Array2::from_shape_vec((2, 2), vec![1.5, 1.0, 4.5, 6.0]).unwrap();

        let mut uhf = ElectronicState::new(&basis, &structure).unwrap();
        uhf.initialize_occupation(2, 2);
        uhf.n0sh = vec![1.0, 2.0];
        uhf.n0at = vec![1.0, 1.0];
        uhf.density[0] = Array2::from_shape_vec((2, 2), vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        uhf.density[1] = Array2::from_shape_vec((2, 2), vec![0.5, -1.0, 1.5, 2.0]).unwrap();

        rhf.refresh_mulliken_channels(&overlap, &dipole_integrals, &quadrupole_integrals);
        uhf.refresh_mulliken_channels(&overlap, &dipole_integrals, &quadrupole_integrals);

        assert_eq!(rhf.qsh[0], uhf.qsh[0]);
        assert_eq!(rhf.qat[0], uhf.qat[0]);
        assert_eq!(rhf.dpat[0], uhf.dpat[0]);
        assert_eq!(rhf.qpat[0], uhf.qpat[0]);
        assert!(uhf.qat[1].iter().any(|value| value.abs() > 0.0));
    }

    #[test]
    fn test_refresh_mulliken_channels_keeps_charge_refresh_when_multipoles_are_invalid() {
        let structure = Structure::new(
            vec![Element::Hydrogen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.4, 0.0, 0.0)],
        )
        .unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();

        let overlap = Array2::from_shape_vec((2, 2), vec![1.0, 10.0, 20.0, 2.0]).unwrap();
        let invalid_dipole_integrals = [
            Array2::zeros((1, 1)),
            Array2::zeros((1, 1)),
            Array2::zeros((1, 1)),
        ];
        let invalid_quadrupole_integrals = [
            Array2::zeros((1, 1)),
            Array2::zeros((1, 1)),
            Array2::zeros((1, 1)),
            Array2::zeros((1, 1)),
            Array2::zeros((1, 1)),
            Array2::zeros((1, 1)),
        ];

        let mut expected = ElectronicState::new(&basis, &structure).unwrap();
        expected.initialize_occupation(2, 2);
        expected.n0sh = vec![1.0, 2.0];
        expected.n0at = vec![1.0, 1.0];
        expected.density[0] = Array2::from_shape_vec((2, 2), vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        expected.density[1] = Array2::from_shape_vec((2, 2), vec![0.5, -1.0, 1.5, 2.0]).unwrap();

        let mut fused = expected.clone();

        expected.compute_charges(&overlap);
        fused.dpat[0].fill(9.0);
        fused.dpat[1].fill(-9.0);
        fused.qpat[0].fill(7.0);
        fused.qpat[1].fill(-7.0);

        fused.refresh_mulliken_channels(
            &overlap,
            &invalid_dipole_integrals,
            &invalid_quadrupole_integrals,
        );

        assert_eq!(fused.qsh, expected.qsh);
        assert_eq!(fused.qat, expected.qat);
        assert!(fused
            .dpat
            .iter()
            .all(|tensor| tensor.iter().all(|value| value.abs() < 1.0e-12)));
        assert!(fused
            .qpat
            .iter()
            .all(|tensor| tensor.iter().all(|value| value.abs() < 1.0e-12)));
    }

    #[test]
    fn test_refresh_mulliken_channels_keeps_quadrupoles_when_dipoles_are_invalid() {
        let structure = Structure::new(
            vec![Element::Hydrogen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.4, 0.0, 0.0)],
        )
        .unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();

        let overlap = Array2::from_shape_vec((2, 2), vec![1.0, 10.0, 20.0, 2.0]).unwrap();
        let invalid_dipole_integrals = [
            Array2::zeros((1, 1)),
            Array2::zeros((1, 1)),
            Array2::zeros((1, 1)),
        ];
        let quadrupole_integrals = [
            Array2::from_shape_vec((2, 2), vec![1.0, 2.0, 3.0, 4.0]).unwrap(),
            Array2::from_shape_vec((2, 2), vec![5.0, 6.0, 7.0, 8.0]).unwrap(),
            Array2::from_shape_vec((2, 2), vec![9.0, 10.0, 11.0, 12.0]).unwrap(),
            Array2::from_shape_vec((2, 2), vec![13.0, 14.0, 15.0, 16.0]).unwrap(),
            Array2::from_shape_vec((2, 2), vec![17.0, 18.0, 19.0, 20.0]).unwrap(),
            Array2::from_shape_vec((2, 2), vec![21.0, 22.0, 23.0, 24.0]).unwrap(),
        ];

        let mut expected = ElectronicState::new(&basis, &structure).unwrap();
        expected.initialize_occupation(2, 2);
        expected.n0sh = vec![1.0, 2.0];
        expected.n0at = vec![1.0, 1.0];
        expected.density[0] = Array2::from_shape_vec((2, 2), vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        expected.density[1] = Array2::from_shape_vec((2, 2), vec![0.5, -1.0, 1.5, 2.0]).unwrap();

        let mut fused = expected.clone();

        fused.refresh_mulliken_channels(&overlap, &invalid_dipole_integrals, &quadrupole_integrals);

        assert_eq!(fused.qsh[0], Array1::from_vec(vec![-20.5, -55.0]));
        assert_eq!(fused.qsh[1], Array1::from_vec(vec![-60.5, -19.0]));
        assert_eq!(fused.qat[0], Array1::from_vec(vec![-20.5, -55.0]));
        assert_eq!(fused.qat[1], Array1::from_vec(vec![-60.5, -19.0]));
        assert_eq!(
            fused.qpat[0],
            Array2::from_shape_vec(
                (6, 2),
                vec![
                    -15.0, -26.0, -39.0, -54.0, -87.0, -110.0, -63.0, -82.0, -111.0, -138.0,
                    -135.0, -166.0,
                ],
            )
            .unwrap()
        );
        assert_eq!(
            fused.qpat[1],
            Array2::from_shape_vec(
                (6, 2),
                vec![
                    -5.0, -14.0, -13.0, -34.0, -29.0, -74.0, -21.0, -54.0, -37.0, -94.0, -45.0,
                    -114.0,
                ],
            )
            .unwrap()
        );
        assert!(fused
            .dpat
            .iter()
            .all(|tensor| tensor.iter().all(|value| value.abs() < 1.0e-12)));
    }

    #[test]
    fn test_sparse_refresh_mulliken_channels_matches_dense_refresh() {
        let structure = Structure::new(
            vec![Element::Hydrogen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.4, 0.0, 0.0)],
        )
        .unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();

        let overlap = Array2::from_shape_vec((2, 2), vec![1.0, 10.0, 20.0, 2.0]).unwrap();
        let dipole_integrals = [
            Array2::from_shape_vec((2, 2), vec![1.0, 2.0, 3.0, 4.0]).unwrap(),
            Array2::from_shape_vec((2, 2), vec![5.0, 6.0, 7.0, 8.0]).unwrap(),
            Array2::from_shape_vec((2, 2), vec![9.0, 10.0, 11.0, 12.0]).unwrap(),
        ];
        let quadrupole_integrals = [
            Array2::from_shape_vec((2, 2), vec![1.0, 2.0, 3.0, 4.0]).unwrap(),
            Array2::from_shape_vec((2, 2), vec![5.0, 6.0, 7.0, 8.0]).unwrap(),
            Array2::from_shape_vec((2, 2), vec![9.0, 10.0, 11.0, 12.0]).unwrap(),
            Array2::from_shape_vec((2, 2), vec![13.0, 14.0, 15.0, 16.0]).unwrap(),
            Array2::from_shape_vec((2, 2), vec![17.0, 18.0, 19.0, 20.0]).unwrap(),
            Array2::from_shape_vec((2, 2), vec![21.0, 22.0, 23.0, 24.0]).unwrap(),
        ];
        let integrals = HamiltonianIntegrals::from_dense(
            &basis,
            overlap.clone(),
            dipole_integrals.clone(),
            quadrupole_integrals.clone(),
        );

        let mut dense = ElectronicState::new(&basis, &structure).unwrap();
        dense.initialize_occupation(2, 2);
        dense.n0sh = vec![1.0, 2.0];
        dense.n0at = vec![1.0, 1.0];
        dense.density[0] = Array2::from_shape_vec((2, 2), vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        dense.density[1] = Array2::from_shape_vec((2, 2), vec![0.5, -1.0, 1.5, 2.0]).unwrap();

        let mut sparse = dense.clone();

        dense.refresh_mulliken_channels(&overlap, &dipole_integrals, &quadrupole_integrals);
        sparse.refresh_mulliken_channels_from_integrals(&integrals);

        assert_eq!(dense.qsh, sparse.qsh);
        assert_eq!(dense.qat, sparse.qat);
        assert_eq!(dense.dpat, sparse.dpat);
        assert_eq!(dense.qpat, sparse.qpat);
    }

    #[test]
    fn test_refresh_mulliken_atomic_multipoles_from_integrals_preserves_charge_channels() {
        let structure = Structure::new(
            vec![Element::Hydrogen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.4, 0.0, 0.0)],
        )
        .unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();

        let overlap = Array2::from_shape_vec((2, 2), vec![1.0, 10.0, 20.0, 2.0]).unwrap();
        let dipole_integrals = [
            Array2::from_shape_vec((2, 2), vec![1.0, 2.0, 3.0, 4.0]).unwrap(),
            Array2::from_shape_vec((2, 2), vec![5.0, 6.0, 7.0, 8.0]).unwrap(),
            Array2::from_shape_vec((2, 2), vec![9.0, 10.0, 11.0, 12.0]).unwrap(),
        ];
        let quadrupole_integrals = [
            Array2::from_shape_vec((2, 2), vec![1.0, 2.0, 3.0, 4.0]).unwrap(),
            Array2::from_shape_vec((2, 2), vec![5.0, 6.0, 7.0, 8.0]).unwrap(),
            Array2::from_shape_vec((2, 2), vec![9.0, 10.0, 11.0, 12.0]).unwrap(),
            Array2::from_shape_vec((2, 2), vec![13.0, 14.0, 15.0, 16.0]).unwrap(),
            Array2::from_shape_vec((2, 2), vec![17.0, 18.0, 19.0, 20.0]).unwrap(),
            Array2::from_shape_vec((2, 2), vec![21.0, 22.0, 23.0, 24.0]).unwrap(),
        ];
        let integrals = HamiltonianIntegrals::from_dense(
            &basis,
            overlap.clone(),
            dipole_integrals.clone(),
            quadrupole_integrals.clone(),
        );

        let mut expected = ElectronicState::new(&basis, &structure).unwrap();
        expected.initialize_occupation(2, 2);
        expected.n0sh = vec![1.0, 2.0];
        expected.n0at = vec![1.0, 1.0];
        expected.density[0] = Array2::from_shape_vec((2, 2), vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        expected.density[1] = Array2::from_shape_vec((2, 2), vec![0.5, -1.0, 1.5, 2.0]).unwrap();

        let mut density_evaluation = expected.clone();
        density_evaluation.qsh[0] = Array1::from_vec(vec![0.25, -0.40]);
        density_evaluation.qsh[1] = Array1::from_vec(vec![0.05, 0.15]);
        density_evaluation.qat[0] = Array1::from_vec(vec![0.25, -0.40]);
        density_evaluation.qat[1] = Array1::from_vec(vec![0.05, 0.15]);
        let live_qsh = density_evaluation.qsh.clone();
        let live_qat = density_evaluation.qat.clone();

        expected.refresh_mulliken_channels(&overlap, &dipole_integrals, &quadrupole_integrals);
        density_evaluation.refresh_mulliken_atomic_multipoles_from_integrals(&integrals);

        assert_eq!(density_evaluation.qsh, live_qsh);
        assert_eq!(density_evaluation.qat, live_qat);
        assert_eq!(density_evaluation.dpat, expected.dpat);
        assert_eq!(density_evaluation.qpat, expected.qpat);
    }

    #[test]
    fn test_sparse_refresh_mulliken_channels_keeps_atom_only_fallback_without_shell_mapping() {
        let structure = Structure::new(
            vec![Element::Hydrogen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.4, 0.0, 0.0)],
        )
        .unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();

        let overlap = Array2::from_shape_vec((2, 2), vec![1.0, 0.1, 0.1, 1.0]).unwrap();
        let dipole_integrals = [
            Array2::from_shape_vec((2, 2), vec![1.0, 2.0, 3.0, 4.0]).unwrap(),
            Array2::from_shape_vec((2, 2), vec![0.5, 1.5, 2.5, 3.5]).unwrap(),
            Array2::from_shape_vec((2, 2), vec![0.25, 1.25, 2.25, 3.25]).unwrap(),
        ];
        let quadrupole_integrals = [
            Array2::from_shape_vec((2, 2), vec![1.0, 2.0, 3.0, 4.0]).unwrap(),
            Array2::from_shape_vec((2, 2), vec![5.0, 6.0, 7.0, 8.0]).unwrap(),
            Array2::from_shape_vec((2, 2), vec![9.0, 10.0, 11.0, 12.0]).unwrap(),
            Array2::from_shape_vec((2, 2), vec![13.0, 14.0, 15.0, 16.0]).unwrap(),
            Array2::from_shape_vec((2, 2), vec![17.0, 18.0, 19.0, 20.0]).unwrap(),
            Array2::from_shape_vec((2, 2), vec![21.0, 22.0, 23.0, 24.0]).unwrap(),
        ];
        let integrals = HamiltonianIntegrals::from_dense(
            &basis,
            overlap.clone(),
            dipole_integrals.clone(),
            quadrupole_integrals.clone(),
        );

        let mut dense = ElectronicState::new(&basis, &structure).unwrap();
        dense.initialize_occupation(2, 2);
        dense.n0sh = vec![1.0, 2.0];
        dense.n0at = vec![1.0, 1.0];
        dense.density[0] = Array2::from_shape_vec((2, 2), vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        dense.density[1] = Array2::from_shape_vec((2, 2), vec![0.5, -1.0, 1.5, 2.0]).unwrap();

        let mut sparse = dense.clone();
        dense.ao_to_shell.truncate(1);
        sparse.ao_to_shell.truncate(1);

        dense.refresh_mulliken_channels(&overlap, &dipole_integrals, &quadrupole_integrals);
        sparse.refresh_mulliken_channels_from_integrals(&integrals);

        assert_eq!(dense.dpat, sparse.dpat);
        assert_eq!(dense.qpat, sparse.qpat);
    }

    #[test]
    fn test_sparse_refresh_mulliken_channels_cached_matches_uncached() {
        let structure = Structure::new(
            vec![Element::Hydrogen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.4, 0.0, 0.0)],
        )
        .unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();

        let overlap = Array2::from_shape_vec((2, 2), vec![1.0, 10.0, 20.0, 2.0]).unwrap();
        let dipole_integrals = [
            Array2::from_shape_vec((2, 2), vec![1.0, 2.0, 3.0, 4.0]).unwrap(),
            Array2::from_shape_vec((2, 2), vec![5.0, 6.0, 7.0, 8.0]).unwrap(),
            Array2::from_shape_vec((2, 2), vec![9.0, 10.0, 11.0, 12.0]).unwrap(),
        ];
        let quadrupole_integrals = [
            Array2::from_shape_vec((2, 2), vec![1.0, 2.0, 3.0, 4.0]).unwrap(),
            Array2::from_shape_vec((2, 2), vec![5.0, 6.0, 7.0, 8.0]).unwrap(),
            Array2::from_shape_vec((2, 2), vec![9.0, 10.0, 11.0, 12.0]).unwrap(),
            Array2::from_shape_vec((2, 2), vec![13.0, 14.0, 15.0, 16.0]).unwrap(),
            Array2::from_shape_vec((2, 2), vec![17.0, 18.0, 19.0, 20.0]).unwrap(),
            Array2::from_shape_vec((2, 2), vec![21.0, 22.0, 23.0, 24.0]).unwrap(),
        ];
        let integrals = HamiltonianIntegrals::from_dense(
            &basis,
            overlap.clone(),
            dipole_integrals.clone(),
            quadrupole_integrals.clone(),
        );
        let cache = SparseIntegralKernelCache::from_integrals(&integrals);

        let mut uncached = ElectronicState::new(&basis, &structure).unwrap();
        uncached.initialize_occupation(2, 2);
        uncached.n0sh = vec![1.0, 2.0];
        uncached.n0at = vec![1.0, 1.0];
        uncached.density[0] = Array2::from_shape_vec((2, 2), vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        uncached.density[1] = Array2::from_shape_vec((2, 2), vec![0.5, -1.0, 1.5, 2.0]).unwrap();

        let mut cached = uncached.clone();
        uncached.refresh_mulliken_channels_from_integrals(&integrals);
        cached.refresh_mulliken_channels_from_integrals_cached(&integrals, &cache);

        assert_eq!(uncached.qsh, cached.qsh);
        assert_eq!(uncached.qat, cached.qat);
        assert_eq!(uncached.dpat, cached.dpat);
        assert_eq!(uncached.qpat, cached.qpat);
    }

    #[test]
    fn test_sparse_refresh_mulliken_channels_precomputed_keeps_atom_only_fallback() {
        let structure = Structure::new(
            vec![Element::Hydrogen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.4, 0.0, 0.0)],
        )
        .unwrap();
        let basis = BasisSet::new_gfn2(&structure).unwrap();

        let overlap = Array2::from_shape_vec((2, 2), vec![1.0, 0.1, 0.1, 1.0]).unwrap();
        let dipole_integrals = [
            Array2::from_shape_vec((2, 2), vec![1.0, 2.0, 3.0, 4.0]).unwrap(),
            Array2::from_shape_vec((2, 2), vec![0.5, 1.5, 2.5, 3.5]).unwrap(),
            Array2::from_shape_vec((2, 2), vec![0.25, 1.25, 2.25, 3.25]).unwrap(),
        ];
        let quadrupole_integrals = [
            Array2::from_shape_vec((2, 2), vec![1.0, 2.0, 3.0, 4.0]).unwrap(),
            Array2::from_shape_vec((2, 2), vec![5.0, 6.0, 7.0, 8.0]).unwrap(),
            Array2::from_shape_vec((2, 2), vec![9.0, 10.0, 11.0, 12.0]).unwrap(),
            Array2::from_shape_vec((2, 2), vec![13.0, 14.0, 15.0, 16.0]).unwrap(),
            Array2::from_shape_vec((2, 2), vec![17.0, 18.0, 19.0, 20.0]).unwrap(),
            Array2::from_shape_vec((2, 2), vec![21.0, 22.0, 23.0, 24.0]).unwrap(),
        ];
        let integrals = HamiltonianIntegrals::from_dense(
            &basis,
            overlap.clone(),
            dipole_integrals.clone(),
            quadrupole_integrals.clone(),
        );
        let sparse_cache = SparseIntegralKernelCache::from_integrals(&integrals);

        let mut baseline = ElectronicState::new(&basis, &structure).unwrap();
        baseline.initialize_occupation(2, 2);
        baseline.n0sh = vec![1.0, 2.0];
        baseline.n0at = vec![1.0, 1.0];
        baseline.density[0] = Array2::from_shape_vec((2, 2), vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        baseline.density[1] = Array2::from_shape_vec((2, 2), vec![0.5, -1.0, 1.5, 2.0]).unwrap();

        let mut precomputed = baseline.clone();
        baseline.ao_to_shell.truncate(1);
        precomputed.ao_to_shell.truncate(1);
        let projection_cache = MullikenProjectionCache::from_layout(
            &precomputed.ao_to_shell,
            &precomputed.ao_to_atom,
            precomputed.qsh[0].len(),
            precomputed.dpat[0].ncols(),
            precomputed.qpat[0].ncols(),
            precomputed.density[0].nrows(),
        );

        baseline.refresh_mulliken_channels_from_integrals(&integrals);
        precomputed.refresh_mulliken_channels_from_integrals_precomputed(
            &integrals,
            &sparse_cache,
            &projection_cache,
        );

        assert_eq!(baseline.dpat, precomputed.dpat);
        assert_eq!(baseline.qpat, precomputed.qpat);
    }

    #[test]
    fn test_reconstruct_hamiltonian_and_orbital_populations() {
        use crate::xtb::gfn2::Gfn2;
        use crate::xtb::singlepoint::ScfOptions;

        let structure = Structure::new(
            vec![Element::Oxygen, Element::Hydrogen, Element::Hydrogen],
            vec![
                Point3::new(0.0, 0.0, 0.22),
                Point3::new(0.0, 1.43, -0.89),
                Point3::new(0.0, -1.43, -0.89),
            ],
        )
        .unwrap();
        let mut calc = Gfn2::default().prepare(structure).unwrap();
        calc.energy(&ScfOptions::default()).unwrap();
        let overlap = calc.overlap().unwrap();
        let state = calc.state().unwrap();

        let h_list = state.reconstruct_hamiltonian(&overlap).unwrap();
        assert_eq!(h_list.len(), 1);
        let h = &h_list[0];
        let c = &state.coeff[0];
        let eps = &state.emo[0];
        let hc = h.dot(c);
        let sc = overlap.dot(c);
        for band in 0..c.ncols() {
            for mu in 0..c.nrows() {
                assert!((hc[[mu, band]] - sc[[mu, band]] * eps[band]).abs() <= 1.0e-11);
            }
        }

        let ao_pops = state.orbital_ao_populations(&overlap).unwrap();
        let sh_pops = state.orbital_shell_populations(&overlap).unwrap();
        let at_pops = state.orbital_atom_populations(&overlap).unwrap();
        for band in 0..c.ncols() {
            let ao_sum: f64 = ao_pops[0].row(band).sum();
            let sh_sum: f64 = sh_pops[0].row(band).sum();
            let at_sum: f64 = at_pops[0].row(band).sum();
            assert!((ao_sum - 1.0).abs() <= 1.0e-12);
            assert!((sh_sum - 1.0).abs() <= 1.0e-12);
            assert!((at_sum - 1.0).abs() <= 1.0e-12);
        }

        let occ = state.logical_occupation(0).unwrap();
        for atom in 0..calc.structure().natoms {
            let pop_atom: f64 = (0..c.ncols())
                .map(|band| occ[band] * at_pops[0][[band, atom]])
                .sum();
            let expected_charge = state.n0at[atom] - pop_atom;
            assert!((expected_charge - state.qat[0][atom]).abs() <= 1.0e-11);
        }
    }
}
