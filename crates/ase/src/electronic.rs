use crate::{Atoms, Error, Result};
use mctc::env::Real;
use ndarray::{linalg::general_mat_mul, s, Array2, Array3, ArrayView1};
use tblite::wavefunction::Wavefunction;

pub const HARTREE_TO_EV: Real = 27.211_386_245_988;

const OCCUPATION_TOLERANCE: Real = 1.0e-12;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DosBroadening {
    Gaussian,
    Lorentzian,
}

#[derive(Debug, Clone, PartialEq)]
pub struct OrbitalState {
    pub spin: usize,
    pub kpoint: usize,
    pub band: usize,
    pub energy_ev: Real,
    pub occupation: Option<Real>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct FrontierOrbitals {
    pub homo: Option<OrbitalState>,
    pub lumo: Option<OrbitalState>,
    pub gap_ev: Option<Real>,
    pub fermi_level_ev: Real,
    pub electron_count: Option<Real>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct EigenvalueSpectrum {
    // Shape is (spin, kpoint, band). TbCalculator currently fills one Gamma
    // k-point; the kpoint axis is kept so the API can accept real k-mesh data
    // once the periodic band backend is available.
    eigenvalues_ev: Array3<Real>,
    occupations: Option<Array3<Real>>,
    kpoint_weights: Vec<Real>,
    fermi_level_ev: Real,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ElectronicDos {
    energies_ev: Vec<Real>,
    spin_dos: Vec<Vec<Real>>,
    total_dos: Vec<Real>,
    integrated_total_dos: Vec<Real>,
    broadening: DosBroadening,
    width_ev: Real,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProjectionLabel {
    Atom(usize),
    Shell(usize),
}

#[derive(Debug, Clone, PartialEq)]
pub struct ProjectedDosSeries {
    pub label: ProjectionLabel,
    pub dos: Vec<Real>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ProjectedDos {
    energies_ev: Vec<Real>,
    total_dos: Vec<Real>,
    series: Vec<ProjectedDosSeries>,
    broadening: DosBroadening,
    width_ev: Real,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AtomPairDosLabel {
    pub atom_a: usize,
    pub atom_b: usize,
}

#[derive(Debug, Clone, PartialEq)]
pub struct OverlapPopulationDosSeries {
    pub label: AtomPairDosLabel,
    pub dos: Vec<Real>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct OverlapPopulationDos {
    energies_ev: Vec<Real>,
    total_opdos: Vec<Real>,
    series: Vec<OverlapPopulationDosSeries>,
    broadening: DosBroadening,
    width_ev: Real,
    gamma_only: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct HamiltonianProjections {
    // Shape is (spin, band, atom). Values are in Hartree.
    atom_values_hartree: Array3<Real>,
}

pub trait ElectronicStructureCalculator {
    fn eigenvalue_spectrum<'a>(&'a mut self, atoms: &Atoms) -> Result<&'a EigenvalueSpectrum>;

    fn get_overlap_matrix<'a>(&'a mut self, atoms: &Atoms) -> Result<&'a Array2<Real>>;

    fn get_hamiltonian_matrices<'a>(&'a mut self, atoms: &Atoms) -> Result<&'a [Array2<Real>]>;

    fn get_hamiltonian_projections(&mut self, atoms: &Atoms) -> Result<HamiltonianProjections>;

    fn get_eigenvalue_spectrum(&mut self, atoms: &Atoms) -> Result<EigenvalueSpectrum> {
        Ok(self.eigenvalue_spectrum(atoms)?.clone())
    }

    fn get_eigenvalues_view<'a>(
        &'a mut self,
        atoms: &Atoms,
        kpoint: usize,
        spin: usize,
    ) -> Result<ArrayView1<'a, Real>> {
        self.eigenvalue_spectrum(atoms)?
            .get_eigenvalues(kpoint, spin)
    }

    fn get_eigenvalues(&mut self, atoms: &Atoms, kpoint: usize, spin: usize) -> Result<Vec<Real>> {
        Ok(self
            .eigenvalue_spectrum(atoms)?
            .get_eigenvalues(kpoint, spin)?
            .to_vec())
    }

    fn get_occupation_numbers(
        &mut self,
        atoms: &Atoms,
        kpoint: usize,
        spin: usize,
    ) -> Result<Vec<Real>> {
        Ok(self
            .eigenvalue_spectrum(atoms)?
            .get_occupation_numbers(kpoint, spin)?
            .to_vec())
    }

    fn get_occupation_numbers_view<'a>(
        &'a mut self,
        atoms: &Atoms,
        kpoint: usize,
        spin: usize,
    ) -> Result<ArrayView1<'a, Real>> {
        self.eigenvalue_spectrum(atoms)?
            .get_occupation_numbers(kpoint, spin)
    }

    fn get_fermi_level(&mut self, atoms: &Atoms) -> Result<Real> {
        Ok(self.eigenvalue_spectrum(atoms)?.get_fermi_level())
    }

    fn get_k_point_weights(&mut self, atoms: &Atoms) -> Result<Vec<Real>> {
        Ok(self.eigenvalue_spectrum(atoms)?.k_point_weights().to_vec())
    }

    fn get_k_point_weights_view<'a>(&'a mut self, atoms: &Atoms) -> Result<&'a [Real]> {
        Ok(self.eigenvalue_spectrum(atoms)?.k_point_weights())
    }

    fn get_number_of_spins(&mut self, atoms: &Atoms) -> Result<usize> {
        Ok(self.eigenvalue_spectrum(atoms)?.get_number_of_spins())
    }

    fn get_electronic_dos(
        &mut self,
        atoms: &Atoms,
        width_ev: Real,
        window_ev: Option<(Real, Real)>,
        npts: usize,
    ) -> Result<ElectronicDos> {
        ElectronicDos::gaussian(self.eigenvalue_spectrum(atoms)?, width_ev, window_ev, npts)
    }
}

impl EigenvalueSpectrum {
    pub fn new(
        eigenvalues_ev: Vec<Vec<Vec<Real>>>,
        occupations: Option<Vec<Vec<Vec<Real>>>>,
        kpoint_weights: Vec<Real>,
        fermi_level_ev: Option<Real>,
    ) -> Result<Self> {
        let eigenvalues_ev = array3_from_nested(eigenvalues_ev, "eigenvalues")?;
        let occupations = occupations
            .map(|values| array3_from_nested(values, "occupations"))
            .transpose()?;
        Self::from_arrays(eigenvalues_ev, occupations, kpoint_weights, fermi_level_ev)
    }

    pub fn from_arrays(
        eigenvalues_ev: Array3<Real>,
        occupations: Option<Array3<Real>>,
        kpoint_weights: Vec<Real>,
        fermi_level_ev: Option<Real>,
    ) -> Result<Self> {
        validate_eigenvalue_shape(&eigenvalues_ev, occupations.as_ref(), &kpoint_weights)?;
        let fermi_level_ev = fermi_level_ev
            .or_else(|| estimate_fermi_level_ev(&eigenvalues_ev, occupations.as_ref()))
            .unwrap_or(0.0);
        Ok(Self {
            eigenvalues_ev,
            occupations,
            kpoint_weights,
            fermi_level_ev,
        })
    }

    pub fn from_wavefunction(wfn: &Wavefunction) -> Result<Self> {
        if wfn.emo.is_empty() {
            return Err(Error::MissingProperty(
                "wavefunction eigenvalues".to_string(),
            ));
        }
        let nspins = wfn.emo.len();
        let nbands = wfn.emo[0].len();
        if nbands == 0 {
            return Err(Error::MissingProperty(
                "wavefunction eigenvalues".to_string(),
            ));
        }

        let mut eigenvalues = Vec::with_capacity(nspins * nbands);
        for (spin, values) in wfn.emo.iter().enumerate() {
            if values.len() != nbands {
                return Err(Error::InvalidInput(format!(
                    "wavefunction spin {spin} has {} eigenvalues, expected {nbands}",
                    values.len()
                )));
            }
            eigenvalues.extend(values.iter().map(|value| value * HARTREE_TO_EV));
        }
        let eigenvalues_ev =
            Array3::from_shape_vec((nspins, 1, nbands), eigenvalues).map_err(|err| {
                Error::InvalidInput(format!("failed to build eigenvalue array: {err}"))
            })?;

        let occupations = if wfn.focc.len() >= nspins
            && wfn.focc.iter().take(nspins).all(|occ| occ.len() == nbands)
        {
            let mut values = Vec::with_capacity(nspins * nbands);
            for spin in 0..nspins {
                values.extend(wfn.focc[spin].iter().copied());
            }
            Some(
                Array3::from_shape_vec((nspins, 1, nbands), values).map_err(|err| {
                    Error::InvalidInput(format!("failed to build occupation array: {err}"))
                })?,
            )
        } else {
            None
        };

        Self::from_arrays(eigenvalues_ev, occupations, vec![1.0], None)
    }

    pub fn eigenvalues_ev(&self) -> &Array3<Real> {
        &self.eigenvalues_ev
    }

    pub fn occupations(&self) -> Option<&Array3<Real>> {
        self.occupations.as_ref()
    }

    pub fn k_point_weights(&self) -> &[Real] {
        &self.kpoint_weights
    }

    pub fn is_gamma_only(&self) -> bool {
        self.get_number_of_kpoints() == 1
    }

    pub fn get_number_of_spins(&self) -> usize {
        self.eigenvalues_ev.shape()[0]
    }

    pub fn get_number_of_kpoints(&self) -> usize {
        self.eigenvalues_ev.shape()[1]
    }

    pub fn get_number_of_bands(&self) -> usize {
        self.eigenvalues_ev.shape()[2]
    }

    pub fn get_fermi_level(&self) -> Real {
        self.fermi_level_ev
    }

    pub fn get_eigenvalues(&self, kpoint: usize, spin: usize) -> Result<ArrayView1<'_, Real>> {
        if spin >= self.get_number_of_spins() || kpoint >= self.get_number_of_kpoints() {
            return Err(Error::InvalidInput(format!(
                "eigenvalue indices out of bounds: spin={spin}, kpoint={kpoint}"
            )));
        }
        Ok(self.eigenvalues_ev.slice(s![spin, kpoint, ..]))
    }

    pub fn get_occupation_numbers(
        &self,
        kpoint: usize,
        spin: usize,
    ) -> Result<ArrayView1<'_, Real>> {
        let occupations = self
            .occupations
            .as_ref()
            .ok_or_else(|| Error::MissingProperty("occupation numbers".to_string()))?;
        if spin >= self.get_number_of_spins() || kpoint >= self.get_number_of_kpoints() {
            return Err(Error::InvalidInput(format!(
                "occupation indices out of bounds: spin={spin}, kpoint={kpoint}"
            )));
        }
        Ok(occupations.slice(s![spin, kpoint, ..]))
    }

    pub fn electron_count(&self) -> Result<Real> {
        let occupations = self
            .occupations
            .as_ref()
            .ok_or_else(|| Error::MissingProperty("occupation numbers".to_string()))?;
        let mut count = 0.0;
        for ((_, kpoint, _), occupation) in occupations.indexed_iter() {
            count += self.kpoint_weights[kpoint] * *occupation;
        }
        Ok(count)
    }

    pub fn check_electron_count(&self, expected: Real, tolerance: Real) -> Result<()> {
        let actual = self.electron_count()?;
        if (actual - expected).abs() <= tolerance {
            Ok(())
        } else {
            Err(Error::InvalidInput(format!(
                "electron count mismatch: got {actual:.12}, expected {expected:.12}, tolerance {tolerance:.3e}"
            )))
        }
    }

    pub fn frontier(&self) -> Result<FrontierOrbitals> {
        let (homo, lumo) = find_frontier(
            &self.eigenvalues_ev,
            self.occupations.as_ref(),
            self.fermi_level_ev,
        );
        let gap_ev = homo
            .as_ref()
            .zip(lumo.as_ref())
            .map(|(homo, lumo)| (lumo.energy_ev - homo.energy_ev).max(0.0));
        Ok(FrontierOrbitals {
            homo,
            lumo,
            gap_ev,
            fermi_level_ev: self.fermi_level_ev,
            electron_count: self.electron_count().ok(),
        })
    }
}

impl HamiltonianProjections {
    pub fn from_wavefunction_atoms(
        wfn: &Wavefunction,
        hamiltonians: &[Array2<Real>],
    ) -> Result<Self> {
        let nspins = wfn.nspin;
        if nspins == 0 {
            return Err(Error::MissingProperty(
                "wavefunction spin channels".to_string(),
            ));
        }
        if hamiltonians.len() != nspins {
            return Err(Error::InvalidInput(format!(
                "Hamiltonian spin channel count {} does not match wavefunction nspin {nspins}",
                hamiltonians.len()
            )));
        }
        if wfn.coeff.len() < nspins || wfn.emo.len() < nspins {
            return Err(Error::MissingProperty(
                "wavefunction coefficients or energies".to_string(),
            ));
        }
        let nao = wfn.ao_to_atom.len();
        let natoms = wfn
            .ao_to_atom
            .iter()
            .copied()
            .max()
            .map(|value| value + 1)
            .ok_or_else(|| Error::MissingProperty("AO-to-atom map".to_string()))?;
        let nbands = wfn
            .emo
            .first()
            .map(|values| values.len())
            .filter(|len| *len > 0)
            .ok_or_else(|| Error::MissingProperty("wavefunction eigenvalues".to_string()))?;
        let mut atom_values_hartree = Array3::zeros((nspins, nbands, natoms));
        let mut band_values = vec![0.0; natoms];

        for spin in 0..nspins {
            let coeff = &wfn.coeff[spin];
            let hamiltonian = &hamiltonians[spin];
            if wfn.emo[spin].len() != nbands {
                return Err(Error::InvalidInput(format!(
                    "wavefunction spin {spin} has {} bands, expected {nbands}",
                    wfn.emo[spin].len()
                )));
            }
            if coeff.nrows() != nao || coeff.ncols() != nbands {
                return Err(Error::InvalidInput(format!(
                    "coefficient shape mismatch for spin {spin}: got ({}, {}), expected ({nao}, {nbands})",
                    coeff.nrows(),
                    coeff.ncols()
                )));
            }
            if hamiltonian.dim() != (nao, nao) {
                return Err(Error::InvalidInput(format!(
                    "Hamiltonian shape mismatch for spin {spin}: got {:?}, expected ({nao}, {nao})",
                    hamiltonian.dim()
                )));
            }

            for band in 0..nbands {
                band_values.fill(0.0);
                for mu in 0..nao {
                    let atom_mu = wfn.ao_to_atom[mu];
                    let coeff_mu = coeff[[mu, band]];
                    if coeff_mu == 0.0 {
                        continue;
                    }
                    for nu in 0..nao {
                        let contribution = coeff_mu * hamiltonian[[mu, nu]] * coeff[[nu, band]];
                        if contribution == 0.0 {
                            continue;
                        }
                        let atom_nu = wfn.ao_to_atom[nu];
                        if atom_mu == atom_nu {
                            band_values[atom_mu] += contribution;
                        } else {
                            let half = 0.5 * contribution;
                            band_values[atom_mu] += half;
                            band_values[atom_nu] += half;
                        }
                    }
                }
                for atom in 0..natoms {
                    atom_values_hartree[[spin, band, atom]] = band_values[atom];
                }
            }
        }

        Ok(Self {
            atom_values_hartree,
        })
    }

    pub fn atom_values_hartree(&self) -> &Array3<Real> {
        &self.atom_values_hartree
    }

    pub fn get_atom_projection(&self, spin: usize, band: usize) -> Result<ArrayView1<'_, Real>> {
        if spin >= self.nspins() || band >= self.nbands() {
            return Err(Error::InvalidInput(format!(
                "Hamiltonian projection indices out of bounds: spin={spin}, band={band}"
            )));
        }
        Ok(self.atom_values_hartree.slice(s![spin, band, ..]))
    }

    pub fn nspins(&self) -> usize {
        self.atom_values_hartree.shape()[0]
    }

    pub fn nbands(&self) -> usize {
        self.atom_values_hartree.shape()[1]
    }

    pub fn natoms(&self) -> usize {
        self.atom_values_hartree.shape()[2]
    }
}

impl ElectronicDos {
    pub fn gaussian(
        spectrum: &EigenvalueSpectrum,
        width_ev: Real,
        window_ev: Option<(Real, Real)>,
        npts: usize,
    ) -> Result<Self> {
        Self::sample(spectrum, DosBroadening::Gaussian, width_ev, window_ev, npts)
    }

    pub fn lorentzian(
        spectrum: &EigenvalueSpectrum,
        width_ev: Real,
        window_ev: Option<(Real, Real)>,
        npts: usize,
    ) -> Result<Self> {
        Self::sample(
            spectrum,
            DosBroadening::Lorentzian,
            width_ev,
            window_ev,
            npts,
        )
    }

    pub fn sample(
        spectrum: &EigenvalueSpectrum,
        broadening: DosBroadening,
        width_ev: Real,
        window_ev: Option<(Real, Real)>,
        npts: usize,
    ) -> Result<Self> {
        let energies_ev = dos_grid(spectrum, width_ev, window_ev, npts)?;
        let mut spin_dos = vec![vec![0.0; energies_ev.len()]; spectrum.get_number_of_spins()];
        for ((spin, kpoint, _), &energy_ev) in spectrum.eigenvalues_ev.indexed_iter() {
            let kweight = spectrum.kpoint_weights[kpoint];
            let relative_ev = energy_ev - spectrum.fermi_level_ev;
            for (grid_index, &grid_ev) in energies_ev.iter().enumerate() {
                spin_dos[spin][grid_index] +=
                    kweight * broaden(broadening, grid_ev, relative_ev, width_ev);
            }
        }
        let total_dos = total_from_spin_dos(&spin_dos);
        let integrated_total_dos = integrate_trapezoid(&energies_ev, &total_dos);
        Ok(Self {
            energies_ev,
            spin_dos,
            total_dos,
            integrated_total_dos,
            broadening,
            width_ev,
        })
    }

    pub fn energies_ev(&self) -> &[Real] {
        &self.energies_ev
    }

    pub fn spin_dos(&self, spin: usize) -> Result<&[Real]> {
        self.spin_dos
            .get(spin)
            .map(Vec::as_slice)
            .ok_or_else(|| Error::InvalidInput(format!("spin index out of bounds: {spin}")))
    }

    pub fn total_dos(&self) -> &[Real] {
        &self.total_dos
    }

    pub fn integrated_total_dos(&self) -> &[Real] {
        &self.integrated_total_dos
    }

    pub fn broadening(&self) -> DosBroadening {
        self.broadening
    }

    pub fn width_ev(&self) -> Real {
        self.width_ev
    }
}

impl ProjectedDos {
    pub fn from_wavefunction_atoms(
        wfn: &Wavefunction,
        overlap: &Array2<Real>,
        width_ev: Real,
        window_ev: Option<(Real, Real)>,
        npts: usize,
    ) -> Result<Self> {
        Self::from_wavefunction_projected(
            wfn,
            overlap,
            ProjectionKind::Atom,
            DosBroadening::Gaussian,
            width_ev,
            window_ev,
            npts,
        )
    }

    pub fn from_wavefunction_shells(
        wfn: &Wavefunction,
        overlap: &Array2<Real>,
        width_ev: Real,
        window_ev: Option<(Real, Real)>,
        npts: usize,
    ) -> Result<Self> {
        Self::from_wavefunction_projected(
            wfn,
            overlap,
            ProjectionKind::Shell,
            DosBroadening::Gaussian,
            width_ev,
            window_ev,
            npts,
        )
    }

    pub fn from_wavefunction_atoms_with_broadening(
        wfn: &Wavefunction,
        overlap: &Array2<Real>,
        broadening: DosBroadening,
        width_ev: Real,
        window_ev: Option<(Real, Real)>,
        npts: usize,
    ) -> Result<Self> {
        Self::from_wavefunction_projected(
            wfn,
            overlap,
            ProjectionKind::Atom,
            broadening,
            width_ev,
            window_ev,
            npts,
        )
    }

    pub fn from_wavefunction_shells_with_broadening(
        wfn: &Wavefunction,
        overlap: &Array2<Real>,
        broadening: DosBroadening,
        width_ev: Real,
        window_ev: Option<(Real, Real)>,
        npts: usize,
    ) -> Result<Self> {
        Self::from_wavefunction_projected(
            wfn,
            overlap,
            ProjectionKind::Shell,
            broadening,
            width_ev,
            window_ev,
            npts,
        )
    }

    fn from_wavefunction_projected(
        wfn: &Wavefunction,
        overlap: &Array2<Real>,
        kind: ProjectionKind,
        broadening: DosBroadening,
        width_ev: Real,
        window_ev: Option<(Real, Real)>,
        npts: usize,
    ) -> Result<Self> {
        if overlap.nrows() == 0 || overlap.nrows() != overlap.ncols() {
            return Err(Error::InvalidInput(format!(
                "PDOS overlap must be a non-empty square matrix, got {:?}",
                overlap.dim()
            )));
        }
        let spectrum = EigenvalueSpectrum::from_wavefunction(wfn)?;
        if !spectrum.is_gamma_only() {
            return Err(Error::InvalidInput(
                "wavefunction PDOS is Gamma-only until k-resolved coefficients are available"
                    .to_string(),
            ));
        }

        // Gamma-only path: the current tb.rs wavefunction stores one coefficient
        // matrix per spin, with no k-point axis. K-resolved PDOS should use a
        // future backend result that carries coefficients for every k-point.
        let mapping = projection_mapping(wfn, kind)?;
        if overlap.dim() != (mapping.len(), mapping.len()) {
            return Err(Error::InvalidInput(format!(
                "PDOS overlap shape {:?} does not match AO count {}",
                overlap.dim(),
                mapping.len()
            )));
        }
        let labels = projection_labels(mapping, kind)?;
        let nseries = labels.len();
        let energies_ev = dos_grid(&spectrum, width_ev, window_ev, npts)?;
        let mut series = labels
            .into_iter()
            .map(|label| ProjectedDosSeries {
                label,
                dos: vec![0.0; energies_ev.len()],
            })
            .collect::<Vec<_>>();
        let spin_factor = if spectrum.get_number_of_spins() == 1 {
            2.0
        } else {
            1.0
        };
        let mut projection = vec![0.0; nseries];
        let mut active_flags = vec![false; nseries];
        let mut active_series = Vec::with_capacity(nseries.min(mapping.len()));

        for spin in 0..spectrum.get_number_of_spins() {
            let coeff = wfn
                .coeff
                .get(spin)
                .ok_or_else(|| Error::MissingProperty("wavefunction coefficients".to_string()))?;
            let nbands = spectrum.get_number_of_bands();
            if coeff.nrows() != mapping.len() || coeff.ncols() != nbands {
                return Err(Error::InvalidInput(format!(
                    "coefficient shape mismatch for spin {spin}: got ({}, {}), expected ({}, {nbands})",
                    coeff.nrows(),
                    coeff.ncols(),
                    mapping.len()
                )));
            }
            let mut overlap_coeff = Array2::<Real>::zeros(coeff.dim());
            general_mat_mul(1.0, overlap, coeff, 0.0, &mut overlap_coeff);

            for band in 0..nbands {
                let norm = (0..coeff.nrows())
                    .map(|ao| coeff[[ao, band]] * overlap_coeff[[ao, band]])
                    .sum::<Real>();
                if norm.abs() <= 1.0e-14 {
                    continue;
                }

                for (ao, &series_index) in mapping.iter().enumerate() {
                    let contribution = coeff[[ao, band]] * overlap_coeff[[ao, band]];
                    if contribution == 0.0 {
                        continue;
                    }
                    if !active_flags[series_index] {
                        active_flags[series_index] = true;
                        active_series.push(series_index);
                    }
                    projection[series_index] += contribution / norm;
                }
                if active_series.is_empty() {
                    continue;
                }

                let relative_ev =
                    spectrum.eigenvalues_ev[[spin, 0, band]] - spectrum.fermi_level_ev;
                let prefactor = spin_factor * spectrum.kpoint_weights[0];
                for (grid_index, &grid_ev) in energies_ev.iter().enumerate() {
                    let band_value =
                        prefactor * broaden(broadening, grid_ev, relative_ev, width_ev);
                    if band_value == 0.0 {
                        continue;
                    }
                    for &series_index in &active_series {
                        series[series_index].dos[grid_index] +=
                            projection[series_index] * band_value;
                    }
                }
                for &series_index in &active_series {
                    projection[series_index] = 0.0;
                    active_flags[series_index] = false;
                }
                active_series.clear();
            }
        }

        let mut total_dos = vec![0.0; energies_ev.len()];
        for item in &series {
            for (total, value) in total_dos.iter_mut().zip(item.dos.iter()) {
                *total += value;
            }
        }
        Ok(Self {
            energies_ev,
            total_dos,
            series,
            broadening,
            width_ev,
        })
    }

    pub fn energies_ev(&self) -> &[Real] {
        &self.energies_ev
    }

    pub fn total_dos(&self) -> &[Real] {
        &self.total_dos
    }

    pub fn series(&self) -> &[ProjectedDosSeries] {
        &self.series
    }

    pub fn series_dos(&self, series_index: usize) -> Result<&[Real]> {
        self.series
            .get(series_index)
            .map(|series| series.dos.as_slice())
            .ok_or_else(|| {
                Error::InvalidInput(format!(
                    "projected DOS series index out of bounds: {series_index}"
                ))
            })
    }

    pub fn broadening(&self) -> DosBroadening {
        self.broadening
    }

    pub fn width_ev(&self) -> Real {
        self.width_ev
    }
}

impl OverlapPopulationDos {
    pub fn from_wavefunction_atom_pairs(
        wfn: &Wavefunction,
        overlap: &Array2<Real>,
        broadening: DosBroadening,
        width_ev: Real,
        window_ev: Option<(Real, Real)>,
        npts: usize,
    ) -> Result<Self> {
        let spectrum = EigenvalueSpectrum::from_wavefunction(wfn)?;
        if !spectrum.is_gamma_only() {
            return Err(Error::InvalidInput(
                "wavefunction OPDOS is Gamma-only until k-resolved coefficients are available"
                    .to_string(),
            ));
        }
        if overlap.nrows() == 0 || overlap.nrows() != overlap.ncols() {
            return Err(Error::InvalidInput(format!(
                "OPDOS overlap must be a non-empty square matrix, got {:?}",
                overlap.dim()
            )));
        }
        if wfn.ao_to_atom.len() != overlap.nrows() {
            return Err(Error::InvalidInput(format!(
                "AO-to-atom map length {} does not match overlap size {}",
                wfn.ao_to_atom.len(),
                overlap.nrows()
            )));
        }

        // Gamma-only path: tb.rs currently stores one coefficient matrix per
        // spin and no k-point-resolved MO coefficients. Pair weights are
        // grouped as A<=B atom pairs from c^T S c overlap populations.
        let natoms = wfn
            .ao_to_atom
            .iter()
            .copied()
            .max()
            .map(|value| value + 1)
            .ok_or_else(|| Error::MissingProperty("AO-to-atom map".to_string()))?;
        let labels = atom_pair_labels(natoms);
        let energies_ev = dos_grid(&spectrum, width_ev, window_ev, npts)?;
        let mut series = labels
            .into_iter()
            .map(|label| OverlapPopulationDosSeries {
                label,
                dos: vec![0.0; energies_ev.len()],
            })
            .collect::<Vec<_>>();
        let spin_factor = if spectrum.get_number_of_spins() == 1 {
            2.0
        } else {
            1.0
        };
        let nao = overlap.nrows();
        let nbands = spectrum.get_number_of_bands();
        let mut weights = vec![0.0; series.len()];
        let mut active = Vec::with_capacity(series.len().min(nao * nao));
        let mut active_flags = vec![false; series.len()];

        for spin in 0..spectrum.get_number_of_spins() {
            let coeff = wfn
                .coeff
                .get(spin)
                .ok_or_else(|| Error::MissingProperty("wavefunction coefficients".to_string()))?;
            if coeff.nrows() != nao || coeff.ncols() != nbands {
                return Err(Error::InvalidInput(format!(
                    "coefficient shape mismatch for spin {spin}: got ({}, {}), expected ({nao}, {nbands})",
                    coeff.nrows(),
                    coeff.ncols()
                )));
            }

            for band in 0..nbands {
                let mut norm = 0.0;
                for mu in 0..nao {
                    for nu in 0..nao {
                        let contribution =
                            coeff[[mu, band]] * overlap[[mu, nu]] * coeff[[nu, band]];
                        norm += contribution;
                        if contribution == 0.0 {
                            continue;
                        }
                        let atom_mu = wfn.ao_to_atom[mu];
                        let atom_nu = wfn.ao_to_atom[nu];
                        let series_index = atom_pair_label_index(atom_mu, atom_nu, natoms);
                        if !active_flags[series_index] {
                            active_flags[series_index] = true;
                            active.push(series_index);
                        }
                        weights[series_index] += contribution;
                    }
                }
                if norm.abs() <= 1.0e-14 || active.is_empty() {
                    for &series_index in &active {
                        weights[series_index] = 0.0;
                        active_flags[series_index] = false;
                    }
                    active.clear();
                    continue;
                }

                let relative_ev =
                    spectrum.eigenvalues_ev[[spin, 0, band]] - spectrum.fermi_level_ev;
                let inv_norm = 1.0 / norm;
                let prefactor = spin_factor * spectrum.kpoint_weights[0];
                for (grid_index, &grid_ev) in energies_ev.iter().enumerate() {
                    let band_value =
                        prefactor * broaden(broadening, grid_ev, relative_ev, width_ev);
                    if band_value == 0.0 {
                        continue;
                    }
                    for &series_index in &active {
                        let weight = weights[series_index] * inv_norm;
                        if weight != 0.0 {
                            series[series_index].dos[grid_index] += weight * band_value;
                        }
                    }
                }
                for &series_index in &active {
                    weights[series_index] = 0.0;
                    active_flags[series_index] = false;
                }
                active.clear();
            }
        }

        let mut total_opdos = vec![0.0; energies_ev.len()];
        for item in &series {
            for (total, value) in total_opdos.iter_mut().zip(item.dos.iter()) {
                *total += value;
            }
        }
        Ok(Self {
            energies_ev,
            total_opdos,
            series,
            broadening,
            width_ev,
            gamma_only: true,
        })
    }

    pub fn energies_ev(&self) -> &[Real] {
        &self.energies_ev
    }

    pub fn total_opdos(&self) -> &[Real] {
        &self.total_opdos
    }

    pub fn series(&self) -> &[OverlapPopulationDosSeries] {
        &self.series
    }

    pub fn broadening(&self) -> DosBroadening {
        self.broadening
    }

    pub fn width_ev(&self) -> Real {
        self.width_ev
    }

    pub fn is_gamma_only(&self) -> bool {
        self.gamma_only
    }
}

#[derive(Debug, Clone, Copy)]
enum ProjectionKind {
    Atom,
    Shell,
}

fn array3_from_nested(values: Vec<Vec<Vec<Real>>>, name: &str) -> Result<Array3<Real>> {
    if values.is_empty() {
        return Err(Error::InvalidInput(format!(
            "{name} require at least one spin channel"
        )));
    }
    let nspins = values.len();
    let nkpts = values[0].len();
    if nkpts == 0 {
        return Err(Error::InvalidInput(format!(
            "{name} require at least one k-point"
        )));
    }
    let nbands = values[0][0].len();
    if nbands == 0 {
        return Err(Error::InvalidInput(format!(
            "{name} require at least one band"
        )));
    }

    let mut flat = Vec::with_capacity(nspins * nkpts * nbands);
    for (spin, spin_values) in values.into_iter().enumerate() {
        if spin_values.len() != nkpts {
            return Err(Error::InvalidInput(format!(
                "{name} spin {spin} has {} k-points, expected {nkpts}",
                spin_values.len()
            )));
        }
        for (kpoint, band_values) in spin_values.into_iter().enumerate() {
            if band_values.len() != nbands {
                return Err(Error::InvalidInput(format!(
                    "{name} spin {spin} k-point {kpoint} has {} bands, expected {nbands}",
                    band_values.len()
                )));
            }
            flat.extend(band_values);
        }
    }

    Array3::from_shape_vec((nspins, nkpts, nbands), flat)
        .map_err(|err| Error::InvalidInput(format!("failed to build {name} array: {err}")))
}

fn validate_eigenvalue_shape(
    eigenvalues_ev: &Array3<Real>,
    occupations: Option<&Array3<Real>>,
    kpoint_weights: &[Real],
) -> Result<()> {
    let shape = eigenvalues_ev.shape();
    if shape[0] == 0 {
        return Err(Error::InvalidInput(
            "eigenvalue spectrum requires at least one spin channel".to_string(),
        ));
    }
    if shape[1] == 0 {
        return Err(Error::InvalidInput(
            "eigenvalue spectrum requires at least one k-point".to_string(),
        ));
    }
    if shape[2] == 0 {
        return Err(Error::InvalidInput(
            "eigenvalue spectrum requires at least one band".to_string(),
        ));
    }
    if kpoint_weights.len() != shape[1] {
        return Err(Error::InvalidInput(format!(
            "k-point weight count {} does not match k-point count {}",
            kpoint_weights.len(),
            shape[1]
        )));
    }
    if kpoint_weights
        .iter()
        .any(|weight| !weight.is_finite() || *weight < 0.0)
    {
        return Err(Error::InvalidInput(
            "k-point weights must be finite and non-negative".to_string(),
        ));
    }
    if eigenvalues_ev.iter().any(|value| !value.is_finite()) {
        return Err(Error::InvalidInput(
            "eigenvalue spectrum contains non-finite eigenvalues".to_string(),
        ));
    }

    if let Some(occupations) = occupations {
        if occupations.shape() != shape {
            return Err(Error::InvalidInput(format!(
                "occupation shape {:?} does not match eigenvalue shape {:?}",
                occupations.shape(),
                shape
            )));
        }
        if occupations.iter().any(|value| !value.is_finite()) {
            return Err(Error::InvalidInput(
                "occupation array contains non-finite values".to_string(),
            ));
        }
    }

    Ok(())
}

fn estimate_fermi_level_ev(
    eigenvalues_ev: &Array3<Real>,
    occupations: Option<&Array3<Real>>,
) -> Option<Real> {
    let (homo, lumo) = find_frontier(eigenvalues_ev, occupations, 0.0);
    match (homo, lumo) {
        (Some(homo), Some(lumo)) => Some(0.5 * (homo.energy_ev + lumo.energy_ev)),
        (Some(homo), None) => Some(homo.energy_ev),
        (None, Some(lumo)) => Some(lumo.energy_ev),
        (None, None) => None,
    }
}

fn find_frontier(
    eigenvalues_ev: &Array3<Real>,
    occupations: Option<&Array3<Real>>,
    fermi_level_ev: Real,
) -> (Option<OrbitalState>, Option<OrbitalState>) {
    let mut homo: Option<OrbitalState> = None;
    let mut lumo: Option<OrbitalState> = None;

    for ((spin, kpoint, band), &energy_ev) in eigenvalues_ev.indexed_iter() {
        let occupation = occupations.map(|values| values[[spin, kpoint, band]]);
        let occupied = occupation
            .map(|value| value > OCCUPATION_TOLERANCE)
            .unwrap_or(energy_ev <= fermi_level_ev + OCCUPATION_TOLERANCE);
        let state = OrbitalState {
            spin,
            kpoint,
            band,
            energy_ev,
            occupation,
        };
        if occupied {
            if homo
                .as_ref()
                .map(|current| energy_ev > current.energy_ev)
                .unwrap_or(true)
            {
                homo = Some(state);
            }
        } else if lumo
            .as_ref()
            .map(|current| energy_ev < current.energy_ev)
            .unwrap_or(true)
        {
            lumo = Some(state);
        }
    }

    (homo, lumo)
}

fn dos_grid(
    spectrum: &EigenvalueSpectrum,
    width_ev: Real,
    window_ev: Option<(Real, Real)>,
    npts: usize,
) -> Result<Vec<Real>> {
    if width_ev <= 0.0 || !width_ev.is_finite() {
        return Err(Error::InvalidInput(
            "DOS broadening width must be positive and finite".to_string(),
        ));
    }
    if npts == 0 {
        return Err(Error::InvalidInput(
            "DOS grid requires at least one point".to_string(),
        ));
    }

    let (emin, emax) = if let Some((emin, emax)) = window_ev {
        if !emin.is_finite() || !emax.is_finite() || emax < emin {
            return Err(Error::InvalidInput(
                "DOS window requires finite emax >= emin".to_string(),
            ));
        }
        (emin, emax)
    } else {
        let mut emin = Real::INFINITY;
        let mut emax = Real::NEG_INFINITY;
        for &energy_ev in spectrum.eigenvalues_ev.iter() {
            let relative_ev = energy_ev - spectrum.fermi_level_ev;
            emin = emin.min(relative_ev);
            emax = emax.max(relative_ev);
        }
        (emin - 5.0 * width_ev, emax + 5.0 * width_ev)
    };

    if npts == 1 {
        return Ok(vec![emin]);
    }

    let step = (emax - emin) / (npts as Real - 1.0);
    Ok((0..npts).map(|index| emin + index as Real * step).collect())
}

fn broaden(kind: DosBroadening, grid_ev: Real, energy_ev: Real, width_ev: Real) -> Real {
    match kind {
        DosBroadening::Gaussian => {
            let x = (grid_ev - energy_ev) / width_ev;
            (-x * x).exp() / (std::f64::consts::PI.sqrt() * width_ev)
        }
        DosBroadening::Lorentzian => {
            let x = grid_ev - energy_ev;
            width_ev / (std::f64::consts::PI * (x * x + width_ev * width_ev))
        }
    }
}

fn total_from_spin_dos(spin_dos: &[Vec<Real>]) -> Vec<Real> {
    if spin_dos.is_empty() {
        return Vec::new();
    }
    let mut total = vec![0.0; spin_dos[0].len()];
    if spin_dos.len() == 1 {
        for (dst, value) in total.iter_mut().zip(spin_dos[0].iter()) {
            *dst = 2.0 * value;
        }
    } else {
        for spin_values in spin_dos {
            for (dst, value) in total.iter_mut().zip(spin_values.iter()) {
                *dst += value;
            }
        }
    }
    total
}

fn integrate_trapezoid(x: &[Real], y: &[Real]) -> Vec<Real> {
    if x.is_empty() {
        return Vec::new();
    }
    let mut integrated = vec![0.0; x.len()];
    for index in 1..x.len() {
        integrated[index] =
            integrated[index - 1] + 0.5 * (y[index - 1] + y[index]) * (x[index] - x[index - 1]);
    }
    integrated
}

fn projection_mapping(wfn: &Wavefunction, kind: ProjectionKind) -> Result<&[usize]> {
    let mapping = match kind {
        ProjectionKind::Atom => &wfn.ao_to_atom,
        ProjectionKind::Shell => &wfn.ao_to_shell,
    };
    if mapping.is_empty() {
        return Err(Error::MissingProperty(match kind {
            ProjectionKind::Atom => "AO-to-atom projection map".to_string(),
            ProjectionKind::Shell => "AO-to-shell projection map".to_string(),
        }));
    }
    Ok(mapping)
}

fn projection_labels(mapping: &[usize], kind: ProjectionKind) -> Result<Vec<ProjectionLabel>> {
    let nseries = mapping
        .iter()
        .copied()
        .max()
        .ok_or_else(|| Error::MissingProperty("AO projection map".to_string()))?
        + 1;
    Ok((0..nseries)
        .map(|index| match kind {
            ProjectionKind::Atom => ProjectionLabel::Atom(index),
            ProjectionKind::Shell => ProjectionLabel::Shell(index),
        })
        .collect())
}

fn atom_pair_labels(natoms: usize) -> Vec<AtomPairDosLabel> {
    let mut labels = Vec::with_capacity(natoms * (natoms + 1) / 2);
    for atom_a in 0..natoms {
        for atom_b in atom_a..natoms {
            labels.push(AtomPairDosLabel { atom_a, atom_b });
        }
    }
    labels
}

fn atom_pair_label_index(atom_a: usize, atom_b: usize, natoms: usize) -> usize {
    let (atom_a, atom_b) = if atom_a <= atom_b {
        (atom_a, atom_b)
    } else {
        (atom_b, atom_a)
    };
    atom_a * natoms - atom_a.saturating_sub(1) * atom_a / 2 + atom_b - atom_a
}
