use crate::{Atoms, Calculator, Error, Result};
use mctc::env::Real;
use nalgebra::{DMatrix, SymmetricEigen, Vector3};
use ndarray::{Array2, Array3, Array4};
use std::f64::consts::PI;
use tblite::properties::{
    PolarizabilityMethod, PolarizabilityRequest, TransitionResponse, TransitionResponseMethod,
    TransitionResponseRequest,
};

const AMU_TO_ME: Real = 1822.888_486_192;
const BOHR_TO_ANGSTROM: Real = 0.529_177_210_92;
const INV_CM_TO_HARTREE: Real = 4.556_335_252_912e-6;
const RAMAN_ACTIVITY_AU_TO_ANGSTROM4_PER_AMU: Real =
    BOHR_TO_ANGSTROM * BOHR_TO_ANGSTROM * BOHR_TO_ANGSTROM * BOHR_TO_ANGSTROM * AMU_TO_ME;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VibrationalEnergy {
    pub real: Real,
    pub imaginary: Real,
}

impl VibrationalEnergy {
    pub fn real(value: Real) -> Self {
        Self {
            real: value,
            imaginary: 0.0,
        }
    }

    pub fn imaginary(value: Real) -> Self {
        Self {
            real: 0.0,
            imaginary: value,
        }
    }

    pub fn is_imaginary(&self) -> bool {
        self.imaginary.abs() > 0.0
    }

    pub fn frequency_cm_inv(&self) -> VibrationalFrequency {
        VibrationalFrequency {
            real: self.real / INV_CM_TO_HARTREE,
            imaginary: self.imaginary / INV_CM_TO_HARTREE,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VibrationalFrequency {
    pub real: Real,
    pub imaginary: Real,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VibrationalMethod {
    Standard,
    Frederiksen,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Difference {
    Central,
    Forward,
    Backward,
}

#[derive(Debug, Clone)]
pub struct Vibrations {
    indices: Option<Vec<usize>>,
    delta_bohr: Real,
    nfree: usize,
    method: VibrationalMethod,
    direction: Difference,
}

impl Vibrations {
    pub fn new(_atoms: &Atoms) -> Self {
        Self {
            indices: None,
            delta_bohr: 0.01,
            nfree: 2,
            method: VibrationalMethod::Standard,
            direction: Difference::Central,
        }
    }

    pub fn with_indices<I>(mut self, indices: I) -> Self
    where
        I: IntoIterator<Item = usize>,
    {
        self.indices = Some(indices.into_iter().collect());
        self
    }

    pub fn with_delta_bohr(mut self, delta_bohr: Real) -> Self {
        self.delta_bohr = delta_bohr;
        self
    }

    pub fn with_nfree(mut self, nfree: usize) -> Self {
        self.nfree = nfree;
        self
    }

    pub fn with_method(mut self, method: VibrationalMethod) -> Self {
        self.method = method;
        self
    }

    pub fn with_direction(mut self, direction: Difference) -> Self {
        self.direction = direction;
        self
    }

    pub fn calculate<C>(&self, atoms: &Atoms, calc: &mut C) -> Result<VibrationsData>
    where
        C: Calculator + ?Sized,
    {
        self.validate()?;
        let indices = self.resolve_indices(atoms)?;
        let finite_difference = calculate_finite_difference(
            self,
            atoms,
            calc,
            &indices,
            DisplacementProperties::default(),
        )?;
        VibrationsData::from_hessian_2d(atoms.clone(), finite_difference.hessian, indices)
    }

    fn validate(&self) -> Result<()> {
        if !self.delta_bohr.is_finite() || self.delta_bohr <= 0.0 {
            return Err(Error::InvalidInput(
                "vibrational displacement must be positive".to_string(),
            ));
        }
        if !matches!(self.nfree, 2 | 4) {
            return Err(Error::InvalidInput(
                "vibrational nfree must be 2 or 4".to_string(),
            ));
        }
        if self.nfree == 4 && self.direction != Difference::Central {
            return Err(Error::InvalidInput(
                "four-point vibrational differences require central direction".to_string(),
            ));
        }
        Ok(())
    }

    fn resolve_indices(&self, atoms: &Atoms) -> Result<Vec<usize>> {
        let indices = match &self.indices {
            Some(indices) => indices.clone(),
            None => atoms
                .fixed_atom_mask()
                .iter()
                .enumerate()
                .filter_map(|(index, fixed)| (!*fixed).then_some(index))
                .collect(),
        };
        validate_indices(atoms, &indices)?;
        Ok(indices)
    }
}

#[derive(Debug, Clone)]
pub struct VibrationsData {
    atoms: Atoms,
    hessian: Array2<Real>,
    indices: Vec<usize>,
}

impl VibrationsData {
    pub fn from_hessian_2d(
        atoms: Atoms,
        hessian: Array2<Real>,
        indices: Vec<usize>,
    ) -> Result<Self> {
        validate_indices(&atoms, &indices)?;
        let expected = 3 * indices.len();
        if hessian.nrows() != expected || hessian.ncols() != expected {
            return Err(Error::InvalidInput(format!(
                "Hessian for these atoms should be {expected}x{expected}"
            )));
        }
        Ok(Self {
            atoms,
            hessian,
            indices,
        })
    }

    pub fn atoms(&self) -> &Atoms {
        &self.atoms
    }

    pub fn indices(&self) -> &[usize] {
        &self.indices
    }

    pub fn hessian_2d(&self) -> &Array2<Real> {
        &self.hessian
    }

    pub fn energies_hartree(&self) -> Vec<VibrationalEnergy> {
        self.diagonalize().0
    }

    pub fn frequencies_cm_inv(&self) -> Vec<VibrationalFrequency> {
        self.energies_hartree()
            .into_iter()
            .map(|energy| energy.frequency_cm_inv())
            .collect()
    }

    pub fn zero_point_energy_hartree(&self) -> Real {
        0.5 * self
            .energies_hartree()
            .iter()
            .map(|energy| energy.real)
            .sum::<Real>()
    }

    pub fn modes(&self, all_atoms: bool) -> Array3<Real> {
        self.diagonalize_modes(all_atoms)
    }

    pub(crate) fn eigenvectors(&self) -> Array2<Real> {
        let (_, eigenvectors) = self.mass_weighted_eigensystem();
        eigenvectors
    }

    fn diagonalize(&self) -> (Vec<VibrationalEnergy>, Array2<Real>) {
        let (eigenvalues, eigenvectors) = self.mass_weighted_eigensystem();
        let energies = eigenvalues
            .into_iter()
            .map(|value| {
                if value >= 0.0 {
                    VibrationalEnergy::real(value.sqrt())
                } else {
                    VibrationalEnergy::imaginary((-value).sqrt())
                }
            })
            .collect();
        (energies, eigenvectors)
    }

    fn diagonalize_modes(&self, all_atoms: bool) -> Array3<Real> {
        let (_, eigenvectors) = self.diagonalize();
        let ndof = 3 * self.indices.len();
        let atom_axis = if all_atoms {
            self.atoms.len()
        } else {
            self.indices.len()
        };
        let mut modes = Array3::<Real>::zeros((ndof, atom_axis, 3));
        let mass_weights = self.mass_weights();
        for mode in 0..ndof {
            for (local_atom, &atom) in self.indices.iter().enumerate() {
                let target_atom = if all_atoms { atom } else { local_atom };
                for axis in 0..3 {
                    let row = 3 * local_atom + axis;
                    modes[[mode, target_atom, axis]] =
                        eigenvectors[[row, mode]] * mass_weights[row];
                }
            }
        }
        modes
    }

    fn mass_weighted_eigensystem(&self) -> (Vec<Real>, Array2<Real>) {
        let ndof = self.hessian.nrows();
        let mass_weights = self.mass_weights();
        let mut weighted = Vec::with_capacity(ndof * ndof);
        for row in 0..ndof {
            for col in 0..ndof {
                weighted.push(self.hessian[[row, col]] * mass_weights[row] * mass_weights[col]);
            }
        }
        let matrix = DMatrix::from_row_slice(ndof, ndof, &weighted);
        let eig = SymmetricEigen::new(matrix);
        let eigenvalues = eig.eigenvalues.as_slice().to_vec();
        let mut eigenvectors = Array2::<Real>::zeros((ndof, ndof));
        for row in 0..ndof {
            for col in 0..ndof {
                eigenvectors[[row, col]] = eig.eigenvectors[(row, col)];
            }
        }
        (eigenvalues, eigenvectors)
    }

    fn mass_weights(&self) -> Vec<Real> {
        let masses = self.atoms.masses();
        self.indices
            .iter()
            .flat_map(|&index| {
                let mass_me = masses[index] * AMU_TO_ME;
                let weight = if mass_me > 0.0 {
                    mass_me.sqrt().recip()
                } else {
                    0.0
                };
                [weight, weight, weight]
            })
            .collect()
    }
}

#[derive(Debug, Clone)]
pub struct Infrared {
    vibrations: Vibrations,
    directions: [bool; 3],
}

impl Infrared {
    pub fn new(atoms: &Atoms) -> Self {
        Self {
            vibrations: Vibrations::new(atoms),
            directions: [true, true, true],
        }
    }

    pub fn with_indices<I>(mut self, indices: I) -> Self
    where
        I: IntoIterator<Item = usize>,
    {
        self.vibrations = self.vibrations.with_indices(indices);
        self
    }

    pub fn with_delta_bohr(mut self, delta_bohr: Real) -> Self {
        self.vibrations = self.vibrations.with_delta_bohr(delta_bohr);
        self
    }

    pub fn with_nfree(mut self, nfree: usize) -> Self {
        self.vibrations = self.vibrations.with_nfree(nfree);
        self
    }

    pub fn with_method(mut self, method: VibrationalMethod) -> Self {
        self.vibrations = self.vibrations.with_method(method);
        self
    }

    pub fn with_directions(mut self, directions: [bool; 3]) -> Self {
        self.directions = directions;
        self
    }

    pub fn calculate<C>(&self, atoms: &Atoms, calc: &mut C) -> Result<InfraredData>
    where
        C: Calculator + ?Sized,
    {
        self.vibrations.validate()?;
        let indices = self.vibrations.resolve_indices(atoms)?;
        if self.vibrations.direction != Difference::Central {
            return Err(Error::InvalidInput(
                "infrared intensities require central differences".to_string(),
            ));
        }

        let finite_difference = calculate_finite_difference(
            &self.vibrations,
            atoms,
            calc,
            &indices,
            DisplacementProperties {
                dipole: true,
                polarizability: None,
                transition_response: None,
            },
        )?;
        let equilibrium = finite_difference
            .equilibrium
            .as_ref()
            .expect("infrared finite differences include equilibrium data");
        let equilibrium_forces = &equilibrium.forces;
        let static_dipole_au = equilibrium.dipole()?.norm();
        let max_force_hartree_per_bohr = indices
            .iter()
            .map(|&index| {
                (0..3)
                    .map(|axis| equilibrium_forces[[index, axis]].powi(2))
                    .sum::<Real>()
                    .sqrt()
            })
            .fold(0.0, Real::max);
        let mut dpdx = finite_difference
            .dpdx
            .expect("infrared finite differences include dipole derivatives");
        for row in 0..dpdx.nrows() {
            for axis in 0..3 {
                if !self.directions[axis] {
                    dpdx[[row, axis]] = 0.0;
                }
            }
        }
        let vibrations =
            VibrationsData::from_hessian_2d(atoms.clone(), finite_difference.hessian, indices)?;
        let intensities = infrared_intensities(&vibrations, &dpdx);
        Ok(InfraredData {
            vibrations,
            intensities,
            static_dipole_au,
            max_force_hartree_per_bohr,
        })
    }
}

#[derive(Debug, Clone)]
pub struct InfraredData {
    vibrations: VibrationsData,
    intensities: Vec<Real>,
    static_dipole_au: Real,
    max_force_hartree_per_bohr: Real,
}

impl InfraredData {
    pub fn vibrations(&self) -> &VibrationsData {
        &self.vibrations
    }

    pub fn intensities_au(&self) -> &[Real] {
        &self.intensities
    }

    pub fn static_dipole_au(&self) -> Real {
        self.static_dipole_au
    }

    pub fn max_force_hartree_per_bohr(&self) -> Real {
        self.max_force_hartree_per_bohr
    }

    pub fn spectrum(
        &self,
        start_cm_inv: Real,
        end_cm_inv: Real,
        npts: Option<usize>,
        width_cm_inv: Real,
        shape: LineShape,
        normalize: bool,
    ) -> Result<Spectrum> {
        let frequencies = self
            .vibrations
            .frequencies_cm_inv()
            .into_iter()
            .map(|frequency| frequency.real)
            .collect::<Vec<_>>();
        Spectrum::fold(
            &frequencies,
            &self.intensities,
            start_cm_inv,
            end_cm_inv,
            npts,
            width_cm_inv,
            shape,
            normalize,
        )
    }
}

#[derive(Debug, Clone)]
pub struct Raman {
    vibrations: Vibrations,
    polarizability: PolarizabilityRequest,
}

impl Raman {
    pub fn new(atoms: &Atoms) -> Self {
        Self {
            vibrations: Vibrations::new(atoms),
            polarizability: PolarizabilityRequest {
                method: PolarizabilityMethod::FiniteFieldDipole { field_au: 1.0e-4 },
            },
        }
    }

    pub fn with_indices<I>(mut self, indices: I) -> Self
    where
        I: IntoIterator<Item = usize>,
    {
        self.vibrations = self.vibrations.with_indices(indices);
        self
    }

    pub fn with_delta_bohr(mut self, delta_bohr: Real) -> Self {
        self.vibrations = self.vibrations.with_delta_bohr(delta_bohr);
        self
    }

    pub fn with_nfree(mut self, nfree: usize) -> Self {
        self.vibrations = self.vibrations.with_nfree(nfree);
        self
    }

    pub fn with_method(mut self, method: VibrationalMethod) -> Self {
        self.vibrations = self.vibrations.with_method(method);
        self
    }

    pub fn with_polarizability_request(mut self, request: PolarizabilityRequest) -> Self {
        self.polarizability = request;
        self
    }

    pub fn with_polarizability_field_au(mut self, field_au: Real) -> Self {
        self.polarizability = PolarizabilityRequest {
            method: PolarizabilityMethod::FiniteFieldDipole { field_au },
        };
        self
    }

    pub fn calculate<C>(&self, atoms: &Atoms, calc: &mut C) -> Result<RamanData>
    where
        C: Calculator + ?Sized,
    {
        self.vibrations.validate()?;
        let indices = self.vibrations.resolve_indices(atoms)?;
        if self.vibrations.direction != Difference::Central {
            return Err(Error::InvalidInput(
                "Raman activities require central differences".to_string(),
            ));
        }

        let finite_difference = calculate_finite_difference(
            &self.vibrations,
            atoms,
            calc,
            &indices,
            DisplacementProperties {
                dipole: false,
                polarizability: Some(self.polarizability),
                transition_response: None,
            },
        )?;
        let cartesian_derivatives = finite_difference
            .dalpha_dx
            .expect("Raman finite differences include polarizability derivatives");
        let vibrations =
            VibrationsData::from_hessian_2d(atoms.clone(), finite_difference.hessian, indices)?;
        let mode_derivatives =
            project_polarizability_derivatives(&vibrations, &cartesian_derivatives);
        let invariants = raman_invariants(&mode_derivatives);
        let activities = raman_activities(&invariants, 0.0);

        Ok(RamanData {
            vibrations,
            cartesian_derivatives,
            mode_derivatives,
            invariants,
            activities,
        })
    }
}

#[derive(Debug, Clone)]
pub struct RamanData {
    vibrations: VibrationsData,
    cartesian_derivatives: Array3<Real>,
    mode_derivatives: Array3<Real>,
    invariants: Vec<RamanInvariants>,
    activities: Vec<Real>,
}

impl RamanData {
    pub fn vibrations(&self) -> &VibrationsData {
        &self.vibrations
    }

    pub fn cartesian_polarizability_derivatives(&self) -> &Array3<Real> {
        &self.cartesian_derivatives
    }

    pub fn mode_polarizability_derivatives(&self) -> &Array3<Real> {
        &self.mode_derivatives
    }

    pub fn invariants(&self) -> &[RamanInvariants] {
        &self.invariants
    }

    pub fn activities(&self) -> &[Real] {
        &self.activities
    }

    pub fn absolute_intensities(&self, asymmetric_anisotropy_weight: Real) -> Vec<Real> {
        raman_activities(&self.invariants, asymmetric_anisotropy_weight)
    }

    pub fn spectrum(
        &self,
        start_cm_inv: Real,
        end_cm_inv: Real,
        npts: Option<usize>,
        width_cm_inv: Real,
        shape: LineShape,
        normalize: bool,
    ) -> Result<Spectrum> {
        let frequencies = self
            .vibrations
            .frequencies_cm_inv()
            .into_iter()
            .map(|frequency| frequency.real)
            .collect::<Vec<_>>();
        Spectrum::fold(
            &frequencies,
            &self.activities,
            start_cm_inv,
            end_cm_inv,
            npts,
            width_cm_inv,
            shape,
            normalize,
        )
    }
}

#[derive(Debug, Clone)]
pub struct PlaczekRaman {
    vibrations: Vibrations,
    response: TransitionResponseRequest,
}

impl PlaczekRaman {
    pub fn new(atoms: &Atoms) -> Self {
        Self {
            vibrations: Vibrations::new(atoms),
            response: TransitionResponseRequest {
                method: TransitionResponseMethod::StdaXtbSos,
                frequencies_ev: vec![0.0],
                nstates: 16,
            },
        }
    }

    pub fn with_indices<I>(mut self, indices: I) -> Self
    where
        I: IntoIterator<Item = usize>,
    {
        self.vibrations = self.vibrations.with_indices(indices);
        self
    }

    pub fn with_delta_bohr(mut self, delta_bohr: Real) -> Self {
        self.vibrations = self.vibrations.with_delta_bohr(delta_bohr);
        self
    }

    pub fn with_nfree(mut self, nfree: usize) -> Self {
        self.vibrations = self.vibrations.with_nfree(nfree);
        self
    }

    pub fn with_vibrational_method(mut self, method: VibrationalMethod) -> Self {
        self.vibrations = self.vibrations.with_method(method);
        self
    }

    pub fn with_response_request(mut self, request: TransitionResponseRequest) -> Self {
        self.response = request;
        self
    }

    pub fn with_response_method(mut self, method: TransitionResponseMethod) -> Self {
        self.response.method = method;
        self
    }

    pub fn with_frequencies_ev<I>(mut self, frequencies_ev: I) -> Self
    where
        I: IntoIterator<Item = Real>,
    {
        self.response.frequencies_ev = frequencies_ev.into_iter().collect();
        self
    }

    pub fn with_nstates(mut self, nstates: usize) -> Self {
        self.response.nstates = nstates;
        self
    }

    pub fn calculate<C>(&self, atoms: &Atoms, calc: &mut C) -> Result<PlaczekRamanData>
    where
        C: Calculator + ?Sized,
    {
        self.vibrations.validate()?;
        validate_transition_response_request(&self.response)?;
        let indices = self.vibrations.resolve_indices(atoms)?;
        if self.vibrations.direction != Difference::Central {
            return Err(Error::InvalidInput(
                "Placzek Raman activities require central differences".to_string(),
            ));
        }

        let finite_difference = calculate_finite_difference(
            &self.vibrations,
            atoms,
            calc,
            &indices,
            DisplacementProperties {
                dipole: false,
                polarizability: None,
                transition_response: Some(self.response.clone()),
            },
        )?;
        let response_derivatives = finite_difference
            .dresponse_dx
            .expect("Placzek Raman finite differences include transition response derivatives");
        let vibrations =
            VibrationsData::from_hessian_2d(atoms.clone(), finite_difference.hessian, indices)?;
        let mode_derivatives =
            project_response_derivatives(&vibrations, &response_derivatives.derivatives);
        let invariants = raman_invariants_by_frequency(&mode_derivatives);
        let activities = raman_activities_by_frequency(&invariants, 0.0);

        Ok(PlaczekRamanData {
            vibrations,
            method: response_derivatives.method,
            frequencies_ev: response_derivatives.frequencies_ev,
            nstates: response_derivatives.nstates,
            cartesian_derivatives: response_derivatives.derivatives,
            mode_derivatives,
            invariants,
            activities,
        })
    }
}

#[derive(Debug, Clone)]
pub struct PlaczekRamanData {
    vibrations: VibrationsData,
    method: TransitionResponseMethod,
    frequencies_ev: Vec<Real>,
    nstates: usize,
    cartesian_derivatives: Array4<Real>,
    mode_derivatives: Array4<Real>,
    invariants: Vec<Vec<RamanInvariants>>,
    activities: Vec<Vec<Real>>,
}

impl PlaczekRamanData {
    pub fn vibrations(&self) -> &VibrationsData {
        &self.vibrations
    }

    pub fn response_method(&self) -> TransitionResponseMethod {
        self.method
    }

    pub fn frequencies_ev(&self) -> &[Real] {
        &self.frequencies_ev
    }

    pub fn nstates(&self) -> usize {
        self.nstates
    }

    pub fn cartesian_polarizability_derivatives(&self) -> &Array4<Real> {
        &self.cartesian_derivatives
    }

    pub fn mode_polarizability_derivatives(&self) -> &Array4<Real> {
        &self.mode_derivatives
    }

    pub fn invariants_by_frequency(&self) -> &[Vec<RamanInvariants>] {
        &self.invariants
    }

    pub fn activities_by_frequency(&self) -> &[Vec<Real>] {
        &self.activities
    }

    pub fn absolute_intensities(
        &self,
        frequency_index: usize,
        asymmetric_anisotropy_weight: Real,
    ) -> Result<Vec<Real>> {
        let invariants = self.invariants.get(frequency_index).ok_or_else(|| {
            Error::InvalidInput(format!(
                "Placzek Raman frequency index {frequency_index} out of bounds for {} frequencies",
                self.frequencies_ev.len()
            ))
        })?;
        Ok(raman_activities(invariants, asymmetric_anisotropy_weight))
    }

    pub fn spectrum(
        &self,
        frequency_index: usize,
        start_cm_inv: Real,
        end_cm_inv: Real,
        npts: Option<usize>,
        width_cm_inv: Real,
        shape: LineShape,
        normalize: bool,
    ) -> Result<Spectrum> {
        let activities = self.activities.get(frequency_index).ok_or_else(|| {
            Error::InvalidInput(format!(
                "Placzek Raman frequency index {frequency_index} out of bounds for {} frequencies",
                self.frequencies_ev.len()
            ))
        })?;
        let frequencies = self
            .vibrations
            .frequencies_cm_inv()
            .into_iter()
            .map(|frequency| frequency.real)
            .collect::<Vec<_>>();
        Spectrum::fold(
            &frequencies,
            activities,
            start_cm_inv,
            end_cm_inv,
            npts,
            width_cm_inv,
            shape,
            normalize,
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RamanInvariants {
    pub alpha2: Real,
    pub gamma2: Real,
    pub delta2: Real,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LineShape {
    Gaussian,
    Lorentzian,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Spectrum {
    pub x_cm_inv: Vec<Real>,
    pub y: Vec<Real>,
}

impl Spectrum {
    pub fn fold(
        frequencies_cm_inv: &[Real],
        intensities: &[Real],
        start_cm_inv: Real,
        end_cm_inv: Real,
        npts: Option<usize>,
        width_cm_inv: Real,
        shape: LineShape,
        normalize: bool,
    ) -> Result<Self> {
        if frequencies_cm_inv.len() != intensities.len() {
            return Err(Error::InvalidInput(
                "spectrum frequencies/intensities length mismatch".to_string(),
            ));
        }
        if !width_cm_inv.is_finite() || width_cm_inv <= 0.0 {
            return Err(Error::InvalidInput(
                "spectrum width must be positive".to_string(),
            ));
        }
        let npts = npts.unwrap_or_else(|| {
            (((end_cm_inv - start_cm_inv) / width_cm_inv * 10.0 + 1.0).max(1.0)) as usize
        });
        if npts == 0 {
            return Err(Error::InvalidInput(
                "spectrum point count must be positive".to_string(),
            ));
        }

        let x_cm_inv = linspace(start_cm_inv, end_cm_inv, npts);
        let mut y = vec![0.0; npts];
        let mut prefactor = 1.0;
        let mut intensities = intensities.to_vec();

        let sigma = match shape {
            LineShape::Gaussian => {
                let sigma = width_cm_inv / 2.0 / (2.0 * 2.0_f64.ln()).sqrt();
                if normalize {
                    prefactor = 1.0 / sigma / (2.0 * PI).sqrt();
                }
                sigma
            }
            LineShape::Lorentzian => {
                for intensity in &mut intensities {
                    *intensity *= width_cm_inv * PI / 2.0;
                }
                if normalize {
                    prefactor = 2.0 / width_cm_inv / PI;
                }
                0.0
            }
        };

        for (i, energy) in x_cm_inv.iter().copied().enumerate() {
            y[i] = frequencies_cm_inv
                .iter()
                .zip(intensities.iter())
                .map(|(frequency, intensity)| match shape {
                    LineShape::Gaussian => {
                        intensity * (-(frequency - energy).powi(2) / (2.0 * sigma.powi(2))).exp()
                    }
                    LineShape::Lorentzian => {
                        intensity * 0.5 * width_cm_inv
                            / PI
                            / ((frequency - energy).powi(2) + 0.25 * width_cm_inv.powi(2))
                    }
                })
                .sum::<Real>()
                * prefactor;
        }

        Ok(Self { x_cm_inv, y })
    }
}

struct FiniteDifferenceData {
    hessian: Array2<Real>,
    dpdx: Option<Array2<Real>>,
    dalpha_dx: Option<Array3<Real>>,
    dresponse_dx: Option<ResponseFiniteDifferenceData>,
    equilibrium: Option<DisplacementEvaluation>,
}

#[derive(Debug, Clone)]
struct ResponseFiniteDifferenceData {
    method: TransitionResponseMethod,
    frequencies_ev: Vec<Real>,
    nstates: usize,
    derivatives: Array4<Real>,
}

struct DisplacementEvaluation {
    forces: Array2<Real>,
    dipole: Option<Vector3<Real>>,
    polarizability: Option<[[Real; 3]; 3]>,
    transition_response: Option<TransitionResponse>,
}

impl DisplacementEvaluation {
    fn dipole(&self) -> Result<Vector3<Real>> {
        self.dipole
            .clone()
            .ok_or_else(|| Error::MissingProperty("dipole".to_string()))
    }

    fn polarizability(&self) -> Result<[[Real; 3]; 3]> {
        self.polarizability
            .ok_or_else(|| Error::MissingProperty("molecular polarizability".to_string()))
    }

    fn transition_response(&self) -> Result<&TransitionResponse> {
        self.transition_response
            .as_ref()
            .ok_or_else(|| Error::MissingProperty("transition response".to_string()))
    }
}

#[derive(Debug, Clone, Default)]
struct DisplacementProperties {
    dipole: bool,
    polarizability: Option<PolarizabilityRequest>,
    transition_response: Option<TransitionResponseRequest>,
}

fn calculate_finite_difference<C>(
    vibrations: &Vibrations,
    atoms: &Atoms,
    calc: &mut C,
    indices: &[usize],
    properties: DisplacementProperties,
) -> Result<FiniteDifferenceData>
where
    C: Calculator + ?Sized,
{
    let ndof = 3 * indices.len();
    let mut hessian = Array2::<Real>::zeros((ndof, ndof));
    let mut dpdx = properties.dipole.then(|| Array2::<Real>::zeros((ndof, 3)));
    let mut dalpha_dx = properties
        .polarizability
        .is_some()
        .then(|| Array3::<Real>::zeros((ndof, 3, 3)));
    let mut dresponse_dx =
        properties
            .transition_response
            .as_ref()
            .map(|request| ResponseFiniteDifferenceData {
                method: request.method,
                frequencies_ev: request.frequencies_ev.clone(),
                nstates: request.nstates,
                derivatives: Array4::<Real>::zeros((request.frequencies_ev.len(), ndof, 3, 3)),
            });
    let equilibrium = if properties.dipole || vibrations.direction != Difference::Central {
        Some(evaluate_structure(atoms, calc, &properties)?)
    } else {
        None
    };

    for (row, (atom, component)) in iter_ai(indices).enumerate() {
        match vibrations.direction {
            Difference::Central => {
                let mut minus = evaluate_displacement(
                    atoms,
                    calc,
                    atom,
                    component,
                    -vibrations.delta_bohr,
                    &properties,
                )?;
                let mut plus = evaluate_displacement(
                    atoms,
                    calc,
                    atom,
                    component,
                    vibrations.delta_bohr,
                    &properties,
                )?;
                apply_force_correction(vibrations, atom, &mut minus);
                apply_force_correction(vibrations, atom, &mut plus);

                if vibrations.nfree == 2 {
                    fill_second_difference_row(&mut hessian, row, indices, &minus, &plus);
                    if let Some(dpdx) = dpdx.as_mut() {
                        let dminus = minus.dipole()?;
                        let dplus = plus.dipole()?;
                        for axis in 0..3 {
                            dpdx[[row, axis]] = dminus[axis] - dplus[axis];
                        }
                    }
                    if let Some(dalpha_dx) = dalpha_dx.as_mut() {
                        fill_second_polarizability_difference_row(dalpha_dx, row, &minus, &plus)?;
                    }
                    if let Some(dresponse_dx) = dresponse_dx.as_mut() {
                        fill_second_response_difference_row(dresponse_dx, row, &minus, &plus)?;
                    }
                } else {
                    let mut minusminus = evaluate_displacement(
                        atoms,
                        calc,
                        atom,
                        component,
                        -2.0 * vibrations.delta_bohr,
                        &properties,
                    )?;
                    let mut plusplus = evaluate_displacement(
                        atoms,
                        calc,
                        atom,
                        component,
                        2.0 * vibrations.delta_bohr,
                        &properties,
                    )?;
                    apply_force_correction(vibrations, atom, &mut minusminus);
                    apply_force_correction(vibrations, atom, &mut plusplus);
                    fill_fourth_difference_row(
                        &mut hessian,
                        row,
                        indices,
                        &minusminus,
                        &minus,
                        &plus,
                        &plusplus,
                    );
                    if let Some(dpdx) = dpdx.as_mut() {
                        let dminusminus = minusminus.dipole()?;
                        let dminus = minus.dipole()?;
                        let dplus = plus.dipole()?;
                        let dplusplus = plusplus.dipole()?;
                        for axis in 0..3 {
                            dpdx[[row, axis]] = (-dplusplus[axis] + 8.0 * dplus[axis]
                                - 8.0 * dminus[axis]
                                + dminusminus[axis])
                                / 6.0;
                        }
                    }
                    if let Some(dalpha_dx) = dalpha_dx.as_mut() {
                        fill_fourth_polarizability_difference_row(
                            dalpha_dx,
                            row,
                            &minusminus,
                            &minus,
                            &plus,
                            &plusplus,
                        )?;
                    }
                    if let Some(dresponse_dx) = dresponse_dx.as_mut() {
                        fill_fourth_response_difference_row(
                            dresponse_dx,
                            row,
                            &minusminus,
                            &minus,
                            &plus,
                            &plusplus,
                        )?;
                    }
                }
            }
            Difference::Forward => {
                let equilibrium = equilibrium.as_ref().expect("equilibrium forces");
                let mut plus = evaluate_displacement(
                    atoms,
                    calc,
                    atom,
                    component,
                    vibrations.delta_bohr,
                    &properties,
                )?;
                apply_force_correction(vibrations, atom, &mut plus);
                fill_forward_difference_row(&mut hessian, row, indices, equilibrium, &plus);
                if let Some(dpdx) = dpdx.as_mut() {
                    let deq = equilibrium.dipole()?;
                    let dplus = plus.dipole()?;
                    for axis in 0..3 {
                        dpdx[[row, axis]] = dplus[axis] - deq[axis];
                    }
                }
                if let Some(dalpha_dx) = dalpha_dx.as_mut() {
                    fill_forward_polarizability_difference_row(dalpha_dx, row, equilibrium, &plus)?;
                }
                if let Some(dresponse_dx) = dresponse_dx.as_mut() {
                    fill_forward_response_difference_row(dresponse_dx, row, equilibrium, &plus)?;
                }
            }
            Difference::Backward => {
                let equilibrium = equilibrium.as_ref().expect("equilibrium forces");
                let mut minus = evaluate_displacement(
                    atoms,
                    calc,
                    atom,
                    component,
                    -vibrations.delta_bohr,
                    &properties,
                )?;
                apply_force_correction(vibrations, atom, &mut minus);
                fill_backward_difference_row(&mut hessian, row, indices, equilibrium, &minus);
                if let Some(dpdx) = dpdx.as_mut() {
                    let deq = equilibrium.dipole()?;
                    let dminus = minus.dipole()?;
                    for axis in 0..3 {
                        dpdx[[row, axis]] = deq[axis] - dminus[axis];
                    }
                }
                if let Some(dalpha_dx) = dalpha_dx.as_mut() {
                    fill_backward_polarizability_difference_row(
                        dalpha_dx,
                        row,
                        equilibrium,
                        &minus,
                    )?;
                }
                if let Some(dresponse_dx) = dresponse_dx.as_mut() {
                    fill_backward_response_difference_row(dresponse_dx, row, equilibrium, &minus)?;
                }
            }
        }

        for col in 0..ndof {
            hessian[[row, col]] /= 2.0 * vibrations.delta_bohr;
        }
        if let Some(dpdx) = dpdx.as_mut() {
            for axis in 0..3 {
                dpdx[[row, axis]] /= 2.0 * vibrations.delta_bohr;
            }
        }
        if let Some(dalpha_dx) = dalpha_dx.as_mut() {
            for i in 0..3 {
                for j in 0..3 {
                    dalpha_dx[[row, i, j]] /= 2.0 * vibrations.delta_bohr;
                }
            }
        }
        if let Some(dresponse_dx) = dresponse_dx.as_mut() {
            for frequency in 0..dresponse_dx.derivatives.shape()[0] {
                for i in 0..3 {
                    for j in 0..3 {
                        dresponse_dx.derivatives[[frequency, row, i, j]] /=
                            2.0 * vibrations.delta_bohr;
                    }
                }
            }
        }
    }

    let hessian = &hessian + &hessian.t();
    Ok(FiniteDifferenceData {
        hessian,
        dpdx,
        dalpha_dx,
        dresponse_dx,
        equilibrium,
    })
}

fn evaluate_displacement<C>(
    atoms: &Atoms,
    calc: &mut C,
    atom: usize,
    component: usize,
    step: Real,
    properties: &DisplacementProperties,
) -> Result<DisplacementEvaluation>
where
    C: Calculator + ?Sized,
{
    let mut displaced = atoms.clone();
    displace(&mut displaced, atom, component, step);
    evaluate_structure(&displaced, calc, properties)
}

fn evaluate_structure<C>(
    atoms: &Atoms,
    calc: &mut C,
    properties: &DisplacementProperties,
) -> Result<DisplacementEvaluation>
where
    C: Calculator + ?Sized,
{
    let calculation = if properties.dipole {
        calc.calculate(atoms, &["forces", "dipole"])?
    } else {
        calc.calculate(atoms, &["forces"])?
    };
    let mut forces = calculation
        .forces
        .ok_or_else(|| Error::MissingProperty("forces".to_string()))?;
    atoms.adjust_forces(&mut forces);
    let dipole = if properties.dipole {
        Some(
            calculation
                .dipole
                .ok_or_else(|| Error::MissingProperty("dipole".to_string()))?,
        )
    } else {
        None
    };
    let polarizability = properties
        .polarizability
        .map(|request| calc.get_molecular_polarizability(atoms, request))
        .transpose()?
        .map(|polarizability| polarizability.tensor_au);
    let transition_response = properties
        .transition_response
        .as_ref()
        .map(|request| calc.get_transition_response(atoms, request.clone()))
        .transpose()?;
    Ok(DisplacementEvaluation {
        forces,
        dipole,
        polarizability,
        transition_response,
    })
}

fn apply_force_correction(
    vibrations: &Vibrations,
    atom: usize,
    sample: &mut DisplacementEvaluation,
) {
    if vibrations.method == VibrationalMethod::Frederiksen {
        apply_frederiksen(&mut sample.forces, atom);
    }
}

fn fill_second_difference_row(
    hessian: &mut Array2<Real>,
    row: usize,
    indices: &[usize],
    minus: &DisplacementEvaluation,
    plus: &DisplacementEvaluation,
) {
    for (local, &index) in indices.iter().enumerate() {
        for axis in 0..3 {
            hessian[[row, 3 * local + axis]] =
                0.5 * (minus.forces[[index, axis]] - plus.forces[[index, axis]]);
        }
    }
}

fn fill_fourth_difference_row(
    hessian: &mut Array2<Real>,
    row: usize,
    indices: &[usize],
    minusminus: &DisplacementEvaluation,
    minus: &DisplacementEvaluation,
    plus: &DisplacementEvaluation,
    plusplus: &DisplacementEvaluation,
) {
    for (local, &index) in indices.iter().enumerate() {
        for axis in 0..3 {
            hessian[[row, 3 * local + axis]] = (-minusminus.forces[[index, axis]]
                + 8.0 * minus.forces[[index, axis]]
                - 8.0 * plus.forces[[index, axis]]
                + plusplus.forces[[index, axis]])
                / 12.0;
        }
    }
}

fn fill_second_polarizability_difference_row(
    dalpha_dx: &mut Array3<Real>,
    row: usize,
    minus: &DisplacementEvaluation,
    plus: &DisplacementEvaluation,
) -> Result<()> {
    let aminus = minus.polarizability()?;
    let aplus = plus.polarizability()?;
    for i in 0..3 {
        for j in 0..3 {
            dalpha_dx[[row, i, j]] = aplus[i][j] - aminus[i][j];
        }
    }
    Ok(())
}

fn fill_fourth_polarizability_difference_row(
    dalpha_dx: &mut Array3<Real>,
    row: usize,
    minusminus: &DisplacementEvaluation,
    minus: &DisplacementEvaluation,
    plus: &DisplacementEvaluation,
    plusplus: &DisplacementEvaluation,
) -> Result<()> {
    let aminusminus = minusminus.polarizability()?;
    let aminus = minus.polarizability()?;
    let aplus = plus.polarizability()?;
    let aplusplus = plusplus.polarizability()?;
    for i in 0..3 {
        for j in 0..3 {
            dalpha_dx[[row, i, j]] = (-aplusplus[i][j] + 8.0 * aplus[i][j] - 8.0 * aminus[i][j]
                + aminusminus[i][j])
                / 6.0;
        }
    }
    Ok(())
}

fn fill_second_response_difference_row(
    dresponse_dx: &mut ResponseFiniteDifferenceData,
    row: usize,
    minus: &DisplacementEvaluation,
    plus: &DisplacementEvaluation,
) -> Result<()> {
    let rminus = minus.transition_response()?;
    let rplus = plus.transition_response()?;
    validate_transition_response_sample(dresponse_dx, rminus)?;
    validate_transition_response_sample(dresponse_dx, rplus)?;
    for frequency in 0..dresponse_dx.frequencies_ev.len() {
        for i in 0..3 {
            for j in 0..3 {
                dresponse_dx.derivatives[[frequency, row, i, j]] = rplus.tensors_au[frequency]
                    .tensor_au[i][j]
                    - rminus.tensors_au[frequency].tensor_au[i][j];
            }
        }
    }
    Ok(())
}

fn fill_fourth_response_difference_row(
    dresponse_dx: &mut ResponseFiniteDifferenceData,
    row: usize,
    minusminus: &DisplacementEvaluation,
    minus: &DisplacementEvaluation,
    plus: &DisplacementEvaluation,
    plusplus: &DisplacementEvaluation,
) -> Result<()> {
    let rminusminus = minusminus.transition_response()?;
    let rminus = minus.transition_response()?;
    let rplus = plus.transition_response()?;
    let rplusplus = plusplus.transition_response()?;
    validate_transition_response_sample(dresponse_dx, rminusminus)?;
    validate_transition_response_sample(dresponse_dx, rminus)?;
    validate_transition_response_sample(dresponse_dx, rplus)?;
    validate_transition_response_sample(dresponse_dx, rplusplus)?;
    for frequency in 0..dresponse_dx.frequencies_ev.len() {
        for i in 0..3 {
            for j in 0..3 {
                dresponse_dx.derivatives[[frequency, row, i, j]] =
                    (-rplusplus.tensors_au[frequency].tensor_au[i][j]
                        + 8.0 * rplus.tensors_au[frequency].tensor_au[i][j]
                        - 8.0 * rminus.tensors_au[frequency].tensor_au[i][j]
                        + rminusminus.tensors_au[frequency].tensor_au[i][j])
                        / 6.0;
            }
        }
    }
    Ok(())
}

fn fill_forward_difference_row(
    hessian: &mut Array2<Real>,
    row: usize,
    indices: &[usize],
    equilibrium: &DisplacementEvaluation,
    plus: &DisplacementEvaluation,
) {
    for (local, &index) in indices.iter().enumerate() {
        for axis in 0..3 {
            hessian[[row, 3 * local + axis]] =
                equilibrium.forces[[index, axis]] - plus.forces[[index, axis]];
        }
    }
}

fn fill_forward_polarizability_difference_row(
    dalpha_dx: &mut Array3<Real>,
    row: usize,
    equilibrium: &DisplacementEvaluation,
    plus: &DisplacementEvaluation,
) -> Result<()> {
    let aeq = equilibrium.polarizability()?;
    let aplus = plus.polarizability()?;
    for i in 0..3 {
        for j in 0..3 {
            dalpha_dx[[row, i, j]] = 2.0 * (aplus[i][j] - aeq[i][j]);
        }
    }
    Ok(())
}

fn fill_forward_response_difference_row(
    dresponse_dx: &mut ResponseFiniteDifferenceData,
    row: usize,
    equilibrium: &DisplacementEvaluation,
    plus: &DisplacementEvaluation,
) -> Result<()> {
    let req = equilibrium.transition_response()?;
    let rplus = plus.transition_response()?;
    validate_transition_response_sample(dresponse_dx, req)?;
    validate_transition_response_sample(dresponse_dx, rplus)?;
    for frequency in 0..dresponse_dx.frequencies_ev.len() {
        for i in 0..3 {
            for j in 0..3 {
                dresponse_dx.derivatives[[frequency, row, i, j]] = 2.0
                    * (rplus.tensors_au[frequency].tensor_au[i][j]
                        - req.tensors_au[frequency].tensor_au[i][j]);
            }
        }
    }
    Ok(())
}

fn fill_backward_difference_row(
    hessian: &mut Array2<Real>,
    row: usize,
    indices: &[usize],
    equilibrium: &DisplacementEvaluation,
    minus: &DisplacementEvaluation,
) {
    for (local, &index) in indices.iter().enumerate() {
        for axis in 0..3 {
            hessian[[row, 3 * local + axis]] =
                minus.forces[[index, axis]] - equilibrium.forces[[index, axis]];
        }
    }
}

fn fill_backward_polarizability_difference_row(
    dalpha_dx: &mut Array3<Real>,
    row: usize,
    equilibrium: &DisplacementEvaluation,
    minus: &DisplacementEvaluation,
) -> Result<()> {
    let aeq = equilibrium.polarizability()?;
    let aminus = minus.polarizability()?;
    for i in 0..3 {
        for j in 0..3 {
            dalpha_dx[[row, i, j]] = 2.0 * (aeq[i][j] - aminus[i][j]);
        }
    }
    Ok(())
}

fn fill_backward_response_difference_row(
    dresponse_dx: &mut ResponseFiniteDifferenceData,
    row: usize,
    equilibrium: &DisplacementEvaluation,
    minus: &DisplacementEvaluation,
) -> Result<()> {
    let req = equilibrium.transition_response()?;
    let rminus = minus.transition_response()?;
    validate_transition_response_sample(dresponse_dx, req)?;
    validate_transition_response_sample(dresponse_dx, rminus)?;
    for frequency in 0..dresponse_dx.frequencies_ev.len() {
        for i in 0..3 {
            for j in 0..3 {
                dresponse_dx.derivatives[[frequency, row, i, j]] = 2.0
                    * (req.tensors_au[frequency].tensor_au[i][j]
                        - rminus.tensors_au[frequency].tensor_au[i][j]);
            }
        }
    }
    Ok(())
}

fn validate_transition_response_request(request: &TransitionResponseRequest) -> Result<()> {
    if request.nstates == 0 {
        return Err(Error::InvalidInput(
            "Placzek Raman transition response nstates must be positive".to_string(),
        ));
    }
    if request.frequencies_ev.is_empty() {
        return Err(Error::InvalidInput(
            "Placzek Raman requires at least one response frequency".to_string(),
        ));
    }
    if let Some(frequency) = request
        .frequencies_ev
        .iter()
        .find(|&&frequency| !frequency.is_finite() || frequency < 0.0)
    {
        return Err(Error::InvalidInput(format!(
            "Placzek Raman response frequency {frequency} eV is invalid"
        )));
    }
    Ok(())
}

fn validate_transition_response_sample(
    expected: &ResponseFiniteDifferenceData,
    response: &TransitionResponse,
) -> Result<()> {
    if response.method != expected.method {
        return Err(Error::InvalidInput(format!(
            "transition response method changed from {:?} to {:?}",
            expected.method, response.method
        )));
    }
    if response.nstates != expected.nstates {
        return Err(Error::InvalidInput(format!(
            "transition response nstates changed from {} to {}",
            expected.nstates, response.nstates
        )));
    }
    if response.frequencies_ev != expected.frequencies_ev {
        return Err(Error::InvalidInput(
            "transition response frequencies changed across displacements".to_string(),
        ));
    }
    if response.tensors_au.len() != expected.frequencies_ev.len() {
        return Err(Error::InvalidInput(format!(
            "transition response returned {} tensors for {} frequencies",
            response.tensors_au.len(),
            expected.frequencies_ev.len()
        )));
    }
    Ok(())
}

fn validate_indices(atoms: &Atoms, indices: &[usize]) -> Result<()> {
    let mut sorted = indices.to_vec();
    sorted.sort_unstable();
    if sorted.windows(2).any(|window| window[0] == window[1]) {
        return Err(Error::InvalidInput(
            "vibrational indices must be unique".to_string(),
        ));
    }
    if let Some(index) = sorted.into_iter().find(|&index| index >= atoms.len()) {
        return Err(Error::InvalidInput(format!(
            "vibrational atom index {index} out of bounds for {} atoms",
            atoms.len()
        )));
    }
    Ok(())
}

fn iter_ai(indices: &[usize]) -> impl Iterator<Item = (usize, usize)> + '_ {
    indices
        .iter()
        .copied()
        .flat_map(|atom| (0..3).map(move |axis| (atom, axis)))
}

fn displace(atoms: &mut Atoms, atom: usize, component: usize, step: Real) {
    let position = &mut atoms.positions_mut()[atom];
    match component {
        0 => position.x += step,
        1 => position.y += step,
        2 => position.z += step,
        _ => unreachable!("Cartesian component is in 0..3"),
    }
}

fn apply_frederiksen(forces: &mut Array2<Real>, atom: usize) {
    for axis in 0..3 {
        let total = (0..forces.nrows())
            .map(|row| forces[[row, axis]])
            .sum::<Real>();
        forces[[atom, axis]] -= total;
    }
}

fn infrared_intensities(vibrations: &VibrationsData, dpdx: &Array2<Real>) -> Vec<Real> {
    let eigenvectors = vibrations.eigenvectors();
    let mass_weights = vibrations.mass_weights();
    let ndof = eigenvectors.nrows();
    let mut dpdq = dpdx.clone();
    for row in 0..ndof {
        for axis in 0..3 {
            dpdq[[row, axis]] *= mass_weights[row];
        }
    }

    (0..ndof)
        .map(|mode| {
            let mut derivative = [0.0; 3];
            for row in 0..ndof {
                for axis in 0..3 {
                    derivative[axis] += eigenvectors[[row, mode]] * dpdq[[row, axis]];
                }
            }
            derivative.iter().map(|value| value * value).sum()
        })
        .collect()
}

fn project_polarizability_derivatives(
    vibrations: &VibrationsData,
    dalpha_dx: &Array3<Real>,
) -> Array3<Real> {
    let eigenvectors = vibrations.eigenvectors();
    let mass_weights = vibrations.mass_weights();
    let ndof = eigenvectors.nrows();
    let mut mode_derivatives = Array3::<Real>::zeros((ndof, 3, 3));

    for mode in 0..ndof {
        for row in 0..ndof {
            let coefficient = eigenvectors[[row, mode]] * mass_weights[row];
            for i in 0..3 {
                for j in 0..3 {
                    mode_derivatives[[mode, i, j]] += coefficient * dalpha_dx[[row, i, j]];
                }
            }
        }
    }

    mode_derivatives
}

fn project_response_derivatives(
    vibrations: &VibrationsData,
    dresponse_dx: &Array4<Real>,
) -> Array4<Real> {
    let eigenvectors = vibrations.eigenvectors();
    let mass_weights = vibrations.mass_weights();
    let ndof = eigenvectors.nrows();
    let nfrequency = dresponse_dx.shape()[0];
    let mut mode_derivatives = Array4::<Real>::zeros((nfrequency, ndof, 3, 3));

    for frequency in 0..nfrequency {
        for mode in 0..ndof {
            for row in 0..ndof {
                let coefficient = eigenvectors[[row, mode]] * mass_weights[row];
                for i in 0..3 {
                    for j in 0..3 {
                        mode_derivatives[[frequency, mode, i, j]] +=
                            coefficient * dresponse_dx[[frequency, row, i, j]];
                    }
                }
            }
        }
    }

    mode_derivatives
}

fn raman_invariants(mode_derivatives: &Array3<Real>) -> Vec<RamanInvariants> {
    let nmodes = mode_derivatives.shape()[0];
    (0..nmodes)
        .map(|mode| raman_invariant_from_components(|i, j| mode_derivatives[[mode, i, j]]))
        .collect()
}

fn raman_invariants_by_frequency(mode_derivatives: &Array4<Real>) -> Vec<Vec<RamanInvariants>> {
    let nfrequency = mode_derivatives.shape()[0];
    let nmodes = mode_derivatives.shape()[1];
    (0..nfrequency)
        .map(|frequency| {
            (0..nmodes)
                .map(|mode| {
                    raman_invariant_from_components(|i, j| {
                        mode_derivatives[[frequency, mode, i, j]]
                    })
                })
                .collect()
        })
        .collect()
}

fn raman_invariant_from_components<F>(component: F) -> RamanInvariants
where
    F: Fn(usize, usize) -> Real,
{
    let axx = component(0, 0);
    let ayy = component(1, 1);
    let azz = component(2, 2);
    let axy = component(0, 1);
    let ayx = component(1, 0);
    let axz = component(0, 2);
    let azx = component(2, 0);
    let ayz = component(1, 2);
    let azy = component(2, 1);

    let alpha2 = (axx + ayy + azz).powi(2) / 9.0;
    let delta2 = 0.75 * ((axy - ayx).powi(2) + (axz - azx).powi(2) + (ayz - azy).powi(2));
    let gamma2 = 0.75 * ((axy + ayx).powi(2) + (axz + azx).powi(2) + (ayz + azy).powi(2))
        + 0.5 * ((axx - ayy).powi(2) + (axx - azz).powi(2) + (ayy - azz).powi(2));

    RamanInvariants {
        alpha2,
        gamma2,
        delta2,
    }
}

fn raman_activities(
    invariants: &[RamanInvariants],
    asymmetric_anisotropy_weight: Real,
) -> Vec<Real> {
    invariants
        .iter()
        .map(|invariant| {
            (45.0 * invariant.alpha2
                + asymmetric_anisotropy_weight * invariant.delta2
                + 7.0 * invariant.gamma2)
                * RAMAN_ACTIVITY_AU_TO_ANGSTROM4_PER_AMU
        })
        .collect()
}

fn raman_activities_by_frequency(
    invariants: &[Vec<RamanInvariants>],
    asymmetric_anisotropy_weight: Real,
) -> Vec<Vec<Real>> {
    invariants
        .iter()
        .map(|invariants| raman_activities(invariants, asymmetric_anisotropy_weight))
        .collect()
}

fn linspace(start: Real, end: Real, npts: usize) -> Vec<Real> {
    if npts == 1 {
        return vec![start];
    }
    let step = (end - start) / (npts as Real - 1.0);
    (0..npts)
        .map(|index| start + index as Real * step)
        .collect()
}
