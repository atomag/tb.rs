use crate::cache::AtomsCacheKey;
use crate::electronic::{EigenvalueSpectrum, ElectronicStructureCalculator};
use crate::{Atoms, Error, Result};
use mctc::env::Real;
use nalgebra::Vector3;
use ndarray::{Array1, Array2};
use tblite::calculator::Calculator as TbliteCalculator;
use tblite::properties::{
    AtomicPolarizabilities, AtomicPolarizabilityMethod, ExcitationRequest, ExcitationSpectrum,
    MolecularPolarizability, PolarizabilityRequest, PropertyCapabilities, PropertyRequest,
    PropertyResult, TransitionResponse, TransitionResponseRequest,
};
use tblite::wavefunction::{get_molecular_dipole_moment, Wavefunction};
use tblite::xtb::calculator::XtbCalculator;
use tblite::xtb::singlepoint::{xtb_singlepoint_with_overlap, AccuracySettings, SinglepointResult};

/// xTB method selection for the tb.rs backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Method {
    Gfn2,
    Gfn1,
    Ipea1,
}

/// ASE-style mutable calculator interface.
pub trait Calculator {
    fn calculate(&mut self, atoms: &Atoms, properties: &[&str]) -> Result<Calculation>;

    fn cache_generation(&self) -> u64 {
        0
    }

    fn property_capabilities(&self) -> PropertyCapabilities {
        PropertyCapabilities::default()
    }

    fn compute_property(
        &mut self,
        _atoms: &Atoms,
        request: PropertyRequest,
    ) -> Result<PropertyResult> {
        Err(Error::MissingProperty(format!("{request:?}")))
    }

    fn get_potential_energy(&mut self, atoms: &Atoms) -> Result<Real> {
        Ok(self.calculate(atoms, &["energy"])?.energy)
    }

    fn get_forces(&mut self, atoms: &Atoms) -> Result<Array2<Real>> {
        self.calculate(atoms, &["forces"])?
            .forces
            .ok_or_else(|| Error::MissingProperty("forces".to_string()))
    }

    fn get_stress(&mut self, atoms: &Atoms) -> Result<Array2<Real>> {
        self.calculate(atoms, &["stress"])?
            .stress
            .ok_or_else(|| Error::MissingProperty("stress".to_string()))
    }

    fn get_dipole_moment(&mut self, atoms: &Atoms) -> Result<Vector3<Real>> {
        self.calculate(atoms, &["dipole"])?
            .dipole
            .ok_or_else(|| Error::MissingProperty("dipole".to_string()))
    }

    fn get_atomic_polarizabilities(
        &mut self,
        atoms: &Atoms,
        method: AtomicPolarizabilityMethod,
    ) -> Result<AtomicPolarizabilities> {
        expect_atomic_polarizabilities(
            self.compute_property(atoms, PropertyRequest::AtomicPolarizabilities(method))?,
        )
    }

    fn get_molecular_polarizability(
        &mut self,
        atoms: &Atoms,
        request: PolarizabilityRequest,
    ) -> Result<MolecularPolarizability> {
        expect_molecular_polarizability(
            self.compute_property(atoms, PropertyRequest::MolecularPolarizability(request))?,
        )
    }

    fn get_excitations(
        &mut self,
        atoms: &Atoms,
        request: ExcitationRequest,
    ) -> Result<ExcitationSpectrum> {
        expect_excitations(self.compute_property(atoms, PropertyRequest::Excitations(request))?)
    }

    fn get_transition_response(
        &mut self,
        atoms: &Atoms,
        request: TransitionResponseRequest,
    ) -> Result<TransitionResponse> {
        expect_transition_response(
            self.compute_property(atoms, PropertyRequest::TransitionResponse(request))?,
        )
    }
}

#[derive(Debug, Clone)]
pub struct Calculation {
    pub energy: Real,
    pub energies: Array1<Real>,
    pub classical_energy: Real,
    pub scf_energy: Real,
    pub gradient: Option<Array2<Real>>,
    pub forces: Option<Array2<Real>>,
    pub stress: Option<Array2<Real>>,
    pub dipole: Option<Vector3<Real>>,
    pub converged: bool,
    pub iterations: usize,
}

impl Calculation {
    fn from_singlepoint(result: SinglepointResult, needs: CalculationNeeds) -> Self {
        let mut gradient = result.gradient;
        let forces = if needs.forces {
            if needs.gradient {
                gradient
                    .as_ref()
                    .map(|gradient| gradient.mapv(|value| -value))
            } else {
                gradient.take().map(|mut gradient| {
                    gradient.mapv_inplace(|value| -value);
                    gradient
                })
            }
        } else {
            None
        };
        if !needs.gradient {
            gradient = None;
        }
        Self {
            energy: result.energy,
            energies: result.energies,
            classical_energy: result.classical_energy,
            scf_energy: result.scf_energy,
            gradient,
            forces,
            stress: result.stress,
            dipole: None,
            converged: result.converged,
            iterations: result.iterations,
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
struct CalculationNeeds {
    forces: bool,
    gradient: bool,
    stress: bool,
    dipole: bool,
    overlap: bool,
    unknown: bool,
}

impl CalculationNeeds {
    fn from_properties(properties: &[&str]) -> Self {
        let mut needs = Self::default();
        for property in properties {
            match *property {
                "energy" => {}
                "forces" => needs.forces = true,
                "gradient" => needs.gradient = true,
                "stress" => needs.stress = true,
                "dipole" => needs.dipole = true,
                "overlap" => needs.overlap = true,
                _ => needs.unknown = true,
            }
        }
        needs
    }

    fn compute_gradient(self) -> bool {
        self.forces || self.gradient || self.stress
    }

    fn is_satisfied_by(self, calculation: &Calculation, overlap_available: bool) -> bool {
        !self.unknown
            && (!self.forces || calculation.forces.is_some())
            && (!self.gradient || calculation.gradient.is_some())
            && (!self.stress || calculation.stress.is_some())
            && (!self.dipole || calculation.dipole.is_some())
            && (!self.overlap || overlap_available)
    }
}

pub struct TbCalculator {
    method: Method,
    inner: XtbCalculator,
    wavefunction: Option<Wavefunction>,
    /// AO overlap paired with `wavefunction`; kept private so callers cannot
    /// accidentally use a matrix from a different structure or basis ordering.
    overlap: Option<Array2<Real>>,
    electronic_spectrum: Option<EigenvalueSpectrum>,
    electronic_spectrum_key: Option<AtomsCacheKey>,
    electronic_spectrum_builds: usize,
    accuracy: AccuracySettings,
    last: Option<Calculation>,
    last_key: Option<AtomsCacheKey>,
    evaluations: usize,
    cache_generation: u64,
}

impl TbCalculator {
    pub fn new(method: Method, atoms: &Atoms) -> Result<Self> {
        let inner = match method {
            Method::Gfn2 => XtbCalculator::new_gfn2(atoms.structure())?,
            Method::Gfn1 => XtbCalculator::new_gfn1(atoms.structure())?,
            Method::Ipea1 => XtbCalculator::new_ipea1(atoms.structure())?,
        };

        Ok(Self {
            method,
            inner,
            wavefunction: None,
            overlap: None,
            electronic_spectrum: None,
            electronic_spectrum_key: None,
            electronic_spectrum_builds: 0,
            accuracy: AccuracySettings::default(),
            last: None,
            last_key: None,
            evaluations: 0,
            cache_generation: 0,
        })
    }

    pub fn method(&self) -> Method {
        self.method
    }

    pub fn tb(&self) -> &XtbCalculator {
        &self.inner
    }

    pub fn tb_mut(&mut self) -> &mut XtbCalculator {
        &mut self.inner
    }

    pub fn accuracy(&self) -> &AccuracySettings {
        &self.accuracy
    }

    pub fn accuracy_mut(&mut self) -> &mut AccuracySettings {
        self.invalidate_cache();
        &mut self.accuracy
    }

    pub fn with_accuracy(mut self, accuracy: AccuracySettings) -> Self {
        self.accuracy = accuracy;
        self.invalidate_cache();
        self
    }

    pub fn with_spin_polarization(mut self, atoms: &Atoms) -> Self {
        self.inner = self.inner.with_spin_polarization(atoms.structure());
        self.invalidate_cache();
        self
    }

    pub fn reset(&mut self) {
        self.invalidate_cache();
    }

    fn invalidate_cache(&mut self) {
        self.wavefunction = None;
        self.overlap = None;
        self.electronic_spectrum = None;
        self.electronic_spectrum_key = None;
        self.last = None;
        self.last_key = None;
        self.cache_generation = self.cache_generation.wrapping_add(1);
    }

    pub fn evaluations(&self) -> usize {
        self.evaluations
    }

    pub fn electronic_spectrum_builds(&self) -> usize {
        self.electronic_spectrum_builds
    }

    pub fn clear_evaluations(&mut self) {
        self.evaluations = 0;
        self.electronic_spectrum_builds = 0;
    }

    pub fn wavefunction(&self) -> Option<&Wavefunction> {
        self.wavefunction.as_ref()
    }

    pub fn property_capabilities(&self) -> PropertyCapabilities {
        TbliteCalculator::capabilities(&self.inner)
    }

    pub fn compute_property(
        &self,
        atoms: &Atoms,
        request: PropertyRequest,
    ) -> Result<PropertyResult> {
        Ok(self.inner.compute_property_with_accuracy(
            atoms.structure(),
            request,
            Some(&self.accuracy),
        )?)
    }

    pub fn get_atomic_polarizabilities(
        &self,
        atoms: &Atoms,
        method: AtomicPolarizabilityMethod,
    ) -> Result<AtomicPolarizabilities> {
        expect_atomic_polarizabilities(
            self.compute_property(atoms, PropertyRequest::AtomicPolarizabilities(method))?,
        )
    }

    pub fn get_molecular_polarizability(
        &self,
        atoms: &Atoms,
        request: PolarizabilityRequest,
    ) -> Result<MolecularPolarizability> {
        expect_molecular_polarizability(
            self.compute_property(atoms, PropertyRequest::MolecularPolarizability(request))?,
        )
    }

    pub fn get_excitations(
        &self,
        atoms: &Atoms,
        request: ExcitationRequest,
    ) -> Result<ExcitationSpectrum> {
        expect_excitations(self.compute_property(atoms, PropertyRequest::Excitations(request))?)
    }

    pub fn get_transition_response(
        &self,
        atoms: &Atoms,
        request: TransitionResponseRequest,
    ) -> Result<TransitionResponse> {
        expect_transition_response(
            self.compute_property(atoms, PropertyRequest::TransitionResponse(request))?,
        )
    }

    pub(crate) fn optimize_settings(&self) -> tblite::xtb::optimization::OptimizationSettings {
        let mut settings = tblite::xtb::optimization::OptimizationSettings::default();
        settings.accuracy = self.accuracy.clone();
        settings
    }

    fn calculate_ref(&mut self, atoms: &Atoms, properties: &[&str]) -> Result<&Calculation> {
        let needs = CalculationNeeds::from_properties(properties);
        let cache_hit = self
            .last_key
            .as_ref()
            .map(|key| key.matches_atoms(atoms))
            .unwrap_or(false)
            && self
                .last
                .as_ref()
                .map(|last| needs.is_satisfied_by(last, self.overlap.is_some()))
                .unwrap_or(false);
        if cache_hit {
            return self
                .last
                .as_ref()
                .ok_or_else(|| Error::MissingProperty("calculation cache".to_string()));
        }

        let key = AtomsCacheKey::new(atoms);
        let mut accuracy = self.accuracy.clone();
        accuracy.compute_gradient = needs.compute_gradient();

        let wfn = match self.wavefunction.as_mut() {
            Some(wfn) => wfn,
            None => {
                self.wavefunction = Some(Wavefunction::new(&self.inner.basis, atoms.structure())?);
                self.wavefunction
                    .as_mut()
                    .expect("wavefunction was inserted")
            }
        };

        let (result, overlap) =
            xtb_singlepoint_with_overlap(atoms.structure(), &self.inner, wfn, accuracy)?;
        self.evaluations += 1;
        self.electronic_spectrum = None;
        self.electronic_spectrum_key = None;

        let mut calculation = Calculation::from_singlepoint(result, needs);
        self.overlap = Some(overlap);
        if needs.dipole {
            calculation.dipole = Some(molecular_dipole_from_wavefunction(atoms, wfn)?);
        }
        self.last = Some(calculation);
        self.last_key = Some(key);
        self.last
            .as_ref()
            .ok_or_else(|| Error::MissingProperty("calculation cache".to_string()))
    }
}

impl ElectronicStructureCalculator for TbCalculator {
    fn eigenvalue_spectrum<'a>(&'a mut self, atoms: &Atoms) -> Result<&'a EigenvalueSpectrum> {
        let spectrum_cache_hit = self.electronic_spectrum.is_some()
            && self
                .electronic_spectrum_key
                .as_ref()
                .map(|key| key.matches_atoms(atoms))
                .unwrap_or(false);
        if spectrum_cache_hit {
            return self
                .electronic_spectrum
                .as_ref()
                .ok_or_else(|| Error::MissingProperty("electronic spectrum".to_string()));
        }

        self.calculate_ref(atoms, &["energy", "overlap"])?;
        let wavefunction = self
            .wavefunction
            .as_ref()
            .ok_or_else(|| Error::MissingProperty("wavefunction".to_string()))?;
        self.electronic_spectrum = Some(EigenvalueSpectrum::from_wavefunction(wavefunction)?);
        self.electronic_spectrum_key = Some(
            self.last_key
                .as_ref()
                .filter(|key| key.matches_atoms(atoms))
                .cloned()
                .unwrap_or_else(|| AtomsCacheKey::new(atoms)),
        );
        self.electronic_spectrum_builds += 1;
        self.electronic_spectrum
            .as_ref()
            .ok_or_else(|| Error::MissingProperty("electronic spectrum".to_string()))
    }

    fn get_overlap_matrix<'a>(&'a mut self, atoms: &Atoms) -> Result<&'a Array2<Real>> {
        self.calculate_ref(atoms, &["overlap"])?;
        self.overlap
            .as_ref()
            .ok_or_else(|| Error::MissingProperty("overlap matrix".to_string()))
    }
}

impl Calculator for TbCalculator {
    fn property_capabilities(&self) -> PropertyCapabilities {
        TbCalculator::property_capabilities(self)
    }

    fn cache_generation(&self) -> u64 {
        self.cache_generation
    }

    fn compute_property(
        &mut self,
        atoms: &Atoms,
        request: PropertyRequest,
    ) -> Result<PropertyResult> {
        TbCalculator::compute_property(self, atoms, request)
    }

    fn calculate(&mut self, atoms: &Atoms, properties: &[&str]) -> Result<Calculation> {
        Ok(self.calculate_ref(atoms, properties)?.clone())
    }
}

pub(crate) fn calculation_satisfies_properties(
    calculation: &Calculation,
    properties: &[&str],
) -> bool {
    CalculationNeeds::from_properties(properties).is_satisfied_by(calculation, false)
}

fn molecular_dipole_from_wavefunction(atoms: &Atoms, wfn: &Wavefunction) -> Result<Vector3<Real>> {
    let charges = wfn
        .qat
        .first()
        .ok_or_else(|| Error::MissingProperty("dipole charges".to_string()))?;
    let dipoles = wfn
        .dpat
        .first()
        .ok_or_else(|| Error::MissingProperty("atomic dipoles".to_string()))?;
    if charges.len() < atoms.len() || dipoles.nrows() < 3 || dipoles.ncols() < atoms.len() {
        return Err(Error::MissingProperty(
            "dipole wavefunction channels do not match atoms".to_string(),
        ));
    }

    let mut positions = Array2::<Real>::zeros((atoms.len(), 3));
    for (iat, position) in atoms.positions().iter().enumerate() {
        positions[[iat, 0]] = position.x;
        positions[[iat, 1]] = position.y;
        positions[[iat, 2]] = position.z;
    }
    let dipole = get_molecular_dipole_moment(charges, &positions, dipoles);
    Ok(Vector3::new(dipole[0], dipole[1], dipole[2]))
}

fn expect_atomic_polarizabilities(result: PropertyResult) -> Result<AtomicPolarizabilities> {
    match result {
        PropertyResult::AtomicPolarizabilities(values) => Ok(values),
        other => Err(Error::MissingProperty(format!(
            "atomic polarizabilities returned {other:?}"
        ))),
    }
}

fn expect_molecular_polarizability(result: PropertyResult) -> Result<MolecularPolarizability> {
    match result {
        PropertyResult::MolecularPolarizability(values) => Ok(values),
        other => Err(Error::MissingProperty(format!(
            "molecular polarizability returned {other:?}"
        ))),
    }
}

fn expect_excitations(result: PropertyResult) -> Result<ExcitationSpectrum> {
    match result {
        PropertyResult::Excitations(values) => Ok(values),
        other => Err(Error::MissingProperty(format!(
            "excitations returned {other:?}"
        ))),
    }
}

fn expect_transition_response(result: PropertyResult) -> Result<TransitionResponse> {
    match result {
        PropertyResult::TransitionResponse(values) => Ok(values),
        other => Err(Error::MissingProperty(format!(
            "transition response returned {other:?}"
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tblite::properties::AtomicPolarizabilityMethod;

    fn h2_atoms() -> Result<Atoms> {
        Atoms::from_symbols_positions_bohr(&["H", "H"], &[[0.0, 0.0, 0.0], [1.4, 0.0, 0.0]])
    }

    #[test]
    fn direct_atomic_polarizability_does_not_run_singlepoint() -> Result<()> {
        let atoms = h2_atoms()?;
        let calc = TbCalculator::new(Method::Gfn2, &atoms)?;

        assert!(calc.last.is_none());
        let values =
            calc.get_atomic_polarizabilities(&atoms, AtomicPolarizabilityMethod::D4Reference)?;

        assert_eq!(values.values_au.len(), atoms.len());
        assert!(calc.last.is_none());
        Ok(())
    }
}
