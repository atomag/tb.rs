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
use tblite::xtb::singlepoint::{xtb_singlepoint, AccuracySettings, SinglepointResult};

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
    fn from_singlepoint(result: SinglepointResult) -> Self {
        let forces = result
            .gradient
            .as_ref()
            .map(|gradient| gradient.mapv(|value| -value));
        Self {
            energy: result.energy,
            energies: result.energies,
            classical_energy: result.classical_energy,
            scf_energy: result.scf_energy,
            gradient: result.gradient,
            forces,
            stress: result.stress,
            dipole: None,
            converged: result.converged,
            iterations: result.iterations,
        }
    }
}

pub struct TbCalculator {
    method: Method,
    inner: XtbCalculator,
    wavefunction: Option<Wavefunction>,
    accuracy: AccuracySettings,
    last: Option<Calculation>,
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
            accuracy: AccuracySettings::default(),
            last: None,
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
        self.last = None;
        &mut self.accuracy
    }

    pub fn with_accuracy(mut self, accuracy: AccuracySettings) -> Self {
        self.accuracy = accuracy;
        self.last = None;
        self
    }

    pub fn with_spin_polarization(mut self, atoms: &Atoms) -> Self {
        self.inner = self.inner.with_spin_polarization(atoms.structure());
        self.wavefunction = None;
        self.last = None;
        self
    }

    pub fn reset(&mut self) {
        self.wavefunction = None;
        self.last = None;
    }

    pub fn property_capabilities(&self) -> PropertyCapabilities {
        TbliteCalculator::capabilities(&self.inner)
    }

    pub fn compute_property(
        &self,
        atoms: &Atoms,
        request: PropertyRequest,
    ) -> Result<PropertyResult> {
        Ok(TbliteCalculator::compute_property(
            &self.inner,
            atoms.structure(),
            request,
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
}

impl Calculator for TbCalculator {
    fn property_capabilities(&self) -> PropertyCapabilities {
        TbCalculator::property_capabilities(self)
    }

    fn compute_property(
        &mut self,
        atoms: &Atoms,
        request: PropertyRequest,
    ) -> Result<PropertyResult> {
        TbCalculator::compute_property(self, atoms, request)
    }

    fn calculate(&mut self, atoms: &Atoms, properties: &[&str]) -> Result<Calculation> {
        let compute_gradient = properties
            .iter()
            .any(|property| matches!(*property, "forces" | "gradient" | "stress"));
        let compute_dipole = properties.iter().any(|property| *property == "dipole");

        let mut accuracy = self.accuracy.clone();
        accuracy.compute_gradient = compute_gradient;

        let wfn = match self.wavefunction.as_mut() {
            Some(wfn) => wfn,
            None => {
                self.wavefunction = Some(Wavefunction::new(&self.inner.basis, atoms.structure())?);
                self.wavefunction
                    .as_mut()
                    .expect("wavefunction was inserted")
            }
        };

        let result = xtb_singlepoint(atoms.structure(), &self.inner, wfn, accuracy)?;
        let mut calculation = Calculation::from_singlepoint(result);
        if compute_dipole {
            calculation.dipole = Some(molecular_dipole_from_wavefunction(atoms, wfn)?);
        }
        self.last = Some(calculation.clone());
        Ok(calculation)
    }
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
