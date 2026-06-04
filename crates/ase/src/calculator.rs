use crate::{Atoms, Error, Result};
use mctc::env::Real;
use ndarray::{Array1, Array2};
use tblite::wavefunction::Wavefunction;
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

    pub(crate) fn optimize_settings(&self) -> tblite::xtb::optimization::OptimizationSettings {
        let mut settings = tblite::xtb::optimization::OptimizationSettings::default();
        settings.accuracy = self.accuracy.clone();
        settings
    }
}

impl Calculator for TbCalculator {
    fn calculate(&mut self, atoms: &Atoms, properties: &[&str]) -> Result<Calculation> {
        let compute_gradient = properties
            .iter()
            .any(|property| matches!(*property, "forces" | "gradient" | "stress"));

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
        let calculation = Calculation::from_singlepoint(result);
        self.last = Some(calculation.clone());
        Ok(calculation)
    }
}
