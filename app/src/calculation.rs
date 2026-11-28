use anyhow::{anyhow, Result};
use mctc::env::Real;
use mctc::io::Structure;
use tb::ceh::CehCalculation;
use tb::electronic::ElectronicState;
use tb::properties::{PropertyRequest, PropertyResult};
use tb::xtb::gxtb::GxtbCalculation;
use tb::xtb::optimization::{OptimizationResult, OptimizationSettings};
use tb::xtb::singlepoint::{ElectronicTemperature, ScfOptions};
use tb::xtb::XtbCalculation;
use tb::xtb::{EnergyResult, GradientResult, StateReuse};

/// Closed application dispatch over concrete calculation sessions.
pub(super) enum AppCalculation {
    Xtb(XtbCalculation),
    Ceh(CehCalculation),
}

impl AppCalculation {
    pub(super) fn energy(&mut self, options: &ScfOptions) -> Result<EnergyResult> {
        match self {
            Self::Xtb(calculation) => calculation.energy(options).map_err(Into::into),
            Self::Ceh(calculation) => calculation.energy(options).map_err(Into::into),
        }
    }

    pub(super) fn gradient(&mut self, options: &ScfOptions) -> Result<GradientResult> {
        match self {
            Self::Xtb(calculation) => calculation.gradient(options).map_err(Into::into),
            Self::Ceh(_) => Err(anyhow!("CEH does not provide analytical nuclear gradients")),
        }
    }

    pub(super) fn nuclear_hessian(
        &mut self,
        options: &ScfOptions,
    ) -> Result<ndarray::Array2<Real>> {
        match self {
            Self::Xtb(calculation) => calculation.nuclear_hessian(options).map_err(Into::into),
            Self::Ceh(_) => Err(anyhow!("CEH does not provide nuclear Hessians")),
        }
    }

    pub(super) fn property(
        &mut self,
        request: PropertyRequest,
        options: &ScfOptions,
    ) -> tb::Result<PropertyResult> {
        match self {
            Self::Xtb(calculation) => calculation.property(request, options),
            Self::Ceh(_) => Err(tb::Error::UnsupportedProperty(
                "CEH does not provide the requested property".to_string(),
            )),
        }
    }

    pub(super) fn optimize(
        &mut self,
        settings: &OptimizationSettings,
    ) -> Result<OptimizationResult> {
        match self {
            Self::Xtb(calculation) => calculation.optimize(settings).map_err(Into::into),
            Self::Ceh(_) => Err(anyhow!(
                "CEH does not provide analytical optimization gradients"
            )),
        }
    }

    pub(super) fn replace_structure(
        &mut self,
        structure: Structure,
        reuse: StateReuse,
    ) -> Result<()> {
        match self {
            Self::Xtb(calculation) => calculation
                .replace_structure(structure, reuse)
                .map_err(Into::into),
            Self::Ceh(calculation) => calculation
                .replace_structure(structure, reuse)
                .map_err(Into::into),
        }
    }

    pub(super) fn structure(&self) -> &Structure {
        match self {
            Self::Xtb(calculation) => calculation.structure(),
            Self::Ceh(calculation) => calculation.structure(),
        }
    }

    pub(super) fn basis(&self) -> &tb::basis::BasisSet {
        match self {
            Self::Xtb(calculation) => calculation.basis(),
            Self::Ceh(calculation) => calculation.basis(),
        }
    }

    pub(super) fn state(&self) -> tb::Result<Option<&ElectronicState>> {
        match self {
            Self::Xtb(calculation) => calculation.state(),
            Self::Ceh(calculation) => Ok(calculation.state()),
        }
    }

    pub(super) const fn is_xtb(&self) -> bool {
        matches!(self, Self::Xtb(_))
    }

    pub(super) fn as_gxtb(&self) -> Option<&GxtbCalculation> {
        match self {
            Self::Xtb(XtbCalculation::Gxtb(calculation)) => Some(calculation),
            Self::Xtb(XtbCalculation::Gfn2(_)) | Self::Ceh(_) => None,
        }
    }

    pub(super) fn electronic_temperature(
        &self,
        temperature: ElectronicTemperature,
    ) -> Result<Real> {
        match self {
            Self::Xtb(calculation) => calculation.temperature(temperature).map_err(Into::into),
            Self::Ceh(_) => match temperature {
                ElectronicTemperature::MethodDefault => Ok(0.0),
                ElectronicTemperature::Explicit(value) => Ok(value),
            },
        }
    }
}
