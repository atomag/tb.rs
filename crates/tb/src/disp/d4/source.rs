//! The public D4 adapter always has a CPU model. Resident SCF borrows device buffers.

use super::{D4Dispersion, RealspaceCutoff};
use crate::disp::{DispersionCorrection, DispersionKind};
use crate::error::{Error, Result};
use dispersion::d3::D3Dispersion;
use mctc::{env::Real, io::Structure};
#[cfg(feature = "webgpu")]
use std::sync::{Arc, OnceLock};

pub(crate) enum SystemDispersion {
    Host(DispersionCorrection),
    #[cfg(feature = "webgpu")]
    Resident(Arc<ResidentD4>),
}

#[cfg(feature = "webgpu")]
pub(crate) struct ResidentD4 {
    pub(crate) owners: wgpu::Buffer,
    pub(crate) species: wgpu::Buffer,
    pub(crate) table: wgpu::Buffer,
    pub(crate) radii: wgpu::Buffer,
    pub(crate) reference_count: usize,
    pub(crate) max_reference_count: u32,
    pub(crate) atom_species: Vec<u32>,
    pub(crate) charge: Vec<[f32; 4]>,
    pub(crate) moments: Vec<f32>,
    pub(crate) cutoff: RealspaceCutoff,
    pub(crate) widths: [Real; 2],
    pub(crate) host: OnceLock<DispersionCorrection>,
}

impl From<DispersionCorrection> for SystemDispersion {
    fn from(value: DispersionCorrection) -> Self {
        Self::Host(value)
    }
}

impl From<D3Dispersion> for SystemDispersion {
    fn from(value: D3Dispersion) -> Self {
        Self::Host(value.into())
    }
}

impl From<D4Dispersion> for SystemDispersion {
    fn from(value: D4Dispersion) -> Self {
        Self::Host(value.into())
    }
}

impl SystemDispersion {
    pub(crate) fn kind(&self) -> DispersionKind {
        match self {
            Self::Host(owner) => owner.kind(),
            #[cfg(feature = "webgpu")]
            Self::Resident(_) => DispersionKind::D4,
        }
    }

    pub(crate) fn model_name(&self) -> &'static str {
        match self {
            Self::Host(owner) => owner.model_name(),
            #[cfg(feature = "webgpu")]
            Self::Resident(_) => "DFT-D4",
        }
    }

    #[cfg(feature = "webgpu")]
    pub(crate) fn resident(&self) -> Result<&Arc<ResidentD4>> {
        match self {
            Self::Resident(owner) => Ok(owner),
            Self::Host(_) => Err(Error::InvalidInput("missing resident revD4 references".into())),
        }
    }

    /// Only explicit host properties and CPU calculations need the f64 model.
    pub(crate) fn host(&self, _structure: &Structure) -> Result<&DispersionCorrection> {
        match self {
            Self::Host(owner) => Ok(owner),
            #[cfg(feature = "webgpu")]
            Self::Resident(owner) => {
                if let Some(host) = owner.host.get() {
                    return Ok(host);
                }
                let model = D4Dispersion::from_gxtb(_structure)
                    .with_cutoff(owner.cutoff)?
                    .with_cutoff_widths(owner.widths)?;
                Ok(owner.host.get_or_init(|| model.into()))
            }
        }
    }

    /// The CPU runtime and explicit parity diagnostics own their reference calculation.
    pub(crate) fn host_scf_model(&self, structure: &Structure) -> Result<Option<D4Dispersion>> {
        match self {
            Self::Host(owner) => owner.scf_d4()
                .map(|model| model.rebuilt_for_geometry(structure)).transpose(),
            #[cfg(feature = "webgpu")]
            Self::Resident(owner) => Ok(Some(D4Dispersion::from_gxtb(structure)
                .with_cutoff(owner.cutoff)?
                .with_cutoff_widths(owner.widths)?)),
        }
    }

    pub(crate) fn rebuilt_for_geometry(&self, structure: &Structure) -> Result<Self> {
        match self {
            Self::Host(owner) => Ok(owner.rebuilt_for_geometry(structure)?.into()),
            #[cfg(feature = "webgpu")]
            Self::Resident(owner) => Ok(Self::Resident(Arc::clone(owner))),
        }
    }

    pub(crate) fn with_cutoff(self, cutoff: RealspaceCutoff, widths: [Real; 2]) -> Result<Self> {
        match self {
            Self::Host(DispersionCorrection::D4(model)) => {
                Ok((*model).with_cutoff(cutoff)?.with_cutoff_widths(widths)?.into())
            }
            _ => Err(Error::InvalidInput("g-xTB cutoffs require native revD4".into())),
        }
    }
}
