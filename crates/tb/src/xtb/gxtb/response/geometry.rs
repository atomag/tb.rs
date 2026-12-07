//! Geometry-owned response layouts. All physical response contractions run on device.
use super::resident::{Rows, Sources};
use crate::error::{Error, Result};
use crate::xtb::gxtb::{Model, PreparedSystem};
use mctc::io::{PeriodicBoundary, Structure};

#[derive(Debug)]
pub(crate) struct GeometryResponse {
    pub sources: Sources,
    pub rows: Rows,
}

impl GeometryResponse {
    pub(crate) fn prepare(
        model: &Model, components: &PreparedSystem, structure: &Structure,
        integral_cutoff: f64,
    ) -> Result<Self> {
        if structure.periodic != PeriodicBoundary::Bulk || !integral_cutoff.is_finite()
            || integral_cutoff <= 0.0 || integral_cutoff >= 1.0
        {
            return Err(Error::InvalidInput("resident nuclear response requires bulk Gamma-point geometry and a valid integral cutoff".into()));
        }
        let nat = structure.natoms;
        let normal = &components.acp_basis;
        let sources = Sources::new(normal.nao(), normal.nsh, nat, nat)?;
        let rows = Rows::new(nat)?;
        if model.atomic_numbers().len() != nat {
            return Err(Error::InvalidInput("resident response atom ownership mismatch".into()));
        }
        Ok(Self { sources, rows })
    }
}
