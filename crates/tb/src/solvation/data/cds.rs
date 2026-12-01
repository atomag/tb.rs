//! CDS reference parameter data backed by the shared `solvation` crate.
//!
//! Reference: `tblite/src/tblite/solvation/data/cds.f90`

use mctc::env::{Error, Real, Result};
use ndarray::Array1;
use solvation::parameters::{lookup_cds_parameters, ParameterFlavor, ParameterSet};

use crate::solvation::data::canonical_solvent_key;
use crate::solvation::input::MethodFamily;
use crate::solvation::Solvent;

#[derive(Debug, Clone)]
pub(crate) struct CdsParameterSet {
    pub(crate) probe_radius: Real,
    pub(crate) tension: Array1<Real>,
    pub(crate) hbond: Array1<Real>,
}

pub(crate) fn load_cds_parameters(
    solvent: &Solvent,
    method: MethodFamily,
    alpb: bool,
) -> Result<CdsParameterSet> {
    let normalized = canonical_solvent_key(solvent.name);
    let leaf_flavor = if alpb {
        ParameterFlavor::Alpb
    } else {
        ParameterFlavor::Gbsa
    };
    let rec = lookup_cds_parameters(&normalized, leaf_flavor, ParameterSet::Standard).map_err(|_| {
        Error::InvalidInput(format!(
            "Unsupported CDS solvent parameters for {} ({:?}, alpb={})",
            normalized, method, alpb
        ))
    })?;
    Ok(CdsParameterSet {
        probe_radius: rec.probe_radius_angstrom,
        tension: Array1::from_vec(rec.tension.to_vec()),
        hbond: Array1::from_vec(rec.hbond.to_vec()),
    })
}
