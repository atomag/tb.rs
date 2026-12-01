//! ALPB/GBSA reference parameter data backed by the shared `solvation` crate.
//!
//! Reference: `tblite/src/tblite/solvation/data/alpb.f90`

use mctc::env::{Error, Real, Result};
use ndarray::Array1;
use solvation::parameters::{
    canonical_parameter_solvent, lookup_alpb_parameters, ParameterFlavor, ParameterSet,
};

use crate::solvation::alpb::{AlpbFlavor, AlpbReferenceMethod};

#[derive(Debug, Clone)]
pub(crate) struct ReferenceAlpbData {
    pub(crate) epsilon: Real,
    pub(crate) born_scaling: Real,
    pub(crate) born_offset: Real,
    pub(crate) descreening: Array1<Real>,
}

pub(crate) fn load_alpb_parameters(
    solvent_name: &str,
    method: AlpbReferenceMethod,
    flavor: AlpbFlavor,
) -> Result<ReferenceAlpbData> {
    let canonical = canonical_parameter_solvent(solvent_name).ok_or_else(|| {
        Error::InvalidInput(format!(
            "Unknown solvent alias for ALPB/GBSA reference data: {}",
            solvent_name
        ))
    })?;
    let leaf_flavor = match flavor {
        AlpbFlavor::Alpb => ParameterFlavor::Alpb,
        AlpbFlavor::Gbsa => ParameterFlavor::Gbsa,
    };
    let rec = lookup_alpb_parameters(canonical, leaf_flavor, ParameterSet::Standard).map_err(|_| {
        Error::InvalidInput(format!(
            "Unsupported ALPB/GBSA solvent for {:?} {:?}: {}",
            method, flavor, solvent_name
        ))
    })?;
    Ok(ReferenceAlpbData {
        epsilon: rec.epsilon,
        born_scaling: rec.born_scaling,
        born_offset: rec.born_offset_bohr,
        descreening: Array1::from(rec.descreening.to_vec()),
    })
}
