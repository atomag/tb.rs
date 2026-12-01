//! Solvent/state free-energy shift reference data backed by the shared `solvation` crate.
//!
//! Reference: `tblite/src/tblite/solvation/data/shift.f90`

use mctc::env::{Error, Real, Result};
use solvation::parameters::{lookup_shift_parameters, ParameterFlavor, ParameterSet};

use crate::solvation::data::canonical_solvent_key;
use crate::solvation::input::MethodFamily;
use crate::solvation::Solvent;

#[derive(Debug, Clone)]
pub(crate) struct ShiftParameterSet {
    pub(crate) molar_mass: Real,
    pub(crate) density: Real,
    pub(crate) gshift: Real,
}

pub(crate) fn load_shift_parameters(
    solvent: &Solvent,
    method: MethodFamily,
    alpb: bool,
) -> Result<ShiftParameterSet> {
    let normalized = canonical_solvent_key(solvent.name);
    let leaf_flavor = if alpb {
        ParameterFlavor::Alpb
    } else {
        ParameterFlavor::Gbsa
    };
    let rec = lookup_shift_parameters(&normalized, leaf_flavor, ParameterSet::Standard).map_err(|_| {
        Error::InvalidInput(format!(
            "Unsupported shift parameters for method={:?} alpb={} solvent={}",
            method, alpb, normalized
        ))
    })?;
    Ok(ShiftParameterSet {
        molar_mass: rec.molar_mass,
        density: rec.density,
        gshift: rec.gshift_hartree,
    })
}
