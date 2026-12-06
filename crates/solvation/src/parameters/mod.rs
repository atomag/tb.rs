//! Static continuum-solvation parameter tables (Ehlert et al., JCTC 2021).
//!
//! All 25 ALPB and 14 GBSA solvents are stored as compile-time Rust constants
//! with zero runtime file parsing. Selection is explicit via [`ParameterFlavor`]
//! and [`ParameterSet`].

mod alpb;
mod cds;
mod shift;

pub use alpb::AlpbParameterRecord;
pub use cds::CdsParameterRecord;
pub use shift::ShiftParameterRecord;

use crate::{SolvationError, SolvationResult};
use serde::{Deserialize, Serialize};

/// Continuum parameterization flavor for bundled static tables.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ParameterFlavor {
    /// Analytical Linearized Poisson-Boltzmann (25 solvents).
    #[default]
    Alpb,
    /// Generalized Born Surface Area (14 solvents).
    Gbsa,
}

/// Published parameter-set provenance for bundled ALPB/GBSA/CDS/Shift tables.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ParameterSet {
    /// Standard ALPB/GBSA parameterization (Ehlert et al., JCTC 2021; multipole tight-binding reference).
    #[default]
    Standard,
}

/// Normalize a user solvent name/alias into the canonical static-table key.
pub fn canonical_parameter_solvent(name: &str) -> Option<&'static str> {
    let normalized: String = name
        .chars()
        .filter(|ch| ch.is_ascii_alphanumeric())
        .map(|ch| ch.to_ascii_lowercase())
        .collect();
    match normalized.as_str() {
        "acetone" => Some("acetone"),
        "acetonitrile" => Some("acetonitrile"),
        "aniline" => Some("aniline"),
        "benzaldehyde" => Some("benzaldehyde"),
        "benzene" => Some("benzene"),
        "ch2cl2" | "dichlormethane" | "dichloromethane" | "methylenechloride" => Some("ch2cl2"),
        "chcl3" | "chloroform" => Some("chcl3"),
        "cs2" | "carbondisulfide" => Some("cs2"),
        "dioxane" | "14dioxane" => Some("dioxane"),
        "dmf" | "dimethylformamide" | "nn-dimethylformamide" | "nndimethylformamide" => Some("dmf"),
        "dmso" | "dimethylsulfoxide" => Some("dmso"),
        "ethanol" => Some("ethanol"),
        "ether" | "diethylether" => Some("ether"),
        "ethylacetate" => Some("ethylacetate"),
        "furan" | "furane" => Some("furane"),
        "hexadecane" | "nhexadecane" => Some("hexadecane"),
        "hexane" | "nhexan" | "nhexane" => Some("hexane"),
        "h2o" | "water" => Some("water"),
        "methanol" => Some("methanol"),
        "nitromethane" => Some("nitromethane"),
        "octanol" | "1octanol" | "noctanol" => Some("octanol"),
        "phenol" => Some("phenol"),
        "tetrahydrofuran" | "thf" => Some("thf"),
        "toluene" => Some("toluene"),
        "woctanol" | "wetoctanol" => Some("woctanol"),
        _ => None,
    }
}

/// List canonical solvent keys available for `(flavor, set)`.
pub fn parameterized_solvents(flavor: ParameterFlavor, set: ParameterSet) -> Vec<&'static str> {
    alpb::ALPB_RECORDS
        .iter()
        .filter(|r| r.flavor == flavor && r.set == set)
        .map(|r| r.solvent)
        .collect()
}

/// Look up static ALPB/GBSA Born-radii parameters for `(solvent, flavor, set)`.
pub fn lookup_alpb_parameters(
    solvent: &str,
    flavor: ParameterFlavor,
    set: ParameterSet,
) -> SolvationResult<&'static AlpbParameterRecord> {
    let key = canonical_parameter_solvent(solvent).ok_or_else(|| {
        SolvationError::InvalidInput(format!(
            "no static ALPB/GBSA parameters for solvent '{solvent}'"
        ))
    })?;
    alpb::ALPB_RECORDS
        .iter()
        .find(|r| r.solvent == key && r.flavor == flavor && r.set == set)
        .ok_or_else(|| {
            SolvationError::InvalidInput(format!(
                "unsupported solvent '{solvent}' for {flavor:?}/{set:?} ALPB parameters"
            ))
        })
}

/// Look up static CDS surface tension and hydrogen-bonding parameters for `(solvent, flavor, set)`.
pub fn lookup_cds_parameters(
    solvent: &str,
    flavor: ParameterFlavor,
    set: ParameterSet,
) -> SolvationResult<&'static CdsParameterRecord> {
    let key = canonical_parameter_solvent(solvent).ok_or_else(|| {
        SolvationError::InvalidInput(format!("no static CDS parameters for solvent '{solvent}'"))
    })?;
    cds::CDS_RECORDS
        .iter()
        .find(|r| r.solvent == key && r.flavor == flavor && r.set == set)
        .ok_or_else(|| {
            SolvationError::InvalidInput(format!(
                "unsupported solvent '{solvent}' for {flavor:?}/{set:?} CDS parameters"
            ))
        })
}

/// Look up static reference-state shift parameters for `(solvent, flavor, set)`.
pub fn lookup_shift_parameters(
    solvent: &str,
    flavor: ParameterFlavor,
    set: ParameterSet,
) -> SolvationResult<&'static ShiftParameterRecord> {
    let key = canonical_parameter_solvent(solvent).ok_or_else(|| {
        SolvationError::InvalidInput(format!(
            "no static shift parameters for solvent '{solvent}'"
        ))
    })?;
    shift::SHIFT_RECORDS
        .iter()
        .find(|r| r.solvent == key && r.flavor == flavor && r.set == set)
        .ok_or_else(|| {
            SolvationError::InvalidInput(format!(
                "unsupported solvent '{solvent}' for {flavor:?}/{set:?} shift parameters"
            ))
        })
}
