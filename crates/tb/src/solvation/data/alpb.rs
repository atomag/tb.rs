//! ALPB/GBSA reference parameter data.
//!
//! Reference: `tblite/src/tblite/solvation/data/alpb.f90`

use mctc::env::{Error, Real, Result};
use ndarray::Array1;

use crate::solvation::alpb::{AlpbFlavor, AlpbReferenceMethod};

const BOHR_PER_ANGSTROM: Real = 1.889_726_124_620_440_4;
const ALPB_OFFSET_SCALE: Real = 0.1 * BOHR_PER_ANGSTROM;
const ALPB_DESCREENING_LEN: usize = 94;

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
    let canonical = canonical_reference_solvent_name(solvent_name).ok_or_else(|| {
        Error::InvalidInput(format!(
            "Unknown solvent alias for ALPB/GBSA reference data: {}",
            solvent_name
        ))
    })?;
    let file = reference_parameter_file(flavor, canonical).ok_or_else(|| {
        Error::InvalidInput(format!(
            "Unsupported ALPB/GBSA solvent for {:?} {:?}: {}",
            method, flavor, solvent_name
        ))
    })?;
    let symbol = symbol_name(method, flavor, canonical);
    parse_reference_alpb_data(file, &symbol)
}

fn symbol_name(method: AlpbReferenceMethod, flavor: AlpbFlavor, canonical: &str) -> String {
    let prefix = match method {
        AlpbReferenceMethod::Gfn1 => "gfn1",
        AlpbReferenceMethod::Gfn2 => "gfn2",
    };
    match flavor {
        AlpbFlavor::Alpb => format!("{prefix}_alpb_{canonical}"),
        AlpbFlavor::Gbsa => format!("{prefix}_{canonical}"),
    }
}

fn canonical_reference_solvent_name(name: &str) -> Option<&'static str> {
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
        "dioxane" => Some("dioxane"),
        "dmf" | "dimethylformamide" => Some("dmf"),
        "dmso" | "dimethylsulfoxide" => Some("dmso"),
        "ethanol" => Some("ethanol"),
        "ether" | "diethylether" => Some("ether"),
        "ethylacetate" => Some("ethylacetate"),
        "furan" | "furane" => Some("furane"),
        "hexadecane" => Some("hexadecane"),
        "hexane" | "nhexan" | "nhexane" => Some("hexane"),
        "h2o" | "water" => Some("water"),
        "methanol" => Some("methanol"),
        "nitromethane" => Some("nitromethane"),
        "octanol" => Some("octanol"),
        "phenol" => Some("phenol"),
        "tetrahydrofuran" | "thf" => Some("thf"),
        "toluene" => Some("toluene"),
        "woctanol" => Some("woctanol"),
        _ => None,
    }
}

fn reference_parameter_file(flavor: AlpbFlavor, solvent: &str) -> Option<&'static str> {
    match (flavor, solvent) {
        (AlpbFlavor::Alpb, "acetone") => Some(include_str!(
            "../../../../../ref/tblite/src/tblite/solvation/data/alpb/param_alpb_acetone.fh"
        )),
        (AlpbFlavor::Alpb, "acetonitrile") => Some(include_str!(
            "../../../../../ref/tblite/src/tblite/solvation/data/alpb/param_alpb_acetonitrile.fh"
        )),
        (AlpbFlavor::Alpb, "aniline") => Some(include_str!(
            "../../../../../ref/tblite/src/tblite/solvation/data/alpb/param_alpb_aniline.fh"
        )),
        (AlpbFlavor::Alpb, "benzaldehyde") => Some(include_str!(
            "../../../../../ref/tblite/src/tblite/solvation/data/alpb/param_alpb_benzaldehyde.fh"
        )),
        (AlpbFlavor::Alpb, "benzene") => Some(include_str!(
            "../../../../../ref/tblite/src/tblite/solvation/data/alpb/param_alpb_benzene.fh"
        )),
        (AlpbFlavor::Alpb, "ch2cl2") => Some(include_str!(
            "../../../../../ref/tblite/src/tblite/solvation/data/alpb/param_alpb_ch2cl2.fh"
        )),
        (AlpbFlavor::Alpb, "chcl3") => Some(include_str!(
            "../../../../../ref/tblite/src/tblite/solvation/data/alpb/param_alpb_chcl3.fh"
        )),
        (AlpbFlavor::Alpb, "cs2") => Some(include_str!(
            "../../../../../ref/tblite/src/tblite/solvation/data/alpb/param_alpb_cs2.fh"
        )),
        (AlpbFlavor::Alpb, "dioxane") => Some(include_str!(
            "../../../../../ref/tblite/src/tblite/solvation/data/alpb/param_alpb_dioxane.fh"
        )),
        (AlpbFlavor::Alpb, "dmf") => Some(include_str!(
            "../../../../../ref/tblite/src/tblite/solvation/data/alpb/param_alpb_dmf.fh"
        )),
        (AlpbFlavor::Alpb, "dmso") => Some(include_str!(
            "../../../../../ref/tblite/src/tblite/solvation/data/alpb/param_alpb_dmso.fh"
        )),
        (AlpbFlavor::Alpb, "ethanol") => Some(include_str!(
            "../../../../../ref/tblite/src/tblite/solvation/data/alpb/param_alpb_ethanol.fh"
        )),
        (AlpbFlavor::Alpb, "ether") => Some(include_str!(
            "../../../../../ref/tblite/src/tblite/solvation/data/alpb/param_alpb_ether.fh"
        )),
        (AlpbFlavor::Alpb, "ethylacetate") => Some(include_str!(
            "../../../../../ref/tblite/src/tblite/solvation/data/alpb/param_alpb_ethylacetate.fh"
        )),
        (AlpbFlavor::Alpb, "furane") => Some(include_str!(
            "../../../../../ref/tblite/src/tblite/solvation/data/alpb/param_alpb_furane.fh"
        )),
        (AlpbFlavor::Alpb, "hexadecane") => Some(include_str!(
            "../../../../../ref/tblite/src/tblite/solvation/data/alpb/param_alpb_hexadecane.fh"
        )),
        (AlpbFlavor::Alpb, "hexane") => Some(include_str!(
            "../../../../../ref/tblite/src/tblite/solvation/data/alpb/param_alpb_hexane.fh"
        )),
        (AlpbFlavor::Alpb, "methanol") => Some(include_str!(
            "../../../../../ref/tblite/src/tblite/solvation/data/alpb/param_alpb_methanol.fh"
        )),
        (AlpbFlavor::Alpb, "nitromethane") => Some(include_str!(
            "../../../../../ref/tblite/src/tblite/solvation/data/alpb/param_alpb_nitromethane.fh"
        )),
        (AlpbFlavor::Alpb, "octanol") => Some(include_str!(
            "../../../../../ref/tblite/src/tblite/solvation/data/alpb/param_alpb_octanol.fh"
        )),
        (AlpbFlavor::Alpb, "phenol") => Some(include_str!(
            "../../../../../ref/tblite/src/tblite/solvation/data/alpb/param_alpb_phenol.fh"
        )),
        (AlpbFlavor::Alpb, "thf") => Some(include_str!(
            "../../../../../ref/tblite/src/tblite/solvation/data/alpb/param_alpb_thf.fh"
        )),
        (AlpbFlavor::Alpb, "toluene") => Some(include_str!(
            "../../../../../ref/tblite/src/tblite/solvation/data/alpb/param_alpb_toluene.fh"
        )),
        (AlpbFlavor::Alpb, "water") => Some(include_str!(
            "../../../../../ref/tblite/src/tblite/solvation/data/alpb/param_alpb_water.fh"
        )),
        (AlpbFlavor::Alpb, "woctanol") => Some(include_str!(
            "../../../../../ref/tblite/src/tblite/solvation/data/alpb/param_alpb_woctanol.fh"
        )),
        (AlpbFlavor::Gbsa, "acetone") => Some(include_str!(
            "../../../../../ref/tblite/src/tblite/solvation/data/alpb/param_gbsa_acetone.fh"
        )),
        (AlpbFlavor::Gbsa, "acetonitrile") => Some(include_str!(
            "../../../../../ref/tblite/src/tblite/solvation/data/alpb/param_gbsa_acetonitrile.fh"
        )),
        (AlpbFlavor::Gbsa, "benzene") => Some(include_str!(
            "../../../../../ref/tblite/src/tblite/solvation/data/alpb/param_gbsa_benzene.fh"
        )),
        (AlpbFlavor::Gbsa, "ch2cl2") => Some(include_str!(
            "../../../../../ref/tblite/src/tblite/solvation/data/alpb/param_gbsa_ch2cl2.fh"
        )),
        (AlpbFlavor::Gbsa, "chcl3") => Some(include_str!(
            "../../../../../ref/tblite/src/tblite/solvation/data/alpb/param_gbsa_chcl3.fh"
        )),
        (AlpbFlavor::Gbsa, "cs2") => Some(include_str!(
            "../../../../../ref/tblite/src/tblite/solvation/data/alpb/param_gbsa_cs2.fh"
        )),
        (AlpbFlavor::Gbsa, "dmf") => Some(include_str!(
            "../../../../../ref/tblite/src/tblite/solvation/data/alpb/param_gbsa_dmf.fh"
        )),
        (AlpbFlavor::Gbsa, "dmso") => Some(include_str!(
            "../../../../../ref/tblite/src/tblite/solvation/data/alpb/param_gbsa_dmso.fh"
        )),
        (AlpbFlavor::Gbsa, "ether") => Some(include_str!(
            "../../../../../ref/tblite/src/tblite/solvation/data/alpb/param_gbsa_ether.fh"
        )),
        (AlpbFlavor::Gbsa, "hexane") => Some(include_str!(
            "../../../../../ref/tblite/src/tblite/solvation/data/alpb/param_gbsa_hexane.fh"
        )),
        (AlpbFlavor::Gbsa, "methanol") => Some(include_str!(
            "../../../../../ref/tblite/src/tblite/solvation/data/alpb/param_gbsa_methanol.fh"
        )),
        (AlpbFlavor::Gbsa, "thf") => Some(include_str!(
            "../../../../../ref/tblite/src/tblite/solvation/data/alpb/param_gbsa_thf.fh"
        )),
        (AlpbFlavor::Gbsa, "toluene") => Some(include_str!(
            "../../../../../ref/tblite/src/tblite/solvation/data/alpb/param_gbsa_toluene.fh"
        )),
        (AlpbFlavor::Gbsa, "water") => Some(include_str!(
            "../../../../../ref/tblite/src/tblite/solvation/data/alpb/param_gbsa_water.fh"
        )),
        _ => None,
    }
}

fn parse_reference_alpb_data(file: &str, symbol: &str) -> Result<ReferenceAlpbData> {
    let block = extract_reference_symbol_block(file, symbol)?;
    let values = parse_reference_real_values(block)?;
    if values.len() != 3 + ALPB_DESCREENING_LEN {
        return Err(Error::InvalidInput(format!(
            "Expected {} numeric ALPB values for {}, found {}",
            3 + ALPB_DESCREENING_LEN,
            symbol,
            values.len()
        )));
    }

    Ok(ReferenceAlpbData {
        epsilon: values[0],
        born_scaling: values[1],
        born_offset: values[2] * ALPB_OFFSET_SCALE,
        descreening: Array1::from(values[3..].to_vec()),
    })
}

fn extract_reference_symbol_block<'a>(file: &'a str, symbol: &str) -> Result<&'a str> {
    let needle = format!(":: {} = alpb_parameter", symbol);
    let symbol_start = file.find(&needle).ok_or_else(|| {
        Error::InvalidInput(format!("Missing ALPB/GBSA parameter symbol {}", symbol))
    })?;
    let open = file[symbol_start..]
        .find('(')
        .map(|idx| symbol_start + idx)
        .ok_or_else(|| {
            Error::InvalidInput(format!("Malformed ALPB/GBSA parameter block {}", symbol))
        })?;

    let mut depth = 0usize;
    let mut close = None;
    for (offset, ch) in file[open..].char_indices() {
        match ch {
            '(' => depth += 1,
            ')' => {
                if depth == 0 {
                    return Err(Error::InvalidInput(format!(
                        "Unbalanced ALPB/GBSA parameter block {}",
                        symbol
                    )));
                }
                depth -= 1;
                if depth == 0 {
                    close = Some(open + offset);
                    break;
                }
            }
            _ => {}
        }
    }

    let close = close.ok_or_else(|| {
        Error::InvalidInput(format!("Unterminated ALPB/GBSA parameter block {}", symbol))
    })?;
    Ok(&file[open + 1..close])
}

fn parse_reference_real_values(block: &str) -> Result<Vec<Real>> {
    let mut normalized = String::with_capacity(block.len());
    let block = block.replace("_wp", "");
    for ch in block.chars() {
        if ch.is_ascii_digit() || matches!(ch, '+' | '-' | '.') {
            normalized.push(ch);
        } else if matches!(ch, 'd' | 'D' | 'e' | 'E') {
            normalized.push('e');
        } else {
            normalized.push(' ');
        }
    }

    normalized
        .split_whitespace()
        .map(|token| {
            token.parse::<Real>().map_err(|_| {
                Error::InvalidInput(format!(
                    "Failed to parse ALPB/GBSA numeric token '{}'",
                    token
                ))
            })
        })
        .collect()
}
