//! CDS reference parameter data.
//!
//! Reference: `tblite/src/tblite/solvation/data/cds.f90`

use mctc::env::{Error, Real, Result};
use ndarray::Array1;

use crate::solvation::data::canonical_solvent_key;
use crate::solvation::input::MethodFamily;
use crate::solvation::Solvent;

const KCAL_TO_AU: Real = 0.0015936014376437039;

#[derive(Debug, Clone)]
pub(crate) struct CdsParameterSet {
    pub(crate) probe_radius: Real,
    pub(crate) tension: Array1<Real>,
    pub(crate) hbond: Array1<Real>,
}

fn parse_parameter_block(src: &str, symbol: &str) -> Result<CdsParameterSet> {
    let start = src
        .find(symbol)
        .ok_or_else(|| Error::InvalidInput(format!("Missing CDS parameter block: {}", symbol)))?;
    let tail = &src[start..];
    let end = tail
        .find("type(cds_parameter),parameter ::")
        .unwrap_or(tail.len());
    let block = &tail[..end];

    let ctor = block.find("cds_parameter").ok_or_else(|| {
        Error::InvalidInput(format!(
            "Missing cds_parameter constructor in block {}",
            symbol
        ))
    })?;
    let args = &block[ctor..];
    let open = args.find('(').ok_or_else(|| {
        Error::InvalidInput(format!("Missing opening parenthesis in block {}", symbol))
    })?;
    let close = args.rfind(')').ok_or_else(|| {
        Error::InvalidInput(format!("Missing closing parenthesis in block {}", symbol))
    })?;
    let values_src = &args[open + 1..close];

    let mut cleaned = String::with_capacity(values_src.len());
    for ch in values_src.chars() {
        let keep = ch.is_ascii_digit() || matches!(ch, '.' | '-' | '+' | 'e' | 'E');
        if keep {
            cleaned.push(ch);
        } else {
            cleaned.push(' ');
        }
    }
    let mut values = Vec::new();
    for token in cleaned.split_whitespace() {
        if token.chars().any(|ch| ch.is_ascii_digit()) {
            if let Ok(value) = token.parse::<Real>() {
                values.push(value);
            }
        }
    }
    if values.len() < 1 + 94 + 94 {
        return Err(Error::InvalidInput(format!(
            "Incomplete CDS parameter block {} ({} values)",
            symbol,
            values.len()
        )));
    }

    Ok(CdsParameterSet {
        probe_radius: values[0],
        tension: Array1::from_vec(values[1..95].iter().map(|value| value * 1.0e-5).collect()),
        hbond: Array1::from_vec(
            values[95..189]
                .iter()
                .map(|value| -KCAL_TO_AU * value * value)
                .collect(),
        ),
    })
}

macro_rules! cds_block {
    ($file:literal, $symbol:literal) => {
        parse_parameter_block(include_str!($file), $symbol)
    };
}

pub(crate) fn load_cds_parameters(
    solvent: &Solvent,
    method: MethodFamily,
    alpb: bool,
) -> Result<CdsParameterSet> {
    let normalized = canonical_solvent_key(&solvent.name);
    match (method, alpb, normalized.as_str()) {
        (MethodFamily::Gfn2, true, "water" | "h2o") => cds_block!(
            "../../../../../ref/tblite/src/tblite/solvation/data/cds/param_alpb_water.fh",
            "gfn2_alpb_water"
        ),
        (MethodFamily::Gfn2, true, "methanol") => cds_block!(
            "../../../../../ref/tblite/src/tblite/solvation/data/cds/param_alpb_methanol.fh",
            "gfn2_alpb_methanol"
        ),
        (MethodFamily::Gfn2, true, "hexane" | "nhexan" | "nhexane") => cds_block!(
            "../../../../../ref/tblite/src/tblite/solvation/data/cds/param_alpb_hexane.fh",
            "gfn2_alpb_hexane"
        ),
        (MethodFamily::Gfn2, true, "aniline") => cds_block!(
            "../../../../../ref/tblite/src/tblite/solvation/data/cds/param_alpb_aniline.fh",
            "gfn2_alpb_aniline"
        ),
        (MethodFamily::Gfn2, true, "benzaldehyde") => cds_block!(
            "../../../../../ref/tblite/src/tblite/solvation/data/cds/param_alpb_benzaldehyde.fh",
            "gfn2_alpb_benzaldehyde"
        ),
        (MethodFamily::Gfn2, true, "benzene") => cds_block!(
            "../../../../../ref/tblite/src/tblite/solvation/data/cds/param_alpb_benzene.fh",
            "gfn2_alpb_benzene"
        ),
        (
            MethodFamily::Gfn2,
            true,
            "ch2cl2" | "dichlormethane" | "dichloromethane" | "methylenechloride",
        ) => cds_block!(
            "../../../../../ref/tblite/src/tblite/solvation/data/cds/param_alpb_ch2cl2.fh",
            "gfn2_alpb_ch2cl2"
        ),
        (MethodFamily::Gfn2, true, "toluene") => cds_block!(
            "../../../../../ref/tblite/src/tblite/solvation/data/cds/param_alpb_toluene.fh",
            "gfn2_alpb_toluene"
        ),
        (MethodFamily::Gfn2, true, "acetone") => cds_block!(
            "../../../../../ref/tblite/src/tblite/solvation/data/cds/param_alpb_acetone.fh",
            "gfn2_alpb_acetone"
        ),
        (MethodFamily::Gfn2, true, "chcl3" | "chloroform") => cds_block!(
            "../../../../../ref/tblite/src/tblite/solvation/data/cds/param_alpb_chcl3.fh",
            "gfn2_alpb_chcl3"
        ),
        (MethodFamily::Gfn2, true, "cs2" | "carbondisulfide") => cds_block!(
            "../../../../../ref/tblite/src/tblite/solvation/data/cds/param_alpb_cs2.fh",
            "gfn2_alpb_cs2"
        ),
        (MethodFamily::Gfn2, true, "dioxane") => cds_block!(
            "../../../../../ref/tblite/src/tblite/solvation/data/cds/param_alpb_dioxane.fh",
            "gfn2_alpb_dioxane"
        ),
        (MethodFamily::Gfn2, true, "acetonitrile") => cds_block!(
            "../../../../../ref/tblite/src/tblite/solvation/data/cds/param_alpb_acetonitrile.fh",
            "gfn2_alpb_acetonitrile"
        ),
        (MethodFamily::Gfn2, true, "dmf" | "dimethylformamide") => cds_block!(
            "../../../../../ref/tblite/src/tblite/solvation/data/cds/param_alpb_dmf.fh",
            "gfn2_alpb_dmf"
        ),
        (MethodFamily::Gfn2, true, "dmso" | "dimethylsulfoxide") => cds_block!(
            "../../../../../ref/tblite/src/tblite/solvation/data/cds/param_alpb_dmso.fh",
            "gfn2_alpb_dmso"
        ),
        (MethodFamily::Gfn2, true, "ether" | "diethylether") => cds_block!(
            "../../../../../ref/tblite/src/tblite/solvation/data/cds/param_alpb_ether.fh",
            "gfn2_alpb_ether"
        ),
        (MethodFamily::Gfn2, true, "tetrahydrofuran" | "thf") => cds_block!(
            "../../../../../ref/tblite/src/tblite/solvation/data/cds/param_alpb_thf.fh",
            "gfn2_alpb_thf"
        ),
        (MethodFamily::Gfn2, true, "ethylacetate") => cds_block!(
            "../../../../../ref/tblite/src/tblite/solvation/data/cds/param_alpb_ethylacetate.fh",
            "gfn2_alpb_ethylacetate"
        ),
        (MethodFamily::Gfn2, true, "ethanol") => cds_block!(
            "../../../../../ref/tblite/src/tblite/solvation/data/cds/param_alpb_ethanol.fh",
            "gfn2_alpb_ethanol"
        ),
        (MethodFamily::Gfn2, true, "furane") => cds_block!(
            "../../../../../ref/tblite/src/tblite/solvation/data/cds/param_alpb_furane.fh",
            "gfn2_alpb_furane"
        ),
        (MethodFamily::Gfn2, true, "hexadecane") => cds_block!(
            "../../../../../ref/tblite/src/tblite/solvation/data/cds/param_alpb_hexadecane.fh",
            "gfn2_alpb_hexadecane"
        ),
        (MethodFamily::Gfn2, true, "nitromethane") => cds_block!(
            "../../../../../ref/tblite/src/tblite/solvation/data/cds/param_alpb_nitromethane.fh",
            "gfn2_alpb_nitromethane"
        ),
        (MethodFamily::Gfn2, true, "octanol") => cds_block!(
            "../../../../../ref/tblite/src/tblite/solvation/data/cds/param_alpb_octanol.fh",
            "gfn2_alpb_octanol"
        ),
        (MethodFamily::Gfn2, true, "phenol") => cds_block!(
            "../../../../../ref/tblite/src/tblite/solvation/data/cds/param_alpb_phenol.fh",
            "gfn2_alpb_phenol"
        ),
        (MethodFamily::Gfn2, true, "woctanol") => cds_block!(
            "../../../../../ref/tblite/src/tblite/solvation/data/cds/param_alpb_woctanol.fh",
            "gfn2_alpb_woctanol"
        ),
        (MethodFamily::Gfn1, true, "water" | "h2o") => cds_block!(
            "../../../../../ref/tblite/src/tblite/solvation/data/cds/param_alpb_water.fh",
            "gfn1_alpb_water"
        ),
        (MethodFamily::Gfn1, true, "methanol") => cds_block!(
            "../../../../../ref/tblite/src/tblite/solvation/data/cds/param_alpb_methanol.fh",
            "gfn1_alpb_methanol"
        ),
        (MethodFamily::Gfn1, true, "hexane" | "nhexan" | "nhexane") => cds_block!(
            "../../../../../ref/tblite/src/tblite/solvation/data/cds/param_alpb_hexane.fh",
            "gfn1_alpb_hexane"
        ),
        (MethodFamily::Gfn1, true, "aniline") => cds_block!(
            "../../../../../ref/tblite/src/tblite/solvation/data/cds/param_alpb_aniline.fh",
            "gfn1_alpb_aniline"
        ),
        (MethodFamily::Gfn1, true, "benzaldehyde") => cds_block!(
            "../../../../../ref/tblite/src/tblite/solvation/data/cds/param_alpb_benzaldehyde.fh",
            "gfn1_alpb_benzaldehyde"
        ),
        (MethodFamily::Gfn1, true, "benzene") => cds_block!(
            "../../../../../ref/tblite/src/tblite/solvation/data/cds/param_alpb_benzene.fh",
            "gfn1_alpb_benzene"
        ),
        (
            MethodFamily::Gfn1,
            true,
            "ch2cl2" | "dichlormethane" | "dichloromethane" | "methylenechloride",
        ) => cds_block!(
            "../../../../../ref/tblite/src/tblite/solvation/data/cds/param_alpb_ch2cl2.fh",
            "gfn1_alpb_ch2cl2"
        ),
        (MethodFamily::Gfn1, true, "toluene") => cds_block!(
            "../../../../../ref/tblite/src/tblite/solvation/data/cds/param_alpb_toluene.fh",
            "gfn1_alpb_toluene"
        ),
        (MethodFamily::Gfn1, true, "acetone") => cds_block!(
            "../../../../../ref/tblite/src/tblite/solvation/data/cds/param_alpb_acetone.fh",
            "gfn1_alpb_acetone"
        ),
        (MethodFamily::Gfn1, true, "chcl3" | "chloroform") => cds_block!(
            "../../../../../ref/tblite/src/tblite/solvation/data/cds/param_alpb_chcl3.fh",
            "gfn1_alpb_chcl3"
        ),
        (MethodFamily::Gfn1, true, "cs2" | "carbondisulfide") => cds_block!(
            "../../../../../ref/tblite/src/tblite/solvation/data/cds/param_alpb_cs2.fh",
            "gfn1_alpb_cs2"
        ),
        (MethodFamily::Gfn1, true, "dioxane") => cds_block!(
            "../../../../../ref/tblite/src/tblite/solvation/data/cds/param_alpb_dioxane.fh",
            "gfn1_alpb_dioxane"
        ),
        (MethodFamily::Gfn1, true, "acetonitrile") => cds_block!(
            "../../../../../ref/tblite/src/tblite/solvation/data/cds/param_alpb_acetonitrile.fh",
            "gfn1_alpb_acetonitrile"
        ),
        (MethodFamily::Gfn1, true, "dmf" | "dimethylformamide") => cds_block!(
            "../../../../../ref/tblite/src/tblite/solvation/data/cds/param_alpb_dmf.fh",
            "gfn1_alpb_dmf"
        ),
        (MethodFamily::Gfn1, true, "dmso" | "dimethylsulfoxide") => cds_block!(
            "../../../../../ref/tblite/src/tblite/solvation/data/cds/param_alpb_dmso.fh",
            "gfn1_alpb_dmso"
        ),
        (MethodFamily::Gfn1, true, "ether" | "diethylether") => cds_block!(
            "../../../../../ref/tblite/src/tblite/solvation/data/cds/param_alpb_ether.fh",
            "gfn1_alpb_ether"
        ),
        (MethodFamily::Gfn1, true, "tetrahydrofuran" | "thf") => cds_block!(
            "../../../../../ref/tblite/src/tblite/solvation/data/cds/param_alpb_thf.fh",
            "gfn1_alpb_thf"
        ),
        (MethodFamily::Gfn1, true, "ethylacetate") => cds_block!(
            "../../../../../ref/tblite/src/tblite/solvation/data/cds/param_alpb_ethylacetate.fh",
            "gfn1_alpb_ethylacetate"
        ),
        (MethodFamily::Gfn1, true, "ethanol") => cds_block!(
            "../../../../../ref/tblite/src/tblite/solvation/data/cds/param_alpb_ethanol.fh",
            "gfn1_alpb_ethanol"
        ),
        (MethodFamily::Gfn1, true, "furane") => cds_block!(
            "../../../../../ref/tblite/src/tblite/solvation/data/cds/param_alpb_furane.fh",
            "gfn1_alpb_furane"
        ),
        (MethodFamily::Gfn1, true, "hexadecane") => cds_block!(
            "../../../../../ref/tblite/src/tblite/solvation/data/cds/param_alpb_hexadecane.fh",
            "gfn1_alpb_hexadecane"
        ),
        (MethodFamily::Gfn1, true, "nitromethane") => cds_block!(
            "../../../../../ref/tblite/src/tblite/solvation/data/cds/param_alpb_nitromethane.fh",
            "gfn1_alpb_nitromethane"
        ),
        (MethodFamily::Gfn1, true, "octanol") => cds_block!(
            "../../../../../ref/tblite/src/tblite/solvation/data/cds/param_alpb_octanol.fh",
            "gfn1_alpb_octanol"
        ),
        (MethodFamily::Gfn1, true, "phenol") => cds_block!(
            "../../../../../ref/tblite/src/tblite/solvation/data/cds/param_alpb_phenol.fh",
            "gfn1_alpb_phenol"
        ),
        (MethodFamily::Gfn1, true, "woctanol") => cds_block!(
            "../../../../../ref/tblite/src/tblite/solvation/data/cds/param_alpb_woctanol.fh",
            "gfn1_alpb_woctanol"
        ),
        (MethodFamily::Gfn2, false, "water" | "h2o") => cds_block!(
            "../../../../../ref/tblite/src/tblite/solvation/data/cds/param_gbsa_water.fh",
            "gfn2_water"
        ),
        (MethodFamily::Gfn2, false, "methanol") => cds_block!(
            "../../../../../ref/tblite/src/tblite/solvation/data/cds/param_gbsa_methanol.fh",
            "gfn2_methanol"
        ),
        (MethodFamily::Gfn2, false, "hexane" | "nhexan" | "nhexane") => cds_block!(
            "../../../../../ref/tblite/src/tblite/solvation/data/cds/param_gbsa_hexane.fh",
            "gfn2_hexane"
        ),
        (MethodFamily::Gfn2, false, "benzene") => cds_block!(
            "../../../../../ref/tblite/src/tblite/solvation/data/cds/param_gbsa_benzene.fh",
            "gfn2_benzene"
        ),
        (
            MethodFamily::Gfn2,
            false,
            "ch2cl2" | "dichlormethane" | "dichloromethane" | "methylenechloride",
        ) => cds_block!(
            "../../../../../ref/tblite/src/tblite/solvation/data/cds/param_gbsa_ch2cl2.fh",
            "gfn2_ch2cl2"
        ),
        (MethodFamily::Gfn2, false, "acetone") => cds_block!(
            "../../../../../ref/tblite/src/tblite/solvation/data/cds/param_gbsa_acetone.fh",
            "gfn2_acetone"
        ),
        (MethodFamily::Gfn2, false, "chcl3" | "chloroform") => cds_block!(
            "../../../../../ref/tblite/src/tblite/solvation/data/cds/param_gbsa_chcl3.fh",
            "gfn2_chcl3"
        ),
        (MethodFamily::Gfn2, false, "cs2" | "carbondisulfide") => cds_block!(
            "../../../../../ref/tblite/src/tblite/solvation/data/cds/param_gbsa_cs2.fh",
            "gfn2_cs2"
        ),
        (MethodFamily::Gfn2, false, "acetonitrile") => cds_block!(
            "../../../../../ref/tblite/src/tblite/solvation/data/cds/param_gbsa_acetonitrile.fh",
            "gfn2_acetonitrile"
        ),
        (MethodFamily::Gfn2, false, "dmf" | "dimethylformamide") => cds_block!(
            "../../../../../ref/tblite/src/tblite/solvation/data/cds/param_gbsa_dmf.fh",
            "gfn2_dmf"
        ),
        (MethodFamily::Gfn2, false, "dmso" | "dimethylsulfoxide") => cds_block!(
            "../../../../../ref/tblite/src/tblite/solvation/data/cds/param_gbsa_dmso.fh",
            "gfn2_dmso"
        ),
        (MethodFamily::Gfn2, false, "ether" | "diethylether") => cds_block!(
            "../../../../../ref/tblite/src/tblite/solvation/data/cds/param_gbsa_ether.fh",
            "gfn2_ether"
        ),
        (MethodFamily::Gfn2, false, "tetrahydrofuran" | "thf") => cds_block!(
            "../../../../../ref/tblite/src/tblite/solvation/data/cds/param_gbsa_thf.fh",
            "gfn2_thf"
        ),
        (MethodFamily::Gfn2, false, "toluene") => cds_block!(
            "../../../../../ref/tblite/src/tblite/solvation/data/cds/param_gbsa_toluene.fh",
            "gfn2_toluene"
        ),
        (MethodFamily::Gfn1, false, "water" | "h2o") => cds_block!(
            "../../../../../ref/tblite/src/tblite/solvation/data/cds/param_gbsa_water.fh",
            "gfn1_water"
        ),
        (MethodFamily::Gfn1, false, "methanol") => cds_block!(
            "../../../../../ref/tblite/src/tblite/solvation/data/cds/param_gbsa_methanol.fh",
            "gfn1_methanol"
        ),
        (MethodFamily::Gfn1, false, "benzene") => cds_block!(
            "../../../../../ref/tblite/src/tblite/solvation/data/cds/param_gbsa_benzene.fh",
            "gfn1_benzene"
        ),
        (
            MethodFamily::Gfn1,
            false,
            "ch2cl2" | "dichlormethane" | "dichloromethane" | "methylenechloride",
        ) => cds_block!(
            "../../../../../ref/tblite/src/tblite/solvation/data/cds/param_gbsa_ch2cl2.fh",
            "gfn1_ch2cl2"
        ),
        (MethodFamily::Gfn1, false, "acetone") => cds_block!(
            "../../../../../ref/tblite/src/tblite/solvation/data/cds/param_gbsa_acetone.fh",
            "gfn1_acetone"
        ),
        (MethodFamily::Gfn1, false, "chcl3" | "chloroform") => cds_block!(
            "../../../../../ref/tblite/src/tblite/solvation/data/cds/param_gbsa_chcl3.fh",
            "gfn1_chcl3"
        ),
        (MethodFamily::Gfn1, false, "cs2" | "carbondisulfide") => cds_block!(
            "../../../../../ref/tblite/src/tblite/solvation/data/cds/param_gbsa_cs2.fh",
            "gfn1_cs2"
        ),
        (MethodFamily::Gfn1, false, "acetonitrile") => cds_block!(
            "../../../../../ref/tblite/src/tblite/solvation/data/cds/param_gbsa_acetonitrile.fh",
            "gfn1_acetonitrile"
        ),
        (MethodFamily::Gfn1, false, "dmso" | "dimethylsulfoxide") => cds_block!(
            "../../../../../ref/tblite/src/tblite/solvation/data/cds/param_gbsa_dmso.fh",
            "gfn1_dmso"
        ),
        (MethodFamily::Gfn1, false, "ether" | "diethylether") => cds_block!(
            "../../../../../ref/tblite/src/tblite/solvation/data/cds/param_gbsa_ether.fh",
            "gfn1_ether"
        ),
        (MethodFamily::Gfn1, false, "tetrahydrofuran" | "thf") => cds_block!(
            "../../../../../ref/tblite/src/tblite/solvation/data/cds/param_gbsa_thf.fh",
            "gfn1_thf"
        ),
        (MethodFamily::Gfn1, false, "toluene") => cds_block!(
            "../../../../../ref/tblite/src/tblite/solvation/data/cds/param_gbsa_toluene.fh",
            "gfn1_toluene"
        ),
        (method, alpb, other) => Err(Error::InvalidInput(format!(
            "Unsupported CDS solvent parameters for {} ({:?}, alpb={})",
            other, method, alpb
        ))),
    }
}
