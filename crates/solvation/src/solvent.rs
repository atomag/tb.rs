//! Finite named-solvent permittivity and refractive-index catalog.
//!
//! Values match the finite electrostatic entries in `ctb.rs` (`tblite` reference tables).
//! The ideal-conductor limit (`epsilon = +inf`) is configured explicitly via
//! [`crate::PcmSettings::conductor`] rather than as a named solvent.

use crate::{SolvationError, SolvationResult};

/// Static permittivity and refractive index for one named continuum solvent.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SolventData {
    /// Canonical lowercase alphanumeric key (for example `"water"`, `"dichloromethane"`).
    pub key: &'static str,
    /// Display name matching the reference table.
    pub name: &'static str,
    /// Static relative permittivity (`>= 1.0`, finite).
    pub dielectric: f64,
    /// Optical refractive index `n` (`>= 1.0`, finite).
    pub refractive_index: f64,
    /// Normalized lookup aliases accepted by [`lookup_solvent`].
    pub aliases: &'static [&'static str],
}

impl SolventData {
    /// High-frequency optical relative permittivity `epsilon_inf = n^2`.
    #[inline]
    pub const fn optical_dielectric(&self) -> f64 {
        self.refractive_index * self.refractive_index
    }
}

fn normalize_key(name: &str) -> String {
    name.chars()
        .filter(|ch| !matches!(ch, '-' | ',' | ' ' | '_'))
        .map(|ch| ch.to_ascii_lowercase())
        .collect()
}

/// Return all finite solvents in the shared catalog.
pub const fn available_solvents() -> &'static [SolventData] {
    SOLVENTS
}

/// Look up a finite solvent by canonical key or common alias (case-, space-, and hyphen-insensitive).
pub fn lookup_solvent(name: &str) -> SolvationResult<SolventData> {
    let key = normalize_key(name);
    if key == "inf" || key == "infinity" || key == "conductor" {
        return Err(SolvationError::InvalidInput(
            "ideal conductor is not a finite named solvent; use PcmSettings::conductor".into(),
        ));
    }
    SOLVENTS
        .iter()
        .copied()
        .find(|s| s.key == key || s.aliases.contains(&key.as_str()))
        .ok_or_else(|| SolvationError::InvalidInput(format!("unknown solvent '{name}'")))
}

const SOLVENTS: &[SolventData] = &[
    SolventData {
        key: "2methylpyridine",
        name: "2MethylPyridine",
        dielectric: 9.9533,
        refractive_index: 1.4957,
        aliases: &["2methylpyridine"],
    },
    SolventData {
        key: "4methyl2pentanone",
        name: "4Methyl2Pentanone",
        dielectric: 12.8871,
        refractive_index: 1.3962,
        aliases: &["4methyl2pentanone"],
    },
    SolventData {
        key: "aceticacid",
        name: "AceticAcid",
        dielectric: 6.2528,
        refractive_index: 1.372,
        aliases: &["aceticacid"],
    },
    SolventData {
        key: "acetone",
        name: "Acetone",
        dielectric: 20.493,
        refractive_index: 1.3588,
        aliases: &["acetone"],
    },
    SolventData {
        key: "acetonitrile",
        name: "Acetonitrile",
        dielectric: 35.6881,
        refractive_index: 1.3442,
        aliases: &["acetonitrile", "mecn"],
    },
    SolventData {
        key: "acetophenone",
        name: "Acetophenone",
        dielectric: 17.44,
        refractive_index: 1.5372,
        aliases: &["acetophenone"],
    },
    SolventData {
        key: "aniline",
        name: "Aniline",
        dielectric: 6.8882,
        refractive_index: 1.5863,
        aliases: &["aniline"],
    },
    SolventData {
        key: "anisole",
        name: "Anisole",
        dielectric: 4.2247,
        refractive_index: 1.5174,
        aliases: &["anisole"],
    },
    SolventData {
        key: "benzaldehyde",
        name: "Benzaldehyde",
        dielectric: 17.85,
        refractive_index: 1.5456,
        aliases: &["benzaldehyde"],
    },
    SolventData {
        key: "benzene",
        name: "Benzene",
        dielectric: 2.2706,
        refractive_index: 1.5011,
        aliases: &["benzene"],
    },
    SolventData {
        key: "benzonitrile",
        name: "Benzonitrile",
        dielectric: 25.592,
        refractive_index: 1.5289,
        aliases: &["benzonitrile"],
    },
    SolventData {
        key: "benzylalcohol",
        name: "BenzylAlcohol",
        dielectric: 12.4569,
        refractive_index: 1.5396,
        aliases: &["benzylalcohol"],
    },
    SolventData {
        key: "bromobenzene",
        name: "Bromobenzene",
        dielectric: 5.3954,
        refractive_index: 1.5597,
        aliases: &["bromobenzene"],
    },
    SolventData {
        key: "bromoethane",
        name: "BromoEthane",
        dielectric: 9.01,
        refractive_index: 1.4239,
        aliases: &["bromoethane"],
    },
    SolventData {
        key: "bromoform",
        name: "Bromoform",
        dielectric: 4.2488,
        refractive_index: 1.6005,
        aliases: &["bromoform"],
    },
    SolventData {
        key: "bromooctane",
        name: "BromoOctane",
        dielectric: 5.0244,
        refractive_index: 1.4524,
        aliases: &["bromooctane"],
    },
    SolventData {
        key: "butanol",
        name: "Butanol",
        dielectric: 17.3323,
        refractive_index: 1.3993,
        aliases: &["butanol"],
    },
    SolventData {
        key: "butanone",
        name: "Butanone",
        dielectric: 18.2457,
        refractive_index: 1.3788,
        aliases: &["butanone"],
    },
    SolventData {
        key: "butylacetate",
        name: "ButylAcetate",
        dielectric: 4.9941,
        refractive_index: 1.3941,
        aliases: &["butylacetate"],
    },
    SolventData {
        key: "butylbenzene",
        name: "ButylBenzene",
        dielectric: 2.36,
        refractive_index: 1.4898,
        aliases: &["butylbenzene"],
    },
    SolventData {
        key: "carbondisulfide",
        name: "Carbondisulfide",
        dielectric: 2.6105,
        refractive_index: 1.6319,
        aliases: &["cs2", "carbondisulfide"],
    },
    SolventData {
        key: "carbontet",
        name: "CarbonTet",
        dielectric: 2.228,
        refractive_index: 1.4601,
        aliases: &["carbontet", "carbontetrachloride"],
    },
    SolventData {
        key: "chlorobenzene",
        name: "Chlorobenzene",
        dielectric: 5.6968,
        refractive_index: 1.5241,
        aliases: &["chlorobenzene"],
    },
    SolventData {
        key: "chloroform",
        name: "Chloroform",
        dielectric: 4.7113,
        refractive_index: 1.4459,
        aliases: &["chcl3", "chloroform"],
    },
    SolventData {
        key: "chlorohexane",
        name: "ChloroHexane",
        dielectric: 5.9491,
        refractive_index: 1.4199,
        aliases: &["chlorohexane"],
    },
    SolventData {
        key: "cyclohexane",
        name: "Cyclohexane",
        dielectric: 2.02,
        refractive_index: 1.426,
        aliases: &["cyclohexane"],
    },
    SolventData {
        key: "cyclohexanone",
        name: "Cyclohexanone",
        dielectric: 15.6186,
        refractive_index: 1.4507,
        aliases: &["cyclohexanone"],
    },
    SolventData {
        key: "decalin",
        name: "Decalin",
        dielectric: 2.196,
        refractive_index: 1.4528,
        aliases: &["decalin"],
    },
    SolventData {
        key: "decane",
        name: "Decane",
        dielectric: 1.9846,
        refractive_index: 1.4102,
        aliases: &["decane"],
    },
    SolventData {
        key: "decanol",
        name: "Decanol",
        dielectric: 7.5305,
        refractive_index: 1.4372,
        aliases: &["decanol"],
    },
    SolventData {
        key: "dibromoethane",
        name: "DibromoEthane",
        dielectric: 4.9313,
        refractive_index: 1.5387,
        aliases: &["dibromoethane"],
    },
    SolventData {
        key: "dibutylether",
        name: "DibutylEther",
        dielectric: 3.0473,
        refractive_index: 1.3992,
        aliases: &["dibutylether"],
    },
    SolventData {
        key: "dichloroethane",
        name: "DichloroEthane",
        dielectric: 10.125,
        refractive_index: 1.4448,
        aliases: &["dichloroethane"],
    },
    SolventData {
        key: "dichloromethane",
        name: "Dichloromethane",
        dielectric: 8.93,
        refractive_index: 1.4242,
        aliases: &[
            "ch2cl2",
            "dichloromethane",
            "dichlormethane",
            "methylenechloride",
        ],
    },
    SolventData {
        key: "diethylether",
        name: "Diethyl ether",
        dielectric: 4.24,
        refractive_index: 1.3526,
        aliases: &["diethylether", "ethylether", "ether"],
    },
    SolventData {
        key: "diisopropylether",
        name: "DiisopropylEther",
        dielectric: 3.38,
        refractive_index: 1.3679,
        aliases: &["diisopropylether"],
    },
    SolventData {
        key: "dimethylacetamide",
        name: "DimethylAcetamide",
        dielectric: 37.7807,
        refractive_index: 1.438,
        aliases: &["dimethylacetamide"],
    },
    SolventData {
        key: "dimethylformamide",
        name: "Dimethylformamide",
        dielectric: 37.219,
        refractive_index: 1.4305,
        aliases: &["dmf", "dimethylformamide", "nndimethylformamide"],
    },
    SolventData {
        key: "dimethylpyridine",
        name: "DimethylPyridine",
        dielectric: 7.1735,
        refractive_index: 1.4953,
        aliases: &["dimethylpyridine"],
    },
    SolventData {
        key: "dioxane",
        name: "Dioxane",
        dielectric: 2.2099,
        refractive_index: 1.4224,
        aliases: &["dioxane"],
    },
    SolventData {
        key: "dmso",
        name: "DMSO",
        dielectric: 46.826,
        refractive_index: 1.417,
        aliases: &["dmso", "dimethylsulfoxide"],
    },
    SolventData {
        key: "dodecane",
        name: "Dodecane",
        dielectric: 2.006,
        refractive_index: 1.4216,
        aliases: &["dodecane"],
    },
    SolventData {
        key: "ethanol",
        name: "Ethanol",
        dielectric: 24.852,
        refractive_index: 1.3611,
        aliases: &["ethanol"],
    },
    SolventData {
        key: "ethoxybenzene",
        name: "EthoxyBenzene",
        dielectric: 4.1797,
        refractive_index: 1.5076,
        aliases: &["ethoxybenzene"],
    },
    SolventData {
        key: "ethylacetate",
        name: "EthylAcetate",
        dielectric: 5.9867,
        refractive_index: 1.3723,
        aliases: &["ethylacetate"],
    },
    SolventData {
        key: "ethylbenzene",
        name: "EthylBenzene",
        dielectric: 2.4339,
        refractive_index: 1.4959,
        aliases: &["ethylbenzene"],
    },
    SolventData {
        key: "fluorobenzene",
        name: "FluoroBenzene",
        dielectric: 5.42,
        refractive_index: 1.4684,
        aliases: &["fluorobenzene"],
    },
    SolventData {
        key: "fluoroctane",
        name: "Fluoroctane",
        dielectric: 3.89,
        refractive_index: 1.3935,
        aliases: &["fluoroctane"],
    },
    SolventData {
        key: "furane",
        name: "Furane",
        dielectric: 2.953,
        refractive_index: 1.4214,
        aliases: &["furan", "furane"],
    },
    SolventData {
        key: "heptane",
        name: "Heptane",
        dielectric: 1.9113,
        refractive_index: 1.3878,
        aliases: &["heptane"],
    },
    SolventData {
        key: "heptanol",
        name: "Heptanol",
        dielectric: 11.321,
        refractive_index: 1.4249,
        aliases: &["heptanol"],
    },
    SolventData {
        key: "hexadecane",
        name: "Hexadecane",
        dielectric: 2.0402,
        refractive_index: 1.4345,
        aliases: &["hexadecane"],
    },
    SolventData {
        key: "hexadecyliodide",
        name: "HexadecylIodide",
        dielectric: 3.5338,
        refractive_index: 1.4806,
        aliases: &["hexadecyliodide"],
    },
    SolventData {
        key: "hexane",
        name: "Hexane",
        dielectric: 1.8819,
        refractive_index: 1.3749,
        aliases: &["hexane", "nhexan", "nhexane"],
    },
    SolventData {
        key: "hexanol",
        name: "Hexanol",
        dielectric: 12.5102,
        refractive_index: 1.4178,
        aliases: &["hexanol"],
    },
    SolventData {
        key: "iodobenzene",
        name: "IodoBenzene",
        dielectric: 4.547,
        refractive_index: 1.62,
        aliases: &["iodobenzene"],
    },
    SolventData {
        key: "isobutanol",
        name: "Isobutanol",
        dielectric: 16.7766,
        refractive_index: 1.3955,
        aliases: &["isobutanol"],
    },
    SolventData {
        key: "isooctane",
        name: "Isooctane",
        dielectric: 1.9358,
        refractive_index: 1.3915,
        aliases: &["isooctane"],
    },
    SolventData {
        key: "isopropanol",
        name: "Isopropanol",
        dielectric: 19.2645,
        refractive_index: 1.3776,
        aliases: &["isopropanol"],
    },
    SolventData {
        key: "isopropylbenzene",
        name: "IsopropylBenzene",
        dielectric: 2.3712,
        refractive_index: 1.4915,
        aliases: &["isopropylbenzene"],
    },
    SolventData {
        key: "mcresol",
        name: "MCresol",
        dielectric: 12.44,
        refractive_index: 1.5438,
        aliases: &["mcresol"],
    },
    SolventData {
        key: "mesitylene",
        name: "Mesitylene",
        dielectric: 2.265,
        refractive_index: 1.4994,
        aliases: &["mesitylene"],
    },
    SolventData {
        key: "methanol",
        name: "Methanol",
        dielectric: 32.613,
        refractive_index: 1.3288,
        aliases: &["methanol"],
    },
    SolventData {
        key: "methoxyethanol",
        name: "MethoxyEthanol",
        dielectric: 17.2,
        refractive_index: 1.4024,
        aliases: &["methoxyethanol"],
    },
    SolventData {
        key: "methylformamide",
        name: "MethylFormamide",
        dielectric: 181.5619,
        refractive_index: 1.4319,
        aliases: &["methylformamide"],
    },
    SolventData {
        key: "nitrobenzene",
        name: "NitroBenzene",
        dielectric: 34.8091,
        refractive_index: 1.5562,
        aliases: &["nitrobenzene"],
    },
    SolventData {
        key: "nitroethane",
        name: "NitroEthane",
        dielectric: 28.2896,
        refractive_index: 1.3917,
        aliases: &["nitroethane"],
    },
    SolventData {
        key: "nitromethane",
        name: "Nitromethane",
        dielectric: 36.5623,
        refractive_index: 1.3817,
        aliases: &["nitromethane"],
    },
    SolventData {
        key: "nonane",
        name: "Nonane",
        dielectric: 1.9605,
        refractive_index: 1.4054,
        aliases: &["nonane"],
    },
    SolventData {
        key: "nonanol",
        name: "Nonanol",
        dielectric: 8.5991,
        refractive_index: 1.4333,
        aliases: &["nonanol"],
    },
    SolventData {
        key: "octane",
        name: "Octane",
        dielectric: 1.9406,
        refractive_index: 1.3974,
        aliases: &["octane"],
    },
    SolventData {
        key: "octanol",
        name: "Octanol",
        dielectric: 9.8629,
        refractive_index: 1.4295,
        aliases: &["octanol"],
    },
    SolventData {
        key: "odichlorobenzene",
        name: "ODichloroBenzene",
        dielectric: 9.9949,
        refractive_index: 1.5515,
        aliases: &["odichlorobenzene"],
    },
    SolventData {
        key: "onitrotoluene",
        name: "ONitroToluene",
        dielectric: 25.6692,
        refractive_index: 1.545,
        aliases: &["onitrotoluene"],
    },
    SolventData {
        key: "pentadecane",
        name: "Pentadecane",
        dielectric: 2.0333,
        refractive_index: 1.4315,
        aliases: &["pentadecane"],
    },
    SolventData {
        key: "pentane",
        name: "Pentane",
        dielectric: 1.8371,
        refractive_index: 1.3575,
        aliases: &["pentane"],
    },
    SolventData {
        key: "pentanol",
        name: "Pentanol",
        dielectric: 15.13,
        refractive_index: 1.4101,
        aliases: &["pentanol"],
    },
    SolventData {
        key: "perfluorobenzene",
        name: "PerfluoroBenzene",
        dielectric: 2.029,
        refractive_index: 1.3777,
        aliases: &["perfluorobenzene"],
    },
    SolventData {
        key: "phenol",
        name: "Phenol",
        dielectric: 12.4,
        refractive_index: 1.5408,
        aliases: &["phenol"],
    },
    SolventData {
        key: "phenylether",
        name: "PhenylEther",
        dielectric: 3.73,
        refractive_index: 1.5787,
        aliases: &["phenylether"],
    },
    SolventData {
        key: "propanol",
        name: "Propanol",
        dielectric: 20.5237,
        refractive_index: 1.385,
        aliases: &["propanol"],
    },
    SolventData {
        key: "propylenecarbonate",
        name: "Propylene carbonate",
        dielectric: 64.92,
        refractive_index: 1.478,
        aliases: &["propylenecarbonate", "propylencarbonate"],
    },
    SolventData {
        key: "pyridine",
        name: "Pyridine",
        dielectric: 12.9776,
        refractive_index: 1.5095,
        aliases: &["pyridine"],
    },
    SolventData {
        key: "secbutanol",
        name: "SecButanol",
        dielectric: 15.9436,
        refractive_index: 1.3978,
        aliases: &["secbutanol"],
    },
    SolventData {
        key: "secbutylbenzene",
        name: "SecButylBenzene",
        dielectric: 2.3446,
        refractive_index: 1.4895,
        aliases: &["secbutylbenzene"],
    },
    SolventData {
        key: "tbutylbenzene",
        name: "TButylBenzene",
        dielectric: 2.3447,
        refractive_index: 1.4927,
        aliases: &["tbutylbenzene", "tertbutylbenzene"],
    },
    SolventData {
        key: "tetrachloroethene",
        name: "TetrachloroEthene",
        dielectric: 2.268,
        refractive_index: 1.5053,
        aliases: &["tetrachloroethene"],
    },
    SolventData {
        key: "tetrahydrofuran",
        name: "Tetrahydrofuran",
        dielectric: 7.4257,
        refractive_index: 1.405,
        aliases: &["tetrahydrofuran", "thf"],
    },
    SolventData {
        key: "tetrahydrothiophenedioxide",
        name: "TetrahydrothiopheneDioxide",
        dielectric: 43.9622,
        refractive_index: 1.4833,
        aliases: &["tetrahydrothiophenedioxide"],
    },
    SolventData {
        key: "tetralin",
        name: "Tetralin",
        dielectric: 2.771,
        refractive_index: 1.5413,
        aliases: &["tetralin"],
    },
    SolventData {
        key: "toluene",
        name: "Toluene",
        dielectric: 2.3741,
        refractive_index: 1.4961,
        aliases: &["toluene"],
    },
    SolventData {
        key: "tributylphosphate",
        name: "TributylPhosphate",
        dielectric: 8.1781,
        refractive_index: 1.4224,
        aliases: &["tributylphosphate"],
    },
    SolventData {
        key: "triethylamine",
        name: "TriethylAmine",
        dielectric: 2.3832,
        refractive_index: 1.401,
        aliases: &["triethylamine"],
    },
    SolventData {
        key: "trimethylbenzene",
        name: "TrimethylBenzene",
        dielectric: 2.3653,
        refractive_index: 1.5048,
        aliases: &["trimethylbenzene"],
    },
    SolventData {
        key: "undecane",
        name: "Undecane",
        dielectric: 1.991,
        refractive_index: 1.4398,
        aliases: &["undecane"],
    },
    SolventData {
        key: "water",
        name: "Water",
        dielectric: 78.36,
        refractive_index: 1.3328,
        aliases: &["water", "h2o"],
    },
    SolventData {
        key: "woctanol",
        name: "Woctanol",
        dielectric: 9.8629,
        refractive_index: 1.0,
        aliases: &["woctanol"],
    },
    SolventData {
        key: "xylene",
        name: "Xylene",
        dielectric: 2.3879,
        refractive_index: 1.4995,
        aliases: &["xylene"],
    },
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn solvent_catalog_lookup() {
        let water = lookup_solvent("H2O").unwrap();
        assert_eq!(water.key, "water");
        assert!((water.dielectric - 78.36).abs() < 1e-12);
        assert!((water.optical_dielectric() - 1.3328 * 1.3328).abs() < 1e-12);
        assert_eq!(lookup_solvent("CH2Cl2").unwrap().key, "dichloromethane");
        assert_eq!(
            lookup_solvent("N,N-dimethylformamide").unwrap().key,
            "dimethylformamide"
        );
        assert!(lookup_solvent("inf").is_err());
        assert!(lookup_solvent("conductor").is_err());
        assert!(lookup_solvent("unknown_xyz").is_err());
    }
}
