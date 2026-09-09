//! Built-in D3 damping parameter database.
//!
//! The 264 BJ/zero/modified/optimized-power records are generated from simple-dftd3
//! v1.2.1 `assets/parameters.toml` at commit
//! `3425201769e7c56e98e3831f9bdb7be71cfaec0d`. The eight CSO records are generated
//! separately from tagged simple-dftd3 v1.6.0 commit
//! `6004cfd62ad2a248ad32167392bd08c674da6161`. That v1.6.0 database contains no
//! named Z records; Z damping is therefore explicit-parameter only.

use crate::damping::{
    D3CsoParameters, D3DampingParameters, D3DampingScheme, D3ModifiedZeroParameters,
    D3OptimizedPowerParameters, D3ZeroParameters,
};
use crate::D3Parameters;

/// Rational D3 parameterization family.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum D3RationalVariant {
    /// Original Becke-Johnson rational damping parameters.
    Bj,
    /// Modified Becke-Johnson parameterization with the same damping formula.
    ModifiedBj,
}

impl D3RationalVariant {
    /// Stable short name used by simple-dftd3 parameter files.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Bj => "bj",
            Self::ModifiedBj => "bjm",
        }
    }
}

impl From<D3RationalVariant> for D3DampingScheme {
    fn from(variant: D3RationalVariant) -> Self {
        match variant {
            D3RationalVariant::Bj => Self::Bj,
            D3RationalVariant::ModifiedBj => Self::ModifiedBj,
        }
    }
}

/// One built-in rational D3 parameter set.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct D3ParameterSet {
    /// Canonical density-functional or method name.
    pub method: &'static str,
    /// Rational damping parameterization family.
    pub variant: D3RationalVariant,
    /// Numerical damping parameters, including standard ATM scaling.
    pub parameters: D3Parameters,
    /// DOI recorded for this parameter set in the pinned simple-dftd3 database.
    pub doi: Option<&'static str>,
}

/// Pinned simple-dftd3 revision used to generate the v1.2.1 parameter catalog.
pub const D3_PARAMETER_SOURCE_REVISION: &str = "3425201769e7c56e98e3831f9bdb7be71cfaec0d";

/// Tagged simple-dftd3 v1.6.0 revision used for CSO parameters and CSO/Z kernels.
pub const D3_EXTENDED_SOURCE_REVISION: &str = "6004cfd62ad2a248ad32167392bd08c674da6161";

macro_rules! record {
    ($method:literal, $variant:expr, $s6:expr, $s8:expr, $s9:expr, $a1:expr, $a2:expr, $alp:expr, $doi:expr) => {
        D3ParameterSet {
            method: $method,
            variant: $variant,
            parameters: D3Parameters {
                s6: $s6,
                s8: $s8,
                s9: $s9,
                a1: $a1,
                a2: $a2,
                alp: $alp,
            },
            doi: $doi,
        }
    };
}

/// Rational parameter sets supported by the current D3 kernel.
///
/// This contains 154 original BJ and 8 modified-BJ parameterizations from the
/// pinned simple-dftd3 v1.2.1 database.
pub const D3_PARAMETER_SETS: &[D3ParameterSet] = include!("parameter_data.in");

/// One built-in D3 damping parameter set.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct D3DampingParameterSet {
    /// Canonical density-functional or method name.
    pub method: &'static str,
    /// Damping scheme.
    pub scheme: D3DampingScheme,
    /// Numerical damping parameters.
    pub parameters: D3DampingParameters,
    /// DOI recorded in the pinned simple-dftd3 parameter database.
    pub doi: Option<&'static str>,
}

macro_rules! zero_record {
    ($method:literal, $s6:expr, $s8:expr, $s9:expr, $rs6:expr, $rs8:expr, $alp:expr, $doi:expr) => {
        D3DampingParameterSet {
            method: $method,
            scheme: D3DampingScheme::Zero,
            parameters: D3DampingParameters::Zero(D3ZeroParameters {
                s6: $s6,
                s8: $s8,
                s9: $s9,
                rs6: $rs6,
                rs8: $rs8,
                alp: $alp,
            }),
            doi: $doi,
        }
    };
}

macro_rules! mzero_record {
    ($method:literal, $s6:expr, $s8:expr, $s9:expr, $rs6:expr, $rs8:expr, $alp:expr, $bet:expr, $doi:expr) => {
        D3DampingParameterSet {
            method: $method,
            scheme: D3DampingScheme::ModifiedZero,
            parameters: D3DampingParameters::ModifiedZero(D3ModifiedZeroParameters {
                s6: $s6,
                s8: $s8,
                s9: $s9,
                rs6: $rs6,
                rs8: $rs8,
                alp: $alp,
                bet: $bet,
            }),
            doi: $doi,
        }
    };
}

macro_rules! op_record {
    ($method:literal, $s6:expr, $s8:expr, $s9:expr, $a1:expr, $a2:expr, $alp:expr, $bet:expr, $doi:expr) => {
        D3DampingParameterSet {
            method: $method,
            scheme: D3DampingScheme::OptimizedPower,
            parameters: D3DampingParameters::OptimizedPower(D3OptimizedPowerParameters {
                s6: $s6,
                s8: $s8,
                s9: $s9,
                a1: $a1,
                a2: $a2,
                alp: $alp,
                bet: $bet,
            }),
            doi: $doi,
        }
    };
}

/// Zero, modified-zero, and optimized-power parameter sets from pinned v1.2.1.
pub const D3_ADDITIONAL_PARAMETER_SETS: &[D3DampingParameterSet] =
    include!("additional_parameter_data.in");

macro_rules! cso_record {
    ($method:literal, $s6:expr, $s9:expr, $a1:expr, $a2:expr, $a3:expr, $a4:expr, $alp:expr, $doi:expr) => {
        D3DampingParameterSet {
            method: $method,
            scheme: D3DampingScheme::Cso,
            parameters: D3DampingParameters::Cso(D3CsoParameters {
                s6: $s6,
                s9: $s9,
                a1: $a1,
                a2: $a2,
                a3: $a3,
                a4: $a4,
                alp: $alp,
            }),
            doi: $doi,
        }
    };
}

/// CSO parameter sets added by simple-dftd3 and present in tagged v1.6.0.
pub const D3_CSO_PARAMETER_SETS: &[D3DampingParameterSet] = include!("cso_parameter_data.in");

const METHOD_ALIASES: &[(&str, &str)] = &[
    ("slaterdiracexchange", "slaterdirac"),
    ("pw91p86", "pwp"),
    ("b1p86", "b1p"),
    ("b3lyp5", "b3lyp"),
    ("b3p86", "b3p"),
    ("bp86", "bp"),
    ("dsdpbepbe", "dsdpbe"),
    ("dsdtpsstpss", "dsdtpss"),
    ("dodpbepbe", "dodpbe"),
    ("lcomegahpbe", "lc_whpbe"),
    ("lcωhpbe", "lc_whpbe"),
    ("mpw1pw91", "mpw1pw"),
    ("mpwpw91", "mpwpw"),
    ("τhcth", "tauhcth"),
    ("τhcthhyb", "tauhcthhyb"),
];

fn normalized_method(method: &str) -> String {
    method
        .chars()
        .filter(|character| !matches!(character, '-' | '_' | '/' | ' '))
        .flat_map(char::to_lowercase)
        .collect()
}

fn method_matches_normalized(method: &str, normalized: &str) -> bool {
    method
        .chars()
        .filter(|character| !matches!(character, '-' | '_' | '/' | ' '))
        .flat_map(char::to_lowercase)
        .eq(normalized.chars())
}

fn canonical_key(method: &str) -> String {
    let normalized = normalized_method(method);
    METHOD_ALIASES
        .iter()
        .find_map(|&(alias, canonical)| {
            method_matches_normalized(alias, &normalized).then(|| normalized_method(canonical))
        })
        .unwrap_or(normalized)
}

/// Look up a rational D3 parameter set by functional/method name and variant.
///
/// Matching is case-insensitive and ignores hyphens, underscores, slashes, and
/// spaces. Historical aliases accepted by simple-dftd3, such as `BP86`,
/// `B3LYP5`, and `LC-omega-HPBE`, are also recognized.
pub fn parameter_set(method: &str, variant: D3RationalVariant) -> Option<&'static D3ParameterSet> {
    let key = canonical_key(method);
    D3_PARAMETER_SETS
        .iter()
        .find(|record| record.variant == variant && method_matches_normalized(record.method, &key))
}

/// Look up a named parameter set from the source-pinned built-in catalogs.
///
/// Z damping always returns `None` because tagged simple-dftd3 v1.6.0 ships no named Z record.
pub fn damping_parameters(method: &str, scheme: D3DampingScheme) -> Option<D3DampingParameters> {
    match scheme {
        D3DampingScheme::Bj => parameter_set(method, D3RationalVariant::Bj)
            .map(|set| D3DampingParameters::Bj(set.parameters)),
        D3DampingScheme::ModifiedBj => parameter_set(method, D3RationalVariant::ModifiedBj)
            .map(|set| D3DampingParameters::ModifiedBj(set.parameters)),
        D3DampingScheme::Zero | D3DampingScheme::ModifiedZero | D3DampingScheme::OptimizedPower => {
            let key = canonical_key(method);
            D3_ADDITIONAL_PARAMETER_SETS
                .iter()
                .find(|record| {
                    record.scheme == scheme && method_matches_normalized(record.method, &key)
                })
                .map(|record| record.parameters)
        }
        D3DampingScheme::Cso => {
            let key = canonical_key(method);
            D3_CSO_PARAMETER_SETS
                .iter()
                .find(|record| method_matches_normalized(record.method, &key))
                .map(|record| record.parameters)
        }
        // Tagged v1.6.0 exposes the Z kernel and constructor but ships no named Z records.
        D3DampingScheme::Z => None,
    }
}

/// Iterate over every named parameter set executable by this crate.
///
/// The first 264 records come from pinned v1.2.1; the final eight CSO records
/// come from tagged v1.6.0. Z damping has no named records in v1.6.0.
pub fn damping_parameter_sets() -> impl Iterator<Item = D3DampingParameterSet> {
    let rational = D3_PARAMETER_SETS.iter().copied().map(|set| {
        let (scheme, parameters) = match set.variant {
            D3RationalVariant::Bj => (D3DampingScheme::Bj, D3DampingParameters::Bj(set.parameters)),
            D3RationalVariant::ModifiedBj => (
                D3DampingScheme::ModifiedBj,
                D3DampingParameters::ModifiedBj(set.parameters),
            ),
        };
        D3DampingParameterSet {
            method: set.method,
            scheme,
            parameters,
            doi: set.doi,
        }
    });
    rational
        .chain(D3_ADDITIONAL_PARAMETER_SETS.iter().copied())
        .chain(D3_CSO_PARAMETER_SETS.iter().copied())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn catalog_matches_pinned_rational_family_counts() {
        assert_eq!(D3_PARAMETER_SETS.len(), 162);
        assert_eq!(
            D3_PARAMETER_SETS
                .iter()
                .filter(|set| set.variant == D3RationalVariant::Bj)
                .count(),
            154
        );
        assert_eq!(
            D3_PARAMETER_SETS
                .iter()
                .filter(|set| set.variant == D3RationalVariant::ModifiedBj)
                .count(),
            8
        );
    }

    #[test]
    fn all_catalog_parameters_validate() {
        for set in D3_PARAMETER_SETS {
            set.parameters
                .validate()
                .unwrap_or_else(|error| panic!("{} {}: {error}", set.method, set.variant.name()));
        }
        let all: Vec<_> = damping_parameter_sets().collect();
        assert_eq!(all.len(), 272);
        assert_eq!(
            all.iter()
                .filter(|set| set.scheme == D3DampingScheme::Zero)
                .count(),
            80
        );
        assert_eq!(
            all.iter()
                .filter(|set| set.scheme == D3DampingScheme::ModifiedZero)
                .count(),
            8
        );
        assert_eq!(
            all.iter()
                .filter(|set| set.scheme == D3DampingScheme::OptimizedPower)
                .count(),
            14
        );
        assert_eq!(
            all.iter()
                .filter(|set| set.scheme == D3DampingScheme::Cso)
                .count(),
            8
        );
        assert_eq!(
            all.iter()
                .filter(|set| set.scheme == D3DampingScheme::Z)
                .count(),
            0
        );
        for set in all {
            set.parameters
                .validate()
                .unwrap_or_else(|error| panic!("{} {}: {error}", set.method, set.scheme.name()));
        }
    }

    #[test]
    fn lookup_handles_source_aliases_and_punctuation() {
        assert_eq!(
            parameter_set("PBE", D3RationalVariant::Bj)
                .unwrap()
                .parameters,
            D3Parameters::PBE_BJ
        );
        assert_eq!(
            parameter_set("PBE-0", D3RationalVariant::Bj)
                .unwrap()
                .method,
            "pbe0"
        );
        assert_eq!(
            parameter_set("BP86", D3RationalVariant::Bj).unwrap().method,
            "bp"
        );
        assert_eq!(
            parameter_set("B3LYP5", D3RationalVariant::Bj)
                .unwrap()
                .method,
            "b3lyp"
        );
        assert_eq!(
            parameter_set("LC-omega-HPBE", D3RationalVariant::Bj)
                .unwrap()
                .method,
            "lc_whpbe"
        );
        assert_eq!(
            parameter_set("τHCTH", D3RationalVariant::Bj)
                .unwrap()
                .method,
            "tauhcth"
        );
        assert!(parameter_set("definitely-unknown", D3RationalVariant::Bj).is_none());
    }

    #[test]
    fn non_rational_lookup_uses_source_values() {
        assert_eq!(
            damping_parameters("PBE", D3DampingScheme::Zero),
            Some(D3DampingParameters::Zero(D3ZeroParameters::new(
                1.0, 0.722, 1.217, 1.0
            )))
        );
        assert_eq!(
            damping_parameters("PBE", D3DampingScheme::ModifiedZero),
            Some(D3DampingParameters::ModifiedZero(
                D3ModifiedZeroParameters::new(1.0, 0.0, 2.340218, 1.0, 0.129434)
            ))
        );
        assert_eq!(
            damping_parameters("PBE", D3DampingScheme::OptimizedPower),
            Some(D3DampingParameters::OptimizedPower(
                D3OptimizedPowerParameters::new(0.91826, 0.0, 0.2, 4.75, 6.0)
            ))
        );
        assert_eq!(
            damping_parameters("slater-dirac-exchange", D3DampingScheme::Zero)
                .unwrap()
                .scheme(),
            D3DampingScheme::Zero
        );
        assert_eq!(
            damping_parameters("PBE", D3DampingScheme::Cso),
            Some(D3DampingParameters::Cso(D3CsoParameters::new(
                1.0, 0.24, 2.5, 0.0, 6.25
            )))
        );
        assert!(damping_parameters("PBE", D3DampingScheme::Z).is_none());
    }

    #[test]
    fn modified_bj_uses_its_distinct_fitted_values() {
        let set = parameter_set("pbe", D3RationalVariant::ModifiedBj).unwrap();
        assert_eq!(
            set.parameters,
            D3Parameters::new(1.0, 0.358940, 1.0, 0.012092, 5.938951)
        );
        assert_eq!(set.doi, Some("10.1021/acs.jpclett.6b00780"));
    }
}
