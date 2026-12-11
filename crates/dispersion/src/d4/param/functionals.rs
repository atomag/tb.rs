// SPDX-License-Identifier: LGPL-3.0-or-later
//! Built-in DFT-D4 / D4S functional damping parameter database.
//!
//! Records are generated from upstream `dftd4/assets/parameters.toml` (v4.3.x)
//! together with official spelling aliases from `dftd4/src/dftd4/param.f90`
//! and the GFN2-xTB parameterization.

use crate::d4::damping::{RationalDampingParameters, ScreenedDampingParameters};

/// D4 rational-damping parameterization variant.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum D4ParameterVariant {
    /// Standard EEQ-D4(BJ)-ATM parameters (`bj-eeq-atm`).
    BjEeqAtm,
    /// Two-body-only EEQ-D4(BJ) parameters (`bj-eeq-two`).
    BjEeqTwo,
    /// Many-body RPA-like EEQ-D4(BJ)-MBD parameters (`bj-eeq-mbd`).
    BjEeqMbd,
}

impl D4ParameterVariant {
    /// Stable short name matching upstream `parameters.toml`.
    pub const fn name(self) -> &'static str {
        match self {
            Self::BjEeqAtm => "bj-eeq-atm",
            Self::BjEeqTwo => "bj-eeq-two",
            Self::BjEeqMbd => "bj-eeq-mbd",
        }
    }
}

/// One built-in DFT-D4 rational damping parameter record.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct D4ParameterSet {
    /// Canonical density-functional or method name.
    pub method: &'static str,
    /// Parameterization variant (`bj-eeq-atm`, `bj-eeq-two`, or `bj-eeq-mbd`).
    pub variant: D4ParameterVariant,
    /// Rational Becke-Johnson damping parameters.
    pub parameters: RationalDampingParameters,
    /// DOI recorded for this parameter set.
    pub doi: Option<&'static str>,
}

impl D4ParameterSet {
    /// Charge-scaling and Gaussian width parameters `(ga, gc, wf)` for this method.
    ///
    /// Almost all DFT-D4 parameterizations use the standard `(3.0, 2.0, 6.0)`
    /// D4 model; Grimme 2021 `r2SCAN-3c` uses `(2.0, 1.0, 6.0)`.
    #[must_use]
    pub fn charge_scaling(&self) -> (f64, f64, f64) {
        if self.method.eq_ignore_ascii_case("r2scan-3c") {
            (2.0, 1.0, 6.0)
        } else {
            (3.0, 2.0, 6.0)
        }
    }
}

macro_rules! d4_record {
    ($method:literal, $variant:expr, $s6:expr, $s8:expr, $s9:expr, $a1:expr, $a2:expr, $alp:expr, $doi:expr) => {
        D4ParameterSet {
            method: $method,
            variant: $variant,
            parameters: RationalDampingParameters {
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

include!("d4_parameter_data.in");

fn normalize_name(name: &str) -> String {
    let base = name.split('/').next().unwrap_or(name).trim();
    base.to_lowercase()
        .replace('²', "2")
        .replace('ω', "w")
        .replace("omega", "w")
        .replace(['-', '_', ' '], "")
}

fn canonical_method_key(name: &str) -> String {
    let normalized = normalize_name(name);
    for &(alias, target) in D4_ALIASES {
        if alias == normalized {
            return normalize_name(target);
        }
    }
    normalized
}

/// Return every built-in D4 parameter record.
#[must_use]
pub fn all_d4_parameter_sets() -> &'static [D4ParameterSet] {
    D4_RECORDS
}

/// Return every unique canonical functional name in the built-in D4 database.
#[must_use]
pub fn supported_d4_methods() -> Vec<&'static str> {
    let mut names = Vec::new();
    for record in D4_RECORDS {
        if names.last().copied() != Some(record.method) {
            names.push(record.method);
        }
    }
    names
}

/// Look up an exact built-in D4 parameter record for `method` and `variant`.
#[must_use]
pub fn lookup_d4_variant(method: &str, variant: D4ParameterVariant) -> Option<D4ParameterSet> {
    let target = canonical_method_key(method);
    D4_RECORDS
        .iter()
        .copied()
        .find(|record| record.variant == variant && normalize_name(record.method) == target)
}

/// Look up published EEQ-D4(BJ) parameters for `method`.
///
/// When `atm` is `true`, returns the `bj-eeq-atm` record with its published `s9`.
/// When `atm` is `false`, retains the ATM-fit pair parameters with `s9 = 0.0`
/// (matching Atomli's `DFTD4(..., atm=False)` contract); callers wanting the
/// separate two-body refit can query [`lookup_d4_variant`] with
/// [`D4ParameterVariant::BjEeqTwo`].
#[must_use]
pub fn lookup_d4(method: &str, atm: bool) -> Option<D4ParameterSet> {
    let mut record = lookup_d4_variant(method, D4ParameterVariant::BjEeqAtm)?;
    if !atm {
        record.parameters.s9 = 0.0;
    }
    Some(record)
}

/// Return the published screened-damping parameters for g-xTB D4S-rev.
#[must_use]
pub const fn gxtb_screened_damping() -> ScreenedDampingParameters {
    ScreenedDampingParameters::GXTB_RELEASE
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolves_major_functionals_and_aliases() {
        let pbe = lookup_d4("PBE", true).expect("PBE");
        assert_eq!(pbe.method, "pbe");
        assert!((pbe.parameters.s8 - 0.95948085).abs() < 1e-12);
        assert_eq!(pbe.parameters.s9, 1.0);

        let pbe_no_atm = lookup_d4("pbe", false).expect("PBE no ATM");
        assert_eq!(pbe_no_atm.parameters.s9, 0.0);
        assert_eq!(pbe_no_atm.parameters.a1, pbe.parameters.a1);

        let r2scan3c = lookup_d4("r2SCAN-3c", true).expect("r2SCAN-3c");
        assert_eq!(r2scan3c.method, "r2scan-3c");
        assert_eq!(r2scan3c.parameters.s8, 0.0);
        assert_eq!(r2scan3c.parameters.s9, 2.0);
        assert!((r2scan3c.parameters.a1 - 0.42).abs() < 1e-12);
        assert!((r2scan3c.parameters.a2 - 5.65).abs() < 1e-12);
        assert_eq!(lookup_d4("r2scan3c", true), Some(r2scan3c));
        assert_eq!(lookup_d4("r²scan-3c", true), Some(r2scan3c));

        assert_eq!(lookup_d4("BP86", true).map(|r| r.method), Some("bp"));
        assert_eq!(lookup_d4("B3-LYP/def2-TZVP", true).map(|r| r.method), Some("b3lyp"));
        assert_eq!(lookup_d4("ωB97M", true).map(|r| r.method), Some("wb97m"));
        assert_eq!(lookup_d4("CAM-B3LYP", true).map(|r| r.method), Some("camb3lyp"));
        assert_eq!(lookup_d4("GFN2", true).map(|r| r.method), Some("gfn2-xtb"));

        // Verify upstream v4.3 fix for r2scan-cidh
        let cidh = lookup_d4("r2scan-cidh", true).expect("r2scan-cidh");
        assert!((cidh.parameters.a2 - 5.9125).abs() < 1e-12);
        assert!(supported_d4_methods().len() >= 119);
    }
}
