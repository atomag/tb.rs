// SPDX-License-Identifier: LGPL-3.0-or-later
//! Unified XC functional parameter catalog across DFT-D3, DFT-D4, D4S, and revD4.

pub use crate::d3::{
    damping_parameter_sets as all_d3_damping_parameter_sets,
    damping_parameters as lookup_d3_damping, parameter_set as lookup_d3_rational,
    D3DampingParameterSet, D3ParameterSet, D3RationalVariant, D3_ADDITIONAL_PARAMETER_SETS,
    D3_CSO_PARAMETER_SETS, D3_PARAMETER_SETS,
};
pub use crate::d4::param::{
    all_d4_parameter_sets, gxtb_screened_damping, lookup_d4, lookup_d4_variant,
    supported_d4_methods, D4ParameterSet, D4ParameterVariant,
};

/// Return every unique canonical functional name in the built-in D3 database.
#[must_use]
pub fn supported_d3_methods() -> Vec<&'static str> {
    let mut names = Vec::new();
    for record in all_d3_damping_parameter_sets() {
        if !names.contains(&record.method) {
            names.push(record.method);
        }
    }
    names.sort_unstable();
    names
}
