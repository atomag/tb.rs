//! DFT-D4 element and functional damping parameters.
//!
//! Reference: `dftd4/src/dftd4/param.f90` and `dftd4/assets/parameters.toml`.

pub mod elements;
pub mod functionals;

pub use functionals::{
    all_d4_parameter_sets, gxtb_screened_damping, lookup_d4, lookup_d4_variant,
    supported_d4_methods, D4ParameterSet, D4ParameterVariant,
};
