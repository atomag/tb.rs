//! DFT-D4 dispersion correction library
//!
//! Reference: dftd4 library (Fortran)
//!
//! This crate provides the DFT-D4 dispersion correction as used in tblite.

pub mod damping;
pub mod charges;
pub mod model;
pub mod param;

pub use damping::RationalDampingParameters;
pub use model::D4Model;
pub use model::D4QMod;
