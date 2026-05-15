//! DFT-D4 dispersion correction library
//!
//! Reference: dftd4 library (Fortran)
//!
//! This crate provides the DFT-D4 dispersion correction as used in tblite.

pub mod charges;
pub mod damping;
pub mod data;
pub mod dispersion;
pub mod model;
pub mod ncoord;
pub mod param;
pub mod reference_data;

pub use damping::RationalDampingParameters;
pub use model::D4Model;
pub use model::D4QMod;
pub use ncoord::get_coordination_number;
