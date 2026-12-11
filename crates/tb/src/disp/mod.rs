//! Dispersion corrections (D3, D4)
//!
//! Reference: tblite/src/tblite/disp/*.f90

mod correction;
pub mod d4;

pub use correction::{DispersionCorrection, DispersionKind};
pub use d4::D4Dispersion;
