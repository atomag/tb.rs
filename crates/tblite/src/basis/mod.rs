//! Basis set handling
//!
//! Reference: tblite/src/tblite/basis/*.f90

pub mod cgto;
pub mod slater;
pub mod slater_data;
pub mod r#type;

pub use r#type::{BasisSet, Shell};
