//! Basis set handling
//!
//! Reference: tblite/src/tblite/basis/*.f90

pub mod slater;
pub mod cgto;
pub mod r#type;

pub use r#type::{BasisSet, Shell};
