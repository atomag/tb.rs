//! Classical corrections (halogen bonding, etc.)
//!
//! Reference: tblite/src/tblite/classical/*.f90

pub mod halogen;
pub mod r#type;

pub use halogen::HalogenCorrection;
pub use r#type::ClassicalType;
