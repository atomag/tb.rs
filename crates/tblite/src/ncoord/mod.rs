//! Coordination number calculation
//!
//! Reference: tblite/src/tblite/ncoord/*.f90

pub mod r#type;
pub mod gfn1;
pub mod gfn2;

pub use r#type::NCoordType;
pub use gfn1::Gfn1NCoord;
pub use gfn2::Gfn2NCoord;
