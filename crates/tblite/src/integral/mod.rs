//! Integral calculation (overlap, kinetic, nuclear, dipole, quadrupole, etc.)
//!
//! Reference: tblite/src/tblite/integral/*.f90

pub mod cutoff;
pub mod dipole;
pub mod kinetic;
pub mod multipole;
pub mod multipole_grad;
pub mod nuclear;
pub mod overlap;
pub mod quadrupole;
pub(crate) mod recurrence;
pub mod trafo;
pub mod r#type;

pub use dipole::{compute_dipole, DipoleIntegrals};
pub use kinetic::compute_kinetic;
pub use multipole::{compute_multipole, MultipoleIntegrals};
pub use nuclear::compute_nuclear;
pub use overlap::{compute_overlap, OverlapIntegrals};
pub use quadrupole::{compute_quadrupole, QuadrupoleIntegrals};
pub use r#type::IntegralStorage;
